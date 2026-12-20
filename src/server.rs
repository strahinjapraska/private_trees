use std::time::Instant;
use tfhe::shortint::ServerKey as ShortintServerKey;
use tfhe::{FheInt8, FheUint2, ServerKey, set_server_key};

use crate::inference::tensor::GemmTensors;
use crate::inference::tree::Tree;

pub struct Server {
    pub server_key: ServerKey,
    pub shortint_sk: ShortintServerKey,
    pub gemm: GemmTensors,
}

impl Server {
    pub fn new(server_key: ServerKey) -> Result<Server, Box<dyn std::error::Error>> {
        let q_json = std::fs::read_to_string("src/python/tree_quantized.json")?;
        let q_tree: Tree<i8> = serde_json::from_str(&q_json)?;
        let gemm = q_tree.gemm.expect("GEMM tensors not found in quantized tree");

        let (int_sk, ..) = server_key.clone().into_raw_parts();
        let shortint_sk = int_sk.into_raw_parts();

        // Install server_key on the current thread and all Rayon worker threads
        set_server_key(server_key.clone());
        rayon::broadcast(|_| {
            set_server_key(server_key.clone());
        });

        Ok(Server {
            server_key,
            shortint_sk,
            gemm,
        })
    }

    pub fn predict(&self, x_q: &[FheInt8]) -> FheUint2 {
        let t0 = Instant::now();
        let p = self.gemm.select_features(x_q);
        let t_select = t0.elapsed();

        let t1 = Instant::now();
        let q = self.gemm.compare_with_thresholds(&p);
        let t_compare = t1.elapsed();

        let t2 = Instant::now();
        let s = self.gemm.compute_paths(&q, &self.shortint_sk);
        let t_paths = t2.elapsed();

        let t3 = Instant::now();
        let out = self.gemm.compute_output(&s);
        let t_output = t3.elapsed();

        println!(
            "  timings: select={:.3}ms | compare={:.1}ms | paths={:.1}ms | output={:.1}ms",
            t_select.as_secs_f64() * 1000.0,
            t_compare.as_secs_f64() * 1000.0,
            t_paths.as_secs_f64() * 1000.0,
            t_output.as_secs_f64() * 1000.0,
        );

        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde::Deserialize;
    use std::time::Instant;
    use tfhe::prelude::*;
    use tfhe::{ConfigBuilder, generate_keys};

    #[derive(Deserialize)]
    struct TestVector {
        x_q: Vec<i8>,
        plain_pred: u8,
        y: u8,
    }

    #[test]
    fn test_server_predict() {
        let vectors_json = std::fs::read_to_string("src/python/test_vectors.json")
            .expect("failed to read test_vectors.json");
        let vectors: Vec<TestVector> =
            serde_json::from_str(&vectors_json).expect("failed to parse test_vectors.json");

        let (client_key, server_key) = generate_keys(ConfigBuilder::default().build());
        let server = Server::new(server_key).expect("failed to initialize Server");

        let mut correct = 0usize;
        let mut total_predict_ms = 0.0f64;

        for (idx, v) in vectors.iter().enumerate() {
            let x_enc: Vec<FheInt8> = v
                .x_q
                .iter()
                .map(|&val| FheInt8::try_encrypt(val, &client_key).unwrap())
                .collect();

            let start = Instant::now();
            let out_enc = server.predict(&x_enc);
            let elapsed_ms = start.elapsed().as_secs_f64() * 1000.0;
            total_predict_ms += elapsed_ms;

            let pred: u8 = out_enc.decrypt(&client_key);
            println!(
                "row {:2}: pred={} plain_pred={} y={} ({:.1} ms)",
                idx, pred, v.plain_pred, v.y, elapsed_ms
            );

            assert_eq!(
                pred, v.plain_pred,
                "FHE prediction diverged from plaintext GEMM on row {idx}"
            );
            if pred == v.y {
                correct += 1;
            }
        }

        let n = vectors.len();
        println!(
            "\nPassed {}/{} exact matches | accuracy: {}/{} ({:.1}%) | avg predict: {:.1} ms/row",
            n,
            n,
            correct,
            n,
            (correct as f64 / n as f64) * 100.0,
            total_predict_ms / n as f64
        );
    }
}