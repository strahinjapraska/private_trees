use std::time::Instant;
use tfhe::shortint::{Ciphertext, ServerKey};

use crate::inference::tensor::GemmTensors;
use crate::inference::tree::Tree;

pub struct Server {
    pub server_key: ServerKey,
    pub gemm: GemmTensors,
}

impl Server {
    pub fn new(server_key: ServerKey) -> Result<Server, Box<dyn std::error::Error>> {
        let q_json = std::fs::read_to_string("src/python/tree_quantized.json")?;
        let q_tree: Tree<i16> = serde_json::from_str(&q_json)?;
        let gemm = q_tree.gemm.expect("GEMM tensors not found in quantized tree");

        Ok(Server { server_key, gemm })
    }

    pub fn predict(&self, x_q: &[Ciphertext]) -> Ciphertext {
        let t0 = Instant::now();
        let p = self.gemm.select_features(x_q);
        let t_select = t0.elapsed();

        let t1 = Instant::now();
        let q = self.gemm.compare_with_thresholds(&p, &self.server_key);
        let t_compare = t1.elapsed();

        let t2 = Instant::now();
        let s = self.gemm.compute_paths(&q, &self.server_key);
        let t_paths = t2.elapsed();

        let t3 = Instant::now();
        let out = self.gemm.compute_output(s, &self.server_key);
        let t_output = t3.elapsed();

        println!(
            "  timings: select={:.3}ms | compare={:.1}ms | paths={:.1}ms | output={:.3}ms",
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
    use tfhe::shortint::gen_keys;
    use tfhe::shortint::parameters::v1_0::V1_0_PARAM_MESSAGE_2_CARRY_2_KS_PBS_GAUSSIAN_2M64;
    use tfhe::shortint::parameters::{CarryModulus, MessageModulus};

    #[derive(Deserialize)]
    struct TestVector {
        x_q: Vec<u8>,
        plain_pred: u64,
        y: u64,
    }

    #[test]
    fn test_server_predict() {
        let vectors_json = std::fs::read_to_string("src/python/test_vectors.json")
            .expect("failed to read test_vectors.json");
        let mut vectors: Vec<TestVector> =
            serde_json::from_str(&vectors_json).expect("failed to parse test_vectors.json");
        vectors.truncate(10);

        let (client_key, server_key) = gen_keys(V1_0_PARAM_MESSAGE_2_CARRY_2_KS_PBS_GAUSSIAN_2M64);
        let server = Server::new(server_key).expect("failed to initialize Server");

        let mut correct = 0usize;
        let mut enc_times = Vec::with_capacity(vectors.len());
        let mut pred_times = Vec::with_capacity(vectors.len());
        let mut dec_times = Vec::with_capacity(vectors.len());
        let mut e2e_times = Vec::with_capacity(vectors.len());

        for (idx, v) in vectors.iter().enumerate() {
            let t_enc = Instant::now();
            let x_enc: Vec<Ciphertext> = v
                .x_q
                .iter()
                .map(|&val| {
                    client_key.encrypt_with_message_and_carry_modulus(
                        val as u64,
                        MessageModulus(8),
                        CarryModulus(2),
                    )
                })
                .collect();
            let enc_ms = t_enc.elapsed().as_secs_f64() * 1000.0;

            let t_pred = Instant::now();
            let out_enc = server.predict(&x_enc);
            let pred_ms = t_pred.elapsed().as_secs_f64() * 1000.0;

            let t_dec = Instant::now();
            let pred: u64 = client_key.decrypt(&out_enc);
            let dec_ms = t_dec.elapsed().as_secs_f64() * 1000.0;

            let e2e_ms = enc_ms + pred_ms + dec_ms;
            enc_times.push(enc_ms);
            pred_times.push(pred_ms);
            dec_times.push(dec_ms);
            e2e_times.push(e2e_ms);

            println!(
                "row {:2}: pred={} plain_pred={} y={} | enc={:.3}ms predict={:.1}ms dec={:.3}ms total={:.1}ms",
                idx, pred, v.plain_pred, v.y, enc_ms, pred_ms, dec_ms, e2e_ms
            );

            assert_eq!(
                pred, v.plain_pred,
                "FHE prediction diverged from plaintext GEMM on row {idx}"
            );
            if pred == v.y {
                correct += 1;
            }
        }

        let stats = |xs: &[f64]| -> (f64, f64, f64, f64) {
            let total: f64 = xs.iter().sum();
            let avg = total / xs.len() as f64;
            let min = xs.iter().copied().fold(f64::INFINITY, f64::min);
            let max = xs.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            (total, avg, min, max)
        };

        let (enc_tot, enc_avg, enc_min, enc_max) = stats(&enc_times);
        let (pred_tot, pred_avg, pred_min, pred_max) = stats(&pred_times);
        let (dec_tot, dec_avg, dec_min, dec_max) = stats(&dec_times);
        let (e2e_tot, e2e_avg, e2e_min, e2e_max) = stats(&e2e_times);

        let n = vectors.len();
        println!(
            "\nPassed {}/{} exact matches | accuracy: {}/{} ({:.1}%)",
            n,
            n,
            correct,
            n,
            (correct as f64 / n as f64) * 100.0,
        );
        println!(
            "Timing summary over {} rows:\n  {:<18} total={:8.3}ms | avg={:7.3}ms | min={:7.3}ms | max={:7.3}ms\n  {:<18} total={:8.3}ms | avg={:7.3}ms | min={:7.3}ms | max={:7.3}ms\n  {:<18} total={:8.3}ms | avg={:7.3}ms | min={:7.3}ms | max={:7.3}ms\n  {:<18} total={:8.3}ms | avg={:7.3}ms | min={:7.3}ms | max={:7.3}ms",
            n,
            "Encryption:", enc_tot, enc_avg, enc_min, enc_max,
            "Prediction:", pred_tot, pred_avg, pred_min, pred_max,
            "Decryption:", dec_tot, dec_avg, dec_min, dec_max,
            "Enc+Pred+Dec:", e2e_tot, e2e_avg, e2e_min, e2e_max,
        );
    }
}