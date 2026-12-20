use tfhe::shortint::{Ciphertext, ServerKey};

use crate::inference::forest_tensor::ForestGemmTensors;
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
        let p = self.gemm.select_features(x_q);
        let q = self.gemm.compare_with_thresholds(&p, &self.server_key);
        let s = self.gemm.compute_paths(&q, &self.server_key);
        let out = self.gemm.compute_output(s, &self.server_key);
        
        out
    }

    pub fn predict_forest(
        &self,
        forest_gemm: &ForestGemmTensors,
        x_q: &[Ciphertext],
    ) -> Vec<Ciphertext> {
        let p = forest_gemm.select_features(x_q);
        let q = forest_gemm.compare_with_thresholds(&p, &self.server_key);
        let s = forest_gemm.compute_paths(&q, &self.server_key);
        forest_gemm.compute_output(s, &self.server_key)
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

    #[test]
    fn test_server_predict_forest() {
        use crate::inference::forest::RandomForest;
        use crate::inference::tree::Node;
        use std::collections::HashMap;
        use tfhe::shortint::parameters::v1_0::V1_0_PARAM_MESSAGE_3_CARRY_3_KS_PBS_GAUSSIAN_2M64;

        let forest = RandomForest::<i16>::from_quantized_json("src/python/forest_quantized.json")
            .expect("failed to load forest_quantized.json");
        let p_bits = forest.p.expect("forest_quantized.json missing p");
        let forest_gemm = forest
            .gemm
            .clone()
            .expect("forest_quantized.json missing gemm tensors");

        // Load balanced samples from penguins_raw.csv (change SAMPLES_PER_CLASS as needed)
        const SAMPLES_PER_CLASS: usize = 1;
        let mut rdr = csv::Reader::from_path("src/python/penguins_raw.csv")
            .expect("failed to read penguins_raw.csv");
        let headers: HashMap<String, usize> = rdr
            .headers()
            .unwrap()
            .iter()
            .enumerate()
            .map(|(i, h)| (h.to_string(), i))
            .collect();

        let csv_col = |feat: &str| -> (&str, Option<&str>) {
            match feat {
                "num__bill_length_mm" => ("Culmen Length (mm)", None),
                "num__bill_depth_mm" => ("Culmen Depth (mm)", None),
                "num__flipper_length_mm" => ("Flipper Length (mm)", None),
                "num__body_mass_g" => ("Body Mass (g)", None),
                "cat__island_Biscoe" => ("Island", Some("Biscoe")),
                "cat__island_Dream" => ("Island", Some("Dream")),
                "cat__island_Torgersen" => ("Island", Some("Torgersen")),
                "cat__sex_Female" => ("Sex", Some("FEMALE")),
                "cat__sex_Male" => ("Sex", Some("MALE")),
                other => panic!("unknown forest feature: {other}"),
            }
        };

        let max_q = (1i64 << p_bits) - 1;
        let mut class_counts = vec![0usize; forest.classes.len()];
        let mut samples: Vec<(Vec<u64>, u64)> = Vec::new();

        for rec in rdr.records().map(|r| r.unwrap()) {
            let required = [
                "Culmen Length (mm)",
                "Culmen Depth (mm)",
                "Flipper Length (mm)",
                "Body Mass (g)",
                "Sex",
            ];
            if required
                .iter()
                .any(|c| matches!(rec[headers[*c]].trim(), "" | "NA"))
            {
                continue;
            }
            let species = rec[headers["Species"]].split_whitespace().next().unwrap();
            let y = forest.classes.iter().position(|c| c == species).unwrap();
            if class_counts[y] >= SAMPLES_PER_CLASS {
                continue;
            }
            class_counts[y] += 1;

            let x_q: Vec<u64> = forest
                .features
                .iter()
                .map(|feat| {
                    let (col, cat) = csv_col(feat);
                    let raw = match cat {
                        None => rec[headers[col]].parse::<f64>().unwrap(),
                        Some(val) => if rec[headers[col]].trim() == val { 1.0 } else { 0.0 },
                    };
                    let q = &forest.q_x[feat];
                    let v = (raw / q.delta + 0.5).floor() as i64 + q.z as i64;
                    v.clamp(0, max_q) as u64
                })
                .collect();
            samples.push((x_q, y as u64));
        }

        let eval_plain_tree = |nodes: &[Node<i16>], x: &[u64]| -> u64 {
            let mut idx = 0;
            loop {
                match &nodes[idx] {
                    Node::Leaf { class_id } => return *class_id as u64,
                    Node::Internal {
                        feature,
                        threshold,
                        left,
                        right,
                    } => {
                        idx = if (x[*feature] as i16) <= *threshold {
                            *left
                        } else {
                            *right
                        };
                    }
                }
            }
        };

        let (client_key, server_key) = gen_keys(V1_0_PARAM_MESSAGE_3_CARRY_3_KS_PBS_GAUSSIAN_2M64);
        let server = Server::new(server_key).expect("failed to initialize Server");

        let n_classes = forest.classes.len();
        let mut correct = 0usize;
        let mut enc_times = Vec::with_capacity(samples.len());
        let mut pred_times = Vec::with_capacity(samples.len());
        let mut dec_times = Vec::with_capacity(samples.len());
        let mut e2e_times = Vec::with_capacity(samples.len());

        for (idx, (x_q, y)) in samples.iter().enumerate() {
            // Plaintext quantized forest prediction (exact ground truth for FHE check)
            let plain_tree_preds: Vec<u64> = forest
                .trees
                .iter()
                .map(|t| eval_plain_tree(&t.nodes, x_q))
                .collect();
            let mut plain_votes = vec![0usize; n_classes];
            for &cls in &plain_tree_preds {
                plain_votes[cls as usize] += 1;
            }
            let plain_pred = (0..n_classes)
                .max_by_key(|&c| (plain_votes[c], std::cmp::Reverse(c)))
                .unwrap() as u64;

            let t_enc = Instant::now();
            let x_enc: Vec<Ciphertext> = x_q.iter().map(|&val| client_key.encrypt(val)).collect();
            let enc_ms = t_enc.elapsed().as_secs_f64() * 1000.0;

            let t_pred = Instant::now();
            let tree_outs = server.predict_forest(&forest_gemm, &x_enc);
            let pred_ms = t_pred.elapsed().as_secs_f64() * 1000.0;

            // Step 5.2 (client): decrypt each tree prediction & take majority vote
            let t_dec = Instant::now();
            let mut votes = vec![0usize; n_classes];
            let mut fhe_tree_preds = Vec::with_capacity(tree_outs.len());
            for ct in &tree_outs {
                let cls = client_key.decrypt(ct);
                fhe_tree_preds.push(cls);
                votes[cls as usize] += 1;
            }
            let pred = (0..n_classes)
                .max_by_key(|&c| (votes[c], std::cmp::Reverse(c)))
                .unwrap() as u64;
            let dec_ms = t_dec.elapsed().as_secs_f64() * 1000.0;

            let e2e_ms = enc_ms + pred_ms + dec_ms;
            enc_times.push(enc_ms);
            pred_times.push(pred_ms);
            dec_times.push(dec_ms);
            e2e_times.push(e2e_ms);

            println!(
                "row {:2}: pred={} plain_pred={} y={} votes={:?} | enc={:.3}ms predict={:.1}ms dec={:.3}ms total={:.1}ms",
                idx, pred, plain_pred, y, votes, enc_ms, pred_ms, dec_ms, e2e_ms
            );

            assert_eq!(
                fhe_tree_preds, plain_tree_preds,
                "FHE per-tree predictions diverged from plaintext on row {idx}"
            );
            assert_eq!(pred, plain_pred);
            if pred == *y {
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

        let n = samples.len();
        println!(
            "\nForest ({} trees) passed {}/{} exact matches | accuracy: {}/{} ({:.1}%)",
            forest.trees.len(),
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