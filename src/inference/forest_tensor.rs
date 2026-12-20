use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use tfhe::shortint::{Ciphertext, ServerKey};

#[derive(Debug, Deserialize, Serialize, Clone)]
pub struct ForestGemmTensors {
    #[serde(rename = "A")]
    pub a: Vec<Vec<Vec<u8>>>, // (N, d, max_m)
    #[serde(rename = "B")]
    pub b: Vec<Vec<i16>>, // (N, max_m), -1 for padded nodes
    #[serde(rename = "C")]
    pub c: Vec<Vec<Vec<i8>>>, // (N, max_m, max_l)
    #[serde(rename = "D")]
    pub d: Vec<Vec<i8>>, // (N, max_l), -1 for padded leaves
    #[serde(rename = "L_q")]
    pub l_q: Vec<Vec<u8>>, // (N, max_l), class_id (0 for class-0 & padded leaves)
}

/// 0-PBS boolean NOT (1 - ct) for a 0/1 shortint ciphertext.
fn shortint_not(ct: &Ciphertext, sk: &ServerKey) -> Ciphertext {
    let mut neg = ct.clone();
    let orig = neg.message_modulus;
    neg.message_modulus.0 = 2;
    sk.bitnot_assign(&mut neg);
    neg.message_modulus = orig;
    neg
}

impl ForestGemmTensors {
    /// Step 1: P <- x_q * A 
    pub fn select_features<'a>(&self, x_q: &'a [Ciphertext]) -> Vec<Vec<Option<&'a Ciphertext>>> {
        (0..self.b.len())
            .map(|k| {
                (0..self.b[k].len())
                    .map(|i| {
                        if self.b[k][i] < 0 {
                            None
                        } else {
                            let feat = self.a[k].iter().position(|row| row[i] == 1).unwrap();
                            Some(&x_q[feat])
                        }
                    })
                    .collect()
            })
            .collect()
    }

    /// Step 2: Q <- P <= B
    pub fn compare_with_thresholds(
        &self,
        p: &[Vec<Option<&Ciphertext>>],
        sk: &ServerKey,
    ) -> Vec<Vec<Ciphertext>> {
        p.par_iter()
            .zip(&self.b)
            .map(|(p_tree, b_tree)| {
                p_tree
                    .par_iter()
                    .zip(b_tree)
                    .map(|(feat_opt, &threshold)| {
                        let Some(feat) = feat_opt else {
                            return sk.create_trivial(0);
                        };
                        if threshold < 0 {
                            return sk.create_trivial(0);
                        }
                        let t = threshold as u64;
                        let lut = sk.generate_lookup_table(|x| u64::from(x <= t));
                        let mut res = sk.apply_lookup_table(feat, &lut);
                        res.message_modulus = sk.message_modulus;
                        res.carry_modulus = sk.carry_modulus;
                        res
                    })
                    .collect()
            })
            .collect()
    }

    /// Steps 3 & 4 (fused with L_q): skips padded and class-0 leaves (l_q[k][l] == 0).
    /// 0-PBS path sum up to depth <= sk.max_noise_level (e.g. 9 on 3_3) + 1 PBS LUT per leaf.
    pub fn compute_paths(&self, q: &[Vec<Ciphertext>], sk: &ServerKey) -> Vec<Vec<Ciphertext>> {
        let q_right: Vec<Vec<Ciphertext>> = q
            .iter()
            .map(|row| row.iter().map(|ct| shortint_not(ct, sk)).collect())
            .collect();

        (0..self.l_q.len())
            .into_par_iter()
            .map(|k| {
                (0..self.l_q[k].len())
                    .into_par_iter()
                    .filter(|&l| self.l_q[k][l] != 0)
                    .map(|l| {
                        let mut sum = sk.create_trivial(0);
                        for i in 0..self.c[k].len() {
                            match self.c[k][i][l] {
                                1 => sk.unchecked_add_assign(&mut sum, &q[k][i]),
                                -1 => sk.unchecked_add_assign(&mut sum, &q_right[k][i]),
                                _ => (),
                            }
                        }

                        let target = self.d[k][l] as u64;
                        debug_assert!(
                            target <= sk.max_noise_level.get() as u64,
                            "tree {k} leaf {l} depth {target} exceeds shortint max noise level {}",
                            sk.max_noise_level.get()
                        );

                        let class_id = self.l_q[k][l] as u64;
                        let lut = sk.generate_lookup_table(|s| if s == target { class_id } else { 0 });
                        sk.apply_lookup_table(&sum, &lut)
                    })
                    .collect()
            })
            .collect()
    }

    /// Step 5.1 (encrypted, server): returns one encrypted class prediction T_k per tree.
    /// Step 5.2 (clear, client): decrypt each T_k and take majority vote.
    pub fn compute_output(
        &self,
        mut tree_leaves: Vec<Vec<Ciphertext>>,
        sk: &ServerKey,
    ) -> Vec<Ciphertext> {
        tree_leaves
            .par_iter_mut()
            .map(|leaves| {
                let mut total = sk.create_trivial(0);
                for ct in leaves.iter_mut() {
                    sk.smart_add_assign(&mut total, ct);
                }
                total
            })
            .collect()
    }
}
