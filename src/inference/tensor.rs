use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use tfhe::shortint::{Ciphertext, ServerKey};

#[derive(Debug, Deserialize, Serialize, Clone)]
pub struct GemmTensors {
    #[serde(rename = "A")]
    pub a: Vec<Vec<u8>>,
    #[serde(rename = "B")]
    pub b: Vec<i8>,
    #[serde(rename = "C")]
    pub c: Vec<Vec<i8>>,
    #[serde(rename = "D")]
    pub d: Vec<i8>,
    #[serde(rename = "L_q")]
    pub l_q: Vec<u8>,
}

/// 0-PBS boolean NOT (1 - ct) for a 0/1 shortint ciphertext (no +4 offset).
fn shortint_not(ct: &Ciphertext, sk: &ServerKey) -> Ciphertext {
    let mut neg = ct.clone();
    let orig = neg.message_modulus;
    neg.message_modulus.0 = 2;
    sk.bitnot_assign(&mut neg);
    neg.message_modulus = orig;
    neg
}

impl GemmTensors {
    /// Step 1: P <- x_q * A
    pub fn select_features<'a>(&self, x_q: &'a [Ciphertext]) -> Vec<&'a Ciphertext> {
        (0..self.b.len())
            .map(|i| &x_q[self.a.iter().position(|row| row[i] == 1).unwrap()])
            .collect()
    }

    /// Step 2: Q <- P <= B
    pub fn compare_with_thresholds(&self, p: &[&Ciphertext], sk: &ServerKey) -> Vec<Ciphertext> {
        p.par_iter()
            .zip(&self.b)
            .map(|(feat, &threshold)| {
                if threshold < 0 {
                    return sk.create_trivial(0);
                }
                let t = threshold as u64;
                let lut = sk.generate_lookup_table(|x| u64::from(x <= t));
                let mut res = sk.apply_lookup_table(feat, &lut);
                // Reset modulus from input's (8,2) to (4,4)
                res.message_modulus = sk.message_modulus;
                res.carry_modulus = sk.carry_modulus;
                res
            })
            .collect()
    }

    /// Steps 3 & 4 (+ leaf weighting(S*L_q)):
    pub fn compute_paths(&self, q: &[Ciphertext], sk: &ServerKey) -> Vec<Ciphertext> {
        let q_right: Vec<Ciphertext> = q.iter().map(|ct| shortint_not(ct, sk)).collect();

        (0..self.l_q.len())
            .into_par_iter()
            .filter(|&l| self.l_q[l] != 0)
            .map(|l| {
                let mut sum = sk.create_trivial(0);
                let mut n_right = 0u64;
                let mut depth = 0u64;
                for i in 0..self.c.len() {
                    match self.c[i][l] {
                        1 => {
                            sk.unchecked_add_assign(&mut sum, &q[i]);
                            depth += 1;
                        }
                        -1 => {
                            sk.unchecked_add_assign(&mut sum, &q_right[i]);
                            n_right += 1;
                            depth += 1;
                        }
                        _ => (),
                    }
                }

                debug_assert!(
                    depth <= sk.max_noise_level.get() as u64,
                    "leaf {l} depth {depth} exceeds shortint max noise level {}",
                    sk.max_noise_level.get()
                );

                let target = self.d[l] as u64 + n_right;
                let class_id = self.l_q[l] as u64;
                let lut = sk.generate_lookup_table(|s| if s == target { class_id } else { 0 });
                sk.apply_lookup_table(&sum, &lut)
            })
            .collect()
    }

    /// Step 5: T <- sum L_q S 
    /// 0 PBS when <= 5 non-zero leaves; automatically refreshes noise if > 5 leaves.
    pub fn compute_output(&self, mut leaves: Vec<Ciphertext>, sk: &ServerKey) -> Ciphertext {
        let mut total = sk.create_trivial(0);
        for ct in &mut leaves {
            sk.smart_add_assign(&mut total, ct);
        }
        total
    }
}