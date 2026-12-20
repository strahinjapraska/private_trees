use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use tfhe::integer::RadixCiphertext;
use tfhe::prelude::*;
use tfhe::shortint::ServerKey as ShortintServerKey;
use tfhe::{FheBool, FheInt8, FheUint2};
  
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

impl GemmTensors {
    /// P <- A*x_q 
    /// Selects from x_q features based on A 
    pub fn select_features<'a>(&self, x_q: &'a [FheInt8]) -> Vec<&'a FheInt8> {
        (0..self.b.len())
            .map(|i| &x_q[self.a.iter().position(|row| row[i] == 1).unwrap()])
            .collect()
    }

    /// Q <- P < B 
    /// Computes encrypted comparisons in parallel
    pub fn compare_with_thresholds(&self, p: &[&FheInt8]) -> Vec<FheBool>{
        p.par_iter()
        .zip(&self.b)
        .map(|(feat, &threshold)| feat.le(threshold)) 
        .collect()
    }

    /// R <- Q * C 
    /// S <- R == D 
    /// Returns Vec<FheUint2> (each encrypting 0 or 1).
    pub fn compute_paths(&self, q: &[FheBool], sk: &ShortintServerKey) -> Vec<FheUint2> {
        let n_leaf = self.d.len();
        let q_left: Vec<_> = q.iter().map(|b| b.clone().into_raw_parts()).collect();
        let q_right: Vec<_> = q.iter().map(|b| (!b).into_raw_parts()).collect();

        (0..n_leaf)
            .into_par_iter()
            .map(|l| {
                if self.l_q[l] == 0 {
                    return FheUint2::encrypt_trivial(0u8);
                }

                let mut sum = sk.create_trivial(0);
                let mut depth = 0u64;
                for i in 0..self.c.len() {
                    match self.c[i][l] {
                        1 => {
                            sk.unchecked_add_assign(&mut sum, &q_left[i]);
                            depth += 1;
                        }
                        -1 => {
                            sk.unchecked_add_assign(&mut sum, &q_right[i]);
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

                let lut = sk.generate_lookup_table(|s| u64::from(s == depth));
                let active = sk.apply_lookup_table(&sum, &lut);

                FheUint2::from_raw_parts(
                    RadixCiphertext::from(vec![active]),
                    Default::default(),
                    Default::default(),
                    Default::default(),
                )
            })
            .collect()
    }

    /// T <- S * L_q (
    pub fn compute_output(&self, s: &[FheUint2]) -> FheUint2 {
        s.par_iter()
            .zip(self.l_q.par_iter())
            .filter(|&(_, &leaf)| leaf != 0) // skip if class id = 0 to not waste time multiplying
            .map(|(s_l, &leaf)| {
                if leaf == 1 {
                    s_l.clone() // small optimization to avoid multiplying for no reason
                } else {
                    s_l * leaf
                }
            })
            .reduce_with(|a, b| a + b)
            .unwrap_or_else(|| FheUint2::encrypt_trivial(0u8))
    }

}