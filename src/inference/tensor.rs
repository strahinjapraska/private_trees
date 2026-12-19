use serde::{Deserialize, Serialize};
use tfhe::{FheBool, FheInt4, FheInt8, FheUint2};
use rayon::prelude::*;
use tfhe::prelude::*; 
  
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

    /// C <- Q * C 
    /// S <- R == C 
    /// Computes path indicator for each leaf node in parallel by summing columns of C weighted by Q and checking if == D
    pub fn compute_paths(&self, q: &[FheBool]) -> Vec<FheBool> {
        let n_leaf = self.d.len();
        let q_int : Vec<FheInt4> =  q.iter()
            .map(|b| b.clone().cast_into())
            .collect(); 

        (0..n_leaf)
        .into_par_iter() 
        .map(|l|{
            if self.l_q[l] == 0 {
                return FheBool::encrypt_trivial(false);
            }
            let mut sum = FheInt4::encrypt_trivial(0i8); 
            for i in 0..self.c.len(){
                match self.c[i][l]{
                    1 => sum = &sum + &q_int[i], 
                    -1 => sum = &sum - &q_int[i], 
                    _ => (), 
                }
            }
            sum.eq(self.d[l])
        }).collect()
    }

    /// S <- R* L_q  
    pub fn compute_output(&self, s: &[FheBool]) -> FheUint2{
        let output: Vec<FheUint2> = 
        s.par_iter()
        .zip(self.l_q.par_iter()) 
        .filter(|&(_, &leaf)|  leaf != 0)// skip if class id = 0 to not waste time multiplying
        .map(|(s_l, &leaf) | {
            let s_int = FheUint2::cast_from(s_l.clone()); 
            if leaf == 1{
                s_int // small optimization to avoid multiplying for no reason 
            } else{
                s_int * leaf 
            }
        }) 
        .collect(); 

        // Tree parallel sum 
        output.into_par_iter().reduce_with(|a, b| a+ b).unwrap_or_else(|| FheUint2::encrypt_trivial(0u8))

    }

}