use std::collections::HashMap;
use std::path::PathBuf;
use std::time::Instant;

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use tfhe::shortint::parameters::v1_0::{
    V1_0_PARAM_MESSAGE_2_CARRY_2_KS_PBS_GAUSSIAN_2M64,
    V1_0_PARAM_MESSAGE_3_CARRY_3_KS_PBS_GAUSSIAN_2M64,
    V1_0_PARAM_MESSAGE_4_CARRY_4_KS_PBS_GAUSSIAN_2M64,
};
use tfhe::shortint::parameters::{CarryModulus, MessageModulus};
use tfhe::shortint::{Ciphertext, ClientKey, gen_keys};

use crate::inference::tree::Tree;
use crate::server::Server;

#[pyclass(frozen)]
struct EncryptedInput(Vec<Ciphertext>);

#[pyclass(frozen)]
struct EncryptedOutput {
    ciphertext: Ciphertext,
    seconds: f64,
}

#[pymethods]
impl EncryptedOutput {
    #[getter]
    fn timings(&self) -> HashMap<&'static str, f64> {
        HashMap::from([("total", self.seconds)])
    }
}

#[pyclass(frozen)]
struct Classifier {
    client_key: ClientKey,
    server: Server,
    p: u8,
}

#[pymethods]
impl Classifier {
    #[new]
    fn new(py: Python<'_>, tree_path: PathBuf) -> PyResult<Self> {
        py.detach(|| {
            let error = |e: String| PyValueError::new_err(format!("{}: {e}", tree_path.display()));
            let json = std::fs::read_to_string(&tree_path).map_err(|e| error(e.to_string()))?;
            let tree: Tree<i16> = serde_json::from_str(&json).map_err(|e| error(e.to_string()))?;
            let p = tree
                .p
                .ok_or_else(|| error("quantized tree does not specify p".into()))?;
            let params = match p {
                1..=4 => V1_0_PARAM_MESSAGE_2_CARRY_2_KS_PBS_GAUSSIAN_2M64,
                5..=6 => V1_0_PARAM_MESSAGE_3_CARRY_3_KS_PBS_GAUSSIAN_2M64,
                7..=8 => V1_0_PARAM_MESSAGE_4_CARRY_4_KS_PBS_GAUSSIAN_2M64,
                _ => return Err(error(format!("p must be in 1..=8, got {p}"))),
            };
            let gemm = tree.gemm.ok_or_else(|| error("no GEMM tensors in tree".into()))?;

            let (client_key, server_key) = gen_keys(params);
            let server = Server { server_key, gemm };
            Ok(Classifier {
                client_key,
                server,
                p,
            })
        })
    }

    #[getter]
    fn n_features(&self) -> usize {
        self.server.gemm.a.len()
    }

    fn encrypt(&self, x_q: Vec<u8>) -> PyResult<EncryptedInput> {
        if x_q.len() != self.n_features() {
            return Err(PyValueError::new_err(format!(
                "expected {} features, got {}",
                self.n_features(),
                x_q.len()
            )));
        }

        let limit = 1u64 << self.p;
        if x_q.iter().any(|&v| u64::from(v) >= limit) {
            return Err(PyValueError::new_err(format!(
                "feature values must be in 0..{limit}"
            )));
        }
        let key = &self.server.server_key;
        let space = key.message_modulus.0 * key.carry_modulus.0;

        Ok(EncryptedInput(
            x_q.iter()
                .map(|&v| {
                    self.client_key.encrypt_with_message_and_carry_modulus(
                        u64::from(v),
                        MessageModulus(limit),
                        CarryModulus(space / limit),
                    )
                })
                .collect(),
        ))
    }

    fn predict(&self, py: Python<'_>, x: &EncryptedInput) -> EncryptedOutput {
        let start = Instant::now();
        let ciphertext = py.detach(|| self.server.predict(&x.0));
        EncryptedOutput {
            ciphertext,
            seconds: start.elapsed().as_secs_f64(),
        }
    }

    fn decrypt(&self, out: &EncryptedOutput) -> u64 {
        self.client_key.decrypt(&out.ciphertext)
    }
}

#[pymodule]
fn private_trees(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Classifier>()?;
    m.add_class::<EncryptedInput>()?;
    m.add_class::<EncryptedOutput>()
}
