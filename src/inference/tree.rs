use std::collections::HashMap;
use serde::{Deserialize, Serialize};
use tfhe::shortint::server_key::CheckError;
use tfhe::shortint::{Ciphertext, ServerKey};

#[derive(Debug, Deserialize, Serialize)]
pub struct FeatureQuantizer {
    pub feature: usize,
    pub delta: f64,
    pub z: i32,
    pub min: f64,
    pub max: f64,
}

impl FeatureQuantizer {
    pub fn quantize(&self, x: f64, p: u8) -> u64 {
        let max_q = ((1u64 << p) - 1) as f64;
        ((x / self.delta + 0.5).floor() + self.z as f64).clamp(0.0, max_q) as u64
    }
}

#[derive(Debug, Deserialize, Serialize)]
/// A decision tree structure that can be serialized/deserialized from JSON.
/// Defaults to `f32` thresholds for unquantized trees; use `Tree<i16>` for quantized trees.
/// Example usage:
/// ```
/// let json = std::fs::read_to_string("tree_quantized.json")?;
/// let tree: Tree<i16> = serde_json::from_str(&json)?;
/// ```
pub struct Tree<T = f32> {
    #[serde(default)]
    pub features: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub p: Option<u8>,
    #[serde(default, rename = "Q_X", skip_serializing_if = "HashMap::is_empty")]
    pub q_x: HashMap<String, FeatureQuantizer>,
    pub nodes: Vec<Node<T>>,
}

impl Tree<f32> {
    pub fn from_json<P: AsRef<std::path::Path>>(path: P) -> Result<Self, Box<dyn std::error::Error>> {
        let json = std::fs::read_to_string(path)?;
        let tree = serde_json::from_str(&json)?;
        Ok(tree)
    }

    pub fn predict(&self, samples: &[&[f32]]) -> Vec<u8> {
        samples.iter().map(|sample| self._traverse_tree(sample, 0)).collect()
    }

    fn _traverse_tree(&self, sample: &[f32], node_idx: usize) -> u8 {
        match &self.nodes[node_idx] {
            Node::Leaf { class_id } => *class_id,
            Node::Internal {
                feature,
                threshold,
                left,
                right,
            } => {
                if sample[*feature] <= *threshold {
                    self._traverse_tree(sample, *left)
                } else {
                    self._traverse_tree(sample, *right)
                }
            }
        }
    }
}

impl Tree<i16> {
    pub fn from_quantized_json<P: AsRef<std::path::Path>>(path: P) -> Result<Self, Box<dyn std::error::Error>> {
        let json = std::fs::read_to_string(path)?;
        let tree = serde_json::from_str(&json)?;
        Ok(tree)
    }

    pub fn predict_shortint(
        &self,
        server_key: &ServerKey,
        sample: &[Ciphertext],
    ) -> Result<Ciphertext, CheckError> {
        let zero = server_key.create_trivial(0);
        self._traverse_tree_shortint(server_key, sample, 0, &zero)
    }

    fn _traverse_tree_shortint(
        &self,
        server_key: &ServerKey,
        sample: &[Ciphertext],
        node_idx: usize,
        penalties: &Ciphertext,
    ) -> Result<Ciphertext, CheckError> {
        match &self.nodes[node_idx] {
            Node::Leaf { class_id: 0 } => Ok(server_key.create_trivial(0)),
            Node::Leaf { class_id } => {
                let class_if_zero = server_key
                    .generate_lookup_table(|x| if x == 0 { *class_id as u64 } else { 0 });
                Ok(server_key.apply_lookup_table(penalties, &class_if_zero))
            }
            Node::Internal {
                feature,
                threshold,
                left,
                right,
            } => {
                let tau = *threshold as i64;
                let children = [
                    (*left, server_key.generate_lookup_table(|x| (x as i64 > tau) as u64)),
                    (*right, server_key.generate_lookup_table(|x| (x as i64 <= tau) as u64)),
                ];
                std::thread::scope(|scope| {
                    let [left_sum, right_sum] = children.map(|(child, is_wrong)| {
                        scope.spawn(move || {
                            let wrong = server_key.apply_lookup_table(&sample[*feature], &is_wrong);
                            let count = server_key.checked_add(penalties, &wrong)?;
                            self._traverse_tree_shortint(server_key, sample, child, &count)
                        })
                    });
                    server_key.checked_add(&left_sum.join().unwrap()?, &right_sum.join().unwrap()?)
                })
            }
        }
    }

    /// Makes encrypted predictions on a batch of encrypted samples.
    /// Uses oblivious tree traversal: both subtrees are evaluated and blended.
    pub fn predict_encrypted(
        &self,
        encrypted_samples: &[&[String]]
    ) -> Result<Vec<String>, Box<dyn std::error::Error>> {
        use tfhe::prelude::*;

        encrypted_samples
            .iter()
            .map(|sample| {
                self._traverse_tree_encrypted(sample, 0)
                    .map(|ct| {
                        let bytes = postcard::to_allocvec(&ct).unwrap_or_default();
                        base64::encode(&bytes)
                    })
            })
            .collect()
    }

    /// Traverses the encrypted tree to make a prediction for a single encrypted sample.
    /// Both subtrees are always evaluated and blended using homomorphic operations.
    fn _traverse_tree_encrypted(
        &self,
        sample: &[String],
        node_idx: usize,
    ) -> Result<tfhe::FheUint8, Box<dyn std::error::Error>> {
        use tfhe::prelude::*;

        match &self.nodes[node_idx] {
            Node::Leaf { class_id } => {
                // Return encrypted trivial encryption of class_id
                Ok(tfhe::FheUint8::encrypt_trivial(*class_id))
            }
            Node::Internal {
                feature,
                threshold,
                left,
                right,
            } => {
                // Decode the encrypted feature value
                let encrypted_feature_bytes = base64::decode(&sample[*feature])?;
                let encrypted_feature: tfhe::FheUint8 = postcard::from_bytes(&encrypted_feature_bytes)?;

                let go_right: tfhe::FheUint8 = encrypted_feature.gt(*threshold as u8).cast_into();

                let left_result = self._traverse_tree_encrypted(sample, *left)?;
                let right_result = self._traverse_tree_encrypted(sample, *right)?;

                let go_left = (&go_right * 255u8) + 1u8;
                let result = (&go_right * &right_result) + (&go_left * &left_result);

                Ok(result)
            }
        }
    }
}

#[derive(Debug, Deserialize)]
/// A random forest structure composed of multiple [`Tree`]s that can be deserialized from JSON.
/// Example usage:
/// ```
/// let json = std::fs::read_to_string("forest.json")?;
/// let forest: RandomForest = serde_json::from_str(&json)?;
/// ```
pub struct RandomForest {
    pub features: Vec<String>,
    #[serde(default)]
    pub classes: Vec<String>,
    pub trees: Vec<Tree>,
}

#[derive(Debug, Deserialize, Serialize)]
pub enum Node<T = f32> {
    Internal {
        feature: usize,
        threshold: T,
        left: usize,
        right: usize,
    },
    Leaf {
        class_id: u8,
    },
}