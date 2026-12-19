use std::collections::HashMap;
use serde::{Deserialize, Serialize};

#[derive(Debug, Deserialize, Serialize)]
pub struct FeatureQuantizer {
    pub feature: usize,
    pub delta: f64,
    pub z: i32,
    pub min: f64,
    pub max: f64,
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
    /// Creates a `Tree<f32>` from a JSON file at the given path.
    /// 
    /// # Arguments
    /// 
    /// * `path` - Path to the tree JSON file
    /// 
    /// # Errors
    /// 
    /// Returns an error if the file cannot be read or if JSON parsing fails.
    pub fn from_json<P: AsRef<std::path::Path>>(path: P) -> Result<Self, Box<dyn std::error::Error>> {
        let json = std::fs::read_to_string(path)?;
        let tree = serde_json::from_str(&json)?;
        Ok(tree)
    }

    /// Makes plaintext predictions on a batch of samples.
    /// 
    /// # Arguments
    /// 
    /// * `samples` - A slice of samples, where each sample is a slice of feature values
    /// 
    /// # Returns
    /// 
    /// A vector of predicted class IDs (u8)
    pub fn predict(&self, samples: &[&[f32]]) -> Vec<u8> {
        samples.iter().map(|sample| self._traverse_tree(sample, 0)).collect()
    }

    /// Traverses the tree to make a prediction for a single sample.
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
    /// Creates a `Tree<i16>` from a JSON file at the given path.
    /// 
    /// # Arguments
    /// 
    /// * `path` - Path to the quantized tree JSON file
    /// 
    /// # Errors
    /// 
    /// Returns an error if the file cannot be read or if JSON parsing fails.
    pub fn from_quantized_json<P: AsRef<std::path::Path>>(path: P) -> Result<Self, Box<dyn std::error::Error>> {
        let json = std::fs::read_to_string(path)?;
        let tree = serde_json::from_str(&json)?;
        Ok(tree)
    }

    /// Makes encrypted predictions on a batch of encrypted samples.
    /// Uses oblivious tree traversal: both subtrees are evaluated and blended.
    /// 
    /// # Arguments
    /// 
    /// * `encrypted_samples` - A slice of samples, where each sample is a slice of base64-encoded ciphertexts
    /// * `client_key` - Reference to the TFHE client key (for trivial encryption)
    /// 
    /// # Returns
    /// 
    /// A vector of base64-encoded encrypted class IDs
    pub fn predict_encrypted(
        &self,
        encrypted_samples: &[&[String]],
        client_key: &tfhe::ClientKey,
    ) -> Result<Vec<String>, Box<dyn std::error::Error>> {
        use tfhe::prelude::*;

        encrypted_samples
            .iter()
            .map(|sample| {
                self._traverse_tree_encrypted(sample, 0, client_key)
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
        client_key: &tfhe::ClientKey,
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

                // Determine if we should go right: Enc(encrypted_feature > threshold)
                let go_right: tfhe::FheUint8 = encrypted_feature.gt(*threshold as u8).cast_into();

                // Recursively evaluate both subtrees
                let left_result = self._traverse_tree_encrypted(sample, *left, client_key)?;
                let right_result = self._traverse_tree_encrypted(sample, *right, client_key)?;

                // Compute go_left = 1 - go_right = (255 * go_right + 1) mod 256
                let go_left = (&go_right * 255u8) + 1u8;

                // Blend: result = go_right * right + go_left * left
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



