use std::collections::HashMap;
use serde::{Deserialize, Serialize};

use crate::inference::tensor::GemmTensors;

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
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gemm: Option<GemmTensors>,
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

