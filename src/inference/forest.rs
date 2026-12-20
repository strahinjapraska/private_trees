use std::collections::HashMap;
use std::error::Error;
use std::io::{Error as IoError, ErrorKind};
use std::path::Path;

use base64::{Engine as _, engine::general_purpose::STANDARD};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use tfhe::prelude::*;

use super::forest_tensor::ForestGemmTensors;
use super::tree::{FeatureQuantizer, Node, Tree};

/// A random forest whose trees vote for the class with the lowest index on ties.
/// Use `RandomForest<f32>` for plaintext models and `RandomForest<i16>` for
/// quantized models. Encrypted inputs must already be quantized using `q_x`.
#[derive(Debug, Deserialize, Serialize)]
pub struct RandomForest<T = f32> {
    pub features: Vec<String>,
    #[serde(default)]
    pub classes: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub p: Option<u8>,
    #[serde(default, rename = "Q_X", skip_serializing_if = "HashMap::is_empty")]
    pub q_x: HashMap<String, FeatureQuantizer>,
    pub trees: Vec<Tree<T>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gemm: Option<ForestGemmTensors>,
}

fn invalid_model(message: &str) -> Box<dyn Error> {
    IoError::new(ErrorKind::InvalidData, message).into()
}

impl<T> RandomForest<T> {
    fn validate(&self) -> Result<(), Box<dyn Error>> {
        if self.classes.is_empty() || self.classes.len() > u8::MAX as usize + 1 {
            return Err(invalid_model("forest must have between 1 and 256 classes"));
        }
        if self.trees.is_empty() || self.trees.len() > u32::MAX as usize {
            return Err(invalid_model("forest must have between 1 and 2^32-1 trees"));
        }

        for tree in &self.trees {
            if tree.nodes.is_empty() {
                return Err(invalid_model("forest contains an empty tree"));
            }
            for node in &tree.nodes {
                match node {
                    Node::Leaf { class_id } if usize::from(*class_id) >= self.classes.len() => {
                        return Err(invalid_model("tree leaf class is not in forest classes"));
                    }
                    Node::Internal {
                        feature,
                        left,
                        right,
                        ..
                    } if *feature >= self.features.len()
                        || *left >= tree.nodes.len()
                        || *right >= tree.nodes.len() =>
                    {
                        return Err(invalid_model(
                            "tree contains an invalid feature or child index",
                        ));
                    }
                    _ => {}
                }
            }

            let mut visited = vec![0u8; tree.nodes.len()];
            let mut stack = vec![(0, false)];
            while let Some((index, leaving)) = stack.pop() {
                if leaving {
                    visited[index] = 2;
                } else if visited[index] == 1 {
                    return Err(invalid_model("tree contains a cycle"));
                } else if visited[index] == 0 {
                    visited[index] = 1;
                    stack.push((index, true));
                    if let Node::Internal { left, right, .. } = &tree.nodes[index] {
                        stack.push((*right, false));
                        stack.push((*left, false));
                    }
                }
            }
        }
        Ok(())
    }

    fn validate_samples<S>(&self, samples: &[&[S]]) -> Result<(), Box<dyn Error>> {
        self.validate()?;
        if samples
            .iter()
            .any(|sample| sample.len() < self.features.len())
        {
            return Err(
                IoError::new(ErrorKind::InvalidInput, "sample has too few features").into(),
            );
        }
        Ok(())
    }
}

impl RandomForest<f32> {
    pub fn from_json<P: AsRef<Path>>(path: P) -> Result<Self, Box<dyn Error>> {
        let forest: Self = serde_json::from_str(&std::fs::read_to_string(path)?)?;
        forest.validate()?;
        Ok(forest)
    }

    /// Predicts by majority vote. Ties resolve to the lowest class index.
    pub fn predict(&self, samples: &[&[f32]]) -> Result<Vec<u8>, Box<dyn Error>> {
        self.validate_samples(samples)?;
        let mut votes = vec![vec![0usize; self.classes.len()]; samples.len()];
        for tree in &self.trees {
            for (counts, class_id) in votes.iter_mut().zip(tree.predict(samples)) {
                counts[usize::from(class_id)] += 1;
            }
        }
        Ok(votes
            .iter()
            .map(|counts| {
                let mut winner = 0;
                for class in 1..counts.len() {
                    if counts[class] > counts[winner] {
                        winner = class;
                    }
                }
                winner as u8
            })
            .collect())
    }
}

impl RandomForest<i16> {
    pub fn from_quantized_json<P: AsRef<Path>>(path: P) -> Result<Self, Box<dyn Error>> {
        let forest: Self = serde_json::from_str(&std::fs::read_to_string(path)?)?;
        forest.validate()?;
        Ok(forest)
    }

    /// Predicts from base64-encoded `FheUint8` features without decrypting votes.
    /// The caller must set a TFHE server key before calling this method.
    pub fn predict_encrypted(
        &self,
        encrypted_samples: &[&[String]],
    ) -> Result<Vec<String>, Box<dyn Error>> {
        self.validate_samples(encrypted_samples)?;
        encrypted_samples
            .iter()
            .map(|sample| {
                let mut counts: Vec<tfhe::FheUint32> = (0..self.classes.len())
                    .map(|_| tfhe::FheUint32::encrypt_trivial(0u32))
                    .collect();
                for tree in &self.trees {
                    let prediction = tree._traverse_tree_encrypted(sample, 0)?;
                    for (class, count) in counts.iter_mut().enumerate() {
                        let vote: tfhe::FheUint32 = prediction.eq(class as u8).cast_into();
                        *count = &*count + &vote;
                    }
                }

                let mut best_count = counts[0].clone();
                let mut winner = tfhe::FheUint8::encrypt_trivial(0u8);
                for (class, count) in counts.iter().enumerate().skip(1) {
                    let better = count.gt(&best_count);
                    best_count = better.if_then_else(count, &best_count);
                    let candidate = tfhe::FheUint8::encrypt_trivial(class as u8);
                    winner = better.if_then_else(&candidate, &winner);
                }
                Ok(STANDARD.encode(postcard::to_allocvec(&winner)?))
            })
            .collect()
    }

    /// Parallel version of `predict_encrypted`: evaluates all trees in parallel across Rayon
    /// workers (broadcasting `server_key` to each worker thread) before aggregating votes.
    pub fn predict_encrypted_parallel(
        &self,
        encrypted_samples: &[&[String]],
        server_key: &tfhe::ServerKey,
    ) -> Result<Vec<String>, Box<dyn Error>> {
        self.validate_samples(encrypted_samples)?;
        rayon::broadcast(|_| tfhe::set_server_key(server_key.clone()));
        tfhe::set_server_key(server_key.clone());

        encrypted_samples
            .iter()
            .map(|sample| {
                let n_classes = self.classes.len();
                let tree_votes: Vec<Vec<tfhe::FheUint32>> = self
                    .trees
                    .par_iter()
                    .map(|tree| {
                        let prediction = tree
                            ._traverse_tree_encrypted(sample, 0)
                            .map_err(|e| e.to_string())?;
                        let votes = (0..n_classes)
                            .map(|class| prediction.eq(class as u8).cast_into())
                            .collect();
                        Ok(votes)
                    })
                    .collect::<Result<Vec<_>, String>>()
                    .map_err(|e| IoError::other(e))?;

                let counts: Vec<tfhe::FheUint32> = (0..n_classes)
                    .into_par_iter()
                    .map(|class| {
                        let mut sum = tfhe::FheUint32::encrypt_trivial(0u32);
                        for votes in &tree_votes {
                            sum = &sum + &votes[class];
                        }
                        sum
                    })
                    .collect();

                let mut best_count = counts[0].clone();
                let mut winner = tfhe::FheUint8::encrypt_trivial(0u8);
                for (class, count) in counts.iter().enumerate().skip(1) {
                    let better = count.gt(&best_count);
                    best_count = better.if_then_else(count, &best_count);
                    let candidate = tfhe::FheUint8::encrypt_trivial(class as u8);
                    winner = better.if_then_else(&candidate, &winner);
                }
                Ok(STANDARD.encode(postcard::to_allocvec(&winner)?))
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const FOREST_JSON: &str = r#"{
        "features": ["x"],
        "classes": ["a", "b"],
        "p": 6,
        "Q_X": {"x": {"feature": 0, "delta": 1.0, "z": 0, "min": 0.0, "max": 63.0}},
        "trees": [
            {"nodes": [
                {"Internal": {"feature": 0, "threshold": 1, "left": 1, "right": 2}},
                {"Leaf": {"class_id": 0}},
                {"Leaf": {"class_id": 1}}
            ]},
            {"nodes": [
                {"Internal": {"feature": 0, "threshold": -1, "left": 1, "right": 2}},
                {"Leaf": {"class_id": 0}},
                {"Leaf": {"class_id": 1}}
            ]},
            {"nodes": [{"Leaf": {"class_id": 0}}]}
        ]
    }"#;

    #[test]
    fn loads_models_and_predicts_majority_and_ties() -> Result<(), Box<dyn Error>> {
        let path =
            std::env::temp_dir().join(format!("private-trees-forest-{}.json", std::process::id()));
        std::fs::write(&path, FOREST_JSON)?;
        let forest = RandomForest::<f32>::from_json(&path)?;
        let quantized = RandomForest::<i16>::from_quantized_json(&path)?;
        std::fs::remove_file(path)?;

        assert_eq!(quantized.p, Some(6));
        assert_eq!(quantized.q_x["x"].feature, 0);
        assert_eq!(forest.predict(&[&[2.0], &[0.0]])?, vec![1, 0]);

        let mut tied: RandomForest<f32> = serde_json::from_str(FOREST_JSON)?;
        tied.trees.remove(1);
        assert_eq!(tied.predict(&[&[2.0]])?, vec![0]);

        let actual = RandomForest::<f32>::from_json(
            Path::new(env!("CARGO_MANIFEST_DIR")).join("src/python/forest.json"),
        )?;
        assert_eq!(actual.trees.len(), 100);
        assert_eq!(
            actual.predict(&[
                &[39.1, 18.7, 181.0, 3750.0, 0.0, 0.0, 1.0, 0.0, 1.0],
                &[46.0, 18.0, 195.0, 4000.0, 0.0, 1.0, 0.0, 0.0, 1.0],
            ])?,
            vec![0, 1]
        );

        let quantized_actual = RandomForest::<i16>::from_quantized_json(
            Path::new(env!("CARGO_MANIFEST_DIR")).join("src/python/forest_quantized.json"),
        )?;
        let gemm = quantized_actual
            .gemm
            .as_ref()
            .expect("forest_quantized.json should include gemm tensors");
        assert_eq!(gemm.a.len(), quantized_actual.trees.len());
        assert_eq!(gemm.b.len(), quantized_actual.trees.len());
        assert_eq!(gemm.c.len(), quantized_actual.trees.len());
        assert_eq!(gemm.d.len(), quantized_actual.trees.len());
        assert_eq!(gemm.l_q.len(), quantized_actual.trees.len());
        Ok(())
    }

    #[test]
    fn rejects_invalid_forests_and_samples() -> Result<(), Box<dyn Error>> {
        let mut forest: RandomForest<f32> = serde_json::from_str(FOREST_JSON)?;
        assert!(forest.predict(&[&[]]).is_err());
        forest.trees.clear();
        assert!(forest.predict(&[&[0.0]]).is_err());

        let mut forest: RandomForest<f32> = serde_json::from_str(FOREST_JSON)?;
        if let Node::Internal { left, .. } = &mut forest.trees[0].nodes[0] {
            *left = 0;
        }
        assert!(forest.predict(&[&[0.0]]).is_err());
        Ok(())
    }

    #[test]
    fn encrypted_majority_and_ties() -> Result<(), Box<dyn Error>> {
        let (client_key, server_key) = tfhe::generate_keys(tfhe::ConfigBuilder::default().build());
        tfhe::set_server_key(server_key);
        let input = tfhe::FheUint8::try_encrypt(2u8, &client_key)?;
        let sample = vec![STANDARD.encode(postcard::to_allocvec(&input)?)];

        let forest: RandomForest<i16> = serde_json::from_str(FOREST_JSON)?;
        let result = forest.predict_encrypted(&[&sample])?;
        let encrypted: tfhe::FheUint8 = postcard::from_bytes(&STANDARD.decode(&result[0])?)?;
        let prediction: u8 = encrypted.decrypt(&client_key);
        assert_eq!(prediction, 1);

        let mut tied: RandomForest<i16> = serde_json::from_str(FOREST_JSON)?;
        tied.trees.remove(1);
        let result = tied.predict_encrypted(&[&sample])?;
        let encrypted: tfhe::FheUint8 = postcard::from_bytes(&STANDARD.decode(&result[0])?)?;
        let prediction: u8 = encrypted.decrypt(&client_key);
        assert_eq!(prediction, 0);
        Ok(())
    }
}
