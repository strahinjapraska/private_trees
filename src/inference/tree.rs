use serde::Deserialize;

#[derive(Debug, Deserialize)]
/// A decision tree structure that can be deserialized from JSON.
/// Example usage:
/// ```
/// let json = std::fs::read_to_string("tree.json")?;
/// let tree: Tree = serde_json::from_str(&json)?;
/// ```
pub struct Tree {
    #[serde(default)]
    pub features: Vec<String>,
    pub nodes: Vec<Node>,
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

#[derive(Debug, Deserialize)]
pub enum Node {
    Internal {
        feature: usize,
        threshold: f32,
        left: usize,
        right: usize,
    },
    Leaf {
        class_id: u8,
    },
}

