use serde::Deserialize;

#[derive(Debug, Deserialize)]
/// A decision tree structure that can be deserialized from JSON. 
/// Example usage: 
/// ```
/// let json = std::fs::read_to_string("tree.json")?;
/// let tree: Tree = serde_json::from_str(&json)?; 
/// ```
pub struct Tree{
    pub features: Vec<String>,
    pub nodes: Vec<Node> 
}

#[derive(Debug, Deserialize)]
pub enum Node {
   Internal{
        feature: usize,  
        threshold: f32, 
        left: usize, 
        right: usize, 
   }, 
   Leaf{
        class_id: u8 
   }
}
