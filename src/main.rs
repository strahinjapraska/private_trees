use private_trees::inference::tree::{RandomForest, Tree};
use tfhe::{ConfigBuilder, FheUint8, generate_keys, prelude::{FheDecrypt, FheTryEncrypt}, set_server_key};

fn main() -> Result<(), Box<dyn std::error::Error>>{
    /*let config = ConfigBuilder::default().build();

    let (client_key, server_key) = generate_keys(config); 

    let clear_a = 13u8; 
    let clear_b = 5u8; 

    let encrypted_a = FheUint8::try_encrypt(clear_a, &client_key)?; 
    let encrypted_b = FheUint8::try_encrypt(clear_b, &client_key)?;

    set_server_key(server_key);

    let encrypted_c = &encrypted_a + &encrypted_b; 

    let clear_c: u8 = encrypted_c.decrypt(&client_key);
    assert!(clear_c == 18u8); 

    Ok(())*/ 
    let json = std::fs::read_to_string("src/python/tree.json")?;
    let tree: Tree = serde_json::from_str(&json)?;
    println!("{:?}", tree);

    let q_json = std::fs::read_to_string("src/python/tree_quantized.json")?;
    let q_tree: Tree<i16> = serde_json::from_str(&q_json)?;
    println!(
        "Loaded quantized tree: p={:?}, {} quantizers, {} nodes",
        q_tree.p,
        q_tree.q_x.len(),
        q_tree.nodes.len()
    );

    let forest_json = std::fs::read_to_string("src/python/forest.json")?;
    let forest: RandomForest = serde_json::from_str(&forest_json)?;
    println!(
        "Loaded forest: {} features, {} classes, {} trees",
        forest.features.len(),
        forest.classes.len(),
        forest.trees.len()
    );

    Ok(())
}
