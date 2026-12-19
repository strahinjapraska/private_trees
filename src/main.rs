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
    // let json = std::fs::read_to_string("src/python/tree.json")?;
    // let tree: Tree = serde_json::from_str(&json)?;
    // println!("{:?}", tree);

    // let forest_json = std::fs::read_to_string("src/python/forest.json")?;
    // let forest: RandomForest = serde_json::from_str(&forest_json)?;
    // println!(
    //     "Loaded forest: {} features, {} classes, {} trees",
    //     forest.features.len(),
    //     forest.classes.len(),
    //     forest.trees.len()
    // );

    // Load plaintext tree
    let tree = Tree::<f32>::from_json("src/python/tree.json")?;
    println!("Loaded plaintext tree: {} features, {} nodes", tree.features.len(), tree.nodes.len());

    // Make predictions
    let sample1 = vec![35.0, 18.0, 180.0, 3600.0, 1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0];
    let sample2 = vec![40.0, 20.0, 200.0, 4500.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0];
    
    let samples = vec![sample1.as_slice(), sample2.as_slice()];
    let predictions = tree.predict(&samples);
    
    println!("Sample 1 prediction: class {}", predictions[0]);
    println!("Sample 2 prediction: class {}", predictions[1]);

    // Load quantized tree
    let tree_q = Tree::<i16>::from_quantized_json("src/python/tree_quantized.json")?;
    println!("\nLoaded quantized tree: {} features, {} nodes", tree_q.features.len(), tree_q.nodes.len());
    
    // Show quantization info
    if !tree_q.q_x.is_empty() {
        println!("Quantization parameters:");
        for (feature_name, quantizer) in &tree_q.q_x {
            println!("  {}: delta={:.4}, z={}", feature_name, quantizer.delta, quantizer.z);
        }
    }

    Ok(())
}