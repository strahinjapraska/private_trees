use std::collections::HashMap;
use std::fs::File;
use std::time::Instant;
use csv::ReaderBuilder;
use private_trees::inference::tree::Tree;

const CLASS_IDS: &[(&str, u8)] = &[("Adelie", 0), ("Chinstrap", 1), ("Gentoo", 2)];
const REQUIRED: &[&str] = &[
    "Culmen Length (mm)",
    "Culmen Depth (mm)",
    "Flipper Length (mm)",
    "Body Mass (g)",
    "Sex",
];

fn feature_value(row: &csv::StringRecord, header: &csv::StringRecord, feature: &str) -> Result<f32, String> {
    // First try direct column lookup
    if let Some(idx) = header.iter().position(|h| h == feature) {
        if let Some(val) = row.get(idx) {
            if !val.is_empty() && val != "NA" {
                return val.parse::<f32>().ok().ok_or_else(|| format!("Cannot parse {}", feature));
            }
        }
    }

    // Try one-hot encoded features (e.g., "Sex_MALE" -> column "Sex", value "MALE")
    if let Some(underscore_pos) = feature.rfind('_') {
        let col_name = &feature[..underscore_pos];
        let expected_val = &feature[underscore_pos + 1..];

        if let Some(col_idx) = header.iter().position(|h| h == col_name) {
            if let Some(actual_val) = row.get(col_idx) {
                return Ok(if actual_val == expected_val { 1.0 } else { 0.0 });
            }
        }
    }

    Err(format!("Feature {} not found in row", feature))
}

fn load_dataset(features: &[String]) -> Result<(Vec<Vec<f32>>, Vec<u8>), Box<dyn std::error::Error>> {
    let file = File::open("src/python/penguins_raw.csv")?;
    let mut reader = ReaderBuilder::new().from_reader(file);
    let header = reader.headers()?.clone();

    let mut X = Vec::new();
    let mut y = Vec::new();
    let class_ids: HashMap<&str, u8> = CLASS_IDS.iter().copied().collect();

    for row in reader.records() {
        let row = row?;

        // Check for missing required values
        if REQUIRED.iter().any(|field| {
            let idx = header.iter().position(|h| h == *field);
            match idx {
                None => true,
                Some(i) => {
                    let v = row.get(i).unwrap_or("");
                    v.is_empty() || v == "NA"
                }
            }
        }) {
            continue;
        }

        // Try to extract features
        let features_result: Result<Vec<f32>, String> = features
            .iter()
            .map(|f| feature_value(&row, &header, f))
            .collect();

        if let Ok(x) = features_result {
            // Extract species and get class ID
            if let Some(species_idx) = header.iter().position(|h| h == "Species") {
                if let Some(species_full) = row.get(species_idx) {
                    let species = species_full.split_whitespace().next().unwrap_or("");
                    if let Some(&class_id) = class_ids.get(species) {
                        X.push(x);
                        y.push(class_id);
                    }
                }
            }
        }
    }

    Ok((X, y))
}

fn run_plain(X: &[Vec<f32>]) -> Result<(Vec<u8>, f64), Box<dyn std::error::Error>> {
    let tree = Tree::<f32>::from_json("src/python/tree.json")?;
    
    let samples: Vec<&[f32]> = X.iter().map(|v| v.as_slice()).collect();
    let start = Instant::now();
    let preds = tree.predict(&samples);
    let elapsed = start.elapsed().as_secs_f64();

    println!("plaintext predict: {} rows in {:.4}s", X.len(), elapsed);
    Ok((preds, elapsed))
}

fn run_encrypted(X: &[Vec<f32>]) -> Result<(Vec<u8>, f64, f64, f64), Box<dyn std::error::Error>> {
    use tfhe::prelude::*;

    // Load quantized tree data
    let quantized_data = std::fs::read_to_string("src/python/tree_quantized.json")?;
    let quantized_json: serde_json::Value = serde_json::from_str(&quantized_data)?;
    
    let p = quantized_json["p"]
        .as_u64()
        .ok_or("Missing 'p' in quantized tree")?;
    
    let q_x_obj = quantized_json["Q_X"]
        .as_object()
        .ok_or("Missing 'Q_X' in quantized tree")?;

    // Build quantizer map
    let mut quantizers: HashMap<usize, (f64, i32)> = HashMap::new();
    for quantizer in q_x_obj.values() {
        if let (Some(feature), Some(delta), Some(z)) = (
            quantizer["feature"].as_u64(),
            quantizer["delta"].as_f64(),
            quantizer["z"].as_i64(),
        ) {
            quantizers.insert(feature as usize, (delta, z as i32));
        }
    }

    // Generate TFHE keys
    let (client_key, server_key) = tfhe::generate_keys(tfhe::ConfigBuilder::default().build());
    tfhe::set_server_key(server_key);

    // Load quantized tree
    let tree_q = Tree::<i16>::from_quantized_json("src/python/tree_quantized.json")?;

    // Encrypt samples
    let start_enc = Instant::now();
    let mut X_enc = Vec::new();
    for sample in X {
        let mut enc_sample = Vec::new();
        for (feature_idx, &value) in sample.iter().enumerate() {
            if let Some((delta, z)) = quantizers.get(&feature_idx) {
                // Quantize: q_a(x) = round((x - min) / delta) + z
                // For simplicity, we approximate by: (value / delta + z) as i16
                let q_val = (((value as f64 / delta) + (*z as f64)).round()) as u8;
                let encrypted = tfhe::FheUint8::try_encrypt(q_val, &client_key)?;
                
                let bytes = postcard::to_allocvec(&encrypted).unwrap_or_default();
                enc_sample.push(base64::encode(&bytes));
            } else {
                // For features not in quantizers, use trivial encryption
                let encrypted = tfhe::FheUint8::encrypt_trivial(value as u8);
                let bytes = postcard::to_allocvec(&encrypted).unwrap_or_default();
                enc_sample.push(base64::encode(&bytes));
            }
        }
        X_enc.push(enc_sample);
    }
    let t_encrypt = start_enc.elapsed().as_secs_f64();
    println!("encrypted {} rows x {} features in {:.2}s", X.len(), X_enc[0].len(), t_encrypt);

    // Predict encrypted
    let start_pred = Instant::now();
    let samples_enc: Vec<&[String]> = X_enc.iter().map(|v| v.as_slice()).collect();
    let preds_enc = tree_q.predict_encrypted(&samples_enc, &client_key)?;
    let t_predict = start_pred.elapsed().as_secs_f64();

    // Decrypt results
    let start_dec = Instant::now();
    let mut preds = Vec::new();
    for enc_pred_b64 in &preds_enc {
        let bytes = base64::decode(enc_pred_b64)?;
        let encrypted_result: tfhe::FheUint8 = postcard::from_bytes(&bytes)?;
        let result: u8 = encrypted_result.decrypt(&client_key);
        preds.push(result);
    }
    let t_decrypt = start_dec.elapsed().as_secs_f64();
    println!("decrypted {} results in {:.2}s", preds.len(), t_decrypt);

    Ok((preds, t_encrypt, t_predict, t_decrypt))
}

fn accuracy(preds: &[u8], y: &[u8]) -> f64 {
    if preds.len() != y.len() {
        return 0.0;
    }
    let correct = preds.iter().zip(y).filter(|(p, actual)| p == actual).count();
    correct as f64 / y.len() as f64
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let limit = 10;

    // Load tree features
    let tree_data = std::fs::read_to_string("src/python/tree.json")?;
    let tree_json: serde_json::Value = serde_json::from_str(&tree_data)?;
    let features: Vec<String> = tree_json["features"]
        .as_array()
        .ok_or("No features in tree")?
        .iter()
        .filter_map(|v| v.as_str().map(String::from))
        .collect();

    // Load dataset
    println!("Loading dataset...");
    let (mut X, mut y) = load_dataset(&features)?;
    if limit > 0 && X.len() > limit {
        X.truncate(limit);
        y.truncate(limit);
    }
    println!("Loaded {} rows\n", X.len());

    // Run plaintext predictions
    println!("1/2 plaintext tree (unquantized thresholds)");
    let (plain_preds, plain_time) = run_plain(&X)?;

    println!("\n2/2 encrypted tree (quantized thresholds)");
    match run_encrypted(&X) {
        Ok((enc_preds, t_encrypt, t_predict, t_decrypt)) => {
            let plain_acc = accuracy(&plain_preds, &y);
            let enc_acc = accuracy(&enc_preds, &y);
            let agree = accuracy(&enc_preds, &plain_preds);

            let n = X.len() as f64;
            let plain_total = plain_time;
            let enc_total = t_encrypt + t_predict + t_decrypt;

            println!("\n{:<28}{:>14}{:>14}", "", "plaintext", "encrypted");
            println!("{:<28}{:>13.1}%{:>13.1}%", "accuracy", plain_acc * 100.0, enc_acc * 100.0);
            println!("{:<28}{:>14.4}{:>14.4}", "encrypt (s)", 0.0, t_encrypt);
            println!("{:<28}{:>14.4}{:>14.4}", "predict (s)", plain_time, t_predict);
            println!("{:<28}{:>14.4}{:>14.4}", "decrypt (s)", 0.0, t_decrypt);
            println!("{:<28}{:>14.4}{:>14.4}", "total (s)", plain_total, enc_total);
            println!(
                "{:<28}{:>14.4}{:>14.1}",
                "predict per row (ms)",
                plain_time / n * 1000.0,
                t_predict / n * 1000.0
            );
            println!("\nEncrypted predictions agreeing with plaintext: {:.1}%", agree * 100.0);
        }
        Err(e) => {
            eprintln!("Error running encrypted predictions: {}", e);
        }
    }

    Ok(())
}


