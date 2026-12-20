use std::error::Error;
use std::path::Path;
use std::time::Instant;

use base64::{Engine as _, engine::general_purpose::STANDARD};
use csv::{ReaderBuilder, StringRecord};
use private_trees::inference::forest::RandomForest;
use private_trees::inference::tree::{FeatureQuantizer, Node};
use tfhe::prelude::*;

type Result<T> = std::result::Result<T, Box<dyn Error>>;

struct Dataset {
    samples: Vec<Vec<f32>>,
    labels: Vec<u8>,
}

fn feature_column(feature: &str) -> Result<(&'static str, Option<&'static str>)> {
    match feature {
        "num__bill_length_mm" => Ok(("Culmen Length (mm)", None)),
        "num__bill_depth_mm" => Ok(("Culmen Depth (mm)", None)),
        "num__flipper_length_mm" => Ok(("Flipper Length (mm)", None)),
        "num__body_mass_g" => Ok(("Body Mass (g)", None)),
        "cat__island_Biscoe" => Ok(("Island", Some("Biscoe"))),
        "cat__island_Dream" => Ok(("Island", Some("Dream"))),
        "cat__island_Torgersen" => Ok(("Island", Some("Torgersen"))),
        "cat__sex_Female" => Ok(("Sex", Some("FEMALE"))),
        "cat__sex_Male" => Ok(("Sex", Some("MALE"))),
        _ => Err(format!("unsupported forest feature: {feature}").into()),
    }
}

fn column_index(header: &StringRecord, column: &str) -> Result<usize> {
    header
        .iter()
        .position(|name| name == column)
        .ok_or_else(|| format!("missing CSV column: {column}").into())
}

fn load_dataset(path: &Path, forest: &RandomForest<f32>, limit: usize) -> Result<Dataset> {
    let mut reader = ReaderBuilder::new().from_path(path)?;
    let header = reader.headers()?.clone();
    let columns = forest
        .features
        .iter()
        .map(|feature| {
            let (column, expected) = feature_column(feature)?;
            Ok((column_index(&header, column)?, expected))
        })
        .collect::<Result<Vec<_>>>()?;
    let required = [
        "Culmen Length (mm)",
        "Culmen Depth (mm)",
        "Flipper Length (mm)",
        "Body Mass (g)",
        "Sex",
    ]
    .map(|column| column_index(&header, column))
    .into_iter()
    .collect::<Result<Vec<_>>>()?;
    let species = column_index(&header, "Species")?;

    let mut samples = Vec::new();
    let mut labels = Vec::new();
    for row in reader.records() {
        let row = row?;
        if required
            .iter()
            .any(|&index| row[index].is_empty() || &row[index] == "NA")
        {
            continue;
        }
        let sample = columns
            .iter()
            .map(|(index, expected)| -> Result<f32> {
                let value = &row[*index];
                match expected {
                    Some(expected) => Ok(if value == *expected { 1.0 } else { 0.0 }),
                    None => {
                        let number = value.parse::<f32>()?;
                        if !number.is_finite() {
                            return Err(format!("non-finite CSV value: {value}").into());
                        }
                        Ok(number)
                    }
                }
            })
            .collect::<Result<Vec<_>>>()?;
        let class = row[species]
            .split_whitespace()
            .next()
            .ok_or("missing species")?;
        let label = forest
            .classes
            .iter()
            .position(|name| name == class)
            .ok_or_else(|| format!("unknown species: {class}"))?;
        samples.push(sample);
        labels.push(u8::try_from(label)?);
        if samples.len() == limit {
            break;
        }
    }
    if samples.is_empty() {
        return Err("no usable samples in CSV".into());
    }
    Ok(Dataset { samples, labels })
}

fn validate_quantized_forest(
    plain: &RandomForest<f32>,
    quantized: &RandomForest<i16>,
) -> Result<u8> {
    if plain.features != quantized.features
        || plain.classes != quantized.classes
        || plain.trees.len() != quantized.trees.len()
    {
        return Err("plaintext and quantized forests do not match".into());
    }
    let p = quantized.p.ok_or("missing quantization precision")?;
    if !(1..=8).contains(&p) {
        return Err("quantization precision must be between 1 and 8 bits".into());
    }
    for (name, q) in &quantized.q_x {
        if quantized.features.get(q.feature) != Some(name) || !q.delta.is_finite() || q.delta <= 0.0
        {
            return Err(format!("invalid quantizer for feature: {name}").into());
        }
    }
    for tree in &quantized.trees {
        for node in &tree.nodes {
            if let Node::Internal { feature, .. } = node {
                let name = &quantized.features[*feature];
                if !quantized.q_x.contains_key(name) {
                    return Err(format!("missing quantizer for feature: {name}").into());
                }
            }
        }
    }
    Ok(p)
}

fn quantize_value(value: f32, q: &FeatureQuantizer, p: u8) -> u8 {
    let max = f64::from((1u16 << p) - 1);
    ((f64::from(value) / q.delta + 0.5).floor() + f64::from(q.z)).clamp(0.0, max) as u8
}

struct EncryptedRun {
    predictions: Vec<u8>,
    encrypt_time: f64,
    predict_time: f64,
    decrypt_time: f64,
}

fn run_encrypted(forest: &RandomForest<i16>, samples: &[Vec<f32>], p: u8) -> Result<EncryptedRun> {
    let (client_key, server_key) = tfhe::generate_keys(tfhe::ConfigBuilder::default().build());
    tfhe::set_server_key(server_key);

    let start = Instant::now();
    let encrypted_samples = samples
        .iter()
        .map(|sample| {
            sample
                .iter()
                .zip(&forest.features)
                .map(|(&value, feature)| -> Result<String> {
                    let encrypted = match forest.q_x.get(feature) {
                        Some(q) => {
                            tfhe::FheUint8::try_encrypt(quantize_value(value, q, p), &client_key)?
                        }
                        None => tfhe::FheUint8::encrypt_trivial(0u8),
                    };
                    Ok(STANDARD.encode(postcard::to_allocvec(&encrypted)?))
                })
                .collect::<Result<Vec<_>>>()
        })
        .collect::<Result<Vec<_>>>()?;
    let encrypt_time = start.elapsed().as_secs_f64();
    println!("encrypted {} rows in {:.2}s", samples.len(), encrypt_time);

    let start = Instant::now();
    let mut encrypted_predictions = Vec::with_capacity(samples.len());
    for (index, sample) in encrypted_samples.iter().enumerate() {
        encrypted_predictions.extend(forest.predict_encrypted(&[sample.as_slice()])?);
        println!(
            "encrypted predict: {}/{} rows, {:.1}s elapsed",
            index + 1,
            samples.len(),
            start.elapsed().as_secs_f64()
        );
    }
    let predict_time = start.elapsed().as_secs_f64();

    let start = Instant::now();
    let predictions = encrypted_predictions
        .iter()
        .map(|prediction| -> Result<u8> {
            let bytes = STANDARD.decode(prediction)?;
            let encrypted: tfhe::FheUint8 = postcard::from_bytes(&bytes)?;
            Ok(encrypted.decrypt(&client_key))
        })
        .collect::<Result<Vec<_>>>()?;
    let decrypt_time = start.elapsed().as_secs_f64();
    println!(
        "decrypted {} results in {:.2}s",
        predictions.len(),
        decrypt_time
    );
    Ok(EncryptedRun {
        predictions,
        encrypt_time,
        predict_time,
        decrypt_time,
    })
}

fn accuracy(predictions: &[u8], labels: &[u8]) -> Result<f64> {
    if predictions.len() != labels.len() || labels.is_empty() {
        return Err("cannot compare empty or differently sized predictions".into());
    }
    let correct = predictions
        .iter()
        .zip(labels)
        .filter(|(prediction, label)| prediction == label)
        .count();
    Ok(correct as f64 / labels.len() as f64)
}

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let limit = match args.next() {
        Some(value) => value.parse::<usize>()?,
        None => 10,
    };
    if limit == 0 || args.next().is_some() {
        return Err("usage: cargo run --bin test_forest -- [positive sample count]".into());
    }

    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("src/python");
    let forest = RandomForest::<f32>::from_json(root.join("forest.json"))?;
    let forest_q = RandomForest::<i16>::from_quantized_json(root.join("forest_quantized.json"))?;
    let p = validate_quantized_forest(&forest, &forest_q)?;
    let dataset = load_dataset(&root.join("penguins_raw.csv"), &forest, limit)?;
    let samples: Vec<&[f32]> = dataset.samples.iter().map(Vec::as_slice).collect();
    println!(
        "Loaded {} rows and {} trees",
        samples.len(),
        forest.trees.len()
    );

    println!("\n1/2 plaintext forest (unquantized thresholds)");
    let start = Instant::now();
    let plain = forest.predict(&samples)?;
    let plain_time = start.elapsed().as_secs_f64();
    println!(
        "plaintext predict: {} rows in {:.4}s",
        samples.len(),
        plain_time
    );

    println!("\n2/2 encrypted forest (quantized thresholds)");
    let EncryptedRun {
        predictions: decrypted,
        encrypt_time,
        predict_time,
        decrypt_time,
    } = run_encrypted(&forest_q, &dataset.samples, p)?;

    println!("\n{:<28}{:>14}{:>14}", "", "plaintext", "encrypted");
    println!(
        "{:<28}{:>13.1}%{:>13.1}%",
        "accuracy",
        accuracy(&plain, &dataset.labels)? * 100.0,
        accuracy(&decrypted, &dataset.labels)? * 100.0,
    );
    println!("{:<28}{:>14}{:>14.4}", "encrypt (s)", "-", encrypt_time);
    println!(
        "{:<28}{:>14.4}{:>14.4}",
        "predict (s)", plain_time, predict_time
    );
    println!("{:<28}{:>14}{:>14.4}", "decrypt (s)", "-", decrypt_time);
    println!(
        "{:<28}{:>14.4}{:>14.4}",
        "total (s)",
        plain_time,
        encrypt_time + predict_time + decrypt_time,
    );
    println!(
        "{:<28}{:>14.4}{:>14.1}",
        "predict per row (ms)",
        plain_time / samples.len() as f64 * 1000.0,
        predict_time / samples.len() as f64 * 1000.0,
    );
    println!(
        "\nEncrypted predictions agreeing with plaintext: {:.1}%",
        accuracy(&decrypted, &plain)? * 100.0,
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn loads_forest_features_and_labels_from_csv() -> Result<()> {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("src/python");
        let forest = RandomForest::<f32>::from_json(root.join("forest.json"))?;
        let dataset = load_dataset(&root.join("penguins_raw.csv"), &forest, 1)?;
        assert_eq!(
            dataset.samples[0],
            vec![39.1, 18.7, 181.0, 3750.0, 0.0, 0.0, 1.0, 0.0, 1.0]
        );
        assert_eq!(dataset.labels, vec![0]);
        Ok(())
    }

    #[test]
    fn quantization_rounds_and_clamps_like_python() {
        let mut q = FeatureQuantizer {
            feature: 0,
            delta: 1.0,
            z: 0,
            min: 0.0,
            max: 63.0,
        };
        assert_eq!(quantize_value(-0.5, &q, 6), 0);
        assert_eq!(quantize_value(0.5, &q, 6), 1);
        assert_eq!(quantize_value(100.0, &q, 6), 63);
        q.z = -5;
        assert_eq!(quantize_value(5.5, &q, 6), 1);
        assert_eq!(quantize_value(1.0, &q, 6), 0);
    }

    #[test]
    fn rejects_missing_or_invalid_quantization_parameters() -> Result<()> {
        let json = r#"{
            "features": ["x"],
            "classes": ["a"],
            "p": 6,
            "Q_X": {"x": {"feature": 0, "delta": 1.0, "z": 0, "min": 0.0, "max": 1.0}},
            "trees": [{"nodes": [
                {"Internal": {"feature": 0, "threshold": 0, "left": 1, "right": 1}},
                {"Leaf": {"class_id": 0}}
            ]}]
        }"#;
        let plain: RandomForest<f32> = serde_json::from_str(json)?;
        let mut quantized: RandomForest<i16> = serde_json::from_str(json)?;
        assert_eq!(validate_quantized_forest(&plain, &quantized)?, 6);
        quantized.q_x.clear();
        assert!(validate_quantized_forest(&plain, &quantized).is_err());
        quantized.p = Some(9);
        assert!(validate_quantized_forest(&plain, &quantized).is_err());
        Ok(())
    }

    #[test]
    fn encrypts_predicts_and_decrypts_a_forest_batch() -> Result<()> {
        let json = r#"{
            "features": ["x"],
            "classes": ["a", "b"],
            "p": 6,
            "Q_X": {"x": {"feature": 0, "delta": 1.0, "z": 0, "min": 0.0, "max": 63.0}},
            "trees": [
                {"nodes": [
                    {"Internal": {"feature": 0, "threshold": 0, "left": 1, "right": 2}},
                    {"Leaf": {"class_id": 0}},
                    {"Leaf": {"class_id": 1}}
                ]},
                {"nodes": [{"Leaf": {"class_id": 1}}]}
            ]
        }"#;
        let plain: RandomForest<f32> = serde_json::from_str(json)?;
        let quantized: RandomForest<i16> = serde_json::from_str(json)?;
        let p = validate_quantized_forest(&plain, &quantized)?;
        let samples = vec![vec![0.0], vec![1.0]];
        let plain_predictions = plain.predict(&[&samples[0], &samples[1]])?;
        let encrypted = run_encrypted(&quantized, &samples, p)?;
        assert_eq!(plain_predictions, vec![0, 1]);
        assert_eq!(encrypted.predictions, plain_predictions);
        Ok(())
    }
}
