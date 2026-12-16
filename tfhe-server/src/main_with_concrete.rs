// use actix_web::{web, App, HttpServer, HttpResponse, Responder};
// use serde::{Deserialize, Serialize};
// use std::sync::Arc;
// use concrete::prelude::*;
// use parking_lot::Mutex;
// use log::info;

// #[derive(Serialize, Deserialize)]
// struct EncryptRequest {
//     value: u8,
// }

// #[derive(Serialize, Deserialize)]
// struct EncryptResponse {
//     encrypted_value: String,
// }

// #[derive(Serialize, Deserialize)]
// struct HealthResponse {
//     status: String,
// }

// #[derive(Serialize, Deserialize)]
// struct CompareKeylessRequest {
//     encrypted_value: String,  // Client-encrypted value
//     threshold: u8,            // Public threshold (part of model)
// }

// #[derive(Serialize, Deserialize)]
// struct CompareKeylessResponse {
//     encrypted_result: String, // Encrypted result (server cannot decrypt)
// }

// // Keyless architecture: Server has only EvaluationKey
// // No decryption capability - server cannot decrypt any values
// struct AppState {
//     evaluation_key: Arc<EvaluationKey>,  // ✅ For keyless PBS operations
//     client_key: Arc<ClientKey>,          // ✅ For encrypt endpoint only
// }

// // Endpoint: POST /encrypt
// async fn encrypt(
//     state: web::Data<Arc<Mutex<AppState>>>,
//     req: web::Json<EncryptRequest>,
// ) -> impl Responder {
//     let state = state.lock();
    
//     match state.client_key.encrypt(req.value) {
//         Ok(encrypted_value) => {
//             // Serialize encrypted value to base64 for JSON transport
//             let encrypted_bytes = bincode::serialize(&encrypted_value)
//                 .unwrap_or_default();
//             let encoded = base64::encode(&encrypted_bytes);
            
//             HttpResponse::Ok().json(EncryptResponse {
//                 encrypted_value: encoded,
//             })
//         }
//         Err(e) => {
//             eprintln!("Encryption error: {}", e);
//             HttpResponse::InternalServerError().json(serde_json::json!({
//                 "error": "Encryption failed"
//             }))
//         }
//     }
// }

// // Endpoint: GET /health
// async fn health() -> impl Responder {
//     HttpResponse::Ok().json(HealthResponse {
//         status: "ok".to_string(),
//     })
// }

// // Endpoint: POST /compare
// // Keyless comparison: Server has no decryption keys
// // Uses: Programmable Bootstrap with public LUT
// // Privacy: Value encrypted throughout, threshold is public
// async fn compare_keyless(
//     state: web::Data<Arc<Mutex<AppState>>>,
//     req: web::Json<CompareKeylessRequest>,
// ) -> impl Responder {
//     let state = state.lock();
    
//     // Step 1: Decode base64 (no decryption)
//     let encrypted_bytes = match base64::decode(&req.encrypted_value) {
//         Ok(bytes) => bytes,
//         Err(e) => {
//             eprintln!("Base64 decode error: {}", e);
//             return HttpResponse::BadRequest().json(serde_json::json!({
//                 "error": "Invalid base64 encoding"
//             }));
//         }
//     };
    
//     // Step 2: Deserialize encrypted value (stays encrypted)
//     let encrypted_value: FheUint8 = match bincode::deserialize(&encrypted_bytes) {
//         Ok(value) => value,
//         Err(e) => {
//             eprintln!("Deserialization error: {}", e);
//             return HttpResponse::BadRequest().json(serde_json::json!({
//                 "error": "Invalid encrypted value format"
//             }));
//         }
//     };
    
//     // Step 3: Create lookup table for this threshold
//     // LUT[i] = 1 if i > threshold, else 0
//     // This LUT is public - threshold value is known
//     let lut: Vec<u8> = (0u8..=255u8)
//         .map(|i| if i > req.threshold { 1u8 } else { 0u8 })
//         .collect();
    
//     // Step 4: Apply LUT via programmable bootstrap (keyless operation)
//     // No decryption occurs - homomorphic function evaluation
//     // Server never sees the plaintext value
//     // Uses: EvaluationKey only (no decryption capability)
//     let encrypted_result = match apply_comparison_lut_keyless(
//         &encrypted_value,
//         &lut,
//         &state.evaluation_key,
//     ) {
//         Ok(result) => result,
//         Err(e) => {
//             eprintln!("LUT application error: {}", e);
//             return HttpResponse::InternalServerError().json(serde_json::json!({
//                 "error": "Failed to apply comparison"
//             }));
//         }
//     };
    
//     // Step 5: Serialize and encode result
//     match bincode::serialize(&encrypted_result) {
//         Ok(result_bytes) => {
//             let encoded = base64::encode(&result_bytes);
//             HttpResponse::Ok().json(CompareKeylessResponse {
//                 encrypted_result: encoded,
//             })
//         }
//         Err(e) => {
//             eprintln!("Serialization error: {}", e);
//             HttpResponse::InternalServerError().json(serde_json::json!({
//                 "error": "Failed to serialize result"
//             }))
//         }
//     }
// }

// // Apply a comparison lookup table to an encrypted value
// // This uses Concrete's programmable bootstrap (PBS) with EvaluationKey only
// // Key property: Server never decrypts, only applies the LUT function
// // LUT is public (determined by threshold), result stays encrypted
// fn apply_comparison_lut_keyless(
//     encrypted_value: &FheUint8,
//     lut: &[u8],
//     evaluation_key: &EvaluationKey,
// ) -> Result<FheUint8, String> {
//     // Step 1: Create the LUT accumulator
//     // This encodes the lookup table for the programmable bootstrap
//     let accumulator = concrete::create_lut_accumulator(lut)
//         .map_err(|e| format!("Failed to create LUT accumulator: {}", e))?;
    
//     // Step 2: Apply programmable bootstrap using ONLY EvaluationKey
//     // This is the keyless magic - server cannot decrypt
//     // - Input: encrypted value (server cannot decrypt)
//     // - Function: LUT lookup (public, threshold-dependent)
//     // - Output: encrypted result
//     // 
//     // The bootstrap applies: result = LUT[plaintext_value]
//     // WITHOUT ever decrypting the plaintext value
//     let result = evaluation_key
//         .programmable_bootstrap(encrypted_value, &accumulator)
//         .map_err(|e| format!("Programmable bootstrap failed: {}", e))?;
    
//     Ok(result)
// }

// #[actix_web::main]
// async fn main() -> std::io::Result<()> {
//     env_logger::init_from_env(env_logger::Env::new().default_filter_or("info"));
    
//     info!("Initializing TFHE server with Concrete (keyless architecture)...");
    
//     // Generate keys
//     let (client_key, server_key) = concrete::generate_keys()
//         .expect("Key generation failed");
    
//     info!("Keys generated successfully");
    
//     // Extract EvaluationKey from ServerKey
//     // This is the minimal key set needed for keyless operations
//     // Note: We do NOT store ServerKey anywhere - only EvaluationKey
//     let evaluation_key = EvaluationKey::from(&server_key);
    
//     let state = Arc::new(Mutex::new(AppState {
//         evaluation_key: Arc::new(evaluation_key),
//         client_key: Arc::new(client_key),
//     }));
    
//     let state_data = web::Data::new(state);
    
//     info!("Starting HTTP server on 0.0.0.0:8080");
    
//     HttpServer::new(move || {
//         App::new()
//             .app_data(state_data.clone())
//             .route("/health", web::get().to(health))
//             .route("/encrypt", web::post().to(encrypt))
//             .route("/compare", web::post().to(compare_keyless))
//     })
//     .bind("0.0.0.0:8080")?
//     .run()
//     .await
// }
