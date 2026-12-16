use actix_web::{web, App, HttpServer, HttpResponse, Responder};
use serde::{Deserialize, Serialize};
use std::sync::Arc;
use tfhe::prelude::*;
use tfhe::{generate_keys, set_server_key, ConfigBuilder, FheUint8};
use parking_lot::Mutex;
use log::info;

#[derive(Serialize, Deserialize)]
struct EncryptRequest {
    value: u8,
}

#[derive(Serialize, Deserialize)]
struct EncryptResponse {
    encrypted_value: String,
}

#[derive(Serialize, Deserialize)]
struct HealthResponse {
    status: String,
}

#[derive(Serialize, Deserialize)]
struct CompareKeylessRequest {
    encrypted_value: String,  // Client-encrypted value
    threshold: u8,            // Public threshold (part of model)
}

#[derive(Serialize, Deserialize)]
struct CompareKeylessResponse {
    encrypted_result: String, // Encrypted result (server cannot decrypt)
}

#[derive(Serialize, Deserialize)]
struct DecryptRequest {
    encrypted_value: String,
}

#[derive(Serialize, Deserialize)]
struct DecryptResponse {
    value: u8,
}

// Only the ClientKey can decrypt; it is used by /encrypt and /decrypt.
// The ServerKey (evaluation key) is installed per worker thread, see main().
struct AppState {
    client_key: Arc<tfhe::ClientKey>,
}

// Endpoint: POST /encrypt
async fn encrypt(
    state: web::Data<Arc<Mutex<AppState>>>,
    req: web::Json<EncryptRequest>,
) -> impl Responder {
    let state = state.lock();
    info!("encrypting...");
    match FheUint8::try_encrypt(req.value, state.client_key.as_ref()) {
        Ok(encrypted_value) => {
            // Serialize encrypted value to base64 for JSON transport
            let encrypted_bytes = postcard::to_allocvec(&encrypted_value)
                .unwrap_or_default();
            let encoded = base64::encode(&encrypted_bytes);
            
            HttpResponse::Ok().json(EncryptResponse {
                encrypted_value: encoded,
            })
        }
        Err(e) => {
            eprintln!("Encryption error: {}", e);
            HttpResponse::InternalServerError().json(serde_json::json!({
                "error": "Encryption failed"
            }))
        }
    }
}

// Endpoint: POST /decrypt
async fn decrypt(
    state: web::Data<Arc<Mutex<AppState>>>,
    req: web::Json<DecryptRequest>,
) -> impl Responder {
    let encrypted_bytes = match base64::decode(&req.encrypted_value) {
        Ok(bytes) => bytes,
        Err(e) => {
            eprintln!("Base64 decode error: {}", e);
            return HttpResponse::BadRequest().json(serde_json::json!({
                "error": "Invalid base64 encoding"
            }));
        }
    };

    let encrypted_value: FheUint8 = match postcard::from_bytes(&encrypted_bytes) {
        Ok(value) => value,
        Err(e) => {
            eprintln!("Deserialization error: {}", e);
            return HttpResponse::BadRequest().json(serde_json::json!({
                "error": "Invalid encrypted value format"
            }));
        }
    };

    let state = state.lock();
    let value: u8 = encrypted_value.decrypt(state.client_key.as_ref());

    HttpResponse::Ok().json(DecryptResponse { value })
}

// Endpoint: GET /health
async fn health() -> impl Responder {
    HttpResponse::Ok().json(HealthResponse {
        status: "ok".to_string(),
    })
}

// Endpoint: POST /compare
// Keyless comparison: Server has no decryption keys
// Uses: Programmable Bootstrap with public LUT
// Privacy: Value encrypted throughout, threshold is public
async fn compare_keyless(
    req: web::Json<CompareKeylessRequest>,
) -> impl Responder {
    // Step 1: Decode base64 (no decryption)
    let encrypted_bytes = match base64::decode(&req.encrypted_value) {
        Ok(bytes) => bytes,
        Err(e) => {
            eprintln!("Base64 decode error: {}", e);
            return HttpResponse::BadRequest().json(serde_json::json!({
                "error": "Invalid base64 encoding"
            }));
        }
    };
    
    // Step 2: Deserialize encrypted value (stays encrypted)
    let encrypted_value: FheUint8 = match postcard::from_bytes(&encrypted_bytes) {
        Ok(value) => value,
        Err(e) => {
            eprintln!("Deserialization error: {}", e);
            return HttpResponse::BadRequest().json(serde_json::json!({
                "error": "Invalid encrypted value format"
            }));
        }
    };
    
    // Step 3: Compare against the public threshold using only the ServerKey
    let encrypted_result = apply_comparison_lut_keyless(&encrypted_value, req.threshold);
    
    // Step 4: Serialize and encode result
    match postcard::to_allocvec(&encrypted_result) {
        Ok(result_bytes) => {
            let encoded = base64::encode(&result_bytes);
            HttpResponse::Ok().json(CompareKeylessResponse {
                encrypted_result: encoded,
            })
        }
        Err(e) => {
            eprintln!("Serialization error: {}", e);
            HttpResponse::InternalServerError().json(serde_json::json!({
                "error": "Failed to serialize result"
            }))
        }
    }
}

// Returns Enc(1) if value > threshold, else Enc(0).
// Scalar comparison against a clear threshold: TFHE-rs evaluates it with
// programmable bootstraps whose lookup tables are derived from the threshold,
// using only the ServerKey (which cannot decrypt).
fn apply_comparison_lut_keyless(encrypted_value: &FheUint8, threshold: u8) -> FheUint8 {
    encrypted_value.gt(threshold).cast_into()
}


#[actix_web::main]
async fn main() -> std::io::Result<()> {
    env_logger::init_from_env(env_logger::Env::new().default_filter_or("info"));
    
    info!("Initializing TFHE server (keyless architecture)...");
    
    // Generate keys
    let (client_key, server_key) = generate_keys(ConfigBuilder::default().build());
    
    info!("Keys generated successfully");
    
    let state = Arc::new(Mutex::new(AppState {
        client_key: Arc::new(client_key),
    }));
    
    let state_data = web::Data::new(state);
    
    info!("Starting HTTP server on 0.0.0.0:8080");
    
    HttpServer::new(move || {
        // set_server_key is thread-local; this factory runs once per worker thread
        set_server_key(server_key.clone());
        App::new()
            .app_data(state_data.clone())
            .route("/health", web::get().to(health))
            .route("/encrypt", web::post().to(encrypt))
            .route("/decrypt", web::post().to(decrypt))
            .route("/compare", web::post().to(compare_keyless))
    })
    .bind("0.0.0.0:8080")?
    .run()
    .await
}
