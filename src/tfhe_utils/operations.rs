use tfhe::prelude::*;
use tfhe::FheUint8;
use super::models::Operand;
use actix_web::HttpResponse;

pub fn apply_comparison_lut_keyless(encrypted_value: &FheUint8, threshold: u8) -> FheUint8 {
    encrypted_value.gt(threshold).cast_into()
}

pub fn decode_ciphertext(b64: &str) -> Result<FheUint8, HttpResponse> {
    let bytes = base64::decode(b64).map_err(|_| {
        HttpResponse::BadRequest().json(serde_json::json!({ "error": "Invalid base64 encoding" }))
    })?;
    postcard::from_bytes(&bytes).map_err(|_| {
        HttpResponse::BadRequest().json(serde_json::json!({ "error": "Invalid encrypted value format" }))
    })
}

pub fn resolve_operand(op: &Operand) -> Result<FheUint8, HttpResponse> {
    match op {
        // Trivial encryption: a noiseless public constant, no key material needed
        Operand::Plain(v) => Ok(FheUint8::encrypt_trivial(*v)),
        Operand::Encrypted(b64) => decode_ciphertext(b64),
    }
}

pub fn encrypted_response(ct: &FheUint8) -> HttpResponse {
    match postcard::to_allocvec(ct) {
        Ok(bytes) => HttpResponse::Ok().json(super::models::SelectResponse {
            encrypted_result: base64::encode(&bytes),
        }),
        Err(e) => {
            eprintln!("Serialization error: {}", e);
            HttpResponse::InternalServerError().json(serde_json::json!({
                "error": "Failed to serialize result"
            }))
        }
    }
}
