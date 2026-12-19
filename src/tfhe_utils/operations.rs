use tfhe::prelude::*;
use tfhe::FheUint8;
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