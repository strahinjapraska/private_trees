use serde::{Deserialize, Serialize};

#[derive(Serialize, Deserialize)]
pub struct EncryptRequest {
    pub value: u8,
}

#[derive(Serialize, Deserialize)]
pub struct EncryptResponse {
    pub encrypted_value: String,
}

#[derive(Serialize, Deserialize)]
pub struct HealthResponse {
    pub status: String,
}

#[derive(Serialize, Deserialize)]
pub struct CompareKeylessRequest {
    pub encrypted_value: String,  // Client-encrypted value
    pub threshold: u8,            // Public threshold (part of model)
}

#[derive(Serialize, Deserialize)]
pub struct CompareKeylessResponse {
    pub encrypted_result: String, // Encrypted result (server cannot decrypt)
}

#[derive(Serialize, Deserialize)]
pub struct DecryptRequest {
    pub encrypted_value: String,
}

#[derive(Serialize, Deserialize)]
pub struct DecryptResponse {
    pub value: u8,
}

// A select operand: either a base64 ciphertext or a public plaintext (e.g. a leaf class id)
#[derive(Deserialize)]
#[serde(untagged)]
pub enum Operand {
    Plain(u8),
    Encrypted(String),
}

#[derive(Deserialize)]
pub struct SelectRequest {
    pub condition: String, // Enc(0) or Enc(1), e.g. the output of /compare
    pub if_true: Operand,
    pub if_false: Operand,
}

#[derive(Serialize)]
pub struct SelectResponse {
    pub encrypted_result: String,
}

#[derive(Deserialize)]
pub struct ArithRequest {
    pub lhs: Operand,
    pub rhs: Operand,
}
