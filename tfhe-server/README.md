# TFHE Server - Docker Service

A containerized homomorphic encryption server using TFHE (Fully Homomorphic Encryption over the Torus), providing REST API endpoints for encrypted operations.

## Features

- **Key Generation**: Automatically generates TFHE server and client keys on startup
- **REST API**: Simple HTTP endpoints for encryption operations
- **Docker Support**: Fully containerized with Docker and docker-compose
- **Health Checks**: Built-in health check endpoint

## Building and Running

### Using Docker Compose (Recommended)

```bash
docker-compose up --build
```

The server will start on `http://localhost:8080`

### Using Docker Directly

```bash
# Build the image
docker build -t tfhe-server .

# Run the container
docker run -p 8080:8080 -e RUST_LOG=info tfhe-server
```

### Building Locally

```bash
cargo build --release
cargo run --release
```

## API Endpoints

### 1. Health Check
```
GET /health
```

**Response:**
```json
{
  "status": "ok"
}
```

### 2. Encrypt u8 Value
```
POST /encrypt
Content-Type: application/json

{
  "value": 42
}
```

**Response:**
```json
{
  "encrypted_value": "base64-encoded-encrypted-bytes"
}
```

**Example using curl:**
```bash
curl -X POST http://localhost:8080/encrypt \
  -H "Content-Type: application/json" \
  -d '{"value": 42}'
```

### 3. Compare Encrypted Value with Threshold
```
POST /compare
Content-Type: application/json

{
  "encrypted_value": "base64-encoded-encrypted-bytes",
  "threshold": 100
}
```

**Response:**
```json
{
  "encrypted_result": "base64-encoded-encrypted-result"
}
```

The endpoint performs a homomorphic comparison: `encrypted_value > threshold`

- Returns encrypted `1` (0x01) if the encrypted value is **greater than** the threshold
- Returns encrypted `0` (0x00) if the encrypted value is **less than or equal to** the threshold

**Key Feature:** The comparison is performed entirely on encrypted data without decrypting the value!

**Example using curl:**
```bash
# First, encrypt a value
ENCRYPTED=$(curl -s -X POST http://localhost:8080/encrypt \
  -H "Content-Type: application/json" \
  -d '{"value": 150}' | jq -r '.encrypted_value')

# Then compare it with a threshold
curl -X POST http://localhost:8080/compare \
  -H "Content-Type: application/json" \
  -d "{\"encrypted_value\": \"$ENCRYPTED\", \"threshold\": 100}"
```

## Environment Variables

- `RUST_LOG`: Set log level (default: `info`)
  - Options: `debug`, `info`, `warn`, `error`

## Architecture

The server implements the following:

1. **Key Generation**: TFHE keys are generated once at startup using the default configuration
2. **Global Server Key**: The server key is set globally for all encrypted operations
3. **Client Key Storage**: The client key is stored in the application state
4. **Encryption Pipeline**: 
   - Accept u8 input via REST API
   - Encrypt using the stored client key
   - Serialize encrypted value using bincode
   - Encode to base64 for JSON transport
   - Return to client

## Security Considerations

- Keys are generated fresh on each server startup
- The client key is stored server-side (clients should provide their own keys in production)
- Encrypted values are base64-encoded for JSON transport
- Communication should use TLS/HTTPS in production

## Development

To modify the server:

1. Edit `src/main.rs`
2. Update dependencies in `Cargo.toml` as needed
3. Run `docker-compose up --build` to rebuild and test

## Troubleshooting

### Server won't start
- Check Docker daemon is running
- Review logs: `docker-compose logs tfhe-server`

### Encryption fails
- Ensure the value is within u8 range (0-255)
- Check the POST request format matches the schema

### Port already in use
- Change the port mapping in `docker-compose.yml`
- Or kill the process using port 8080: `lsof -i :8080`

## Performance Notes

- Initial startup includes key generation which may take several seconds
- Encryption operations are deterministic and reproducible
- Server key is set globally for performance
