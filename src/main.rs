use tfhe::shortint::gen_keys;
use tfhe::shortint::parameters::v1_0::V1_0_PARAM_MESSAGE_2_CARRY_2_KS_PBS_GAUSSIAN_2M64;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let (_client_key, server_key) = gen_keys(V1_0_PARAM_MESSAGE_2_CARRY_2_KS_PBS_GAUSSIAN_2M64);
    let _server = private_trees::server::Server::new(server_key)?;

    Ok(())
}
