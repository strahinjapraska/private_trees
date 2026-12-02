use tfhe::shortint::atomic_pattern::AtomicPatternServerKey;
use tfhe::shortint::server_key::{GenericServerKey, LookupTable};
use tfhe::{ServerKey, shortint::gen_keys};
struct Server{
    pub server_key: GenericServerKey<AtomicPatternServerKey>, 
    pub lut: LookupTable<Vec<u64>>
}
fn new(server_key: GenericServerKey<AtomicPatternServerKey>) -> Server{
    // TODO: change to proper parameters
    let t:[u64; 8] = [1, 1, 1, 1, 0, 0, 0, 0]; 
    let lut = server_key.generate_lookup_table(|x: u64| t[x as usize]); 
    return Server { server_key, lut }    
}