# Private Decision Tree Inference

We provide an implementation of Jordan et al.'s [work](https://link.springer.com/chapter/10.1007/978-3-031-52426-4_10) on privacy-preserving tree-Based inference using TFHE.

## File structure

```text
.
├── Cargo.toml              # Rust crate (library + binaries)
├── pyproject.toml          # maturin config for the optional Python bindings
├── benchmark.py            # Benchmarks accuracy/time against Concrete ML
├── plots/                  # Benchmark plots (accuracy_vs_p, time_vs_p) and precision.json data
├── src/
│   ├── lib.rs              # Library root
│   ├── main.rs             # Generates keys and starts the server
│   ├── server.rs           # Server: encrypted tree evaluation with the server key
│   ├── client.rs           # Client side
│   ├── bindings.rs         # PyO3 Python bindings (feature `python`)
│   ├── inference/
│   │   ├── mod.rs          # Module declarations
│   │   ├── tree.rs         # Tree model and feature quantizers
│   │   ├── forest.rs       # Random forest (majority vote over trees)
│   │   ├── tensor.rs       # GEMM tensors (A, B, C) used for encrypted single-tree evaluation
│   │   └── forest_tensor.rs # Batched forest GEMM tensors (A, B, C, D, L_q) for encrypted forest evaluation
│   ├── bin/
│   │   ├── test.rs         # Plaintext vs. encrypted single-tree test
│   │   └── test_forest.rs  # Plaintext vs. encrypted random forest test
│   └── python/
│       ├── decision_tree.py    # Exports a trained tree to JSON
│       ├── random_forest.py    # Exports a trained forest to JSON
│       ├── quantize_tree.py    # Quantizes a tree and builds its GEMM tensors
│       ├── quantize_forest.py  # Quantizes the forest
│       ├── test_gemm.py        # Checks the GEMM form against the plain tree
│       ├── requirements.txt    # Python dependencies
│       ├── penguins_raw.csv    # Palmer Penguins dataset
│       ├── tree.json, tree_quantized.json        # Tree and quantized tree
│       ├── forest.json, forest_quantized.json    # Forest and quantized forest
│       └── test_vectors.json   # Test inputs
```

## Prerequisites

- [Rust](https://rustup.rs/) 1.91.1 or newer
- Python 3.9 or newer, with `venv` and `pip`

## Run

First the tree need to be quantized using Python and only then can inference be provided.

```bash
python3 -m venv venv
source venv/bin/activate  
pip3 install -r ./src/python/requirements.txt
python3 quantize_tree.py
cargo run --bin [respective-binary]
```

## Binding (optional)

We provide optional Python bindings to be able to benchmark it against `concrete-ml`'s implementation.