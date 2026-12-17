## To run the tfhe-server
```bash
docker-compose up --build
```

The server will start on `http://localhost:8080`

## To run the tests
```bash
cd ./src/python
python3 -m venv venv
source venv/bin/activate  
pip3 install -r requirements.txt
python3 test.py 
```

It will run the tests on the first 10 lines in `penguins_raw.csv`. It runs the normal tranverse of the tree on the normal weights (from `tree.json`), then it runs the the encrypted traverse on quantized weights (from `tree_quantized.json`).
The results should be:
```logs
2026-12-17 14:53:09,522 INFO loaded 10 rows
2026-12-17 14:53:09,541 INFO 1/2 plaintext tree (unquantized thresholds)
2026-12-17 14:53:09,542 INFO plaintext predict: 10 rows in 0.0001s
2026-12-17 14:53:09,542 INFO 2/2 naive encrypted tree (quantized thresholds)
2026-12-17 14:53:09,656 INFO encrypted 10 rows x 6 features in 0.11s
2026-12-17 14:53:44,471 INFO encrypted predict: 10/10 rows, 34.8s elapsed
2026-12-17 14:53:44,493 INFO decrypted 10 results in 0.02s

Rows: 10
                                 plaintext     encrypted
accuracy                           100.00%       100.00%
encrypt inputs (s)                       -          0.11
predict (s)                         0.0001         34.82
decrypt outputs (s)                      -          0.02
total (s)                           0.0001         34.95
predict per row (ms)                0.0083        3481.5
Encrypted predictions agreeing with plaintext: 100.00%
```