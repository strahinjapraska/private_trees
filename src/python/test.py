import argparse
import csv
import json
import logging
import time
from pathlib import Path

import numpy as np

from DecisionTree import create_from_json
from TfheClient import TfheClient
from quantize_tree import feature_value, q_a

PATH = Path(__file__).parent
# Class ids follow the alphabetical label encoding used when the model was trained
CLASS_IDS = {"Adelie": 0, "Chinstrap": 1, "Gentoo": 2}
REQUIRED = ("Culmen Length (mm)", "Culmen Depth (mm)", "Flipper Length (mm)", "Body Mass (g)", "Sex")

log = logging.getLogger("test")


def load_dataset(features):
    """Same row filtering as quantize_tree.load_rows, plus the true class labels."""
    X, y = [], []
    with open(PATH / "penguins_raw.csv") as f:
        for r in csv.DictReader(f):
            if any(r[c] in ("NA", "") for c in REQUIRED):
                continue
            try:
                x = [feature_value(r, name) for name in features]
            except ValueError:
                continue
            X.append(x)
            y.append(CLASS_IDS[r["Species"].split()[0]])
    return np.array(X), np.array(y)


def run_plain(X):
    tree = create_from_json(str(PATH / "tree.json"))
    start = time.perf_counter()
    preds = tree.predict(X)
    elapsed = time.perf_counter() - start
    log.info("plaintext predict: %d rows in %.4fs", len(X), elapsed)
    return preds, {"predict": elapsed}


def run_encrypted(X, client):
    with open(PATH / "tree_quantized.json") as f:
        quantized = json.load(f)
    p = quantized["p"]
    Q = {q["feature"]: q for q in quantized["Q_X"].values()}
    tree = create_from_json(str(PATH / "tree_quantized.json"), client=client)

    # Only the features the tree actually uses are quantized and encrypted
    start = time.perf_counter()
    X_enc = [{j: client.encrypt(q_a(x[j], Q[j], p)) for j in Q} for x in X]
    t_encrypt = time.perf_counter() - start
    log.info("encrypted %d rows x %d features in %.2fs", len(X), len(Q), t_encrypt)

    preds_enc = []
    start = time.perf_counter()
    for i, x in enumerate(X_enc, 1):
        preds_enc.append(tree.predict_encrypted([x])[0])
        if i % 25 == 0 or i == len(X_enc):
            log.info("encrypted predict: %d/%d rows, %.1fs elapsed", i, len(X_enc), time.perf_counter() - start)
    t_predict = time.perf_counter() - start

    start = time.perf_counter()
    preds = np.array([client.decrypt(ct) for ct in preds_enc])
    t_decrypt = time.perf_counter() - start
    log.info("decrypted %d results in %.2fs", len(preds), t_decrypt)

    return preds, {"encrypt": t_encrypt, "predict": t_predict, "decrypt": t_decrypt}


def main():
    server="http://localhost:8080"
    limit=10

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    with open(PATH / "tree.json") as f:
        features = json.load(f)["features"]
    X, y = load_dataset(features)
    if limit:
        X, y = X[:limit], y[:limit]
    log.info("loaded %d rows", len(X))

    client = TfheClient(server)
    if not client.health():
        raise SystemExit(f"tfhe-server at {server} is not healthy")

    log.info("1/2 plaintext tree (unquantized thresholds)")
    plain_preds, plain_t = run_plain(X)

    log.info("2/2 naive encrypted tree (quantized thresholds)")
    enc_preds, enc_t = run_encrypted(X, client)

    n = len(y)
    plain_total, enc_total = sum(plain_t.values()), sum(enc_t.values())
    print()
    print(f"Rows: {n}")
    print(f"{'':<28}{'plaintext':>14}{'encrypted':>14}")
    print(f"{'accuracy':<28}{(plain_preds == y).mean():>14.2%}{(enc_preds == y).mean():>14.2%}")
    print(f"{'encrypt inputs (s)':<28}{'-':>14}{enc_t['encrypt']:>14.2f}")
    print(f"{'predict (s)':<28}{plain_t['predict']:>14.4f}{enc_t['predict']:>14.2f}")
    print(f"{'decrypt outputs (s)':<28}{'-':>14}{enc_t['decrypt']:>14.2f}")
    print(f"{'total (s)':<28}{plain_total:>14.4f}{enc_total:>14.2f}")
    print(f"{'predict per row (ms)':<28}{plain_t['predict'] / n * 1000:>14.4f}{enc_t['predict'] / n * 1000:>14.1f}")
    print(f"Encrypted predictions agreeing with plaintext: {(enc_preds == plain_preds).mean():.2%}")


if __name__ == "__main__":
    main()
