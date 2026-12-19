import csv
import json
from pathlib import Path

from quantize_tree import feature_value, predict, predict_gemm, q_a

PATH = Path(__file__).parent
CLASS_IDS = {"Adelie": 0, "Chinstrap": 1, "Gentoo": 2}
REQUIRED = (
    "Culmen Length (mm)",
    "Culmen Depth (mm)",
    "Flipper Length (mm)",
    "Body Mass (g)",
    "Sex",
)


def load_dataset(features):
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
    return X, y


def quantize_row(row, Q_X, p, n_features):
    return [q_a(row[j], Q_X[j], p) if j in Q_X else 0 for j in range(n_features)]


def test_gemm(nodes_q, gemm, X, Q_X, p):
    n_features = len(gemm["A"])
    n_int = len(gemm["B"])

    assert all(sum(gemm["A"][j][i] for j in range(n_features)) == 1 for i in range(n_int))
    assert all(v in (-1, 0, 1) for row in gemm["C"] for v in row)

    for row in X:
        x_q = quantize_row(row, Q_X, p, n_features)
        assert predict(nodes_q, x_q) == predict_gemm(gemm, x_q)


def export_test_vectors(X, y, Q_X, p, gemm, per_class=4, out_path=PATH / "test_vectors.json"):
    n_features = len(gemm["A"])
    counts = {c: 0 for c in sorted(set(y))}
    vectors = []

    for row, label in zip(X, y):
        if counts[label] >= per_class:
            continue
        x_q = quantize_row(row, Q_X, p, n_features)
        vectors.append({
            "x_raw": row,
            "x_q": x_q,
            "plain_pred": int(predict_gemm(gemm, x_q)),
            "y": int(label),
        })
        counts[label] += 1
        if all(c >= per_class for c in counts.values()):
            break

    with open(out_path, "w") as f:
        json.dump(vectors, f, indent=2)

    return vectors


if __name__ == "__main__":
    with open(PATH / "tree_quantized.json") as f:
        data = json.load(f)

    features = data["features"]
    p = data["p"]
    Q_X = {q["feature"]: q for q in data["Q_X"].values()}
    nodes_q = data["nodes"]
    gemm = data["gemm"]

    X, y = load_dataset(features)
    test_gemm(nodes_q, gemm, X, Q_X, p)
    print(f"test_gemm passed on all {len(X)} rows")

    vectors = export_test_vectors(X, y, Q_X, p, gemm, per_class=4)
    acc = sum(v["plain_pred"] == v["y"] for v in vectors) / len(vectors)
    print(f"Exported {len(vectors)} balanced test vectors to test_vectors.json (plain acc={acc:.2%})")
