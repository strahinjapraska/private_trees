import csv
import json
import math
from pathlib import Path

PATH = Path(__file__).parent

def feature_value(row: dict, name: str) -> float:
    if name in row:
        return float(row[name])
    col, val = name.rsplit("_", 1)
    return 1.0 if row[col] == val else 0.0

def load_rows(features: list) -> list:
    rows = []
    for r in csv.DictReader(open(PATH / "penguins_raw.csv")):
        try:
            if any(r[c] in ("NA", "") for c in ("Culmen Length (mm)", "Culmen Depth (mm)",
                                                "Flipper Length (mm)", "Body Mass (g)", "Sex")):
                continue
            rows.append([feature_value(r, f) for f in features])
        except ValueError:
            continue
    return rows

# Eq. 3
def train_quantizer(x: list, p: int) -> dict:
    delta = (max(x) - min(x)) / (2**p - 1)
    z = -math.floor(min(x) / delta)
    return {"delta": delta, "z": z, "min": min(x), "max": max(x)}


# Eq. 4
def q_a(x: float, Q: dict, p: int) -> int:
    q = math.floor(x / Q["delta"] + 0.5) + Q["z"]
    return max(0, min(2**p - 1, q))

# Algorithm 1 Step 3
def quantize_threshold(tau: float, Q: dict, p: int) -> int:
    tau_prime = math.floor(tau / Q["delta"]) + Q["z"]
    return max(-1, min(2**p - 1, tau_prime))

# Algorithm 1
def quantize(tree: dict, X: list, p: int) -> tuple[dict, list]:
    used_features = sorted({n["Internal"]["feature"] for n in tree["nodes"] if "Internal" in n})
    Q_X = {j: train_quantizer([x[j] for x in X], p) for j in used_features}
    nodes = []
    for n in tree["nodes"]:
        if "Internal" in n:
            i = n["Internal"]
            nodes.append({"Internal": {**i, "threshold": quantize_threshold(
                i["threshold"], Q_X[i["feature"]], p)}})
        else:
            nodes.append(n)
    return Q_X, nodes


def predict(nodes: list, x: list) -> int:
    i = 0
    while "Internal" in nodes[i]:
        n = nodes[i]["Internal"]
        i = n["left"] if x[n["feature"]] <= (n["threshold"]) else n["right"]
    return nodes[i]["Leaf"]["class_id"]

if __name__ == "__main__":
    p = 6
    tree = json.load(open(PATH / "tree.json"))
    X = load_rows(tree["features"])

    Q_X, nodes_q = quantize(tree, X, p)
    out = {
        "features": tree["features"],
        "p": p,
        "Q_X": {tree["features"][j]: {"feature": j, **Q} for j, Q in Q_X.items()},
        "nodes": nodes_q,
    }
    with open(PATH / "tree_quantized.json", "w") as f:
        json.dump(out, f, indent=2)