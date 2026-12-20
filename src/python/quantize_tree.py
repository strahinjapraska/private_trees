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

def build_gemm(nodes, n_features):
    internal_nodes = [node for node in nodes if "Internal" in node] 
    n_int = len(internal_nodes) 
    n_leaf = len(nodes) - n_int

    A = [[0]*n_int for _ in range(n_features)]
    B = [] 
    C = [[0]*n_leaf for _ in range(n_int)] 
    D = [] 
    L_q = [] 
    
    def dfs(node_id, path): 
        node = nodes[node_id] 
        if "Leaf" in node: 
            leaf_id = len(L_q) 
            L_q.append(node["Leaf"]["class_id"]) 
            D.append(len(path))
            for i, direction in path: 
                C[i][leaf_id] = direction 

        else: 
            i = len(B) 
            B.append(node["Internal"]["threshold"]) 
            A[node["Internal"]["feature"]][i] = 1
            dfs(node["Internal"]["left"], path + [(i, 1)]) 
            dfs(node["Internal"]["right"], path + [(i, -1)])

    dfs(0, [])

    return {"A": A, "B": B, "C": C, "D": D, "L_q": L_q}

def predict_gemm(gemm, x_q):
    A, B, C, D, L_q = gemm["A"], gemm["B"], gemm["C"], gemm["D"], gemm["L_q"]
    n_int, n_leaf = len(B), len(L_q)

    P = [sum(x_q[j] * A[j][i] for j in range(len(x_q))) for i in range(n_int)]
    Q = [int(P[i] <= B[i]) for i in range(n_int)]
    R = [
        sum(
            Q[i] if C[i][l] == 1 else (1 - Q[i]) if C[i][l] == -1 else 0
            for i in range(n_int)
        )
        for l in range(n_leaf)
    ]
    S = [int(R[l] == D[l]) for l in range(n_leaf)]

    return sum(S[l] * L_q[l] for l in range(n_leaf))

def benchmark(nodes: list, X: list, tree: dict, p: int) -> float:
    correct = 0
    Q_X, nodes_q = quantize(tree, X, p)
    for x in X:
        x_q = [q_a(v, Q_X[j], p) if j in Q_X else v for j, v in enumerate(x)]
        y_pred = predict(nodes_q, x_q)
        y_true = predict(nodes, x)
        if y_pred == y_true:
            correct += 1
    return correct / len(X)

if __name__ == "__main__":

    tree = json.load(open(PATH / "tree.json"))
    X = load_rows(tree["features"])

    for p in range(1, 9):
        print(f"Benchmark accuracy: {benchmark(tree['nodes'], X, tree, p):.4f}")

    p = 3

    Q_X, nodes_q = quantize(tree, X, p)
    gemm = build_gemm(nodes_q, len(tree["features"]))

    out = {
        "features": tree["features"],
        "p": p,
        "Q_X": {tree["features"][j]: {"feature": j, **Q} for j, Q in Q_X.items()},
        "nodes": nodes_q,
        "gemm": gemm,
    }

    with open(PATH / "tree_quantized.json", "w") as f:
        json.dump(out, f, indent=2)