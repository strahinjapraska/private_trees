import json
from pathlib import Path

from quantize_tree import build_gemm, load_rows, quantize


PATH = Path(__file__).parent

CSV_FEATURES = {
    "num__bill_length_mm": "Culmen Length (mm)",
    "num__bill_depth_mm": "Culmen Depth (mm)",
    "num__flipper_length_mm": "Flipper Length (mm)",
    "num__body_mass_g": "Body Mass (g)",
    "cat__island_Biscoe": "Island_Biscoe",
    "cat__island_Dream": "Island_Dream",
    "cat__island_Torgersen": "Island_Torgersen",
    "cat__sex_Female": "Sex_FEMALE",
    "cat__sex_Male": "Sex_MALE",
}


def tree_depth(nodes, idx=0):
    node = nodes[idx]
    if "Leaf" in node:
        return 0
    inn = node["Internal"]
    return 1 + max(tree_depth(nodes, inn["left"]), tree_depth(nodes, inn["right"]))


def quantize_forest(forest, X, p, max_depth=9):
    Q_X = {}
    trees = []
    for tree in forest["trees"]:
        if tree_depth(tree["nodes"]) > max_depth:
            continue
        tree_Q_X, nodes = quantize(tree, X, p)
        Q_X.update(tree_Q_X)
        trees.append({**tree, "nodes": nodes})
    return Q_X, trees


def build_forest_gemm(trees, n_features):
    gemms = [build_gemm(t["nodes"], n_features) for t in trees]
    max_m = max(len(g["B"]) for g in gemms)
    max_l = max(len(g["D"]) for g in gemms)

    A, B, C, D, L_q = [], [], [], [], []
    for g in gemms:
        m, l = len(g["B"]), len(g["D"])
        A.append([row + [0] * (max_m - m) for row in g["A"]])
        B.append(g["B"] + [-1] * (max_m - m))
        C.append(
            [row + [0] * (max_l - l) for row in g["C"]]
            + [[0] * max_l for _ in range(max_m - m)]
        )
        D.append(g["D"] + [-1] * (max_l - l))
        L_q.append(g["L_q"] + [0] * (max_l - l))

    return {"A": A, "B": B, "C": C, "D": D, "L_q": L_q}


if __name__ == "__main__":
    p = 3
    max_depth = 9
    with open(PATH / "forest.json") as f:
        forest = json.load(f)
    X = load_rows([CSV_FEATURES[feature] for feature in forest["features"]])

    Q_X, trees_q = quantize_forest(forest, X, p, max_depth=max_depth)
    gemm = build_forest_gemm(trees_q, len(forest["features"]))

    out = {
        **forest,
        "p": p,
        "Q_X": {forest["features"][j]: {"feature": j, **Q} for j, Q in Q_X.items()},
        "trees": trees_q,
        "gemm": gemm,
    }
    with open(PATH / "forest_quantized.json", "w") as f:
        json.dump(out, f, indent=2)
