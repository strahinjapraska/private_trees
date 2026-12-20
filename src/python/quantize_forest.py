import json
from pathlib import Path

from quantize_tree import load_rows, quantize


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


def quantize_forest(forest, X, p):
    Q_X = {}
    trees = []
    for tree in forest["trees"]:
        tree_Q_X, nodes = quantize(tree, X, p)
        Q_X.update(tree_Q_X)
        trees.append({**tree, "nodes": nodes})
    return Q_X, trees


if __name__ == "__main__":
    p = 6
    with open(PATH / "forest.json") as f:
        forest = json.load(f)
    X = load_rows([CSV_FEATURES[feature] for feature in forest["features"]])

    Q_X, trees_q = quantize_forest(forest, X, p)
    out = {
        **forest,
        "p": p,
        "Q_X": {forest["features"][j]: {"feature": j, **Q} for j, Q in Q_X.items()},
        "trees": trees_q,
    }
    with open(PATH / "forest_quantized.json", "w") as f:
        json.dump(out, f, indent=2)
