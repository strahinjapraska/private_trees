import json
import sys
import tempfile
import time
from pathlib import Path
from statistics import median

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT / "src" / "python"))
sys.dont_write_bytecode = True

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from concrete.ml.sklearn import DecisionTreeClassifier
from huggingface_hub import hf_hub_download

from decision_tree import serialize_tree
from private_trees import Classifier
from quantize_tree import build_gemm, predict_gemm, quantize
from test_gemm import load_dataset, quantize_row

PRECISIONS = range(1, 9)
TIMED_ROWS = 5


def timed(run, inputs):
    outputs, times = [], []
    for x in inputs:
        start = time.perf_counter()
        outputs.append(run(x))
        times.append(time.perf_counter() - start)
    return outputs, median(times)


def our(tree, X, y, p):
    Q_X, nodes = quantize(tree, X, p)
    gemm = build_gemm(nodes, len(X[0]))
    rows = [quantize_row(x, Q_X, p, len(x)) for x in X]
    preds = [predict_gemm(gemm, row) for row in rows]

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "tree.json"
        path.write_text(json.dumps({"p": p, "nodes": nodes, "gemm": gemm}))
        clf = Classifier(path)

    outputs, seconds = timed(clf.predict, [clf.encrypt(r) for r in rows[:TIMED_ROWS]])
    assert [clf.decrypt(o) for o in outputs] == preds[:TIMED_ROWS], "error 1"
    return np.mean(np.array(preds) == y), seconds


def concrete(sk_model, X, y, p):
    model = DecisionTreeClassifier.from_sklearn_model(sk_model, X, n_bits=p)
    accuracy = np.mean(model.predict(X) == y)

    model.compile(X, p_error=2**-64)
    circuit = model.fhe_circuit
    circuit.keygen()
    inputs = [circuit.encrypt(q[None]) for q in model.quantize_input(X[:TIMED_ROWS])]
    _, seconds = timed(circuit.run, inputs)
    return accuracy, seconds


def plot(results, column, ylabel, filename, scale="linear"):
    plt.figure()
    markers = ("o", "s")
    for marker, (name, values) in zip(markers, results.items()):
        plt.plot(PRECISIONS, [v[column] for v in values], marker=marker, label=name)
    plt.xlabel("p (bits)")
    plt.ylabel(ylabel)
    plt.yscale(scale)
    plt.legend()
    plt.savefig(ROOT / "plots" / filename, dpi=150, bbox_inches="tight")
    plt.close()


def main():
    sk_model = joblib.load(hf_hub_download("gusdelact/penguins-decision-tree", "model.joblib"))
    tree = {"nodes": serialize_tree(sk_model.tree_, classes=sk_model.classes_)}
    X, y = load_dataset(list(sk_model.feature_names_in_))
    y = np.array(y)

    results = {"Our": [], "Concrete ML": []}
    for p in PRECISIONS:
        results["Our"].append(our(tree, X, y, p))
        results["Concrete ML"].append(concrete(sk_model, np.array(X), y, p))
        for name, values in results.items():
            accuracy, seconds = values[-1]
            print(f"p={p}  {name:<12} accuracy {accuracy:.1%}  time {seconds:.3f} s", flush=True)

    (ROOT / "plots").mkdir(exist_ok=True)
    plot(results, 0, "accuracy", "accuracy_vs_p.png")
    plot(results, 1, "server time (s)", "time_vs_p.png", scale="log")


if __name__ == "__main__":
    main()
