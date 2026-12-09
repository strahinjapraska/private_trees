from huggingface_hub import hf_hub_download
import joblib
import json


def serialize_tree(t, classes=None, scaler=None):
    nodes = []
    for i in range(t.node_count):
        if t.children_left[i] == t.children_right[i]:
            idx = int(t.value[i][0].argmax())
            class_id = int(classes[idx]) if classes is not None else idx
            nodes.append({
                "Leaf": {
                    "class_id": class_id,
                }
            })
        else:
            feat = int(t.feature[i])
            thresh = float(t.threshold[i])
            if scaler is not None and feat < len(scaler.scale_):
                thresh = float(thresh * scaler.scale_[feat] + scaler.mean_[feat])
            nodes.append({
                "Internal": {
                    "feature": feat,
                    "threshold": thresh,
                    "left": int(t.children_left[i]),
                    "right": int(t.children_right[i]),
                }
            })
    return nodes


if __name__ == "__main__":
    model = joblib.load(
        hf_hub_download("gusdelact/penguins-decision-tree", "model.joblib")
    )

    metadata = {
        "features": list(model.feature_names_in_),
        "nodes": serialize_tree(model.tree_, classes=model.classes_),
    }

    with open("tree.json", "w") as f:
        json.dump(metadata, f, indent=2)
