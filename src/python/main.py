from huggingface_hub import hf_hub_download
import joblib
import json 

model = joblib.load(
    hf_hub_download("gusdelact/penguins-decision-tree", "model.joblib")
)

t = model.tree_ 

nodes = [] 
for i in range(t.node_count):
    if t.children_left[i] == t.children_right[i]:   
        nodes.append({
            "Leaf": {
                "class_id": int(model.classes_[t.value[i][0].argmax()]),
            }
        })
    else: 
        nodes.append({
            "Internal":{
                "feature": int(t.feature[i]),
                "threshold": float(t.threshold[i]),
                "left": int(t.children_left[i]),
                "right": int(t.children_right[i])
            }
        })

metadata = {
    "features": list(model.feature_names_in_), 
    "nodes": nodes
}

with open("tree.json", "w") as f:
    json.dump(metadata, f, indent=2)