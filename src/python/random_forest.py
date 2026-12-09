from huggingface_hub import hf_hub_download
import joblib
import json
from decision_tree import serialize_tree

pipeline = joblib.load(
    hf_hub_download("AhsanFarabi/Penguins", "artifacts/model_pipeline.joblib")
)

preprocessor = pipeline.named_steps["preprocessor"]
scaler = preprocessor.named_transformers_["num"].named_steps["scaler"]
rf = pipeline.named_steps["classifier"]

metadata = {
    "features": list(preprocessor.get_feature_names_out()),
    "classes": list(rf.classes_),
    "trees": [
        {"nodes": serialize_tree(est.tree_, scaler=scaler)}
        for est in rf.estimators_
    ],
}

with open("forest.json", "w") as f:
    json.dump(metadata, f, indent=2)
