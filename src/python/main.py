from huggingface_hub import hf_hub_download
import joblib

model = joblib.load(
    hf_hub_download("gusdelact/penguins-decision-tree", "model.joblib")
)

print("ja")