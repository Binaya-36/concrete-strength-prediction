import argparse
import joblib
import pandas as pd

FEATURES = [
    "Cement", "Blast_Furnace_Slag", "Fly_Ash", "Water",
    "Superplasticizer", "Coarse_Aggregate", "Fine_Aggregate", "Age"
]

parser = argparse.ArgumentParser(description="Predict concrete compressive strength from a CSV file.")
parser.add_argument("input_csv", help="CSV containing the eight concrete input features.")
parser.add_argument("--model", default="best_concrete_model.pkl", help="Saved model file.")
parser.add_argument("--output", default="batch_predictions.csv", help="Output CSV filename.")
args = parser.parse_args()

bundle = joblib.load(args.model)
model = bundle["model"]
data = pd.read_csv(args.input_csv)

missing = [col for col in FEATURES if col not in data.columns]
if missing:
    raise ValueError(f"Input CSV is missing required columns: {missing}")

data["Predicted_Concrete_Strength_MPa"] = model.predict(data[FEATURES])
data.to_csv(args.output, index=False)
print(f"Predictions saved to {args.output}")
