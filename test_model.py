import json
from pathlib import Path

import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parent
model = joblib.load(ROOT / "models" / "garage_cost_pipeline.joblib")
meta = json.loads((ROOT / "models" / "metadata.json").read_text(encoding="utf-8"))
data = pd.read_csv(ROOT / "data" / "garage_service_jobs.csv")

assert len(data) == meta["clean_rows"]
assert len(meta["service_types"]) == 14
assert "Ertiga" in meta["brand_catalogue"]["Maruti Suzuki"]["models"]
assert "Sonet" in meta["brand_catalogue"]["Kia"]["models"]

sample = pd.DataFrame([{
    "kilometres": 40000,
    "vehicle_age": 4,
    "brand_tier": meta["brand_catalogue"]["Maruti Suzuki"]["tier"],
    "car_model": "Ertiga",
    "service_type": "Regular / General Service"
}])
prediction = float(model.predict(sample)[0])
assert prediction > 0
print(f"All checks passed. Sample estimate: ₹{prediction:,.0f}")
