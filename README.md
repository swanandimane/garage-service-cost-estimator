# Case Study 131 — Garage Service Cost Estimator (Enhanced Version)

## Overview
This project predicts an approximate car service bill in INR using:
- Car brand tier
- Specific car model
- Service type
- Kilometres driven
- Vehicle age

It uses Supervised Learning (Regression), a Scikit-Learn Pipeline, OneHotEncoder and Linear Regression, with a Streamlit user interface.

## What has been expanded
- Brand dropdown with dependent car-model dropdown.
- 11 brands and 60+ model choices.
- 14 service categories.
- Model-aware training dataset and prediction pipeline.
- Cost-by-service bar chart.
- Model information, MAE explanation and limitations.

## Project structure
- `app.py` — Streamlit application
- `data/garage_service_jobs_raw.csv` — raw synthetic job cards including duplicate and invalid odometer examples
- `data/garage_service_jobs.csv` — cleaned dataset
- `models/garage_cost_pipeline.joblib` — trained ML pipeline
- `models/metadata.json` — app catalogue and evaluation details
- `models/model_coefficients.csv` — coefficient table for cost-driver discussion
- `notebooks/Case_Study_131_Garage_Service_Cost_Estimator.ipynb` — data cleaning, training, evaluation and coefficient inspection
- `short_report.md` — short project report
- `test_model.py` — basic prediction and catalogue checks
- `requirements.txt` — Python dependencies

## Run locally in VS Code (macOS)
1. Extract the ZIP and open the `garage_service_cost_estimator_v2` folder in VS Code.
2. Open Terminal → New Terminal.
3. Create and activate a virtual environment:
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```
4. Install libraries:
   ```bash
   python -m pip install -r requirements.txt
   ```
5. Run the app:
   ```bash
   python -m streamlit run app.py
   ```
6. Open the local URL shown in the terminal (usually `http://localhost:8501`).

## Run locally in VS Code (Windows)
```powershell
py -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

## Run the notebook
From the project root:
```bash
python -m jupyter notebook
```
Open the notebook in the `notebooks` folder.

## Run the test
```bash
python test_model.py
```

## Dataset and evaluation
- The generated dataset contains 550 original synthetic job cards.
- The raw CSV contains extra duplicate rows and invalid negative odometer readings for cleaning practice.
- The cleaning process removes duplicates by job card ID and invalid odometer readings, leaving 550 rows.
- The data is split into training and test sets using an 80:20 split.
- Test MAE on this synthetic dataset: ₹671.61.

## Important academic note
All job-card records and bill values are fictional. Brand/model availability is a curated illustrative list, not a complete or guaranteed current market catalogue. The service estimates are not real garage quotations. The project does not include unexpected repairs.
