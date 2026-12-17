# Short Report — Garage Service Cost Estimator (Case Study 131)

## Objective
The project estimates an approximate vehicle service bill in INR using kilometres driven, vehicle age, brand tier, car model and service type.

## Dataset and cleaning
A synthetic dataset of 550 original job cards was generated. The raw CSV also contains duplicate job cards and invalid negative odometer readings for demonstration. Pandas removes duplicate job-card IDs and invalid odometer readings. The cleaned dataset contains 550 records.

## Model
A Scikit-Learn Pipeline applies OneHotEncoder to brand tier, car model and service type, and passes kilometres and vehicle age through as numerical inputs. Linear Regression is trained using an 80:20 train-test split.

## Evaluation
The test Mean Absolute Error (MAE) is ₹671.61. This is the average absolute difference between predicted and actual bills on the held-out synthetic test records. It should not be interpreted as a real-world accuracy guarantee.

## Cost drivers
The model uses service type, brand tier and car model as categorical cost drivers, along with kilometres and vehicle age. The coefficient table is provided in `models/model_coefficients.csv`. Categorical coefficients are relative to encoder reference categories and should be interpreted comparatively.

## Application
The Streamlit application provides a brand dropdown, a dependent car-model dropdown, a service dropdown with 14 options, odometer and vehicle-age inputs, a predicted estimate, and a bar chart of average bill by service type.

## Limitations
The data is fictional. The application cannot inspect a vehicle or account for hidden faults, exact garage labour rates, part availability, taxes or unexpected repairs. The result is an educational estimate only.
