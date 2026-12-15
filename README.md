# Customer Churn Prediction

## Business problem
A telecom company wants to identify customers with a high probability of churn so the retention team can prioritize outreach.

## What was done
- performed exploratory analysis of churn patterns;
- built a preprocessing pipeline for numeric and categorical features;
- compared Logistic Regression, Random Forest and Gradient Boosting;
- evaluated Accuracy, Precision, Recall, F1 and ROC-AUC;
- exported customer-level churn probabilities for downstream reporting;
- saved the best model with `joblib`.

## Best model on the generated dataset
**Logistic Regression** — ROC-AUC **0.663**, F1 **0.474**, Recall **0.615**.

## Tech stack
Python · Pandas · NumPy · Scikit-learn · Jupyter · Matplotlib

## Run
```bash
pip install -r requirements.txt
python src/train_model.py
```
Open `notebooks/churn_prediction.ipynb` for the full analysis.

## Data
Synthetic portfolio dataset generated with a fixed seed. No real personal information is included.
