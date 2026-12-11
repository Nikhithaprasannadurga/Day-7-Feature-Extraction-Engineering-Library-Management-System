# Day 7 – Feature Engineering: Library Management System

## Objective
Create synthetic helper variables (ratios, date components and flags), then compare a baseline regression model with a model using engineered features to predict the number of loan renewals.

## Technologies
Python, Pandas, NumPy, scikit-learn, Matplotlib.

## Setup (Windows PowerShell)
```powershell
python -m venv .venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python main.py
python -m unittest discover -s tests -v
```

## Outputs
- `outputs/library_features_engineered.csv`
- `outputs/model_report.txt`
- `outputs/actual_vs_predicted.png`

## Features engineered
Borrow month, quarter, weekday, weekend flag, member experience ratio, book price per loan day, prior loans per year of age, and long-loan indicator.

## Important modelling note
The target is `renewals`. `return_date` and `actual_date_gap` are deliberately excluded from model predictors because they are only known after the loan is completed and could cause target leakage. The dataset is synthetic; a higher R-squared is not guaranteed. Compare held-out test R-squared and MAE rather than relying on training performance.
