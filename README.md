# Customer Churn Prediction Model

A machine learning project that predicts customer churn for a telecom company using logistic regression and random forest classifiers.

## Overview

This project analyzes customer data from the Telco Customer Churn dataset to identify customers likely to churn (leave the service) and builds predictive models to help with customer retention strategies. It now includes a full Streamlit dashboard for interactive scoring and model exploration.

## Dataset

- **File**: `WA_Fn-UseC_-Telco-Customer-Churn.csv`
- **Records**: 7,043 customer records
- **Features**: Customer demographics, service information, and account details
- **Target**: Churn (Yes/No)

## Features Used

The model uses the following features for prediction:
- `tenure` - Number of months customer has been with the company
- `MonthlyCharges` - Monthly billing amount
- `TotalCharges` - Total amount billed to customer
- `Contract` - Contract type (Month-to-month, One year, Two year)
- `InternetService` - Type of internet service (DSL, Fiber optic, No)
- `PaymentMethod` - How customer pays the bill
- `SeniorCitizen` - Whether customer is a senior citizen

## Models

The project implements and compares two models:
1. **Logistic Regression** - Baseline model for classification
2. **Random Forest Classifier** - Ensemble method for improved accuracy

## Performance Metrics

- Accuracy
- Precision
- Recall
- F1-Score
- Confusion Matrix

## Requirements

See `requirements.txt` for all dependencies. Main packages:
- pandas
- numpy
- scikit-learn

## Usage

```bash
python churn_prediction.py
```

To launch the Streamlit app locally:

```bash
streamlit run app.py
```

The script will:
1. Load and preprocess the customer data
2. Encode categorical variables
3. Scale features using StandardScaler
4. Split data into training and testing sets
5. Train both models
6. Evaluate and compare performance

The Streamlit app provides:
1. A customer profile form for churn prediction
2. Side-by-side model metrics and confusion matrices
3. Dataset preview and target distribution
4. A random forest feature-importance view

## Data Preprocessing

- Removes `customerID` column (not needed for prediction)
- Converts `TotalCharges` to numeric format
- Handles missing values by dropping NaN rows
- Encodes categorical variables using one-hot encoding
- Scales numerical features using StandardScaler

## Author

Anirudh Ganesh

## License

MIT

## Deploy on Streamlit Cloud

You can deploy this app on [share.streamlit.io](https://share.streamlit.io) using the following steps:

1. Push this project to a GitHub repository.
2. Make sure `app.py`, `churn_model.py`, `requirements.txt`, and the CSV file are committed.
3. Sign in to Streamlit Community Cloud with your GitHub account.
4. Click **New app** and select the repository, branch, and `app.py` as the main file.
5. Deploy the app and wait for Streamlit to install dependencies from `requirements.txt`.

If deployment fails, the first things to check are:
1. The CSV file path is still relative to the project root.
2. `requirements.txt` includes `streamlit`.
3. The repository contains the same file structure as the local project.
