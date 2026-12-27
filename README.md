# Customer Churn Prediction & Analytics

## Project Overview

Customer Churn Prediction is a machine learning project that identifies customers who are likely to discontinue a company's services.

The project uses the IBM Telco Customer Churn dataset and compares multiple machine learning algorithms to identify the best-performing model.

An interactive Streamlit dashboard allows users to explore customer churn patterns, predict churn probability, classify customer risk, and view retention recommendations.

## Features

- Customer data analysis and exploratory data analysis (EDA).
- Data preprocessing and feature engineering.
- Machine learning model training and comparison.
- Customer churn prediction using XGBoost.
- Interactive Streamlit analytics dashboard.
- Customer risk classification: Low, Medium, and High.
- Retention recommendations.
- Downloadable customer prediction reports.
- Model performance visualization.

## Machine Learning Algorithms

The following algorithms were evaluated:

1. Logistic Regression
2. Decision Tree
3. Random Forest
4. XGBoost

**Selected Model: XGBoost**

XGBoost was selected based on its ROC-AUC and F1 score.

## Model Performance

| Algorithm | Accuracy | Precision | Recall | F1 Score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| XGBoost | 75.51% | 52.60% | 78.34% | 62.94% | 84.32% |
| Logistic Regression | 73.81% | 50.43% | 78.34% | 61.36% | 84.16% |
| Random Forest | 76.08% | 53.50% | 75.67% | 62.68% | 83.80% |
| Decision Tree | 73.95% | 50.60% | 78.88% | 61.65% | 82.82% |

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- XGBoost
- Streamlit
- Joblib
- Git and GitHub

## Project Structure

```text
Customer-Churn-Prediction/
│
├── app/
│   └── app.py
│
├── data/
│   └── raw/
│       └── WA_Fn-UseC_-Telco-Customer-Churn.csv
│
├── models/
│   ├── best_churn_model.pkl
│   └── churn_model.pkl
│
├── reports/
│   ├── figures/
│   └── model_comparison.csv
│
├── src/
│   ├── inspect_data.py
│   ├── data_quality.py
│   ├── eda.py
│   ├── train_model.py
│   └── model_comparison.py
│
├── .gitignore
├── requirements.txt
└── README.md
```

## Installation and Execution

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd Customer-Churn-Prediction
```

### 2. Create a virtual environment

```bash
py -m venv venv
```

### 3. Activate the environment

Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

### 4. Install dependencies

```bash
py -m pip install -r requirements.txt
```

### 5. Run the Streamlit application

```bash
py -m streamlit run app/app.py
```

## Dataset

The project uses the IBM Telco Customer Churn dataset, containing 7,043 customer records and 21 columns.

The target variable is `Churn`, which indicates whether a customer discontinued the service.

## Future Improvements

- Deploy the application to a cloud platform.
- Add batch customer churn prediction.
- Improve model performance through hyperparameter tuning.
- Add explainable AI using SHAP.
- Develop customer retention strategies using business insights.

## Author

Machine Learning Project | Customer Churn Prediction & Analytics