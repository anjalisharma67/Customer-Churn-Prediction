
import pandas as pd
import joblib
import shap
import numpy as np

# Load trained pipeline
model = joblib.load("models/best_churn_model.pkl")

# Load dataset
df = pd.read_csv(
    "data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv"
)

# Prepare dataset
df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"].str.strip(),
    errors="coerce"
).fillna(0)

X = df.drop(columns=["customerID", "Churn"])

# Select 100 customer records
sample = X.sample(n=100, random_state=42)

# Apply saved preprocessing
preprocessor = model.named_steps["preprocessor"]
classifier = model.named_steps["classifier"]

X_transformed = preprocessor.transform(sample)

# Convert sparse matrix to dense if required
if hasattr(X_transformed, "toarray"):
    X_transformed = X_transformed.toarray()

# Get transformed feature names
feature_names = preprocessor.get_feature_names_out()

X_transformed = pd.DataFrame(
    X_transformed,
    columns=feature_names
)

# Create SHAP explainer
explainer = shap.TreeExplainer(classifier)

shap_values = explainer.shap_values(X_transformed)

print("SHAP VERSION:", shap.__version__)
print("Transformed data shape:", X_transformed.shape)
print("Feature names:", len(feature_names))
print("SHAP values shape:", np.asarray(shap_values).shape)

print("\nSHAP explanation generated successfully!")
