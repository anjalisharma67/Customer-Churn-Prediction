
import pandas as pd

# Load dataset
df = pd.read_csv(
    "data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv"
)

print("========== TOTAL CHARGES ANALYSIS ==========")

# Check original data type
print("Original data type:", df["TotalCharges"].dtype)

# Remove leading and trailing spaces
df["TotalCharges"] = df["TotalCharges"].str.strip()

# Convert to numeric
df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"], errors="coerce"
)

# Check missing values after conversion
print("\nMissing TotalCharges values:")
print(df["TotalCharges"].isnull().sum())

# Display rows with missing TotalCharges
print("\nRows with missing TotalCharges:")
print(df[df["TotalCharges"].isnull()][
    ["customerID", "tenure", "MonthlyCharges", "TotalCharges"]
])

# Check numerical summary
print("\nTotalCharges statistical summary:")
print(df["TotalCharges"].describe())

print("\nData quality analysis completed!")
