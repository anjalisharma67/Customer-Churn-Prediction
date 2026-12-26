
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Load dataset
df = pd.read_csv(
    "data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv"
)

# Clean TotalCharges
df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"].str.strip(),
    errors="coerce"
)

# Create output folder
os.makedirs("reports/figures", exist_ok=True)

sns.set_theme(style="whitegrid")

# 1. Churn Distribution
plt.figure(figsize=(7, 5))
sns.countplot(data=df, x="Churn")
plt.title("Customer Churn Distribution")
plt.xlabel("Churn")
plt.ylabel("Number of Customers")
plt.savefig("reports/figures/churn_distribution.png")
plt.show()

# 2. Contract vs Churn
plt.figure(figsize=(8, 5))
sns.countplot(data=df, x="Contract", hue="Churn")
plt.title("Customer Churn by Contract Type")
plt.xlabel("Contract Type")
plt.ylabel("Number of Customers")
plt.savefig("reports/figures/contract_vs_churn.png")
plt.show()

# 3. Tenure vs Churn
plt.figure(figsize=(8, 5))
sns.histplot(
    data=df,
    x="tenure",
    hue="Churn",
    bins=30,
    multiple="stack"
)
plt.title("Customer Churn by Tenure")
plt.xlabel("Tenure (Months)")
plt.ylabel("Number of Customers")
plt.savefig("reports/figures/tenure_vs_churn.png")
plt.show()

# 4. Monthly Charges vs Churn
plt.figure(figsize=(8, 5))
sns.boxplot(data=df, x="Churn", y="MonthlyCharges")
plt.title("Monthly Charges vs Customer Churn")
plt.xlabel("Churn")
plt.ylabel("Monthly Charges")
plt.savefig("reports/figures/monthly_charges_vs_churn.png")
plt.show()

# Additional numerical analysis
print("\n========== CHURN RATE BY CONTRACT ==========")

contract_analysis = pd.crosstab(
    df["Contract"],
    df["Churn"],
    normalize="index"
) * 100

print(contract_analysis.round(2))

print("\n========== AVERAGE TENURE BY CHURN ==========")
print(df.groupby("Churn")["tenure"].mean().round(2))

print("\n========== AVERAGE MONTHLY CHARGES BY CHURN ==========")
print(df.groupby("Churn")["MonthlyCharges"].mean().round(2))

print("\nEDA completed successfully!")
print("Visualizations saved inside reports/figures/")
