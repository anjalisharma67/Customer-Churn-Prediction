import streamlit as st
import pandas as pd
import joblib
import os
import shap
import numpy as np

# Page configuration
st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="wide"
)

# Load trained model
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "models", "best_churn_model.pkl")
DATA_PATH = os.path.join(
    BASE_DIR,
    "data",
    "raw",
    "WA_Fn-UseC_-Telco-Customer-Churn.csv"
)

@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)

df = load_data()
@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

model = load_model()
@st.cache_resource
def load_shap_explainer():
    return shap.TreeExplainer(model.named_steps["classifier"])


explainer = load_shap_explainer()
# Application title
st.title("📊 Customer Churn Prediction System")

st.write(
    "An AI-powered application to predict customer churn "
    "and help businesses improve customer retention."
)

st.divider()

# Sidebar
st.sidebar.title("Navigation")
page = st.sidebar.radio(
    "Select a page",
    ["Home", "Predict Churn", "Model Performance", "Explainable AI (SHAP)", "About"]
)


if page == "Home":
    st.title("Customer Churn Analytics Dashboard")
    st.write("Explore customer behaviour and churn patterns.")

    total_customers = len(df)
    churned = (df["Churn"] == "Yes").sum()
    retained = (df["Churn"] == "No").sum()
    churn_rate = (churned / total_customers) * 100
    avg_monthly = df["MonthlyCharges"].mean()

    # KPI cards
    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Customers", f"{total_customers:,}")
    col2.metric("Churned Customers", f"{churned:,}")
    col3.metric("Retention Rate", f"{100-churn_rate:.2f}%")
    col4.metric("Average Monthly Bill", f"${avg_monthly:.2f}")

    st.divider()

    # Churn distribution
    st.subheader("Customer Churn Distribution")

    churn_counts = df["Churn"].value_counts()

    col1, col2 = st.columns(2)

    with col1:
        st.bar_chart(churn_counts)

    with col2:
        st.write("### Customer Summary")
        st.write(f"Customers retained: {retained:,}")
        st.write(f"Customers churned: {churned:,}")
        st.write(f"Overall churn rate: {churn_rate:.2f}%")

    st.divider()

    # Contract analysis
    st.subheader("Churn Rate by Contract Type")

    contract_churn = pd.crosstab(
        df["Contract"],
        df["Churn"],
        normalize="index"
    ) * 100

    st.bar_chart(contract_churn)

    st.divider()

    # Tenure analysis
    st.subheader("Average Tenure Analysis")

    tenure_data = df.groupby("Churn")["tenure"].mean()

    col1, col2 = st.columns(2)

    with col1:
        st.bar_chart(tenure_data)

    with col2:
        st.write("### Key Insights")

        st.write(
            f"- Average tenure of retained customers: "
            f"{tenure_data['No']:.2f} months"
        )

        st.write(
            f"- Average tenure of churned customers: "
            f"{tenure_data['Yes']:.2f} months"
        )

        st.write(
            "- Month-to-month contracts have the highest churn rate."
        )


elif page == "Predict Churn":
    st.header("Customer Churn Prediction")
    st.write("Enter customer details to predict the possibility of churn.")

    with st.form("customer_form"):

        st.subheader("Personal Information")

        col1, col2 = st.columns(2)

        with col1:
            gender = st.selectbox("Gender", ["Male", "Female"])
            senior = st.selectbox("Senior Citizen", [0, 1])
            partner = st.selectbox("Partner", ["Yes", "No"])
            dependents = st.selectbox("Dependents", ["Yes", "No"])

        with col2:
            tenure = st.number_input("Tenure (Months)", 0, 72, 12)
            phone = st.selectbox("Phone Service", ["Yes", "No"])
            multiple_lines = st.selectbox(
                "Multiple Lines", ["Yes", "No", "No phone service"]
            )

        st.subheader("Internet Services")

        col3, col4 = st.columns(2)

        with col3:
            internet = st.selectbox(
                "Internet Service", ["DSL", "Fiber optic", "No"]
            )
            online_security = st.selectbox(
                "Online Security", ["Yes", "No", "No internet service"]
            )
            online_backup = st.selectbox(
                "Online Backup", ["Yes", "No", "No internet service"]
            )
            device_protection = st.selectbox(
                "Device Protection", ["Yes", "No", "No internet service"]
            )

        with col4:
            tech_support = st.selectbox(
                "Tech Support", ["Yes", "No", "No internet service"]
            )
            streaming_tv = st.selectbox(
                "Streaming TV", ["Yes", "No", "No internet service"]
            )
            streaming_movies = st.selectbox(
                "Streaming Movies", ["Yes", "No", "No internet service"]
            )

        st.subheader("Billing Information")

        col5, col6 = st.columns(2)

        with col5:
            contract = st.selectbox(
                "Contract",
                ["Month-to-month", "One year", "Two year"]
            )
            paperless = st.selectbox("Paperless Billing", ["Yes", "No"])

        with col6:
            payment = st.selectbox(
                "Payment Method",
                [
                    "Electronic check",
                    "Mailed check",
                    "Bank transfer (automatic)",
                    "Credit card (automatic)"
                ]
            )
            monthly_charges = st.number_input(
                "Monthly Charges ($)", min_value=0.0, value=70.0
            )

        total_charges = st.number_input(
            "Total Charges ($)", min_value=0.0, value=840.0
        )

        submitted = st.form_submit_button("Predict Customer Churn")

    if submitted:

        customer = pd.DataFrame([{
            "gender": gender,
            "SeniorCitizen": senior,
            "Partner": partner,
            "Dependents": dependents,
            "tenure": tenure,
            "PhoneService": phone,
            "MultipleLines": multiple_lines,
            "InternetService": internet,
            "OnlineSecurity": online_security,
            "OnlineBackup": online_backup,
            "DeviceProtection": device_protection,
            "TechSupport": tech_support,
            "StreamingTV": streaming_tv,
            "StreamingMovies": streaming_movies,
            "Contract": contract,
            "PaperlessBilling": paperless,
            "PaymentMethod": payment,
            "MonthlyCharges": monthly_charges,
            "TotalCharges": total_charges
        }])

        probability = model.predict_proba(customer)[0][1]
        prediction = model.predict(customer)[0]

        
        st.divider()
        st.subheader("Prediction Result")

        risk_percentage = probability * 100

        col1, col2 = st.columns(2)

        with col1:
            st.metric("Churn Probability", f"{risk_percentage:.2f}%")

        with col2:
            if risk_percentage < 30:
                risk_level = "Low Risk"
                st.success("🟢 Low Risk")
            elif risk_percentage < 70:
                risk_level = "Medium Risk"
                st.warning("🟡 Medium Risk")
            else:
                risk_level = "High Risk"
                st.error("🔴 High Risk")

        st.write("### Churn Probability Indicator")
        st.progress(float(probability))

        if prediction == 1:
            st.error("⚠️ The model predicts that this customer may churn.")
        else:
            st.success("✅ The model predicts that this customer may stay.")

        st.write("### Recommended Retention Actions")

        if risk_level == "High Risk":
            st.write("- Contact the customer with a personalized retention offer.")
            st.write("- Review pricing and available discounts.")
            st.write("- Offer a suitable long-term contract.")
            st.write("- Arrange proactive customer support.")

        elif risk_level == "Medium Risk":
            st.write("- Send personalized engagement messages.")
            st.write("- Check customer satisfaction.")
            st.write("- Highlight benefits of long-term plans.")

        else:
            st.write("- Continue regular customer engagement.")
            st.write("- Maintain service quality.")
            st.write("- Offer loyalty rewards when appropriate.")

        st.caption(
            "Risk categories are illustrative thresholds based on predicted probability. "
            "Retention actions are general recommendations, not model-generated explanations."
        )

        # Generate downloadable prediction report
        import datetime

        report = customer.copy()

        report["Churn_Probability"] = round(probability * 100, 2)
        report["Predicted_Churn"] = "Yes" if prediction == 1 else "No"
        report["Risk_Level"] = risk_level
        report["Prediction_Date"] = datetime.datetime.now().strftime(
            "%Y-%m-%d %H:%M:%S"
        )

        csv_report = report.to_csv(index=False).encode("utf-8")

        st.divider()
        st.subheader("Download Prediction Report")

        st.download_button(
            label="📥 Download Customer Report",
            data=csv_report,
            file_name="customer_churn_prediction.csv",
            mime="text/csv",
            on_click="ignore"
        )

elif page == "Model Performance":

    st.title("Model Performance Evaluation")
    st.write("Comparison of four machine learning algorithms.")

    comparison_path = os.path.join(
        BASE_DIR, "reports", "model_comparison.csv"
    )

    results = pd.read_csv(comparison_path)

    st.subheader("Algorithm Comparison")

    st.dataframe(
        results.style.format({
            "Accuracy": "{:.2%}",
            "Precision": "{:.2%}",
            "Recall": "{:.2%}",
            "F1 Score": "{:.2%}",
            "ROC-AUC": "{:.2%}"
        }),
        use_container_width=True
    )

    st.divider()

    st.subheader("ROC-AUC Comparison")

    roc_data = results.set_index("Model")[["ROC-AUC"]]
    st.bar_chart(roc_data)

    st.subheader("F1 Score Comparison")

    f1_data = results.set_index("Model")[["F1 Score"]]
    st.bar_chart(f1_data)

    st.subheader("Accuracy Comparison")

    accuracy_data = results.set_index("Model")[["Accuracy"]]
    st.bar_chart(accuracy_data)

    st.divider()

    st.subheader("Selected Model")

    best_model = results.sort_values(
        by="ROC-AUC", ascending=False
    ).iloc[0]

    st.success(f"Selected Algorithm: {best_model['Model']}")

    st.write(
        f"ROC-AUC Score: {best_model['ROC-AUC']:.4f}"
    )

    st.write(
        f"F1 Score: {best_model['F1 Score']:.4f}"
    )

    st.caption(
        "The selected model is based on the highest ROC-AUC score."
    )
    
elif page == "Explainable AI (SHAP)":
    
    st.title("Explainable AI - SHAP")
    st.write(
        "Understand which customer attributes influence "
        "the model's churn predictions."
    )

    st.divider()

    st.subheader("Global Feature Importance")

    st.write(
        "This analysis identifies the features that have the "
        "greatest overall influence on the model's predictions."
    )

    # Prepare customer data
    explain_df = df.copy()

    explain_df["TotalCharges"] = pd.to_numeric(
        explain_df["TotalCharges"].astype(str).str.strip(),
        errors="coerce"
    ).fillna(0)

    X = explain_df.drop(columns=["customerID", "Churn"])

    # Select a representative sample
    sample = X.sample(
        n=min(100, len(X)),
        random_state=42
    )

    # Apply the trained preprocessing pipeline
    preprocessor = model.named_steps["preprocessor"]

    X_transformed = preprocessor.transform(sample)

    if hasattr(X_transformed, "toarray"):
        X_transformed = X_transformed.toarray()

    feature_names = preprocessor.get_feature_names_out()

    X_transformed = pd.DataFrame(
        X_transformed,
        columns=feature_names
    )

    # Generate SHAP values
    shap_values = explainer.shap_values(X_transformed)

    shap_values = np.asarray(shap_values)

    # Calculate average absolute SHAP importance
    importance = np.abs(shap_values).mean(axis=0)

    importance_df = pd.DataFrame({
        "Feature": feature_names,
        "Importance": importance
    })

    importance_df = importance_df.sort_values(
        by="Importance",
        ascending=False
    ).head(15)

    st.write("### Top 15 Influential Features")

    st.bar_chart(
        importance_df.set_index("Feature")
    )

    st.caption(
        "Higher SHAP importance indicates a greater average "
        "influence on the model's predictions. It does not "
        "indicate whether a feature increases or decreases churn."
    )
    st.divider()

    st.subheader("Individual Customer Explanation")

    customer_index = st.selectbox(
        "Select a customer",
        options=list(range(len(X))),
        format_func=lambda i: f"Customer {i + 1}"
    )

    selected_customer = X.iloc[[customer_index]]

    # Transform selected customer
    customer_transformed = preprocessor.transform(selected_customer)

    if hasattr(customer_transformed, "toarray"):
        customer_transformed = customer_transformed.toarray()

    customer_transformed = pd.DataFrame(
        customer_transformed,
        columns=feature_names
    )

    # Calculate individual SHAP values
    individual_shap = np.asarray(
        explainer.shap_values(customer_transformed)
    ).reshape(-1)

    individual_importance = pd.DataFrame({
        "Feature": feature_names,
        "SHAP Value": individual_shap
    })

    individual_importance["Impact"] = np.where(
        individual_importance["SHAP Value"] > 0,
        "Increases churn prediction",
        "Decreases churn prediction"
    )

    individual_importance["Absolute Impact"] = (
        individual_importance["SHAP Value"].abs()
    )

    individual_importance = individual_importance.sort_values(
        by="Absolute Impact",
        ascending=False
    ).head(10)

    st.write("### Top 10 Factors Affecting This Customer")

    st.dataframe(
        individual_importance[
            ["Feature", "SHAP Value", "Impact"]
        ],
        use_container_width=True
    )

    st.caption(
        "Positive SHAP values push the model output towards churn; "
        "negative values push it away from churn. These values explain "
        "the model output, not a guaranteed real-world cause."
    )
    
elif page == "About":
    st.header("About the Project")
    st.write(
        "This project uses machine learning algorithms "
        "to predict customer churn."
    )

    st.write("Algorithms evaluated:")
    st.write("- Logistic Regression")
    st.write("- Decision Tree")
    st.write("- Random Forest")
    st.write("- XGBoost")

    st.write("Selected algorithm: XGBoost")
