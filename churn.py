from pathlib import Path

import pandas as pd
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


# Page setup
st.set_page_config(
    page_title="Customer Churn",
    page_icon="📊",
    layout="wide",
)

# Colors and layout
st.markdown("""
<style>
.stApp,
[data-testid="stAppViewContainer"] {
    background: #F3F6FB !important;
    color: #1F2937 !important;
}

[data-testid="stHeader"] {
    background: transparent !important;
}

[data-testid="stSidebar"] {
    background: #E5ECF5 !important;
}

[data-testid="stSidebar"] * {
    color: #1F2937 !important;
}

[data-testid="stMarkdownContainer"],
[data-testid="stMarkdownContainer"] p,
[data-testid="stMarkdownContainer"] li,
[data-testid="stSubheader"],
label,
[data-testid="stCaptionContainer"] {
    color: #1F2937 !important;
}

.block-container {
    max-width: 1200px;
    padding-top: 2rem;
}

.hero {
    padding: 1.5rem 2rem;
    border-radius: 18px;
    color: #FFFFFF !important;
    background: linear-gradient(110deg, #16324F, #2563EB);
    margin-bottom: 1.5rem;
}

.hero h1,
.hero p {
    color: #FFFFFF !important;
}

div[data-testid="stMetric"] {
    background: #FFFFFF !important;
    color: #1F2937 !important;
    border: 1px solid #D8E1ED;
    padding: 16px;
    border-radius: 14px;
}

[data-testid="stMetricLabel"],
[data-testid="stMetricValue"] {
    color: #1F2937 !important;
}

input,
textarea,
[data-baseweb="select"] > div {
    background: #FFFFFF !important;
    color: #1F2937 !important;
}

[role="listbox"],
[role="option"] {
    background: #FFFFFF !important;
    color: #1F2937 !important;
}

/* Clear, high-contrast buttons */
.stButton > button,
[data-testid="stFormSubmitButton"] button,
[data-testid="stDownloadButton"] button {
    background-color: #123B63 !important;
    color: #FFFFFF !important;
    border: 2px solid #0B2C4A !important;
    border-radius: 12px !important;
    min-height: 48px;
    padding: 0.65rem 1.2rem;
    font-size: 16px !important;
    font-weight: 700 !important;
    box-shadow: 0 4px 10px rgba(11, 44, 74, 0.22);
}

.stButton > button *,
[data-testid="stFormSubmitButton"] button *,
[data-testid="stDownloadButton"] button * {
    color: #FFFFFF !important;
}

.stButton > button:hover,
[data-testid="stFormSubmitButton"] button:hover,
[data-testid="stDownloadButton"] button:hover {
    background-color: #087E8B !important;
    border-color: #065F68 !important;
    color: #FFFFFF !important;
}

.stButton > button:focus,
[data-testid="stFormSubmitButton"] button:focus,
[data-testid="stDownloadButton"] button:focus {
    outline: 3px solid #F4B942 !important;
    outline-offset: 2px;
}

[data-testid="stDataFrame"] {
    background: #FFFFFF !important;
    border-radius: 10px;
}
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="hero">
    <h1>Customer Churn Dashboard</h1>
    <p>Explore the data, review the model, and estimate churn risk.</p>
</div>
""", unsafe_allow_html=True)


# Load the CSV from the same folder as this Python file
csv_path = Path(__file__).parent / "customer_churn_1000.csv"


@st.cache_data
def load_data(path):
    df = pd.read_csv(path)

    required = [
        "tenure",
        "MonthlyCharges",
        "Contract",
        "InternetService",
        "Churn",
    ]

    missing = [column for column in required if column not in df.columns]
    if missing:
        raise ValueError(f"CSV is missing columns: {', '.join(missing)}")

    df = df.dropna(subset=required).copy()
    df["Churn"] = df["Churn"].astype(str).str.strip()
    return df


try:
    data = load_data(str(csv_path))
except FileNotFoundError:
    st.error(
        "Dataset not found. Put customer_churn_1000.csv "
        "in the same folder as this Python file."
    )
    st.stop()
except ValueError as error:
    st.error(str(error))
    st.stop()

if not {"Yes", "No"}.issubset(set(data["Churn"].unique())):
    st.error("The Churn column must contain both 'Yes' and 'No' values.")
    st.stop()


# Train and evaluate the model
features = ["tenure", "MonthlyCharges", "Contract", "InternetService"]
X = data[features]
y = data["Churn"]


@st.cache_resource
def train_model(X, y):
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    preprocessing = ColumnTransformer([
        (
            "categories",
            OneHotEncoder(handle_unknown="ignore"),
            ["Contract", "InternetService"],
        ),
        (
            "numbers",
            "passthrough",
            ["tenure", "MonthlyCharges"],
        ),
    ])

    model = Pipeline([
        ("preprocessing", preprocessing),
        (
            "classifier",
            RandomForestClassifier(
                n_estimators=150,
                random_state=42,
                class_weight="balanced",
            ),
        ),
    ])

    model.fit(X_train, y_train)
    test_predictions = model.predict(X_test)

    scores = {
        "accuracy": accuracy_score(y_test, test_predictions),
        "precision": precision_score(
            y_test,
            test_predictions,
            pos_label="Yes",
            zero_division=0,
        ),
        "recall": recall_score(
            y_test,
            test_predictions,
            pos_label="Yes",
            zero_division=0,
        ),
    }

    matrix = confusion_matrix(
        y_test,
        test_predictions,
        labels=["No", "Yes"],
    )

    feature_names = model.named_steps[
        "preprocessing"
    ].get_feature_names_out()

    importances = model.named_steps[
        "classifier"
    ].feature_importances_

    importance_df = pd.DataFrame({
        "Feature": feature_names,
        "Importance": importances,
    }).sort_values("Importance", ascending=False)

    return model, scores, matrix, importance_df


model, scores, matrix, importance_df = train_model(X, y)


# Sidebar navigation
page = st.sidebar.radio(
    "Project pages",
    [
        "Dashboard",
        "Data explanation",
        "Enter customer details",
    ],
)
st.sidebar.caption("Customer churn prediction project")


def show_model_results():
    st.subheader("Model scores")
    st.caption("Scores use a portion of the data held aside during training.")

    col1, col2, col3 = st.columns(3)
    col1.metric("Accuracy", f"{scores['accuracy']:.1%}")
    col2.metric("Precision for churn", f"{scores['precision']:.1%}")
    col3.metric("Recall for churn", f"{scores['recall']:.1%}")

    left, right = st.columns(2)

    with left:
        st.subheader("Confusion matrix")
        st.caption("Rows show actual results. Columns show model predictions.")

        confusion_df = pd.DataFrame(
            matrix,
            index=["Actual: No churn", "Actual: Churn"],
            columns=["Predicted: No churn", "Predicted: Churn"],
        )
        st.dataframe(confusion_df, use_container_width=True)

    with right:
        st.subheader("Feature importance")
        st.caption("Shows which inputs the model relied on most.")
        chart_data = importance_df.head(10).set_index("Feature")
        st.bar_chart(chart_data["Importance"])


# Dashboard page
if page == "Dashboard":
    st.subheader("Project dashboard")

    total_customers = len(data)
    churned_customers = int((data["Churn"] == "Yes").sum())
    churn_rate = churned_customers / total_customers

    col1, col2, col3 = st.columns(3)
    col1.metric("Customers in dataset", f"{total_customers:,}")
    col2.metric("Customers marked churned", f"{churned_customers:,}")
    col3.metric("Churn rate", f"{churn_rate:.1%}")

    left, right = st.columns(2)

    with left:
        st.subheader("Churn counts")
        st.bar_chart(data["Churn"].value_counts())

    with right:
        st.subheader("Customer data preview")
        st.dataframe(
            data[features + ["Churn"]].head(10),
            use_container_width=True,
        )

    show_model_results()

    st.info(
        "This is a learning project. A model estimate does not guarantee "
        "that a customer will stay or leave."
    )


# Data explanation page
elif page == "Data explanation":
    st.subheader("What the dataset contains")
    st.write(
        "Each row represents a customer. The model uses four customer details "
        "to estimate the Churn label."
    )

    explanation = pd.DataFrame([
        {
            "Column": "tenure",
            "Meaning": "How many months the customer has stayed with the company.",
            "Used by model": "Yes",
        },
        {
            "Column": "MonthlyCharges",
            "Meaning": "The customer's monthly service charge.",
            "Used by model": "Yes",
        },
        {
            "Column": "Contract",
            "Meaning": "The customer's contract type.",
            "Used by model": "Yes",
        },
        {
            "Column": "InternetService",
            "Meaning": "The customer's internet service type.",
            "Used by model": "Yes",
        },
        {
            "Column": "Churn",
            "Meaning": "Whether the customer left: Yes or No.",
            "Used by model": "Prediction target",
        },
    ])

    st.dataframe(explanation, hide_index=True, use_container_width=True)

    st.subheader("Data quality")
    quality = pd.DataFrame({
        "Column": features + ["Churn"],
        "Missing values": [
            int(data[column].isna().sum())
            for column in features + ["Churn"]
        ],
    })
    st.dataframe(quality, hide_index=True, use_container_width=True)

    st.subheader("Sample customer records")
    st.dataframe(
        data[features + ["Churn"]].head(15),
        use_container_width=True,
    )

    st.caption(
        "The dataset includes a customerID column, but this model does not use it."
    )


# Customer prediction page
else:
    st.subheader("Estimate churn for a customer")
    st.write("Enter the customer details, then click the prediction button.")

    with st.form("customer_form"):
        col1, col2 = st.columns(2)

        with col1:
            tenure = st.number_input(
                "Months with the company",
                min_value=0,
                max_value=100,
                value=12,
            )

            monthly_charges = st.number_input(
                "Monthly charges",
                min_value=0.0,
                max_value=float(data["MonthlyCharges"].max()),
                value=float(data["MonthlyCharges"].median()),
                step=1.0,
            )

        with col2:
            contract = st.selectbox(
                "Contract type",
                sorted(data["Contract"].unique()),
            )

            internet = st.selectbox(
                "Internet service",
                sorted(data["InternetService"].unique()),
            )

        submitted = st.form_submit_button(
            "Estimate churn risk",
            use_container_width=True,
        )

    if submitted:
        customer = pd.DataFrame([{
            "tenure": tenure,
            "MonthlyCharges": monthly_charges,
            "Contract": contract,
            "InternetService": internet,
        }])

        churn_index = list(model.classes_).index("Yes")
        churn_probability = float(
            model.predict_proba(customer)[0][churn_index]
        )
        prediction = model.predict(customer)[0]

        st.subheader("Prediction")

        if churn_probability >= 0.60:
            st.error(f"Higher estimated churn risk: {churn_probability:.0%}")
        elif churn_probability >= 0.35:
            st.warning(f"Moderate estimated churn risk: {churn_probability:.0%}")
        else:
            st.success(f"Lower estimated churn risk: {churn_probability:.0%}")

        st.progress(churn_probability)
        st.caption("This is a model estimate, not a certainty.")

        st.subheader("Possible next steps")
        suggestions = []

        if contract == "Month-to-month":
            suggestions.append(
                "Review whether another contract option fits the customer."
            )
        if tenure < 6:
            suggestions.append(
                "Consider offering extra onboarding or customer support."
            )
        if monthly_charges >= data["MonthlyCharges"].median():
            suggestions.append(
                "Review the customer's plan and available pricing options."
            )

        if suggestions:
            for suggestion in suggestions:
                st.write(f"- {suggestion}")
        else:
            st.write("Review the customer's feedback and service experience.")

        result = pd.DataFrame([{
            "tenure": tenure,
            "MonthlyCharges": monthly_charges,
            "Contract": contract,
            "InternetService": internet,
            "PredictedChurn": prediction,
            "EstimatedChurnProbability": round(churn_probability, 4),
        }])

        st.download_button(
            "Download prediction as CSV",
            data=result.to_csv(index=False).encode("utf-8"),
            file_name="customer_churn_prediction.csv",
            mime="text/csv",
        )
