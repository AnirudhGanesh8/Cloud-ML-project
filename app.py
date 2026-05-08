import pandas as pd
import streamlit as st

from churn_model import DATA_FILE, build_input_frame, map_prediction_label, predict_churn, train_models


st.set_page_config(
    page_title="Customer Churn Predictor",
    page_icon="📉",
    layout="wide",
    initial_sidebar_state="expanded",
)


st.markdown(
    """
    <style>
        .stApp {
            background:
                radial-gradient(circle at top left, rgba(59, 130, 246, 0.16), transparent 32%),
                radial-gradient(circle at top right, rgba(15, 23, 42, 0.10), transparent 24%),
                linear-gradient(180deg, #f8fafc 0%, #eef2ff 100%);
        }
        .block-container {
            padding-top: 2rem;
            padding-bottom: 2rem;
        }
        .hero {
            background: linear-gradient(135deg, rgba(15, 23, 42, 0.94), rgba(30, 41, 59, 0.92));
            color: white;
            padding: 2rem;
            border-radius: 24px;
            box-shadow: 0 24px 60px rgba(15, 23, 42, 0.18);
        }
        .hero h1 {
            margin-bottom: 0.35rem;
            font-size: 2.4rem;
        }
        .hero p {
            margin: 0;
            opacity: 0.9;
            font-size: 1rem;
            max-width: 60rem;
        }
        .metric-card {
            background: rgba(255, 255, 255, 0.82);
            border: 1px solid rgba(148, 163, 184, 0.25);
            border-radius: 18px;
            padding: 1rem 1.15rem;
            box-shadow: 0 12px 30px rgba(15, 23, 42, 0.08);
        }
        .section-title {
            font-size: 1.05rem;
            font-weight: 700;
            letter-spacing: 0.02em;
            margin: 0 0 0.75rem 0;
        }
        .prediction-yes {
            background: linear-gradient(135deg, #7f1d1d, #dc2626);
            color: white;
            padding: 1rem 1.2rem;
            border-radius: 18px;
            font-weight: 700;
            border: 1px solid rgba(255, 255, 255, 0.14);
        }
        .prediction-no {
            background: linear-gradient(135deg, #064e3b, #059669);
            color: white;
            padding: 1rem 1.2rem;
            border-radius: 18px;
            font-weight: 700;
            border: 1px solid rgba(255, 255, 255, 0.14);
        }
        .small-note {
            color: #475569;
            font-size: 0.92rem;
        }
        .stTabs [data-baseweb="tab-list"] {
            gap: 0.75rem;
        }
        .stTabs [data-baseweb="tab"] {
            border-radius: 999px;
            padding: 0.55rem 1rem;
            background: rgba(255, 255, 255, 0.75);
            border: 1px solid rgba(148, 163, 184, 0.25);
        }
        .stTabs [aria-selected="true"] {
            background: #0f172a !important;
            color: white !important;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner=True)
def load_bundle():
    return train_models()


@st.cache_data(show_spinner=False)
def load_preview_data() -> pd.DataFrame:
    bundle = load_bundle()
    return bundle.data.copy()


bundle = load_bundle()
data = load_preview_data()

st.markdown(
    """
    <div class="hero">
        <h1>Customer Churn Predictor</h1>
        <p>
            Explore telecom churn data, compare logistic regression with random forest,
            and score an individual customer profile in a polished Streamlit dashboard.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

st.write("")

col1, col2, col3, col4 = st.columns(4)
metrics_summary = bundle.metrics[bundle.best_model_name]
cards = [
    (col1, "Best model", bundle.best_model_name),
    (col2, "Accuracy", f"{metrics_summary['accuracy']:.3f}"),
    (col3, "F1 score", f"{metrics_summary['f1']:.3f}"),
    (col4, "Churn rate", f"{bundle.churn_rate:.1%}"),
]

for column, label, value in cards:
    with column:
        st.markdown(
            f"""
            <div class="metric-card">
                <div class="small-note">{label}</div>
                <div style="font-size: 1.7rem; font-weight: 800; margin-top: 0.2rem;">{value}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

st.write("")

tab_predict, tab_insights, tab_data = st.tabs(["Predict", "Model Insights", "Data Preview"])

with tab_predict:
    left, right = st.columns([1.05, 0.95], gap="large")

    with left:
        st.markdown("<div class='section-title'>Customer profile</div>", unsafe_allow_html=True)
        with st.form("prediction_form"):
            tenure = st.slider("Tenure (months)", 0, 72, 12)
            monthly_charges = st.slider("Monthly charges", 0.0, 150.0, 70.0, 0.5)
            total_charges = st.number_input("Total charges", min_value=0.0, value=840.0, step=10.0)

            contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
            internet_service = st.selectbox("Internet service", ["DSL", "Fiber optic", "No"])
            payment_method = st.selectbox(
                "Payment method",
                [
                    "Electronic check",
                    "Mailed check",
                    "Bank transfer (automatic)",
                    "Credit card (automatic)",
                ],
            )
            senior_citizen = st.selectbox("Senior citizen", [0, 1], format_func=lambda value: "Yes" if value == 1 else "No")

            submitted = st.form_submit_button("Predict churn", type="primary")

    with right:
        st.markdown("<div class='section-title'>Prediction result</div>", unsafe_allow_html=True)
        st.caption("The score is based on the best model selected by F1 score in the current run.")

        if submitted:
            customer_values = {
                "tenure": tenure,
                "MonthlyCharges": monthly_charges,
                "TotalCharges": total_charges,
                "Contract": contract,
                "InternetService": internet_service,
                "PaymentMethod": payment_method,
                "SeniorCitizen": senior_citizen,
            }
            prediction, probability = predict_churn(bundle, customer_values)
            label = map_prediction_label(prediction)

            if prediction == 1:
                st.markdown(f"<div class='prediction-yes'>Likely to churn: {label}</div>", unsafe_allow_html=True)
            else:
                st.markdown(f"<div class='prediction-no'>Likely to stay: {label}</div>", unsafe_allow_html=True)

            st.write("")
            st.metric("Churn probability", f"{probability:.1%}")
            st.progress(min(max(probability, 0.0), 1.0))

            if prediction == 1:
                st.warning("This customer profile has a higher churn risk. Consider retention incentives, service review, or a follow-up call.")
            else:
                st.success("This customer profile looks stable. Continue monitoring engagement and billing patterns.")
        else:
            st.info("Complete the form and select **Predict churn** to score the customer.")

    st.write("")
    st.markdown("<div class='section-title'>Encoded feature preview</div>", unsafe_allow_html=True)
    sample_frame = build_input_frame(
        {
            "tenure": tenure,
            "MonthlyCharges": monthly_charges,
            "TotalCharges": total_charges,
            "Contract": contract,
            "InternetService": internet_service,
            "PaymentMethod": payment_method,
            "SeniorCitizen": senior_citizen,
        },
        bundle.feature_columns,
    )
    st.dataframe(sample_frame, width="stretch", height=220)

with tab_insights:
    left, right = st.columns([1.05, 0.95], gap="large")

    with left:
        st.markdown("<div class='section-title'>Model comparison</div>", unsafe_allow_html=True)
        comparison = pd.DataFrame(bundle.metrics).T[["accuracy", "precision", "recall", "f1"]]
        comparison = comparison.rename_axis("model").reset_index()
        st.dataframe(comparison, width="stretch", height=220)
        st.bar_chart(comparison.set_index("model"))

    with right:
        st.markdown("<div class='section-title'>Confusion matrices</div>", unsafe_allow_html=True)
        matrix_option = st.selectbox("Select model", list(bundle.confusion_matrices.keys()))
        matrix = pd.DataFrame(
            bundle.confusion_matrices[matrix_option],
            index=["Actual 0", "Actual 1"],
            columns=["Predicted 0", "Predicted 1"],
        )
        st.dataframe(matrix, width="stretch")

    st.write("")
    importance = bundle.feature_importances.head(10).set_index("feature")
    st.markdown("<div class='section-title'>Top random forest drivers</div>", unsafe_allow_html=True)
    st.bar_chart(importance)

with tab_data:
    st.markdown("<div class='section-title'>Dataset preview</div>", unsafe_allow_html=True)
    st.caption(f"Source file: {DATA_FILE}")
    st.dataframe(data.head(20), width="stretch", height=340)

    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown("<div class='section-title'>Target balance</div>", unsafe_allow_html=True)
        class_labels = pd.Series(bundle.class_distribution.index).map({0: "Stayed", 1: "Churned"})
        target_df = pd.DataFrame({"Class": class_labels, "Count": bundle.class_distribution.values}).set_index("Class")
        st.bar_chart(target_df)
    with col_b:
        st.markdown("<div class='section-title'>Summary statistics</div>", unsafe_allow_html=True)
        numeric_summary = data[["tenure", "MonthlyCharges", "TotalCharges"]].describe().T
        st.dataframe(numeric_summary, width="stretch")

st.caption(
    "Built with Streamlit. The app retrains the two models from the local CSV and keeps the data path relative to the project root so it works in Streamlit Cloud."
)
