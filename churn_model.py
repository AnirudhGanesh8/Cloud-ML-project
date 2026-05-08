from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


DATA_FILE = "WA_Fn-UseC_-Telco-Customer-Churn.csv"
FEATURE_COLUMNS = [
    "tenure",
    "MonthlyCharges",
    "TotalCharges",
    "Contract",
    "InternetService",
    "PaymentMethod",
    "SeniorCitizen",
]


@dataclass
class ModelBundle:
    data: pd.DataFrame
    encoded_features: pd.DataFrame
    target: pd.Series
    feature_columns: list[str]
    scaler: StandardScaler
    logistic_model: LogisticRegression
    random_forest_model: RandomForestClassifier
    best_model_name: str
    best_model: object
    metrics: dict[str, dict[str, float]]
    confusion_matrices: dict[str, np.ndarray]
    feature_importances: pd.DataFrame
    class_distribution: pd.Series
    churn_rate: float


def project_root() -> Path:
    return Path(__file__).resolve().parent


def data_path() -> Path:
    return project_root() / DATA_FILE


def load_data(csv_path: Path | None = None) -> pd.DataFrame:
    path = csv_path or data_path()
    data = pd.read_csv(path)
    data = data.drop(columns=["customerID"])
    data["TotalCharges"] = pd.to_numeric(data["TotalCharges"], errors="coerce")
    data = data.dropna().copy()
    data["Churn"] = data["Churn"].map({"Yes": 1, "No": 0})
    return data


def prepare_features(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    features = data[FEATURE_COLUMNS].copy()
    encoded_features = pd.get_dummies(features)
    target = data["Churn"].astype(int)
    return encoded_features, target


def train_models(test_size: float = 0.2, random_state: int = 42) -> ModelBundle:
    data = load_data()
    encoded_features, target = prepare_features(data)

    X_train, X_test, y_train, y_test = train_test_split(
        encoded_features,
        target,
        test_size=test_size,
        random_state=random_state,
        stratify=target,
    )

    scaler = StandardScaler()
    X_train_lr = scaler.fit_transform(X_train)
    X_test_lr = scaler.transform(X_test)

    logistic_model = LogisticRegression(max_iter=300)
    logistic_model.fit(X_train_lr, y_train)

    random_forest_model = RandomForestClassifier(n_estimators=100, random_state=random_state)
    random_forest_model.fit(X_train, y_train)

    logistic_predictions = logistic_model.predict(X_test_lr)
    random_forest_predictions = random_forest_model.predict(X_test)

    metrics = {
        "Logistic Regression": {
            "accuracy": accuracy_score(y_test, logistic_predictions),
            "precision": precision_score(y_test, logistic_predictions),
            "recall": recall_score(y_test, logistic_predictions),
            "f1": f1_score(y_test, logistic_predictions),
        },
        "Random Forest": {
            "accuracy": accuracy_score(y_test, random_forest_predictions),
            "precision": precision_score(y_test, random_forest_predictions),
            "recall": recall_score(y_test, random_forest_predictions),
            "f1": f1_score(y_test, random_forest_predictions),
        },
    }

    confusion_matrices = {
        "Logistic Regression": confusion_matrix(y_test, logistic_predictions),
        "Random Forest": confusion_matrix(y_test, random_forest_predictions),
    }

    best_model_name = max(metrics, key=lambda name: metrics[name]["f1"])
    best_model = logistic_model if best_model_name == "Logistic Regression" else random_forest_model

    feature_importances = pd.DataFrame(
        {
            "feature": encoded_features.columns,
            "importance": random_forest_model.feature_importances_,
        }
    ).sort_values("importance", ascending=False)

    class_distribution = data["Churn"].value_counts().sort_index()
    churn_rate = float(data["Churn"].mean())

    return ModelBundle(
        data=data,
        encoded_features=encoded_features,
        target=target,
        feature_columns=list(encoded_features.columns),
        scaler=scaler,
        logistic_model=logistic_model,
        random_forest_model=random_forest_model,
        best_model_name=best_model_name,
        best_model=best_model,
        metrics=metrics,
        confusion_matrices=confusion_matrices,
        feature_importances=feature_importances,
        class_distribution=class_distribution,
        churn_rate=churn_rate,
    )


def build_input_frame(values: dict[str, object], feature_columns: list[str]) -> pd.DataFrame:
    sample = pd.DataFrame([values])
    sample = pd.get_dummies(sample)
    return sample.reindex(columns=feature_columns, fill_value=0)


def predict_churn(bundle: ModelBundle, values: dict[str, object]) -> tuple[int, float]:
    sample = build_input_frame(values, bundle.feature_columns)

    if bundle.best_model_name == "Logistic Regression":
        scaled_sample = bundle.scaler.transform(sample)
        prediction = bundle.best_model.predict(scaled_sample)[0]
        probability = bundle.best_model.predict_proba(scaled_sample)[0][1]
    else:
        prediction = bundle.best_model.predict(sample)[0]
        probability = bundle.best_model.predict_proba(sample)[0][1]

    return int(prediction), float(probability)


def map_prediction_label(prediction: int) -> str:
    return "Yes" if prediction == 1 else "No"
