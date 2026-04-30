import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    classification_report, confusion_matrix,
    ConfusionMatrixDisplay, roc_curve, auc
)


def load_data(filepath: str) -> pd.DataFrame:
    df = pd.read_csv(filepath)
    print(f"Rows: {df.shape[0]} | Columns: {df.shape[1]}")
    print(f"\nChurn breakdown:\n{df['Churn'].value_counts()}")
    print(f"\nChurn rate: {df['Churn'].value_counts(normalize=True)['Yes']:.1%}")
    return df


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df["TotalCharges"] = df["TotalCharges"].fillna(df["TotalCharges"].median())

    df = df.drop(columns=["customerID"])

    df["Churn"] = (df["Churn"] == "Yes").astype(int)

    return df


def encode_features(df: pd.DataFrame):
    df = df.copy()
    y = df["Churn"]
    X = df.drop(columns=["Churn"])

    # Binary columns: convert Yes/No to 1/0
    binary_cols = [col for col in X.columns if X[col].nunique() == 2]
    for col in binary_cols:
        unique_vals = X[col].unique()
        if set(unique_vals).issubset({"Yes", "No"}):
            X[col] = (X[col] == "Yes").astype(int)
        elif set(unique_vals).issubset({"Male", "Female"}):
            X[col] = (X[col] == "Male").astype(int)

    # One-hot encode remaining categoricals
    X = pd.get_dummies(X, drop_first=True)

    return X, y


def plot_roc_curve(models: dict, X_test, y_test, save_path: str = None):
    plt.figure(figsize=(8, 6))

    for name, model in models.items():
        y_prob = model.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        roc_auc = auc(fpr, tpr)
        plt.plot(fpr, tpr, linewidth=2, label=f"{name} (AUC = {roc_auc:.3f})")

    plt.plot([0, 1], [0, 1], "k--", linewidth=1, label="Random classifier")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate (Recall)")
    plt.title("ROC Curve Comparison")
    plt.legend(loc="lower right")
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()


def plot_feature_importance(model, feature_names: list,
                             title: str, save_path: str = None, top_n: int = 15):
    importances = pd.Series(model.feature_importances_, index=feature_names)
    top = importances.sort_values(ascending=False).head(top_n)

    plt.figure(figsize=(12, 6))
    sns.barplot(x=top.values, y=top.index, palette="Reds_r")
    plt.title(title)
    plt.xlabel("Feature Importance")
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()


def evaluate_model(model, X_test, y_test, model_name: str):
    y_pred = model.predict(X_test)
    print(f"\n--- {model_name} ---")
    print(classification_report(y_test, y_pred, target_names=["Retained", "Churned"]))

    fig, ax = plt.subplots(figsize=(5, 4))
    cm = confusion_matrix(y_test, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm,
                                   display_labels=["Retained", "Churned"])
    disp.plot(ax=ax, colorbar=False, cmap="Blues")
    plt.title(f"Confusion Matrix — {model_name}")
    plt.tight_layout()
    plt.show()
