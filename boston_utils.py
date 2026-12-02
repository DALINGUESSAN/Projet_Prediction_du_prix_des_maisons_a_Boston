from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split


BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "Boston.csv"
FEATURES = ["crim", "zn", "indus", "chas", "nox", "rm", "age", "dis", "rad", "tax", "ptratio", "black", "lstat"]
FEATURE_LABELS = {
    "crim": "Taux de criminalité",
    "zn": "Part résidentielle",
    "indus": "Part industrielle",
    "chas": "Près de la rivière",
    "nox": "Pollution NOx",
    "rm": "Nombre moyen de pièces",
    "age": "Maisons construites avant 1940",
    "dis": "Distance aux emplois",
    "rad": "Accessibilité autoroutière",
    "tax": "Taxe foncière",
    "ptratio": "Ratio élève/enseignant",
    "black": "Indice démographique",
    "lstat": "Statut économique faible",
}


@st.cache_data
def load_data():
    df = pd.read_csv(DATA_PATH)
    if "Unnamed: 0" in df.columns:
        df = df.drop(columns=["Unnamed: 0"])
    return df


@st.cache_resource
def train_model(test_size=0.2, random_state=42):
    df = load_data()
    X = df[FEATURES]
    y = df["medv"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )
    model = LinearRegression()
    model.fit(X_train, y_train)
    train_pred = model.predict(X_train)
    test_pred = model.predict(X_test)
    residuals = y_test - test_pred
    return {
        "model": model,
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "train_pred": train_pred,
        "test_pred": test_pred,
        "residuals": residuals,
        "metrics": {
            "train_r2": r2_score(y_train, train_pred),
            "test_r2": r2_score(y_test, test_pred),
            "train_mae": mean_absolute_error(y_train, train_pred),
            "test_mae": mean_absolute_error(y_test, test_pred),
            "train_mse": mean_squared_error(y_train, train_pred),
            "test_mse": mean_squared_error(y_test, test_pred),
            "train_rmse": np.sqrt(mean_squared_error(y_train, train_pred)),
            "test_rmse": np.sqrt(mean_squared_error(y_test, test_pred)),
        },
    }
