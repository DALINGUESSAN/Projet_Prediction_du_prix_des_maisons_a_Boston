import numpy as np
import plotly.graph_objects as go
import scipy.stats as stats
import streamlit as st

from boston_utils import FEATURE_LABELS, train_model


st.title("Performance du modèle")
result = train_model()
metrics = result["metrics"]

cols = st.columns(4)
cols[0].metric("R² test", f"{metrics['test_r2']:.3f}", f"{metrics['test_r2'] - metrics['train_r2']:.3f} vs train")
cols[1].metric("RMSE test", f"{metrics['test_rmse']:.3f} k$")
cols[2].metric("MAE test", f"{metrics['test_mae']:.3f} k$")
cols[3].metric("MSE test", f"{metrics['test_mse']:.3f}")

tab1, tab2, tab3 = st.tabs(["Prédictions", "Résidus", "Coefficients"])

with tab1:
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=result["y_test"],
        y=result["test_pred"],
        mode="markers",
        marker=dict(color="#2563EB", opacity=0.72),
        name="Observations",
    ))
    low, high = float(result["y_test"].min()), float(result["y_test"].max())
    fig.add_trace(go.Scatter(
        x=[low, high],
        y=[low, high],
        mode="lines",
        line=dict(color="#EF4444", dash="dash"),
        name="Parfait",
    ))
    fig.update_layout(template="plotly_white", height=470, xaxis_title="Prix observé (k$)", yaxis_title="Prix prédit (k$)")
    st.plotly_chart(fig, width="stretch")

with tab2:
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=result["test_pred"],
        y=result["residuals"],
        mode="markers",
        marker=dict(color="#0F766E", opacity=0.72),
        name="Résidus",
    ))
    fig.add_hline(y=0, line_dash="dash", line_color="#EF4444")
    fig.update_layout(template="plotly_white", height=470, xaxis_title="Prix prédit (k$)", yaxis_title="Résidu")
    st.plotly_chart(fig, width="stretch")

with tab3:
    coefficients = result["model"].coef_
    names = list(FEATURE_LABELS)
    data = sorted(
        zip(names, coefficients),
        key=lambda item: abs(item[1]),
        reverse=True,
    )
    names_sorted = [FEATURE_LABELS[name] for name, _ in data]
    values_sorted = [value for _, value in data]
    fig = go.Figure(go.Bar(
        x=values_sorted,
        y=names_sorted,
        orientation="h",
        marker=dict(color=np.where(np.array(values_sorted) >= 0, "#2563EB", "#EF4444")),
    ))
    fig.update_layout(template="plotly_white", height=520, xaxis_title="Coefficient", yaxis_title="")
    st.plotly_chart(fig, width="stretch")

st.caption("Découpage : 80 % entraînement / 20 % test, graine aléatoire 42.")
