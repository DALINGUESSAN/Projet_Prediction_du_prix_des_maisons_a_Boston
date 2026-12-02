import plotly.express as px
import streamlit as st

from boston_utils import FEATURE_LABELS, load_data


st.title("Explorer les données")
df = load_data()

tab1, tab2, tab3 = st.tabs(["Distribution", "Relations", "Données"])

with tab1:
    variable = st.selectbox(
        "Variable",
        options=list(df.columns),
        format_func=lambda name: "Prix médian" if name == "medv" else FEATURE_LABELS.get(name, name),
    )
    bins = st.slider("Nombre d'intervalles", 10, 50, 25)
    fig = px.histogram(df, x=variable, nbins=bins, marginal="box", color_discrete_sequence=["#2563EB"])
    fig.update_layout(template="plotly_white", bargap=0.05, height=470)
    st.plotly_chart(fig, width="stretch")

with tab2:
    x_var = st.selectbox("Axe horizontal", options=["crim", "rm", "age", "dis", "tax", "lstat", "ptratio"], index=1)
    y_var = st.selectbox("Axe vertical", options=["medv", "rm", "lstat", "crim", "tax"], index=0)
    color_var = st.selectbox("Couleur", options=["chas", "rad", "tax", "age"], index=0)
    fig = px.scatter(
        df,
        x=x_var,
        y=y_var,
        color=color_var,
        color_continuous_scale="Blues",
        trendline="ols",
        opacity=0.75,
    )
    fig.update_layout(template="plotly_white", height=470)
    st.plotly_chart(fig, width="stretch")

with tab3:
    search = st.text_input("Filtrer les lignes", placeholder="Exemple: 25")
    filtered = df
    if search:
        mask = df.astype(str).apply(lambda column: column.str.contains(search, case=False, na=False)).any(axis=1)
        filtered = df[mask]
    st.caption(f"{len(filtered)} lignes affichées")
    st.dataframe(filtered, width="stretch", height=500)
