import pandas as pd
import streamlit as st

from boston_utils import load_data


st.title("Boston Housing")
st.caption("Analyse exploratoire et prédiction du prix médian des logements")

df = load_data()

col1, col2, col3, col4 = st.columns(4)
col1.metric("Observations", f"{len(df):,}")
col2.metric("Variables", len(df.columns) - 1)
col3.metric("Prix moyen", f"{df['medv'].mean():.2f} k$")
col4.metric("Valeurs manquantes", int(df.isna().sum().sum()))

st.divider()
left, right = st.columns([1.15, 0.85])
with left:
    st.subheader("Vue d'ensemble")
    st.dataframe(
        df.head(25),
        height=430,
        width="stretch",
        column_config={
            "medv": st.column_config.NumberColumn("Prix médian (k$)", format="$%.2f"),
        },
    )
with right:
    st.subheader("Statistiques clés")
    summary = df[["crim", "rm", "age", "tax", "lstat", "medv"]].describe().T
    summary = summary.rename(index={
        "crim": "Criminalité",
        "rm": "Pièces",
        "age": "Ancienneté",
        "tax": "Taxe",
        "lstat": "Statut faible",
        "medv": "Prix médian",
    })
    st.dataframe(summary[["mean", "std", "min", "50%", "max"]].round(2), width="stretch")

st.info("Le prix médian est exprimé en milliers de dollars.", icon=":material/info:")
