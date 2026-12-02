import streamlit as st

from boston_utils import load_data, train_model


st.title("Rapport du projet")
df = load_data()
result = train_model()
metrics = result["metrics"]

st.subheader("Synthèse")
st.markdown(
    """
Ce projet modélise la valeur médiane des logements à Boston à partir de treize caractéristiques
urbaines, immobilières et socio-économiques. Le modèle utilisé est une régression linéaire
entraînée sur 80 % des données et évaluée sur les 20 % restants.
"""
)

c1, c2 = st.columns(2)
with c1:
    st.markdown("### Qualité")
    st.write(f"- R² entraînement : **{metrics['train_r2']:.3f}**")
    st.write(f"- R² test : **{metrics['test_r2']:.3f}**")
    st.write(f"- RMSE test : **{metrics['test_rmse']:.3f} k$**")
    st.write(f"- MAE test : **{metrics['test_mae']:.3f} k$**")
with c2:
    st.markdown("### Jeu de données")
    st.write(f"- Observations : **{len(df)}**")
    st.write(f"- Variables explicatives : **13**")
    st.write("- Valeurs manquantes : **0**")
    st.write(f"- Prix moyen : **{df['medv'].mean():.2f} k$**")

st.subheader("Exporter")
csv = df.to_csv(index=False).encode("utf-8")
st.download_button(
    "Télécharger les données CSV",
    data=csv,
    file_name="Boston_housing.csv",
    mime="text/csv",
    width="stretch",
)
