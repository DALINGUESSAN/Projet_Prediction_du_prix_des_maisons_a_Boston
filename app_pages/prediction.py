import pandas as pd
import streamlit as st

from boston_utils import FEATURE_LABELS, FEATURES, train_model


st.title("Prédire le prix d'un logement")
result = train_model()
model = result["model"]
df = result["X_test"].join(result["y_test"])
source = result["X_train"].median()

with st.form("prediction_form"):
    st.subheader("Caractéristiques du bien")
    values = {}
    for index, feature in enumerate(FEATURES):
        if index % 3 == 0:
            cols = st.columns(3)
        with cols[index % 3]:
            low = float(result["X_train"][feature].min())
            high = float(result["X_train"][feature].max())
            default = float(source[feature])
            values[feature] = st.slider(
                FEATURE_LABELS[feature],
                min_value=low,
                max_value=high,
                value=min(max(default, low), high),
                step=(high - low) / 100,
                key=f"input_{feature}",
            )
    submitted = st.form_submit_button("Calculer la prédiction", type="primary", width="stretch")

if submitted:
    input_df = pd.DataFrame([values], columns=FEATURES)
    prediction = float(model.predict(input_df)[0])
    prediction = max(0, prediction)
    st.success(f"Prix médian estimé : **{prediction:.2f} k$**", icon=":material/paid:")

    interval = result["metrics"]["test_rmse"]
    c1, c2, c3 = st.columns(3)
    c1.metric("Fourchette basse", f"{max(0, prediction - interval):.2f} k$")
    c2.metric("Estimation", f"{prediction:.2f} k$")
    c3.metric("Fourchette haute", f"{prediction + interval:.2f} k$")
    with st.expander("Voir les valeurs saisies"):
        st.dataframe(input_df.T.rename(columns={0: "Valeur"}), width="stretch")
