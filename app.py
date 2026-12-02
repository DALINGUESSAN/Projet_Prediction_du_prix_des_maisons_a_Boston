import streamlit as st


st.set_page_config(
    page_title="Boston Housing Analytics",
    page_icon=":material/home:",
    layout="wide",
)

overview = st.Page("app_pages/overview.py", title="Vue générale", icon=":material/dashboard:", default=True)
exploration = st.Page("app_pages/explorer.py", title="Explorer les données", icon=":material/table:")
model = st.Page("app_pages/model.py", title="Performance du modèle", icon=":material/analytics:")
prediction = st.Page("app_pages/prediction.py", title="Prédire un bien", icon=":material/calculate:")
report = st.Page("app_pages/report.py", title="Rapport", icon=":material/description:")

navigation = st.navigation([overview, exploration, model, prediction, report], position="sidebar")
navigation.run()
