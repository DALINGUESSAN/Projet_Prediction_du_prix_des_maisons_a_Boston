import streamlit as st
from pathlib import Path
import base64


st.set_page_config(
    page_title="Boston Housing Analytics",
    page_icon=":material/home:",
    layout="wide",
)

image_path = Path(__file__).resolve().parent / "variant_opensans.png"
image_base64 = base64.b64encode(image_path.read_bytes()).decode("utf-8")
st.html(
    f"""
    <div class="boston-background"></div>
    <style>
      .boston-background {{
        position: fixed;
        inset: 0;
        z-index: -2;
        background-image:
          linear-gradient(rgba(248, 250, 252, 0.92), rgba(248, 250, 252, 0.92)),
          url("data:image/png;base64,{image_base64}");
        background-size: cover;
        background-position: center;
        background-repeat: no-repeat;
      }}
      .stApp {{
        background: transparent;
      }}
    </style>
    """
)

overview = st.Page("app_pages/overview.py", title="Vue générale", icon=":material/dashboard:", default=True)
exploration = st.Page("app_pages/explorer.py", title="Explorer les données", icon=":material/table:")
model = st.Page("app_pages/model.py", title="Performance du modèle", icon=":material/analytics:")
prediction = st.Page("app_pages/prediction.py", title="Prédire un bien", icon=":material/calculate:")
report = st.Page("app_pages/report.py", title="Rapport", icon=":material/description:")

navigation = st.navigation([overview, exploration, model, prediction, report], position="sidebar")
navigation.run()
