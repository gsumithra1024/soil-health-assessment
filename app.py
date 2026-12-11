import streamlit as st
import pandas as pd
import joblib

st.set_page_config(page_title="Soil Health Assessment", page_icon="🌱", layout="wide")

st.markdown("""
<style>
.hero {background: linear-gradient(90deg, #1B5E20, #43A047);
       padding: 28px 32px; border-radius: 14px; color: white; margin-bottom: 24px;}
.hero h1 {color: white; margin: 0; font-size: 2.2rem;}
.hero p {margin: 6px 0 0 0; font-size: 1.05rem;}
.result {padding: 22px 26px; border-radius: 14px; color: white; margin: 14px 0 18px 0;}
.result h2 {color: white; margin: 0;}
.result p {margin: 6px 0 0 0; font-size: 1.05rem;}
div.stButton > button {background: #2E7D32; color: white; border: none;
       border-radius: 10px; padding: 0.6rem 2.2rem; font-weight: 600;}
div.stButton > button:hover {background: #1B5E20; color: white;}
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_model():
    return joblib.load("soil_model.pkl")

@st.cache_data
def load_data():
    return pd.read_csv("dataset/dataset1.csv")

model = load_model()
df = load_data()
features = [c for c in df.columns if c != "Output"]

info = {
    0: ("Less fertile", "#D84315", "This soil needs more nutrients and care."),
    1: ("Fertile", "#558B2F", "This soil is in good condition for crops."),
    2: ("Highly fertile", "#1B5E20", "This soil is very rich and healthy."),
}

st.markdown("""
<div class="hero">
  <h1>🌱 Soil Health Assessment</h1>
  <p>Enter your soil test values and find out how fertile your soil is.</p>
</div>
""", unsafe_allow_html=True)

groups = {
    "Main nutrients": ["N", "P", "K"],
    "Soil chemistry": ["pH", "EC", "OC"],
    "Other nutrients": ["S", "Zn", "Fe", "Cu", "Mn", "B"],
}

values = {}
columns = st.columns(3)
for col, (title, names) in zip(columns, groups.items()):
    with col:
        st.subheader(title)
        for name in names:
            values[name] = st.number_input(
                name,
                min_value=float(df[name].min()),
                max_value=float(df[name].max()),
                value=float(df[name].median()),
            )

st.write("")
if st.button("Predict soil health"):
    X_new = pd.DataFrame([values], columns=features)
    pred = int(model.predict(X_new)[0])
    proba = model.predict_proba(X_new)[0]
    label, color, message = info[pred]

    st.markdown(
        f"""
        <div class="result" style="background:{color};">
          <h2>{label}</h2>
          <p>{message} Confidence: {proba.max() * 100:.1f}%</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.subheader("Chance for each class")
    for cls, p in zip(model.classes_, proba):
        st.progress(float(p), text=f"{info[int(cls)][0]}: {p * 100:.1f}%")

