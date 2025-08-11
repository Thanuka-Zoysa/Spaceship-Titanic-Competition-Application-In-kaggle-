# app.py — Decorated Streamlit app (no header image, no batch predict)
import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

# ---------- Page & theme ----------
st.set_page_config(
    page_title="Spaceship Titanic – Transported Predictor",
    page_icon="🚀",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------- Simple CSS polish ----------
PRIMARY = "#6C63FF"   # accent
BG_SOFT = "#F7F7FB"   # soft background card
TEXT_MUTED = "#6b7280"

st.markdown(
    f"""
    <style>
      .app-header {{
        background: linear-gradient(90deg, {PRIMARY} 0%, #9C9BFF 100%);
        color: white; padding: 22px 24px; border-radius: 16px; margin-bottom: 18px;
      }}
      .app-card {{ background: {BG_SOFT}; padding: 18px; border-radius: 16px; border: 1px solid #eee; }}
      .metric-card {{ background: white; padding: 14px 16px; border-radius: 12px; border: 1px solid #eee; }}
      .stButton>button {{ background: {PRIMARY}; color: white; border-radius: 10px; border: none; padding: 0.6rem 1.1rem; }}
      .stButton>button:hover {{ background: #5851d4; }}
      .muted {{ color: {TEXT_MUTED}; font-size: 0.92rem; }}
      footer {{ visibility: hidden; }} /* keep UI clean */
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------- Header ----------
st.markdown(
    '<div class="app-header"><h1 style="margin:0;">🚀 Spaceship Titanic – Transported Predictor</h1>'
    '<p style="margin:6px 0 0 0;">Interactive app powered by your trained <b>Gradient Boosting (Ensemble)</b> model.</p></div>',
    unsafe_allow_html=True,
)

# ---------- Load model ----------
MODEL_PATH = Path("spaceship_model.joblib")
pipe = joblib.load(MODEL_PATH)

# ---------- Sidebar (help) ----------
with st.sidebar:
    st.subheader("About")
    st.markdown(
        "Enter passenger details to predict whether they were **Transported**. "
        "This app uses your saved scikit‑learn pipeline (preprocessing + model)."
    )
    st.markdown("---")
    st.markdown("**Tips**")
    st.markdown(
        "- CryoSleep and spend features usually move the prediction noticeably.\n"
        "- TotalSpend is auto‑calculated from the five spend inputs."
    )
    st.markdown("---")
    st.caption("Built for your assignment demo 🧪")

# ---------- Form card ----------


colA, colB = st.columns(2)

with colA:
    HomePlanet = st.selectbox("HomePlanet", ["Earth", "Europa", "Mars"], index=0)
    CryoSleep  = st.selectbox("CryoSleep", [True, False], index=1)
    Deck       = st.selectbox("Deck", list("ABCDEFGT"), index=0)
    Age        = st.number_input("Age", min_value=0.0, max_value=100.0, value=27.0, step=1.0)
    FamilySize = st.number_input("Family size (group size)", min_value=1, max_value=12, value=1, step=1)

with colB:
    Destination = st.selectbox("Destination", ["TRAPPIST-1e", "55 Cancri e", "PSO J318.5-22"], index=0)
    VIP         = st.selectbox("VIP", [False, True], index=0)
    Side        = st.selectbox("Side", ["P", "S"], index=0)
    CabinNum    = st.number_input("Cabin number", min_value=0.0, max_value=20000.0, value=0.0, step=1.0)

colS1, colS2, colS3, colS4, colS5 = st.columns(5)
with colS1:
    RoomService = st.number_input("RoomService", min_value=0.0, value=0.0, step=10.0)
with colS2:
    FoodCourt = st.number_input("FoodCourt", min_value=0.0, value=0.0, step=10.0)
with colS3:
    ShoppingMall = st.number_input("ShoppingMall", min_value=0.0, value=0.0, step=10.0)
with colS4:
    Spa = st.number_input("Spa", min_value=0.0, value=0.0, step=10.0)
with colS5:
    VRDeck = st.number_input("VRDeck", min_value=0.0, value=0.0, step=10.0)

TotalSpend = RoomService + FoodCourt + ShoppingMall + Spa + VRDeck
st.caption(f"**TotalSpend** (auto): {TotalSpend:,.0f}")

go = st.button("Predict", type="primary")
st.markdown('</div>', unsafe_allow_html=True)  # end card

# ---------- Prediction output ----------
if go:
    row = pd.DataFrame([{
        "Age": Age, "RoomService": RoomService, "FoodCourt": FoodCourt,
        "ShoppingMall": ShoppingMall, "Spa": Spa, "VRDeck": VRDeck,
        "CabinNum": CabinNum, "TotalSpend": TotalSpend, "FamilySize": FamilySize,
        "HomePlanet": HomePlanet, "CryoSleep": CryoSleep, "Destination": Destination,
        "VIP": VIP, "Deck": Deck, "Side": Side
    }])

    pred_bool = bool(pipe.predict(row)[0])
    st.success(f"**Transported:** {pred_bool}")

    # Probability bar if supported
    if hasattr(pipe, "predict_proba"):
        proba_true = pipe.predict_proba(row)[0][1]  # P(Transported=True)
        st.markdown("**Probability (True):**")
        st.progress(min(max(float(proba_true), 0.0), 1.0))
        cols = st.columns(3)
        with cols[0]:
            st.markdown(f'<div class="metric-card"><div class="muted">Probability True</div><h3>{proba_true:.3f}</h3></div>', unsafe_allow_html=True)
        with cols[1]:
            st.markdown(f'<div class="metric-card"><div class="muted">TotalSpend</div><h3>{TotalSpend:,.0f}</h3></div>', unsafe_allow_html=True)
        with cols[2]:
            st.markdown(f'<div class="metric-card"><div class="muted">FamilySize</div><h3>{FamilySize}</h3></div>', unsafe_allow_html=True)
