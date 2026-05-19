# car_app.py
import streamlit as st

st.set_page_config(page_title="Car Price Predictor", layout="wide", page_icon="🚗")

import pandas as pd
import joblib

@st.cache_resource
def load_model():
    return joblib.load("car_best_model.pkl")

model = load_model()

# Custom CSS
st.markdown("""
<style>
    .stApp {
        background: linear-gradient(135deg, #2c3e50, #3498db);
    }
    .budget-card {
        background: linear-gradient(135deg, #8e9eab, #eef2f3);
        padding: 30px;
        border-radius: 20px;
        text-align: center;
    }
    .mid-card {
        background: linear-gradient(135deg, #2193b0, #6dd5ed);
        padding: 30px;
        border-radius: 20px;
        text-align: center;
        color: white;
    }
    .luxury-card {
        background: linear-gradient(135deg, #f12711, #f5af19);
        padding: 30px;
        border-radius: 20px;
        text-align: center;
        color: white;
    }
</style>
""", unsafe_allow_html=True)

st.title("🚗 Car Price Range Predictor")
st.markdown("### Predict if a car is Budget, Mid-range, or Luxury")

col1, col2 = st.columns(2)

with col1:
    st.subheader("⚙️ Engine & Performance")
    engine_size = st.number_input("Engine Size (Liters)", min_value=0.8, max_value=6.0, value=2.0, step=0.1)
    horsepower = st.number_input("Horsepower (HP)", min_value=50, max_value=600, value=150, step=10)
    mileage = st.number_input("Mileage (km/L)", min_value=5.0, max_value=30.0, value=15.0, step=0.5)

with col2:
    st.subheader("📋 Vehicle History")
    year = st.slider("Manufacturing Year", min_value=2000, max_value=2023, value=2015)
    owners = st.selectbox("Number of Previous Owners", options=[0, 1, 2, 3])
    fuel_type = st.selectbox("Fuel Type", options=[0, 1, 2], format_func=lambda x: ["⛽ Petrol", "⛽ Diesel", "⚡ Electric"][x])
    transmission = st.selectbox("Transmission", options=[0, 1], format_func=lambda x: ["Manual", "Automatic"][x])
    accident_history = st.selectbox("Accident History", options=[0, 1], format_func=lambda x: ["No", "Yes"][x])

input_data = pd.DataFrame([{
    'engine_size': engine_size,
    'horsepower': horsepower,
    'mileage': mileage,
    'year': year,
    'owners': owners,
    'fuel_type': fuel_type,
    'transmission': transmission,
    'accident_history': accident_history
}])

st.markdown("---")
if st.button("🚗 PREDICT CAR PRICE RANGE", use_container_width=True):
    prediction = model.predict(input_data)[0]
    proba = model.predict_proba(input_data)[0]
    
    categories = ["Budget", "Mid-range", "Luxury"]
    predicted_category = categories[prediction]
    
    if prediction == 0:
        st.markdown(f"""
        <div class="budget-card">
            <h1>💰 BUDGET CAR</h1>
            <h2>Price Range: Under $15,000</h2>
            <p>Great value for money! Perfect for first-time buyers.</p>
        </div>
        """, unsafe_allow_html=True)
    elif prediction == 1:
        st.markdown(f"""
        <div class="mid-card">
            <h1>🚙 MID-RANGE CAR</h1>
            <h2>Price Range: $15,000 - $40,000</h2>
            <p>Balanced performance and comfort. Excellent choice!</p>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.balloons()
        st.markdown(f"""
        <div class="luxury-card">
            <h1>💎 LUXURY CAR</h1>
            <h2>Price Range: $40,000+</h2>
            <p>Premium features and top-tier performance!</p>
        </div>
        """, unsafe_allow_html=True)
    
    with st.expander("📊 Price Probability Breakdown"):
        for i, cat in enumerate(categories):
            st.progress(proba[i], text=f"{cat}: {proba[i]*100:.1f}%")

st.sidebar.markdown("""
## 📊 Price Categories

### 💰 Budget (Under $15k)
- Small engine (1.0-1.6L)
- Higher mileage
- Older model year
- Manual transmission

### 🚙 Mid-Range ($15k-$40k)
- Balanced specs
- 2.0L+ engine
- 150-250 HP
- Automatic option

### 💎 Luxury ($40k+)
- Large engine (3.0L+)
- 300+ HP
- Electric option
- Low mileage
""")