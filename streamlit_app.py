import streamlit as st
import pandas as pd
import joblib

# Load trained model
model = joblib.load('models/rf_model.pkl')

st.title("🧒 Child Malnutrition Prediction App")
st.markdown("Enter health data manually or use sliders to check if a child is malnourished.")

st.warning("⚠️ This app is designed for children under 60 months only.")

# --- Input Fields ---
age = st.number_input("Age (in months)", min_value=0.0, max_value=60.0, value=12.0, step=0.5)
weight = st.number_input("Weight (kg)", min_value=1.0, max_value=25.0, value=5.0, step=0.1)
height = st.number_input("Height (cm)", min_value=30.0, max_value=120.0, value=70.0, step=0.5)
muac = st.number_input("MUAC (cm)", min_value=10.0, max_value=20.0, value=13.0, step=0.1)
bmi = st.number_input("BMI", min_value=10.0, max_value=25.0, value=13.0, step=0.1)

# Create input dataframe
input_df = pd.DataFrame([[age, weight, height, muac, bmi]],
                        columns=['age_months', 'weight_kg', 'height_cm', 'muac_cm', 'bmi'])

# Predict button
if st.button("Predict"):
    prediction = model.predict(input_df)[0]

    # Show result
    if prediction == 1:
        st.error("⚠️ The child is likely **Malnourished**.")
    else:
        st.success("✅ The child is **Not Malnourished**.")

    # 🧾 Prediction Summary
    st.subheader("📊 Prediction Summary")
    st.write(f"**Prediction:** {'Malnourished' if prediction == 1 else 'Normal'}")

    # MUAC based interpretation
    if muac < 11.5:
        st.warning("⚠️ Severe Malnutrition (MUAC < 11.5 cm)")
    elif muac < 12.5:
        st.info("⚠️ Moderate Malnutrition (MUAC 11.5–12.5 cm)")
    else:
        st.success("✅ MUAC is in normal range")
