import streamlit as st
import joblib
import numpy as np

# Page Configuration
st.set_page_config(
    page_title="Sales Prediction Dashboard",
    page_icon="📈",
    layout="centered"
)

# Load Model
model = joblib.load("sales_model.pkl")

# Title
st.title("📈 Sales Prediction Dashboard")
st.markdown("Predict product sales based on advertising expenditure.")

st.divider()

# User Inputs
st.subheader("Enter Advertising Budget")

tv = st.slider("📺 TV Advertising Budget ($)", 0.0, 300.0, 100.0)

radio = st.slider("📻 Radio Advertising Budget ($)", 0.0, 50.0, 20.0)

newspaper = st.slider("📰 Newspaper Advertising Budget ($)", 0.0, 120.0, 30.0)

st.divider()

# Budget Summary
st.subheader("Budget Summary")

col1, col2, col3 = st.columns(3)

with col1:
    st.metric("TV", f"${tv:.0f}")

with col2:
    st.metric("Radio", f"${radio:.0f}")

with col3:
    st.metric("Newspaper", f"${newspaper:.0f}")

total_budget = tv + radio + newspaper

st.metric("Total Advertising Budget", f"${total_budget:.0f}")

st.divider()

# Prediction Button
if st.button("Predict Sales", use_container_width=True):

    input_data = np.array([[tv, radio, newspaper]])

    prediction = model.predict(input_data)

    st.success(
        f"🎯 Predicted Sales: {prediction[0]:.2f} units"
    )

    if prediction[0] > 20:
        st.balloons()
        st.info("Excellent sales forecast based on current advertising spend.")

    elif prediction[0] > 10:
        st.info("Moderate sales forecast.")

    else:
        st.warning("Predicted sales are relatively low. Consider increasing advertising investment.")

st.divider()

# Model Information
st.subheader("Model Information")

st.metric(
    "Model Accuracy (R² Score)",
    "90%"
)

st.write(
    """
    This machine learning model predicts sales using:
    - TV Advertising Budget
    - Radio Advertising Budget
    - Newspaper Advertising Budget

    Algorithm Used: Linear Regression
    """
)

# Insights
st.subheader("Advertising Insights")

if tv > 200:
    st.info("High TV advertising spend can significantly improve sales.")

if radio > 35:
    st.info("Radio advertising is contributing strongly to the campaign.")

if newspaper > 80:
    st.info("Newspaper advertising budget is relatively high.")