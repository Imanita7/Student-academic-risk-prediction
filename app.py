
import streamlit as st
import pandas as pd
import joblib

# Load the saved model package
package = joblib.load("student_risk_model.pkl")

model = package["model"]
threshold = package["threshold"]
features = package["features"]
categories = package["categories"]
defaults = package["defaults"]
numeric_limits = package["numeric_limits"]

# Configure the application
st.set_page_config(
    page_title="Student Risk Prediction",
    page_icon="🎓",
    layout="centered"
)

# Application heading
st.title("🎓 Student Academic Risk Prediction")

st.write(
    "Enter student information below to estimate "
    "whether the student may be academically at risk."
)

st.info(
    "At Risk: G3 below 10 | "
    "Not At Risk: G3 of 10 or above"
)

st.header("Student Information")

# Collect student information
student_data = {}

for feature in features:

    if feature in categories:

        student_data[feature] = st.selectbox(
            feature,
            options=categories[feature],
            index=categories[feature].index(defaults[feature])
        )

    else:

        limits = numeric_limits[feature]

        student_data[feature] = st.number_input(
            feature,
            min_value=limits["min"],
            max_value=limits["max"],
            value=defaults[feature],
            step=1
        )

# Make prediction
if st.button("Predict Student Risk", type="primary"):

    input_data = pd.DataFrame(
        [student_data],
        columns=features
    )

    probability = model.predict_proba(input_data)[0][1]

    prediction = int(probability >= threshold)

    st.subheader("Prediction Result")

    if prediction == 1:
        st.error("⚠️ AT RISK")
        st.write(
            "The model has identified this student as potentially "
            "at academic risk. Consider reviewing their academic "
            "progress and support needs."
        )
    else:
        st.success("✅ NOT AT RISK")
        st.write(
            "The model has not identified this student as "
            "academically at risk."
        )

    st.metric(
        "Estimated probability of being At Risk",
        f"{probability * 100:.2f}%"
    )

    st.caption(
        "This is a machine-learning estimate, not a definitive "
        "assessment of a student's academic performance."
    )
