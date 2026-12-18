
import os
import streamlit as st
import pandas as pd
import joblib


# Load the model committed by the pipeline (sits next to this file)
model_path = os.path.join(
    os.path.dirname(__file__),
    "best_model.joblib"
)

model = joblib.load(model_path)


# Streamlit application
st.title("Tourism Package Purchase Prediction App")

st.write("""
This application predicts whether a customer is likely to purchase
a tourism package based on their demographic details, travel
preferences, and interaction with the sales team.
""")


# Customer details
age = st.number_input("Age", 18, 100, 35)

type_of_contact = st.selectbox(
    "Type of Contact",
    ["Self Enquiry", "Company Invited"]
)

city_tier = st.selectbox(
    "City Tier",
    [1, 2, 3]
)

duration_of_pitch = st.number_input(
    "Duration of Pitch",
    0.0, 120.0, 15.0
)

occupation = st.selectbox(
    "Occupation",
    ["Salaried", "Small Business", "Large Business", "Free Lancer"]
)

gender = st.selectbox(
    "Gender",
    ["Male", "Female"]
)

number_of_person_visiting = st.number_input(
    "Number of Persons Visiting",
    1, 20, 2
)

number_of_followups = st.number_input(
    "Number of Followups",
    0, 20, 3
)

product_pitched = st.selectbox(
    "Product Pitched",
    ["Basic", "Standard", "Deluxe", "Super Deluxe", "King"]
)

preferred_property_star = st.selectbox(
    "Preferred Property Star",
    [3, 4, 5]
)

marital_status = st.selectbox(
    "Marital Status",
    ["Single", "Married", "Divorced"]
)

number_of_trips = st.number_input(
    "Number of Trips",
    0, 30, 3
)

passport = st.selectbox(
    "Passport",
    [0, 1],
    format_func=lambda x: "Yes" if x == 1 else "No"
)

pitch_satisfaction_score = st.selectbox(
    "Pitch Satisfaction Score",
    [1, 2, 3, 4, 5]
)

own_car = st.selectbox(
    "Own Car",
    [0, 1],
    format_func=lambda x: "Yes" if x == 1 else "No"
)

number_of_children_visiting = st.number_input(
    "Number of Children Visiting",
    0, 10, 0
)

designation = st.selectbox(
    "Designation",
    ["Executive", "Manager", "Senior Manager", "AVP", "VP"]
)

monthly_income = st.number_input(
    "Monthly Income",
    0.0, 200000.0, 25000.0
)


# Prepare input data
input_data = pd.DataFrame([{

    "Age": age,
    "TypeofContact": type_of_contact,
    "CityTier": city_tier,
    "DurationOfPitch": duration_of_pitch,
    "Occupation": occupation,
    "Gender": gender,
    "NumberOfPersonVisiting": number_of_person_visiting,
    "NumberOfFollowups": number_of_followups,
    "ProductPitched": product_pitched,
    "PreferredPropertyStar": preferred_property_star,
    "MaritalStatus": marital_status,
    "NumberOfTrips": number_of_trips,
    "Passport": passport,
    "PitchSatisfactionScore": pitch_satisfaction_score,
    "OwnCar": own_car,
    "NumberOfChildrenVisiting": number_of_children_visiting,
    "Designation": designation,
    "MonthlyIncome": monthly_income

}])


# Prediction
if st.button("Predict Package Purchase"):

    classification_threshold = 0.5

    prediction_probability = model.predict_proba(input_data)[0][1]

    prediction = int(
        prediction_probability >= classification_threshold
    )

    result = (
        "Customer Likely to Purchase"
        if prediction == 1
        else "Customer Unlikely to Purchase"
    )

    st.subheader("Prediction Result:")

    st.success(f"Prediction: **{result}**")

    st.write(
        f"Purchase Probability: **{prediction_probability:.2%}**"
    )
