import streamlit as st
import pandas as pd
import pickle
import os
import numpy as np
def load_model():
    # Get the directory where the script is located
    working_dir = os.path.dirname(os.path.abspath(__file__))
    
    # Define the path to the model
    model_path = os.path.join(working_dir, "saved_model", "model.pkl")
    
    # Check if the file exists
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"The file '{model_path}' does not exist.")
    
    # Load the model
    with open(model_path, "rb") as file:
        model = pickle.load(file)
    
    return model



def main():
    # Load the model
    model = load_model()

    # Set up the Streamlit app layout
    st.title("Employee Attrition Prediction")
    st.write("Provide employee details for attrition prediction.")

    # Numeric inputs
    age = st.number_input("Age", min_value=18, max_value=100, value=30)
    daily_rate = st.number_input("Daily Rate", min_value=0, max_value=1000, value=500)
    distance_from_home = st.number_input("Distance From Home", min_value=0, max_value=50, value=10)
    education = st.selectbox("Education Level (1: Below College, 2: College, 3: Bachelor's, 4: Master's, 5: Doctor)", [1,2,3,4,5])
    environment_satisfaction = st.number_input("Environment Satisfaction (1-4)", min_value=1, max_value=4, value=3)
    hourly_rate = st.number_input("Hourly Rate", min_value=0, max_value=1000, value=50)
    job_involvement = st.number_input("Job Involvement (1-4)", min_value=1, max_value=4, value=3)
    job_satisfaction = st.number_input("Job Satisfaction (1-4)", min_value=1, max_value=4, value=3)
    monthly_income = st.number_input("Monthly Income", min_value=1000, max_value=50000, value=5000)
    monthly_rate = st.number_input("Monthly Rate", min_value=1000, max_value=100000, value=10000)
    num_companies_worked = st.number_input("Number of Companies Worked", min_value=0, max_value=20, value=5)
    performance_rating = st.number_input("Performance Rating (1-4)", min_value=1, max_value=4, value=3)
    relationship_satisfaction = st.number_input("Relationship Satisfaction (1-4)", min_value=1, max_value=4, value=3)
    stock_option_level = st.number_input("Stock Option Level (0-3)", min_value=0, max_value=3, value=1)
    training_times_last_year = st.number_input("Training Times Last Year", min_value=0, max_value=10, value=1)
    work_life_balance = st.number_input("Work-Life Balance (1-4)", min_value=1, max_value=4, value=3)
    years_at_company = st.number_input("Years at Company", min_value=0, max_value=40, value=5)
    years_since_last_promotion = st.number_input("Years Since Last Promotion", min_value=0, max_value=10, value=2)

    # Categorical inputs
    gender = st.selectbox("Gender", ["Male", "Female"] )
    business_travel = st.selectbox("Business Travel", ["Non-Travel", "Travel_Frequently", "Travel_Rarely"])
    department = st.selectbox("Department", ["Human Resources", "Research & Development", "Sales"])
    education_field = st.selectbox("Education Field", ["Human Resources", "Life Sciences", "Marketing", "Medical", "Other", "Technical Degree"])
    job_role = st.selectbox("Job Role", [
        "Healthcare Representative", "Human Resources", "Laboratory Technician", "Manager",
        "Manufacturing Director", "Research Director", "Research Scientist", "Sales Executive", "Sales Representative"
    ])
    marital_status = st.selectbox("Marital Status", ["Divorced", "Married", "Single"])
    overtime = st.selectbox("OverTime", ["No", "Yes"])

    # Build one-hot/dummy encoding for categorical features
    gender_num = 1 if gender == "Male" else 0

    bt_non_travel = 1 if business_travel == "Non-Travel" else 0
    bt_freq = 1 if business_travel == "Travel_Frequently" else 0
    bt_rare = 1 if business_travel == "Travel_Rarely" else 0

    dept_hr = 1 if department == "Human Resources" else 0
    dept_rd = 1 if department == "Research & Development" else 0
    dept_sales = 1 if department == "Sales" else 0

    ef_hr = int(education_field == "Human Resources")
    ef_ls = int(education_field == "Life Sciences")
    ef_mark = int(education_field == "Marketing")
    ef_med = int(education_field == "Medical")
    ef_other = int(education_field == "Other")
    ef_tech = int(education_field == "Technical Degree")

    jr_hr = int(job_role == "Human Resources")
    jr_health = int(job_role == "Healthcare Representative")
    jr_lab = int(job_role == "Laboratory Technician")
    jr_manager = int(job_role == "Manager")
    jr_mfg = int(job_role == "Manufacturing Director")
    jr_resdir = int(job_role == "Research Director")
    jr_research = int(job_role == "Research Scientist")
    jr_salexec = int(job_role == "Sales Executive")
    jr_salrep = int(job_role == "Sales Representative")

    ms_div = int(marital_status == "Divorced")
    ms_married = int(marital_status == "Married")
    ms_single = int(marital_status == "Single")

    ot_no = int(overtime == "No")
    ot_yes = int(overtime == "Yes")

    # Create the input vector in the exact feature order expected by the model
    input_vector = [
        age, daily_rate, distance_from_home, education, environment_satisfaction,
        gender_num, hourly_rate, job_involvement, job_satisfaction,
        monthly_income, monthly_rate, num_companies_worked, performance_rating,
        relationship_satisfaction, stock_option_level, training_times_last_year,
        work_life_balance, years_at_company, years_since_last_promotion,
        bt_non_travel, bt_freq, bt_rare,
        dept_hr, dept_rd, dept_sales,
        ef_hr, ef_ls, ef_mark, ef_med, ef_other, ef_tech,
        jr_health, jr_hr, jr_lab, jr_manager, jr_mfg, jr_resdir, jr_research, jr_salexec, jr_salrep,
        ms_div, ms_married, ms_single,
        ot_no, ot_yes
    ]

    # Debug: confirm shape
    st.write("Input vector:", input_vector)
    st.write("Input vector shape:", np.array(input_vector).reshape(1, -1).shape)
    
    # Prediction section
    if st.button("Predict"):
        input_arr = np.array(input_vector).reshape(1, -1)
        # Try sklearn-style predict first
        try:
            prediction = model.predict(input_arr)
        except TypeError:
            # Fallback to raw Booster DMatrix
            try:
                from xgboost import DMatrix
                dmatrix = DMatrix(input_arr)
                prediction = model.predict(dmatrix)
            except Exception as e:
                st.error(f"Prediction error: {e}")
                return
        st.write("Prediction:", prediction[0])
            # Interpret prediction
        if prediction[0] == 0:
         st.success("Prediction: No Attrition")
        else:
         st.error("Prediction: Attrition")


if __name__ == "__main__":
    main()