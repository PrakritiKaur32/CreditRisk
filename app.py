#1 Good (Lower risk) 0 Bad (Higher risk) 

import streamlit as st
import joblib   
import pandas as pd
import os

model=joblib.load(r"C:\Users\asus\OneDrive\Desktop\pandasDS\Credit Risk ML\extra_trees_credit_model.pkl")
# encoders={col : joblib.load(f"{col}_label_encoder.pkl") for col in ["Sex","Housing","Saving accounts","Checking account"]}

 

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

encoders = {
    col: joblib.load(os.path.join(BASE_DIR, f"{col}_label_encoder.pkl"))
    for col in ["Sex","Housing","Saving accounts","Checking account"]
}

st.title("Credit Risk Prediction")
st.write("Please enter the following details to predict the credit risk:")

age=st.number_input("Age", min_value=18, max_value=100, value=30)
sex=st.selectbox("Sex", ["male", "female"])
# job=st.selectbox("Job", [0,1,2,3])
job=st.number_input("Job", min_value=0, max_value=3, value=1)
housing=st.selectbox("Housing", ["own", "rent", "free"])
saving_accounts=st.selectbox("Saving accounts", ["little", "moderate", "rich", "quite rich"])
checking_account=st.selectbox("Checking account", ["little", "moderate", "rich"])
credit_amount=st.number_input("Credit amount", min_value=0, value=1000)
duration=st.number_input("Duration", min_value=1, value=12)

input_df=pd.DataFrame({
    "Age":[age],
    "Sex":[encoders["Sex"].transform([sex])[0]],
    "Job":[job],
    "Housing":[encoders["Housing"].transform([housing])[0]],
    "Saving accounts":[encoders["Saving accounts"].transform([saving_accounts])[0]],
    "Checking account":[encoders["Checking account"].transform([checking_account])[0]],
    "Credit amount":[credit_amount],
    "Duration":[duration]
})

if st.button("Predict"):
    pred=model.predict(input_df)[0]
    if pred==1:
        st.success("The credit risk is LOW (Good)")
    else:
        st.error("The credit risk is HIGH (Bad)")
        

                                                   
