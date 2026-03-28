import streamlit as st
import pandas as pd
import pickle
import numpy as np

st.set_page_config(layout="wide", page_title="?? Readmission Predictor")

# Load model and encoders
@st.cache_resource
def load_assets():
    with open("diabetic_xgboost_model.pkl", "rb") as f:
        data = pickle.load(f)
    return data["model"], data["label_encoders"], data["columns"]

model, encoders, columns = load_assets()

st.title("?? Diabetes Readmission Predictor (<30 Days)")

# Create tabs to separate prediction and model info
tab1, tab2 = st.tabs(["?? Patient Prediction", "?? Model Performance & Insights"])

with tab1:
    st.write("Enter the most critical patient data to predict the likelihood of early readmission.")

    # Initialize all features with default values to satisfy the model schema
    inputs = {}
    for col in columns:
        if col in encoders:
            inputs[col] = encoders[col].classes_[0]  # default categorical
        else:
            inputs[col] = 0.0  # default numeric

    # Create a clean UI for the top high-impact features
    with st.form("patient_form"):
        st.subheader("Key Patient Features")
        st.markdown("These top features have the highest impact on readmission likelihood based on our trained model.")
        
        col1, col2 = st.columns(2)
        
        inputs['number_inpatient'] = col1.number_input("Number of Inpatient Visits (Previous Year)", min_value=0, max_value=50, value=0)
        inputs['time_in_hospital'] = col2.number_input("Time in Hospital (Days)", min_value=1, max_value=14, value=3)
        inputs['number_emergency'] = col1.number_input("Number of Emergency Visits (Previous Year)", min_value=0, max_value=50, value=0)
        inputs['number_diagnoses'] = col2.number_input("Number of Diagnoses", min_value=1, max_value=20, value=5)
        inputs['discharge_disposition_id'] = col1.number_input("Discharge Disposition ID", min_value=1, max_value=30, value=1)
        
        inputs['diabetesMed'] = col2.selectbox(
            "Diabetes Medication Prescribed?", 
            options=list(encoders['diabetesMed'].classes_) if 'diabetesMed' in encoders else ["No", "Yes"],
            index=1 if 'diabetesMed' in encoders else 0
        )
        
        inputs['change'] = col1.selectbox(
            "Change in Diabetic Medications?", 
            options=list(encoders['change'].classes_) if 'change' in encoders else ["No", "Ch"]
        )
        
        inputs['max_glu_serum'] = col2.selectbox(
            "Max Glucose Serum Result", 
            options=list(encoders['max_glu_serum'].classes_) if 'max_glu_serum' in encoders else ["None"]
        )
        
        submit = st.form_submit_button("Predict Readmission")

    if submit:
        try:
            user_df = pd.DataFrame([inputs])
            
            for col in columns:
                if col in encoders:
                    val = str(user_df[col].iloc[0])
                    if val in encoders[col].classes_:
                        user_df[col] = encoders[col].transform([val])[0]
                    else:
                        user_df[col] = 0
                else:
                    user_df[col] = pd.to_numeric(user_df[col], errors='coerce').fillna(0)

            user_df = user_df[columns]
            prediction = model.predict(user_df)[0]
            probabilities = model.predict_proba(user_df)[0]
            prob_readmit = probabilities[1] 
            
            st.divider()
            if prediction == 1:
                st.error(f"?? High Risk: Patient is likely to be readmitted within 30 days! (Confidence: {prob_readmit*100:.2f}%)")
            else:
                st.success(f"? Low Risk: Patient is unlikely to be readmitted within 30 days. (Confidence: {(1-prob_readmit)*100:.2f}%)")
                
        except Exception as e:
            st.error(f"Error making prediction: {str(e)}")

with tab2:
    st.header("Model Evaluation & Metrics")
    st.markdown("""
    This advanced extreme gradient boosting (**XGBClassifier**) model was trained on the UCI Diabetes Readmission dataset.
    - **Target Variable:** Binary Classification (`Early Readmission <30 days` vs `Others`)
    - **Performance Accuracy:** ~88.78%
    """)
    
    st.divider()
    
    # Display the plots in a grid format
    row1_col1, row1_col2 = st.columns(2)
    
    with row1_col1:
        st.subheader("Confusion Matrix")
        st.markdown("Shows heavily imbalanced learning handling. High true negatives against the difficult minor class (<30 days).")
        try:
            st.image("confusion_matrix.png", use_container_width=True)
        except:
            st.warning("Chart not found.")
            
    with row1_col2:
        st.subheader("ROC Curve")
        st.markdown("Measures the model's ability to discriminate between the two classes globally across thresholds.")
        try:
            st.image("roc_curve.png", use_container_width=True)
        except:
            st.warning("Chart not found.")

    st.divider()
    
    row2_col1, row2_col2 = st.columns(2)
    
    with row2_col1:
        st.subheader("Precision-Recall Curve")
        st.markdown("A crucial metric for clinical datasets displaying the tradeoff between capturing all high-risk patients versus false alarms.")
        try:
            st.image("precision_recall_curve.png", use_container_width=True)
        except:
            st.warning("Chart not found.")
            
    with row2_col2:
        st.subheader("Top Feature Importances")
        st.markdown("The most influential patient data factors the AI relies on to predict early readmission.")
        try:
            st.image("feature_importance.png", use_container_width=True)
        except:
            st.warning("Chart not found.")
