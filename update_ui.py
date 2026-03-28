with open("D:/Bigdata/app.py", "w", encoding="utf-8") as f:
    f.write("""import streamlit as st
import pandas as pd
import pickle
import numpy as np

# --- Page Config ---
st.set_page_config(
    page_title="Healthcare AI | Readmission Predictor",
    page_icon="??",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- Custom CSS for Premium Dark/Neon Healthcare UI ---
st.markdown('''
    <style>
    /* Global Background */
    .stApp {
        background: linear-gradient(135deg, #0d1117 0%, #1e293b 100%);
        color: #f8fafc;
    }
    
    /* Headers and Text */
    h1, h2, h3, h4, p, span, div, label {
        color: #f8fafc;
    }
    
    /* Main Header */
    .main-header {
        text-align: center;
        color: #38bdf8 !important;
        margin-bottom: 30px;
        font-weight: 800;
        font-size: 40px;
        text-shadow: 0px 2px 10px rgba(56, 189, 248, 0.3);
    }

    /* Metric Cards */
    .metric-card {
        background: rgba(30, 41, 59, 0.6);
        border: 1px solid #334155;
        backdrop-filter: blur(10px);
        padding: 25px;
        border-radius: 12px;
        box-shadow: 0 8px 20px rgba(0,0,0,0.3);
        text-align: center;
        transition: transform 0.3s ease, border-color 0.3s ease;
    }
    .metric-card:hover {
        transform: translateY(-5px);
        border-color: #38bdf8;
    }
    .metric-title {
        color: #cbd5e1 !important;
        font-size: 15px;
        text-transform: uppercase;
        letter-spacing: 1.5px;
        margin-bottom: 10px;
    }
    .big-font {
        font-size: 32px !important;
        font-weight: 800;
        color: #38bdf8 !important;
        margin: 0;
    }
    
    /* Form Background */
    div[data-testid="stForm"] {
        background: rgba(30, 41, 59, 0.4);
        border: 1px solid #334155;
        border-radius: 12px;
        padding: 25px;
    }
    
    /* Sidebar */
    [data-testid="stSidebar"] {
        background-color: #0f172a;
        border-right: 1px solid #1e293b;
    }
    [data-testid="stSidebar"] p {
        color: #cbd5e1;
    }
    
    /* Button */
    .stButton>button {
        width: 100%;
        background: linear-gradient(90deg, #0ea5e9, #3b82f6);
        color: white !important;
        font-weight: bold;
        font-size: 16px;
        padding: 12px;
        border-radius: 8px;
        border: none;
        box-shadow: 0 4px 15px rgba(14, 165, 233, 0.4);
        transition: all 0.3s ease;
    }
    .stButton>button:hover {
        background: linear-gradient(90deg, #38bdf8, #60a5fa);
        box-shadow: 0 6px 20px rgba(56, 189, 248, 0.6);
        transform: scale(1.02);
    }
    
    /* Prediction Boxes */
    .prediction-box-high {
        background: linear-gradient(135deg, #450a0a, #7f1d1d);
        border-left: 6px solid #f87171;
        padding: 20px;
        border-radius: 8px;
        margin-top: 20px;
        box-shadow: 0 4px 10px rgba(0,0,0,0.4);
    }
    .prediction-box-low {
        background: linear-gradient(135deg, #064e3b, #14532d);
        border-left: 6px solid #4ade80;
        padding: 20px;
        border-radius: 8px;
        margin-top: 20px;
        box-shadow: 0 4px 10px rgba(0,0,0,0.4);
    }
    
    /* Tabs Overrides */
    .stTabs [data-baseweb="tab-list"] {
        gap: 15px;
    }
    .stTabs [data-baseweb="tab"] {
        background-color: transparent;
        color: #94a3b8;
    }
    .stTabs [aria-selected="true"] {
        color: #38bdf8 !important;
        border-bottom-color: #38bdf8 !important;
    }
    </style>
''', unsafe_allow_html=True)

# --- Load model and encoders ---
@st.cache_resource
def load_assets():
    with open("diabetic_xgboost_model.pkl", "rb") as f:
        data = pickle.load(f)
    return data["model"], data["label_encoders"], data["columns"]

try:
    model, encoders, columns = load_assets()
except Exception as e:
    st.error("Error loading model. Please ensure 'diabetic_xgboost_model.pkl' exists in the directory.")
    st.stop()

# --- Sidebar ---
with st.sidebar:
    st.markdown("<h1>??</h1>", unsafe_allow_html=True)
    st.title("Healthcare AI Analytics")
    st.markdown("---")
    st.markdown('''
    ### ????? About this Tool
    This application uses an **Apache PySpark** data pipeline and an **XGBoost Machine Learning** model to flag patients at high risk of 30-day hospital readmission based on their clinical profile.
    
    **Model Specs:**
    - **Architecture:** Gradient Boosted Trees (XGBoost)
    - **Processing:** PySpark Distributed Engine
    - **Accuracy:** ~88.78%
    ''')
    st.markdown("---")
    st.caption("Powered by Streamlit & Big Data Tech")


# --- Main Header ---
st.markdown("<h1 class='main-header'>?? Advanced Patient Readmission Predictor</h1>", unsafe_allow_html=True)

# --- Metric Cards ---
col_m1, col_m2, col_m3 = st.columns(3)
with col_m1:
    st.markdown('''
    <div class="metric-card">
        <div class="metric-title">Total Records Processed</div>
        <p class="big-font">101,766</p>
    </div>
    ''', unsafe_allow_html=True)
with col_m2:
    st.markdown('''
    <div class="metric-card">
        <div class="metric-title">Model Accuracy</div>
        <p class="big-font">88.78%</p>
    </div>
    ''', unsafe_allow_html=True)
with col_m3:
    st.markdown('''
    <div class="metric-card">
        <div class="metric-title">Pipeline Engine</div>
        <p class="big-font" style="color: #4ade80 !important;">Apache PySpark</p>
    </div>
    ''', unsafe_allow_html=True)

st.markdown("<br><br>", unsafe_allow_html=True)

# --- Tabs ---
tab1, tab2 = st.tabs(["?? Live Patient Screening", "?? Model Performance Dashboard"])

with tab1:
    st.markdown("### Patient Intake Form")
    st.write("Enter the patient's critical clinical details to generate a real-time risk assessment.")

    # Initialize defaults
    inputs = {}
    for col in columns:
        if col in encoders:
            inputs[col] = encoders[col].classes_[0]
        else:
            inputs[col] = 0.0

    # Clean UI Form
    with st.form("patient_form"):
        # Section 1: Admission Details
        st.markdown("#### 1. Admission & Hospitalization History")
        col1, col2 = st.columns(2)
        
        inputs['number_inpatient'] = col1.slider("Inpatient Visits (Past Year)", min_value=0, max_value=20, value=0, help="Number of hospital admissions in the past 12 months.")
        inputs['number_emergency'] = col2.slider("Emergency Room Visits (Past Year)", min_value=0, max_value=20, value=0)
        
        inputs['time_in_hospital'] = col1.number_input("Current Time in Hospital (Days)", min_value=1, max_value=14, value=3)
        inputs['discharge_disposition_id'] = col2.selectbox("Planned Discharge Disposition ID", options=range(1, 30), index=0, help="Code for where patient is being sent (1=Home, 11=Transfer, etc.)")

        st.markdown("<hr/>", unsafe_allow_html=True)
        
        # Section 2: Clinical Data
        st.markdown("#### 2. Clinical Indicators & Treatment")
        col3, col4 = st.columns(2)
        
        inputs['number_diagnoses'] = col3.number_input("Number of Diagnoses Entered", min_value=1, max_value=16, value=5)
        
        inputs['max_glu_serum'] = col4.selectbox(
            "Max Glucose Serum Result", 
            options=list(encoders['max_glu_serum'].classes_) if 'max_glu_serum' in encoders else ["None"],
            help="High glucose levels can indicate severe complications."
        )

        inputs['diabetesMed'] = col3.radio(
            "Is the patient prescribed Diabetes Medication?", 
            options=list(encoders['diabetesMed'].classes_) if 'diabetesMed' in encoders else ["No", "Yes"],
            horizontal=True
        )
        
        inputs['change'] = col4.radio(
            "Was there a Change in Medication?", 
            options=list(encoders['change'].classes_) if 'change' in encoders else ["No", "Ch"],
            help="'Ch' indicates a dosage change or drug swap.",
            horizontal=True
        )
        
        st.markdown("<br>", unsafe_allow_html=True)
        submit = st.form_submit_button("?? Generate AI Risk Assessment")

    if submit:
        # Show a cool spinner
        with st.spinner('Analyzing patient data utilizing distributed PySpark model...'):
            try:
                user_df = pd.DataFrame([inputs])
                
                # Encode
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
                
                # Predict
                prediction = model.predict(user_df)[0]
                probabilities = model.predict_proba(user_df)[0]
                prob_readmit = probabilities[1] 
                
                # Beautiful Results Output
                if prediction == 1:
                    st.markdown(f'''
                    <div class="prediction-box-high">
                        <h2 style="color: #fca5a5; margin-top: 0;">?? HIGH RISK ALERT</h2>
                        <p style="font-size: 18px; margin-bottom: 5px;">This patient has a <strong>{prob_readmit*100:.1f}% probability</strong> of early hospital readmission (< 30 days).</p>
                        <p style="font-size: 14px; color: #fecaca;"><strong>Recommendation:</strong> Schedule follow-up consultations within 14 days and initiate post-discharge care protocols.</p>
                    </div>
                    ''', unsafe_allow_html=True)
                else:
                    st.markdown(f'''
                    <div class="prediction-box-low">
                        <h2 style="color: #86efac; margin-top: 0;">? STANDARD CARE</h2>
                        <p style="font-size: 18px; margin-bottom: 5px;">This patient is at low risk of early readmission. Confidence: <strong>{(1-prob_readmit)*100:.1f}%</strong>.</p>
                        <p style="font-size: 14px; color: #bbf7d0;"><strong>Recommendation:</strong> Proceed with standard discharge instructions.</p>
                    </div>
                    ''', unsafe_allow_html=True)
                    
            except Exception as e:
                st.error(f"Error making prediction: {str(e)}")


with tab2:
    st.markdown("### ?? Model Evaluation Metrics")
    st.write("Visualizations generated directly from the PySpark + XGBoost training pipeline assessing the model's validity against historical hospital data.")
    
    st.markdown("<hr/>", unsafe_allow_html=True)
    
    r1c1, r1c2 = st.columns(2)
    with r1c1:
        st.markdown("#### Feature Influence (Top KPIs)")
        st.caption("How strongly each patient metric impacts the AI's final decision.")
        try:
            st.image("feature_importance.png", use_container_width=True)
        except:
            st.error("feature_importance.png not found.")
            
    with r1c2:
        st.markdown("#### ROC Curve (AUC Score)")
        st.caption("Illustrates the diagnostic capability and discrimination threshold of the model.")
        try:
            st.image("roc_curve.png", use_container_width=True)
        except:
            st.error("roc_curve.png not found.")

    st.markdown("<hr/>", unsafe_allow_html=True)
            
    r2c1, r2c2 = st.columns(2)
    with r2c1:
        st.markdown("#### Model Confusion Matrix")
        st.caption("True Positives vs False Positives tracking.")
        try:
            st.image("confusion_matrix.png", use_container_width=True)
        except:
            st.error("confusion_matrix.png not found.")
            
    with r2c2:
        st.markdown("#### Precision vs. Recall")
        st.caption("Validating the model's performance on finding high-risk cases in imbalanced data.")
        try:
            st.image("precision_recall_curve.png", use_container_width=True)
        except:
            st.error("precision_recall_curve.png not found.")
""")
