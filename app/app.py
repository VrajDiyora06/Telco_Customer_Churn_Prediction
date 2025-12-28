import streamlit as st
import pandas as pd
import joblib
import os

# Helper to load model
@st.cache_resource
def load_churn_model():
    model_path = os.path.join(os.path.dirname(__file__), '../model/churn_pipeline.pkl')
    try:
        model = joblib.load(model_path)
        return model
    except FileNotFoundError:
        st.error("Model file not found. Please train the model first.")
        return None

def main():
    st.set_page_config(page_title="Telco Customer Churn Prediction", page_icon="🔮")
    
    st.title("🔮 Telco Customer Churn Prediction")
    st.write("Enter customer details to predict the likelihood of churn.")
    
    # Custom CSS for Premium Look
    st.markdown("""
    <style>
        /* General styling - Mesh Gradient Background */
        .stApp {
            background-color: #FAACA8;
            background-image: linear-gradient(19deg, #FAACA8 0%, #DDD6F3 100%);
            font-family: 'Inter', sans-serif;
        }
        
        /* Headers */
        h1 {
            color: #2c3e50;
            font-weight: 800;
            text-align: center;
            padding: 20px;
            text-shadow: 2px 2px 4px rgba(0,0,0,0.1);
        }
        
        h3 {
            color: #4b6cb7;
            /* border-bottom removed as requested */
            padding-bottom: 10px;
            margin-top: 30px;
            margin-bottom: 25px; /* Added spacing to prevent overlap */
            font-weight: 700;
        }
        
        /* Card effect for inputs with colorful top border */
        div.stSelectbox, div.stNumberInput, div.stTextInput {
            background-color: rgba(255, 255, 255, 0.9);
            padding: 15px;
            border-radius: 12px;
            box-shadow: 0 10px 15px rgba(0,0,0,0.1);
            border-top: 5px solid #FF4B4B; /* Brand color accent */
            transition: transform 0.3s ease, box-shadow 0.3s ease;
        }
        
        div.stSelectbox:hover, div.stNumberInput:hover, div.stTextInput:hover {
            transform: translateY(-5px);
            box-shadow: 0 15px 25px rgba(0,0,0,0.2);
            border-top-color: #4b6cb7; /* Hover accent change */
        }

        /* Force text color to black for all inputs and labels inside cards */
        div.stSelectbox label, div.stNumberInput label, div.stTextInput label,
        div.stSelectbox div[data-baseweb="select"] div, 
        div.stNumberInput input, div.stTextInput input {
            color: #2c3e50 !important;
            font-weight: 500;
        }

        /* Fix for numeric input background in dark mode */
        div.stNumberInput div[data-baseweb="input"] {
            background-color: #ffffff !important;
            border: 1px solid #ddd;
            border-radius: 8px;
            color: black !important;
        }
        
        div.stNumberInput input {
            color: black !important;
            background-color: #ffffff !important;
            -webkit-text-fill-color: black !important;
            caret-color: black !important;
        }
        
        /* Hide the +/- buttons as requested */
        div.stNumberInput button {
            display: none !important;
        }
        
        /* Hover effect for select boxes */
        div[data-baseweb="select"] > div, 
        div[data-baseweb="base-input"] > div {
            border-radius: 8px;
            cursor: pointer;
            border: 1px solid #ddd; /* Visible border as requested */
            background-color: #f8f9fa;
        }

        div[data-baseweb="select"] > div:hover, 
        div[data-baseweb="base-input"] > div:hover {
            border-color: #4b6cb7;
            background-color: white;
        }
        
        /* Button Styling - Vibrant Gradient */
        div.stButton > button {
            background: linear-gradient(to right, #ee0979, #ff6a00);
            color: white;
            border: none;
            padding: 15px 30px;
            border-radius: 30px;
            font-size: 18px;
            font-weight: bold;
            box-shadow: 0 5px 15px rgba(238, 9, 121, 0.4);
            cursor: pointer !important;
            width: 100%;
            transition: all 0.4s ease;
            text-transform: uppercase;
            letter-spacing: 1px;
        }
        
        div.stButton > button:hover {
            transform: scale(1.02);
            box-shadow: 0 8px 25px rgba(238, 9, 121, 0.6);
            background: linear-gradient(to right, #ff6a00, #ee0979);
        }
        
        /* Result Alerts */
        div[data-baseweb="notification"] {
            border-radius: 12px;
            box-shadow: 0 4px 10px rgba(0,0,0,0.1);
            border-left: 8px solid;
            font-weight: 600;
        }

        /* ---------------------------------------------------- */
        /* FIXES FOR USER REQUESTS (Headers, Arrows, Borders, Menu) */
        
        /* Force Headers to be Black/Dark */
        /* Force Headers and Text to be Black/Dark */
        h1, h2, h3, h4, h5, h6,
        .stMarkdown h1, .stMarkdown h2, .stMarkdown h3,
        p, li, .stMarkdown li, div.stMarkdown, span {
            color: #2c3e50 !important;
            text-shadow: none !important;
        }
        
        /* 2. Fix Dropdown Arrow Visibility */
        div[data-baseweb="select"] svg {
            fill: #2c3e50 !important;
        }
        
        /* 3. Standardize Borders for Inputs - Strict Unification */
        div[data-baseweb="input"], 
        div[data-baseweb="select"] > div,
        div.stNumberInput div[data-baseweb="input"] {
            border: 1px solid #999 !important;
            border-radius: 6px !important;
            background-color: #ffffff !important;
            box-shadow: none !important;
            /* opacity: 1 !important; REMOVED to allow disabled state styling */
            min-height: 45px !important;
            height: 45px !important;
            display: flex !important;
            align-items: center !important;
            padding-left: 10px !important; /* Ensure simplified alignment */
        }
        
        /* Fix the ugly number input spinners */
        input[type=number]::-webkit-inner-spin-button, 
        input[type=number]::-webkit-outer-spin-button { 
            -webkit-appearance: none; 
            margin: 0; 
        }
        input[type=number] {
            -moz-appearance: textfield; /* Firefox */
            font-size: 16px !important; /* Match dropdown text */
            color: #2c3e50 !important;
            font-weight: 500 !important;
            padding: 0 !important; /* Remove default padding inside input */
            height: 100% !important;
        }

        /* 4. Fix Dropdown Menu Background (Popovers) */
        ul[data-baseweb="menu"] {
            background-color: #ffffff !important;
        }
        
        ul[data-baseweb="menu"] li {
            background-color: #ffffff !important;
            color: #2c3e50 !important;
        }
        
        ul[data-baseweb="menu"] li:hover,
        ul[data-baseweb="menu"] li[aria-selected="true"] {
            background-color: #f0f2f6 !important;
            color: #ff4b4b !important;
        }
        
        div[data-baseweb="select"] span {
            color: #2c3e50 !important;
            font-weight: 500;
        }

        /* 5. Simplified Button Styling - High Visibility CTA */
        div.stButton > button {
            background: linear-gradient(to right, #FF512F 0%, #DD2476 51%, #FF512F 100%) !important; /* Premium Berry Gradient */
            color: white !important;
            border: none !important;
            padding: 15px 30px;
            border-radius: 50px !important; /* Pill shape for modern look */
            font-size: 20px !important;
            font-weight: 700 !important;
            box-shadow: 0 4px 15px rgba(221, 36, 118, 0.4) !important;
            width: 100%;
            transition: 0.5s;
            background-size: 200% auto !important;
            text-transform: uppercase;
            letter-spacing: 1px;
        }
        
        div.stButton > button:hover {
            background-position: right center !important; /* change the direction of the change here */
            color: #fff !important;
            transform: translateY(-2px);
            box-shadow: 0 6px 20px rgba(221, 36, 118, 0.6) !important;
            text-decoration: none !important;
        }
        
        /* Force text inside button to be white */
        div.stButton > button p, div.stButton > button div {
            color: white !important;
        }
        /* Force Dropdown Menu to be White (Aggressive Selector) */
        div[data-baseweb="popover"],
        div[data-baseweb="popover"] > div,
        div[data-baseweb="menu"],
        div[data-baseweb="menu"] > div {
            background-color: #ffffff !important;
            color: #2c3e50 !important;
        }
        
        /* Dropdown Options */
        li[role="option"] {
            background-color: #ffffff !important;
            color: #2c3e50 !important;
        }
        
        li[role="option"]:hover, li[role="option"][aria-selected="true"] {
            background-color: #f0f2f6 !important;
            color: #ff4b4b !important;
        }

        /* DULL START for Disabled Inputs - PREMIUM SOFT GREY */
        /* DULL START for Disabled Inputs - PREMIUM SOFT GREY */
        div[data-baseweb="select"] > div[aria-disabled="true"],
        div[data-baseweb="input"] > div[disabled],
        input:disabled {
            background-color: #F4F6F8 !important; /* Very soft premium grey */
            color: #9CACBF !important; /* Soft muted blue-grey text */
            cursor: not-allowed !important;
            border-color: #E2E8F0 !important;
            opacity: 1 !important; /* Force visibility */
            -webkit-text-fill-color: #9CACBF !important;
            font-style: italic;
        }
        /* ---------------------------------------------------- */
    </style>
    """, unsafe_allow_html=True)
    
    model = load_churn_model()
    
    if model is None:
        return

    # Helper: Identify Potential Churn Risks
    def identify_churn_risks(data):
        reasons = []
        # Contract Type (High Impact)
        if data['Contract'][0] == "Month-to-month":
            reasons.append("Contract is Month-to-month (Short-term)")
            
        # Tenure
        if data['tenure'][0] < 12:
            reasons.append("New Customer (Tenure < 12 months)")
            
        # Internet Service
        if data['InternetService'][0] == "Fiber optic":
            reasons.append("Fiber optic service (History of higher churn rates)")
            
        # Support Services
        if data['OnlineSecurity'][0] == "No":
            reasons.append("Lacks Online Security")
        if data['TechSupport'][0] == "No":
            reasons.append("Lacks Tech Support")
            
        # Payment Info
        if data['PaymentMethod'][0] == "Electronic check":
            reasons.append("Payment Method: Electronic check")
        if data['MonthlyCharges'][0] > 70:
            reasons.append(f"High Monthly Charges (${data['MonthlyCharges'][0]:.2f})")
            
        return reasons

    # Using st.container to organize, but avoiding st.form to allow dynamic updates
    # Input Fields
    st.subheader("Customer Demographics")
    col1, col2 = st.columns(2)
    with col1:
        senior_citizen = st.selectbox("Senior Citizen", ["No", "Yes"])
        partner = st.selectbox("Partner", ["Yes", "No"])
    with col2:
        gender = st.selectbox("Gender", ["Male", "Female"])
        dependents = st.selectbox("Dependents", ["Yes", "No"])
        
    st.subheader("Service Details")
    col3, col4 = st.columns(2)
    
    with col3:
        tenure = st.number_input("Tenure (Months)", min_value=0, max_value=100, value=12)
        phone_service = st.selectbox("Phone Service", ["No", "Yes"])
        
        # Multiple Lines Logic
        if phone_service == "No":
            ml_options = ["No phone service"]
            ml_disabled = True
        else:
            ml_options = ["No", "Yes"]
            ml_disabled = False
            
        multiple_lines = st.selectbox("Multiple Lines", ml_options, disabled=ml_disabled, key="multiple_lines")

        internet_service = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
        
        # Internet Dependents Logic Helper
        if internet_service == "No":
            inet_options = ["No internet service"]
            inet_disabled = True
        else:
            inet_options = ["No", "Yes"]
            inet_disabled = False

        online_security = st.selectbox("Online Security", inet_options, disabled=inet_disabled, key="online_security")

    with col4:
        online_backup = st.selectbox("Online Backup", inet_options, disabled=inet_disabled, key="online_backup")
        device_protection = st.selectbox("Device Protection", inet_options, disabled=inet_disabled, key="device_protection")
        tech_support = st.selectbox("Tech Support", inet_options, disabled=inet_disabled, key="tech_support")
        streaming_tv = st.selectbox("Streaming TV", inet_options, disabled=inet_disabled, key="streaming_tv")
        streaming_movies = st.selectbox("Streaming Movies", inet_options, disabled=inet_disabled, key="streaming_movies")


    st.subheader("Account Details")
    col5, col6 = st.columns(2)
    with col5:
        contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
        paperless_billing = st.selectbox("Paperless Billing", ["Yes", "No"])
        payment_method = st.selectbox("Payment Method", [
            "Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"
        ])
    with col6:
        monthly_charges = st.number_input("Monthly Charges ($)", min_value=0.0, value=50.0)
        total_charges = st.number_input("Total Charges ($)", min_value=0.0, value=500.0)
        
    st.divider()
    
    if st.button("Predict Churn"):
        input_data = {
            'gender': [gender],
            'SeniorCitizen': [senior_citizen],
            'Partner': [partner],
            'Dependents': [dependents],
            'tenure': [tenure],
            'PhoneService': [phone_service],
            'MultipleLines': [multiple_lines],
            'InternetService': [internet_service],
            'OnlineSecurity': [online_security],
            'OnlineBackup': [online_backup],
            'DeviceProtection': [device_protection],
            'TechSupport': [tech_support],
            'StreamingTV': [streaming_tv],
            'StreamingMovies': [streaming_movies],
            'Contract': [contract],
            'PaperlessBilling': [paperless_billing],
            'PaymentMethod': [payment_method],
            'MonthlyCharges': [monthly_charges],
            'TotalCharges': [total_charges]
        }
        
        df_input = pd.DataFrame(input_data)
        
        try:
            prediction = model.predict(df_input)[0]
            probability = model.predict_proba(df_input)[0][1]
            
            if prediction == 1:
                st.error(f"**Prediction: CHURN** (Probability: {probability:.2%})")
                st.write("This customer is likely to churn. Consider offering incentives.")
                
                # Show Reasons
                risks = identify_churn_risks(input_data)
                if risks:
                    st.markdown("### ⚠️ Potential Risk Factors:")
                    for risk in risks:
                        st.markdown(f"- {risk}")
            else:
                st.success(f"**Prediction: NO CHURN** (Probability: {probability:.2%})")
                st.write("This customer is likely to stay.")
                
        except Exception as e:
            st.error(f"Error during prediction: {e}")

if __name__ == "__main__":
    main()
