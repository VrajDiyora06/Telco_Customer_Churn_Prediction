# Telco Customer Churn Prediction Pipeline

## 📌 Project Overview
The **Telco Customer Churn Prediction** project is an end-to-end data science solution designed to identify customers at risk of cancelling their service ("churning"). By leveraging machine learning, this pipeline helps businesses proactively retain customers through targeted interventions.

The project includes:
- **Data Processing**: Cleaning, feature engineering, and preprocessing.
- **Model Training**: A robust Scikit-Learn pipeline (using GridSearch for optimization).
- **Interactive UI**: A user-friendly Streamlit web application for real-time predictions.
- **Explainability**: Logic-based reasoning to explain *why* a customer might churn.

## 🎯 Business Objective
- **Goal**: Predict customer churn with high **Recall** (minimizing false negatives) to ensure at-risk customers are identified.
- **Value**: Reducing churn increases Lifetime Value (LTV) and profitability. The application provides actionable insights (e.g., "Contract is Month-to-month") to guide retention teams.

## 📂 Project Structure
```
customer-churn-pipeline/
├── app/
│   └── app.py              # Streamlit Web Application
├── data/
│   └── raw/                # Raw CSV data
├── model/
│   ├── churn_pipeline.pkl  # Trained Model Artifact
│   └── model_card.md       # Model Performance Report
├── src/
│   ├── data_loader.py      # Data ingestion logic
│   ├── preprocessing.py    # Cleaning & Feature Engineering
│   └── train_model.py      # Training & Evaluation Script
├── requirements.txt        # Python Dependencies
├── README.md               # Project Documentation
└── .agent/                 # Agent configuration (internal)
```

## 🚀 Setup Instructions

### 1. Prerequisites
- Python 3.8+
- [Git](https://git-scm.com/)

### 2. Installation
Clone the repository and install dependencies:
```bash
git clone <repository_url>
cd customer-churn-pipeline

# Create virtual environment (optional but recommended)
python -m venv venv
# Windows:
venv\Scripts\activate
# Mac/Linux:
source venv/bin/activate

# Install requirements
pip install -r requirements.txt
```

## 🛠️ Usage

### 1. Train the Model
To retrain the model from scratch (dataset required in `data/raw/`):
```bash
python src/train_model.py
```
*Outputs a trained model to `model/churn_pipeline.pkl`.*

### 2. Run the Web App
Launch the Streamlit dashboard:
```bash
streamlit run app/app.py
```
The app will open in your browser at `http://localhost:8501`.

## 📊 Model details
- **Algorithm**: The pipeline compares Logistic Regression, Random Forest, and Gradient Boosting, selecting the best one based on **Recall**.
- **Preprocessing**: 
    - Median imputation for numerical values.
    - OneHotEncoding for categorical variables.
- **Key Features**: Tenure, Contract Type, Monthly Charges, Internet Service, Payment Method.

## ⚠️ Risk Factors & Explainability
The application includes a heuristic engine that flags high-risk customers based on:
- **Contract Type**: Month-to-month contracts are high risk.
- **Tenure**: New customers (<1 year) are more volatile.
- **Service**: Fiber optic users often have higher churn rates.
- **Logic**: These rules are applied post-prediction to provide context to the user.

## 📝 License
[MIT](LICENSE)
