import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder, FunctionTransformer
from sklearn.impute import SimpleImputer

def clean_data(df):
    """
    Perform initial data cleaning.
    
    Args:
        df (pd.DataFrame): Raw DataFrame.
        
    Returns:
        pd.DataFrame: Cleaned DataFrame.
    """
    df = df.copy()

    if 'customerID' in df.columns:
        df = df.drop('customerID', axis=1)
    
    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
    
    # Handle missing values by imputing with median
    if df['TotalCharges'].isnull().sum() > 0:
        df['TotalCharges'] = df['TotalCharges'].fillna(df['TotalCharges'].median())
        
    df['SeniorCitizen'] = df['SeniorCitizen'].map({0: 'No', 1: 'Yes'})
    
    return df

def get_feature_lists(df):
    """
    Identify numerical and categorical features.
    Assumes 'Churn' is the target.
    
    Args:
        df (pd.DataFrame): The dataframe (without target ideally, or we filter it out).
        
    Returns:
        tuple: (numeric_features, categorical_features)
    """
    cols = [c for c in df.columns if c != 'Churn']
    
    numeric_features = ['tenure', 'MonthlyCharges', 'TotalCharges']
    categorical_features = [c for c in cols if c not in numeric_features]
    
    return numeric_features, categorical_features

def create_preprocessor(numeric_features, categorical_features):
    """
    Create a scikit-learn ColumnTransformer for preprocessing.
    
    Args:
        numeric_features (list): List of numeric feature names.
        categorical_features (list): List of categorical feature names.
        
    Returns:
        ColumnTransformer: Predifined preprocessor.
    """
    
    numeric_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])
    
    categorical_transformer = Pipeline(steps=[
        # Impute with constant just in case, though usually not needed for this dataset
        ('imputer', SimpleImputer(strategy='constant', fill_value='Missing')), 
        ('onehot', OneHotEncoder(drop='first', handle_unknown='ignore'))
    ])
    
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, numeric_features),
            ('cat', categorical_transformer, categorical_features)
        ]
    )
    
    return preprocessor

if __name__ == "__main__":
    # Simple test
    try:
        data = {
            'customerID': ['1', '2'],
            'tenure': [12, 24],
            'MonthlyCharges': [50.0, 70.0],
            'TotalCharges': ['600.0', ' '], # Test coercion
            'SeniorCitizen': [0, 1],
            'Partner': ['Yes', 'No'],
            'Churn': ['No', 'Yes']
        }
        df = pd.DataFrame(data)
        cleaned_df = clean_data(df)
        print("Cleaned Data dtypes:\n", cleaned_df.dtypes)
        print("Cleaned Data head:\n", cleaned_df.head())
        
        num_feats, cat_feats = get_feature_lists(cleaned_df)
        print("Numeric:", num_feats)
        print("Categorical:", cat_feats)
        
        preprocessor = create_preprocessor(num_feats, cat_feats)
        # Fit transform on X (drop Churn)
        X = cleaned_df.drop('Churn', axis=1)
        X_processed = preprocessor.fit_transform(X)
        print("Processed shape:", X_processed.shape)
        
    except Exception as e:
        print(f"Error: {e}")
