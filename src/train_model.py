import pandas as pd
import numpy as np
import joblib
import os
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import recall_score, roc_auc_score, accuracy_score, classification_report, confusion_matrix

from data_loader import load_data
from preprocessing import clean_data, get_feature_lists, create_preprocessor

# Configuration
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "../data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv")
MODEL_SAVE_PATH = os.path.join(BASE_DIR, "../model/churn_pipeline.pkl")
RANDOM_STATE = 42

def train_and_evaluate():
    # 1. Load Data
    print(f"Loading data from {DATA_PATH}...")
    df = load_data(DATA_PATH)
    
    # 2. Clean Data
    print("Cleaning data...")
    df_clean = clean_data(df)
    
    # 3. Target Encoding
    df_clean['Churn'] = df_clean['Churn'].map({'Yes': 1, 'No': 0})
    
    # Separate X and y
    X = df_clean.drop('Churn', axis=1)
    y = df_clean['Churn']
    
    # 4. Split Data
    # 80-20 split, stratified by y
    print("Splitting data...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )
    
    # 5. Preprocessor
    num_feats, cat_feats = get_feature_lists(X)
    preprocessor = create_preprocessor(num_feats, cat_feats)
    
    # 6. Model Definition & Comparison
    print("Defining models...")
    
    # Note: We prioritize Recall (finding churners).
    models = {
        'LogisticRegression': {
            'model': LogisticRegression(random_state=RANDOM_STATE, max_iter=1000, class_weight='balanced'),
            'params': {
                'classifier__C': [0.1, 1, 10],
                'classifier__solver': ['liblinear', 'lbfgs']
            }
        },
        'RandomForest': {
            'model': RandomForestClassifier(random_state=RANDOM_STATE, class_weight='balanced'),
            'params': {
                'classifier__n_estimators': [100, 200],
                'classifier__max_depth': [10, 20, None],
                'classifier__min_samples_split': [2, 5]
            }
        },
        'GradientBoosting': {
            'model': GradientBoostingClassifier(random_state=RANDOM_STATE),
            'params': {
                'classifier__n_estimators': [100, 200],
                'classifier__learning_rate': [0.05, 0.1],
                'classifier__max_depth': [3, 5]
            }
        }
    }
    
    results = []
    best_model_overall = None
    best_score_overall = -1
    
    for name, config in models.items():
        print(f"\nTraining {name} with GridSearch...")
        pipeline = Pipeline(steps=[
            ('preprocessor', preprocessor),
            ('classifier', config['model'])
        ])
        
        # Grid Search optimized for recall
        grid = GridSearchCV(pipeline, config['params'], cv=5, scoring='recall', n_jobs=-1, verbose=1)
        grid.fit(X_train, y_train)
        
        # Best model from grid
        best_model = grid.best_estimator_
        
        # Evaluate on Test Set
        y_pred = best_model.predict(X_test)
        y_prob = best_model.predict_proba(X_test)[:, 1] if hasattr(best_model, "predict_proba") else [0]*len(y_test)
        
        recall = recall_score(y_test, y_pred)
        roc_auc = roc_auc_score(y_test, y_prob)
        accuracy = accuracy_score(y_test, y_pred)
        
        print(f"{name} - Recall: {recall:.4f}, ROC-AUC: {roc_auc:.4f}, Accuracy: {accuracy:.4f}")
        print("Best Params:", grid.best_params_)
        
        results.append({
            'Model': name,
            'Recall': recall,
            'ROC-AUC': roc_auc,
            'Accuracy': accuracy,
            'Best Params': grid.best_params_
        })
        
        # Selection Criteria: Maximize Recall, then ROC-AUC
        # Simple Logic: Update if recall is significantly better or if similar recall but better AUC
        if recall > best_score_overall:
            best_score_overall = recall
            best_model_overall = best_model
        elif recall == best_score_overall:
             if roc_auc > roc_auc_score(y_test, best_model_overall.predict_proba(X_test)[:, 1]):
                 best_model_overall = best_model
                 
    # 7. Final Model Selection
    print("\nModel Comparison Results:")
    results_df = pd.DataFrame(results)
    print(results_df)

    # Justification for exclusions (printed for log)
    print("\nExcluded Models Justification:")
    print("- KNN: Computationally expensive at inference time with large datasets; sensitive to outliers.")
    print("- SVM: Slow training on large datasets; harder to interpret probability outputs.")
    print("- Naive Bayes: Assumption of feature independence often violated; generally outperformed by tree-based methods for this type of data.")
    
    print(f"\nSelected Best Model based on Recall: {best_model_overall.named_steps['classifier'].__class__.__name__}")
    
    # 8. Save Model
    if not os.path.exists("../model"):
        os.makedirs("../model")
        
    print(f"Saving model to {MODEL_SAVE_PATH}...")
    joblib.dump(best_model_overall, MODEL_SAVE_PATH)
    print("Done.")

if __name__ == "__main__":
    train_and_evaluate()
