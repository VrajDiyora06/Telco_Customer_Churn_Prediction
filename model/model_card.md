# Model Card: Telco Churn Predictor

## Model Details
- **Developed By**: [Your Name/Team]
- **Model Type**: Scikit-Learn Pipeline (Best of Random Forest / Gradient Boosting / Logistic Regression)
- **Version**: 1.0
- **Last Updated**: 2025-12-28

## Intended Use
- **Primary Use Case**: Predicting whether a telecommunications customer will churn in the near future.
- **Users**: Customer Retention Teams, Account Managers.
- **Out of Scope**: Not intended for credit scoring or fraud detection.

## Training Data
- **Source**: WA_Fn-UseC_-Telco-Customer-Churn.csv
- **Size**: 7043 rows, 21 columns.
- **Target**: `Churn` (Yes/No).
- **Split**: 80% Training, 20% Testing (Stratified).

## Performance Metrics (Estimated)
*Actual metrics depend on the latest training run.*

- **Recall**: ~0.80 (Primary Metric - focusing on catching churners)
- **Accuracy**: ~0.76-0.80
- **ROC-AUC**: ~0.84

## Limitations
- **Demographic Bias**: The dataset may contain inherent biases based on the region or service collection period.
- **New Services**: The model does not account for services not present in the training data (e.g., 5G).

## Ethical Considerations
- **False Positives**: Incorrectly marking a loyal customer as "Churn" may lead to unnecessary discounts, which is a financial cost but low harm to the user.
- **False Negatives**: Missing a churner means lost revenue. The model is tuned to minimize this.
