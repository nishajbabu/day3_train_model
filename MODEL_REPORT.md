# Churn Prediction Model Report

## 1. Train/Test Split Strategy
The dataset was split into training and testing sets using an 80/20 ratio. Because churn datasets naturally have class imbalance (fewer people churn than stay), I used a stratified split (`stratify=y`). This ensures that the proportion of churned customers remains identical in both the training and testing sets, preventing the model from training on skewed data.

## 2. Preprocessing Pipeline
To prepare the data for modeling without introducing data leakage, I built a strict pipeline:
*   **Feature Selection:** Dropped `customer_id` and `Unnamed: 0` to prevent target leakage. Dropped `signup_date` because it is redundant with `tenure_months` and cannot be processed mathematically.
*   **Encoding:** Used `pd.get_dummies` to one-hot encode all categorical variables (like gender and contract type) into binary columns.
*   **Scaling:** Applied `StandardScaler` to numerical columns (charges, tenure, tickets). Crucially, the scaler was *fit* only on the training data, and then used to *transform* the test data, ensuring the model had no early access to testing distributions.

## 3. Models Used
1.  **Logistic Regression:** Chosen as a baseline model because it is highly interpretable and less prone to overfitting on smaller datasets.
2.  **Random Forest Classifier:** Chosen as a more complex ensemble model capable of capturing non-linear relationships between customer features.

## 4. Evaluation Metrics (Side-by-Side)
Both models were evaluated on the held-out 20% test set.

| Metric | Logistic Regression | Random Forest |
| :--- | :--- | :--- |
| **Accuracy** | 0.7381 | 0.7381 |
| **Precision** | 0.5625 | 0.6000 |
| **Recall** | 0.3750 | 0.2500 |
| **F1 Score** | 0.4500 | 0.3529 |
| **ROC-AUC** | 0.7479 | 0.6910 |

## 5. Metric Prioritization & Business Cost
For a churn prediction problem, **Recall** is the most important metric. 

*   **Cost of a False Positive:** The model predicts a customer will churn, but they were actually going to stay. The business cost is low (e.g., sending an unnecessary 10% discount code).
*   **Cost of a False Negative:** The model predicts a customer is safe, but they actually churn. The business cost is high (losing the customer's entire lifetime revenue).

Because missing a churner is much more expensive than accidentally rewarding a loyal customer, the model must prioritize minimizing False Negatives (which means maximizing Recall).

## 6. Overfitting Analysis
I compared the accuracy of the training data against the testing data to check for overfitting:
*   **Logistic Regression:** Train Accuracy: 75.89% | Test Accuracy: 73.81% (Generalizing well)
*   **Random Forest:** Train Accuracy: 86.61% | Test Accuracy: 73.81% (Overfitting)

The Random Forest model is memorizing the training data. The ~13% drop in performance on unseen data shows it is failing to generalize.

## 7. Final Model Recommendation
I recommend deploying the **Logistic Regression** model. While both models achieved the exact same overall accuracy, Logistic Regression is the clear winner for two reasons:
1.  **Business Value:** It has a significantly higher Recall (37.5% vs 25%), meaning it correctly identifies far more at-risk customers.
2.  **Stability:** It generalized well to the test data without overfitting, whereas the Random Forest proved unstable.

## 8. Future Improvements (With More Time)
If given more time, I would improve the pipeline by:
*   Implementing SMOTE (Synthetic Minority Over-sampling Technique) to handle the class imbalance and push the Recall score higher.
*   Applying hyperparameter tuning (GridSearchCV) to the Random Forest to restrict its depth and fix the overfitting issue.
*   Testing a Gradient Boosting model like XGBoost, which often outperforms Random Forest on tabular data.