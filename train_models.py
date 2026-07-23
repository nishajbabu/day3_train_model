import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

# 1. Load the cleaned data from Day 2
df = pd.read_csv('clean_customer_churn.csv')

# 2. Feature Selection (Dropping ID or Leakage columns if they exist)
# If you have a 'customer_id' column, we drop it because it doesn't predict churn.
if 'customer_id' in df.columns:
    df = df.drop('customer_id', axis=1)
if 'Unnamed: 0' in df.columns:
    df = df.drop('Unnamed: 0', axis=1)

# Drop the date column because the model can't process it (and we already have tenure_months)
if 'signup_date' in df.columns:
    df = df.drop('signup_date', axis=1)

# 3. Encode Categorical Variables (Turning text like 'Male'/'Female' into numbers)
# We use get_dummies which creates binary columns for our categories
categorical_cols = ['gender', 'contract_type', 'payment_method', 'value_segment', 'tenure_group']
# Only encode columns that actually exist in the dataframe
cols_to_encode = [col for col in categorical_cols if col in df.columns]
df = pd.get_dummies(df, columns=cols_to_encode, drop_first=True)

# 4. Define Features (X) and Target (y)
X = df.drop('has_churned', axis=1)
y = df['has_churned']

# 5. Train/Test Split
# We use stratify=y to ensure the 80/20 split has the same ratio of churned customers in both sets.
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# 6. Scale numerical features ONLY on the training data to prevent leakage
scaler = StandardScaler()
# Let's scale columns that have larger numbers
num_cols = ['tenure_months', 'monthly_charges', 'total_charges', 'num_support_tickets', 'ticket_frequency']
valid_num_cols = [col for col in num_cols if col in X_train.columns]

X_train[valid_num_cols] = scaler.fit_transform(X_train[valid_num_cols])
X_test[valid_num_cols] = scaler.transform(X_test[valid_num_cols]) # Notice we use transform, NOT fit_transform

# 7. Train Model 1: Logistic Regression
print("Training Logistic Regression...")
log_reg = LogisticRegression(random_state=42, max_iter=1000)
log_reg.fit(X_train, y_train)

# 8. Train Model 2: Random Forest
print("Training Random Forest...")
rf_model = RandomForestClassifier(random_state=42, n_estimators=100, max_depth=5) 
# Note: max_depth=5 helps prevent the Random Forest from overfitting
rf_model.fit(X_train, y_train)

print("Models trained successfully! Ready for evaluation.")

# 9. Create a helper function to grade the models
def evaluate_model(model_name, model, X_train, y_train, X_test, y_test):
    # Predict on the unseen Test Set
    y_test_pred = model.predict(X_test)
    y_test_prob = model.predict_proba(X_test)[:, 1] # Gets probabilities for ROC-AUC
    
    # Predict on the Train Set (to check if the model just memorized the answers)
    y_train_pred = model.predict(X_train)
    
    print(f"\n" + "="*30)
    print(f"--- {model_name} Evaluation ---")
    print("="*30)
    
    # Print Test Set Metrics
    print("TEST SET METRICS:")
    print(f"Accuracy:  {accuracy_score(y_test, y_test_pred):.4f}")
    print(f"Precision: {precision_score(y_test, y_test_pred):.4f}")
    print(f"Recall:    {recall_score(y_test, y_test_pred):.4f}")
    print(f"F1 Score:  {f1_score(y_test, y_test_pred):.4f}")
    print(f"ROC-AUC:   {roc_auc_score(y_test, y_test_prob):.4f}")
    
    # Overfitting Check
    train_acc = accuracy_score(y_train, y_train_pred)
    test_acc = accuracy_score(y_test, y_test_pred)
    print(f"\nOVERFITTING CHECK:")
    print(f"Train Accuracy: {train_acc:.4f} | Test Accuracy: {test_acc:.4f}")
    
    # If the train score is way higher than test score, it memorized the data
    if train_acc - test_acc > 0.05:
        print("Warning: Model might be overfitting!")
    else:
        print("Model is generalizing well.")

# 10. Run the evaluation for both models
evaluate_model("Logistic Regression", log_reg, X_train, y_train, X_test, y_test)
evaluate_model("Random Forest", rf_model, X_train, y_train, X_test, y_test)