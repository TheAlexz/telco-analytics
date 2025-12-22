import joblib
import pandas as pd
import os
import sys

# Add project root to path
sys.path.append(os.getcwd())

try:
    # Try loading the model
    model_path = 'models/churn_model.pkl'
    print(f"Loading model from {model_path}...")
    model = joblib.load(model_path)
    print("Model loaded successfully.")

    # Create dummy data matching the schema
    data = {
        'gender': 'Male',
        'SeniorCitizen': 0,
        'Partner': 'No',
        'Dependents': 'No',
        'tenure': 1,
        'PhoneService': 'Yes',
        'MultipleLines': 'No',
        'InternetService': 'DSL',
        'OnlineSecurity': 'No',
        'OnlineBackup': 'Yes',
        'DeviceProtection': 'No',
        'TechSupport': 'No',
        'StreamingTV': 'No',
        'StreamingMovies': 'No',
        'Contract': 'Month-to-month',
        'PaperlessBilling': 'Yes',
        'PaymentMethod': 'Electronic check',
        'MonthlyCharges': 29.85,
        'TotalCharges': 29.85
    }
    
    df = pd.DataFrame([data])
    print("Input DataFrame created.")
    
    # Try prediction
    print("Attempting prediction...")
    pred = model.predict(df)
    print(f"Prediction: {pred}")

except Exception as e:
    print(f"ERROR: {e}")
    import traceback
    traceback.print_exc()
