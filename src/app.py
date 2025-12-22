from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import joblib
import pandas as pd
import os
import xgboost as xgb

# Initialize FastAPI app
app = FastAPI(title="Telco Churn Prediction API", version="1.0")

# Load serialized pipeline artifact
MODEL_PATH = os.path.join(os.path.dirname(__file__), '../models/churn_model.pkl')

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"Model artifact not found at {MODEL_PATH}. Ensure training pipeline has been executed.")

model = joblib.load(MODEL_PATH)

class CustomerData(BaseModel):
    """
    Input schema defining the feature space for the churn prediction model.
    Enforces type validation for all required customer attributes.
    """
    gender: str
    SeniorCitizen: int
    Partner: str
    Dependents: str
    tenure: int
    PhoneService: str
    MultipleLines: str
    InternetService: str
    OnlineSecurity: str
    OnlineBackup: str
    DeviceProtection: str
    TechSupport: str
    StreamingTV: str
    StreamingMovies: str
    Contract: str
    PaperlessBilling: str
    PaymentMethod: str
    MonthlyCharges: float
    TotalCharges: float

@app.get("/")
def health_check():
    """Health check endpoint to verify service status."""
    return {"status": "active", "service": "Telco Churn Prediction API"}

@app.post("/predict")
def predict_churn(data: CustomerData):
    """
    Generates a churn probability score for a given customer profile.
    
    Args:
        data (CustomerData): Validated customer feature set.
        
    Returns:
        dict: Binary prediction and probability score.
    """
    try:
        # Transform Pydantic model to DataFrame for pipeline consumption
        input_df = pd.DataFrame([data.dict()])
        
        # Execute inference pipeline (Preprocessing -> XGBoost)
        prediction = model.predict(input_df)[0]
        probability = model.predict_proba(input_df)[0][1]
        
        return {
            "churn_prediction": "Yes" if prediction == 1 else "No",
            "churn_probability": float(probability)
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Inference error: {str(e)}")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
