import os
import logging
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, status
from pydantic import BaseModel, Field
from contextlib import asynccontextmanager

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Global model variable
model = None
MODEL_PATH = os.path.join(os.path.dirname(__file__), "../models/churn_model.pkl")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Lifespan context manager to handle startup and shutdown events.
    Loads the ML model into memory on startup.
    """
    global model
    if os.path.exists(MODEL_PATH):
        logger.info(f"Loading model artifact from {MODEL_PATH}...")
        model = joblib.load(MODEL_PATH)
        logger.info("Model loaded successfully.")
    else:
        logger.error(
            f"Model artifact not found at {MODEL_PATH}. Inference endpoints will fail."
        )
    yield
    # Clean up resources if needed
    model = None


app = FastAPI(
    title="Telco Customer Retention API",
    description="Real-time inference API for predicting customer churn probability.",
    version="1.0.0",
    lifespan=lifespan,
)


class CustomerData(BaseModel):
    """
    Input schema defining the feature space for the churn prediction model.
    Enforces type validation and provides example values for documentation.
    """

    gender: str = Field(..., example="Female")
    SeniorCitizen: int = Field(..., example=0)
    Partner: str = Field(..., example="Yes")
    Dependents: str = Field(..., example="No")
    tenure: int = Field(..., ge=0, example=12)
    PhoneService: str = Field(..., example="No")
    MultipleLines: str = Field(..., example="No phone service")
    InternetService: str = Field(..., example="DSL")
    OnlineSecurity: str = Field(..., example="No")
    OnlineBackup: str = Field(..., example="Yes")
    DeviceProtection: str = Field(..., example="No")
    TechSupport: str = Field(..., example="Yes")
    StreamingTV: str = Field(..., example="No")
    StreamingMovies: str = Field(..., example="No")
    Contract: str = Field(..., example="Month-to-month")
    PaperlessBilling: str = Field(..., example="Yes")
    PaymentMethod: str = Field(..., example="Electronic check")
    MonthlyCharges: float = Field(..., gt=0, example=29.85)
    TotalCharges: float = Field(..., ge=0, example=29.85)


@app.get("/health", status_code=status.HTTP_200_OK)
def health_check():
    """
    Health check endpoint to verify service status and model availability.
    """
    if model is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="Model not loaded"
        )
    return {"status": "healthy", "model_version": "v1.0"}


@app.post("/predict", status_code=status.HTTP_200_OK)
def predict_churn(data: CustomerData):
    """
    Generates a churn probability score for a given customer profile.

    Args:
        data (CustomerData): Validated customer feature set.

    Returns:
        dict: Binary prediction and probability score.
    """
    if model is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model not initialized",
        )

    try:
        # Transform Pydantic model to DataFrame for pipeline consumption
        input_data = data.dict() if hasattr(data, "dict") else data.model_dump()
        input_df = pd.DataFrame([input_data])

        # Execute inference pipeline (Preprocessing -> XGBoost)
        prediction = model.predict(input_df)[0]
        probability = model.predict_proba(input_df)[0][1]

        return {
            "churn_prediction": "Yes" if prediction == 1 else "No",
            "churn_probability": float(probability),
            "risk_level": (
                "High"
                if probability > 0.7
                else "Medium" if probability > 0.3 else "Low"
            ),
        }
    except Exception as e:
        logger.error(f"Inference error: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Internal inference error",
        )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)
