import pandera.pandas as pa
from pandera.typing import Series


class TrainingDataSchema(pa.DataFrameModel):
    """
    Pandera schema for validating the Telco Customer Churn training dataset.
    Enforces data types and statistical constraints to ensure data quality.
    """

    gender: Series[str] = pa.Field(isin=["Male", "Female"])
    SeniorCitizen: Series[int] = pa.Field(isin=[0, 1])
    Partner: Series[str] = pa.Field(isin=["Yes", "No"])
    Dependents: Series[str] = pa.Field(isin=["Yes", "No"])
    tenure: Series[int] = pa.Field(ge=0, description="Tenure must be non-negative")
    PhoneService: Series[str] = pa.Field(isin=["Yes", "No"])
    MultipleLines: Series[str]
    InternetService: Series[str]
    OnlineSecurity: Series[str]
    OnlineBackup: Series[str]
    DeviceProtection: Series[str]
    TechSupport: Series[str]
    StreamingTV: Series[str]
    StreamingMovies: Series[str]
    Contract: Series[str] = pa.Field(isin=["Month-to-month", "One year", "Two year"])
    PaperlessBilling: Series[str] = pa.Field(isin=["Yes", "No"])
    PaymentMethod: Series[str]
    MonthlyCharges: Series[float] = pa.Field(
        gt=0, description="Monthly charges must be positive"
    )
    TotalCharges: Series[float] = pa.Field(
        ge=0, nullable=True, description="Total charges must be non-negative"
    )
    Churn: Series[str] = pa.Field(
        isin=["Yes", "No"], nullable=True, description="Target variable"
    )

    class Config:
        coerce = True
        strict = False  # Allow extra columns if any
