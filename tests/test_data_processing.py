import pytest
import pandas as pd
import numpy as np
import os
from src.data_processing import load_and_clean_data


@pytest.fixture
def sample_csv(tmp_path):
    """Creates a temporary CSV file for testing."""
    # Create a DataFrame that matches the TrainingDataSchema
    df = pd.DataFrame(
        {
            "customerID": ["123-ABC", "456-DEF", "789-GHI"],
            "gender": ["Male", "Female", "Male"],
            "SeniorCitizen": [0, 1, 0],
            "Partner": ["Yes", "No", "Yes"],
            "Dependents": ["No", "Yes", "No"],
            "tenure": [12, 24, 36],
            "PhoneService": ["Yes", "No", "Yes"],
            "MultipleLines": ["No", "No phone service", "Yes"],
            "InternetService": ["DSL", "Fiber optic", "No"],
            "OnlineSecurity": ["No", "Yes", "No internet service"],
            "OnlineBackup": ["Yes", "No", "No internet service"],
            "DeviceProtection": ["No", "Yes", "No internet service"],
            "TechSupport": ["Yes", "No", "No internet service"],
            "StreamingTV": ["No", "Yes", "No internet service"],
            "StreamingMovies": ["Yes", "No", "No internet service"],
            "Contract": ["Month-to-month", "One year", "Two year"],
            "PaperlessBilling": ["Yes", "No", "Yes"],
            "PaymentMethod": [
                "Electronic check",
                "Mailed check",
                "Bank transfer (automatic)",
            ],
            "MonthlyCharges": [50.0, 80.0, 20.0],
            "TotalCharges": [
                "100.5",
                " ",
                "200.0",
            ],  # ' ' should become NaN then filled
            "Churn": ["No", "Yes", "No"],
        }
    )
    filepath = tmp_path / "test_data.csv"
    df.to_csv(filepath, index=False)
    return str(filepath)


def test_load_and_clean_data_drops_customer_id(sample_csv):
    """Test that customerID column is removed."""
    df = load_and_clean_data(sample_csv)
    assert "customerID" not in df.columns


def test_total_charges_is_numeric(sample_csv):
    """Test that TotalCharges is converted to numeric."""
    df = load_and_clean_data(sample_csv)
    assert pd.api.types.is_numeric_dtype(df["TotalCharges"])


def test_total_charges_handles_missing_values(sample_csv):
    """Test that missing TotalCharges are filled (imputed)."""
    df = load_and_clean_data(sample_csv)
    # The middle value was ' ', which becomes NaN, then filled with median of (100.5, 200.0) -> 150.25
    assert not df["TotalCharges"].isnull().any()
    assert df["TotalCharges"].iloc[1] == 150.25
