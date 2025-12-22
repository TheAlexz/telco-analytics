import pandas as pd
import numpy as np
import pandera as pa
from pandera.typing import DataFrame
from .schemas import TrainingDataSchema

@pa.check_types
def load_and_clean_data(filepath: str) -> DataFrame[TrainingDataSchema]:
    """
    Ingests raw Telco data and executes preliminary cleaning procedures.
    
    Handles type conversion for 'TotalCharges' and imputes missing values 
    to ensure data integrity for downstream modeling.
    Validates output against TrainingDataSchema.

    Args:
        filepath (str): Absolute path to the raw CSV dataset.

    Returns:
        DataFrame[TrainingDataSchema]: Cleaned and validated dataframe.
    """
    df = pd.read_csv(filepath)
    
    # Coerce 'TotalCharges' to numeric, replacing whitespace/errors with NaN
    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
    
    # Impute missing charges using median strategy to minimize outlier impact
    df['TotalCharges'] = df['TotalCharges'].fillna(df['TotalCharges'].median())
    
    # Remove unique identifiers that offer no predictive signal
    if 'customerID' in df.columns:
        df.drop('customerID', axis=1, inplace=True)
        
    return df