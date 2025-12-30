import logging
import pandas as pd
import numpy as np
import pandera.pandas as pa
from pandera.typing import DataFrame
from .schemas import TrainingDataSchema

# Configure module-level logger
logger = logging.getLogger(__name__)


@pa.check_types
def load_and_clean_data(filepath: str) -> DataFrame[TrainingDataSchema]:
    """
    Ingests raw Telco customer data and executes critical cleaning procedures.

    This function serves as the entry point for the data pipeline. It enforces
    strict schema validation using Pandera to prevent data drift issues in production.

    Key Cleaning Steps:
    1. **Type Coercion**: 'TotalCharges' is often read as object due to empty strings.
       We coerce it to numeric, treating errors as NaNs.
    2. **Imputation**: Missing 'TotalCharges' are imputed with the median. We choose
       median over mean to be robust against skewed charge distributions.
    3. **Feature Selection**: Drops 'customerID' as it is a high-cardinality identifier
       with no predictive power.

    Args:
        filepath (str): Absolute path to the raw CSV dataset.

    Returns:
        DataFrame[TrainingDataSchema]: A validated pandas DataFrame conforming to the
        TrainingDataSchema definition.

    Raises:
        FileNotFoundError: If the filepath does not exist.
        pa.errors.SchemaError: If the cleaned data fails validation.
    """
    try:
        logger.info(f"Reading data from {filepath}")
        df = pd.read_csv(filepath)
    except FileNotFoundError:
        logger.error(f"Dataset not found at {filepath}")
        raise

    # Coerce 'TotalCharges' to numeric, replacing whitespace/errors with NaN
    # This handles the common issue where ' ' represents missing values in legacy systems
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")

    # Impute missing charges using median strategy to minimize outlier impact
    if df["TotalCharges"].isnull().any():
        median_val = df["TotalCharges"].median()
        logger.info(
            f"Imputing {df['TotalCharges'].isnull().sum()} missing TotalCharges with median: {median_val}"
        )
        df["TotalCharges"] = df["TotalCharges"].fillna(median_val)

    # Remove unique identifiers that offer no predictive signal
    if "customerID" in df.columns:
        df.drop("customerID", axis=1, inplace=True)

    return df
