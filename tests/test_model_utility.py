import pytest
import pandas as pd
from src.model_utility import get_preprocessing_pipeline
from sklearn.compose import ColumnTransformer

def test_get_preprocessing_pipeline_returns_transformer():
    """Test that the function returns a ColumnTransformer."""
    df = pd.DataFrame({
        'age': [25, 30],
        'gender': ['Male', 'Female']
    })
    pipeline = get_preprocessing_pipeline(df)
    assert isinstance(pipeline, ColumnTransformer)

def test_pipeline_identifies_columns_correctly():
    """Test that numeric and categorical columns are correctly identified."""
    df = pd.DataFrame({
        'tenure': [1, 2],           # int64
        'MonthlyCharges': [10.5, 20.0], # float64
        'PaymentMethod': ['Check', 'Card'] # object
    })
    
    pipeline = get_preprocessing_pipeline(df)
    
    # Access the transformers list
    # transformers is a list of tuples: (name, transformer, columns)
    transformers = pipeline.transformers
    
    # We expect 2 transformers: 'num' and 'cat'
    # Note: The order depends on implementation, but usually it preserves order.
    
    num_cols_found = next(t[2] for t in transformers if t[0] == 'num')
    cat_cols_found = next(t[2] for t in transformers if t[0] == 'cat')
    
    assert 'tenure' in num_cols_found
    assert 'MonthlyCharges' in num_cols_found
    assert 'PaymentMethod' in cat_cols_found
