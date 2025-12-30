from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from xgboost import XGBClassifier
import pandas as pd


def get_preprocessing_pipeline(X: pd.DataFrame) -> ColumnTransformer:
    """
    Constructs a dual-path preprocessing pipeline to handle heterogeneous feature sets.

    Separates processing logic for numeric (scaling/imputation) and categorical
    (encoding) features to ensure robust handling of unseen data.

    Args:
        X (pd.DataFrame): Reference dataframe for schema inference.

    Returns:
        ColumnTransformer: Configured Scikit-Learn transformer.
    """
    # Dynamically identify feature types
    num_cols = [c for c in X.columns if X[c].dtype in ["int64", "float64"]]
    cat_cols = [c for c in X.columns if X[c].dtype == "object"]

    # Numeric Pipeline: Robust to outliers via median imputation
    num_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    # Categorical Pipeline: Handles unknown categories gracefully
    cat_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", num_transformer, num_cols),
            ("cat", cat_transformer, cat_cols),
        ]
    )


def get_xgb_model() -> XGBClassifier:
    """
    Instantiates an XGBoost classifier with production-optimized hyperparameters.

    Configuration balances model complexity (n_estimators) with generalization
    capability (learning_rate) to prevent overfitting.

    Returns:
        XGBClassifier: Configured estimator instance.
    """
    return XGBClassifier(
        n_estimators=500, learning_rate=0.05, n_jobs=4, random_state=42
    )
