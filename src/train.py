import os
import sys
import logging
import joblib
import pandas as pd
import mlflow
import mlflow.sklearn
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Adjust imports for script execution
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.model_utility import get_preprocessing_pipeline, get_xgb_model
from src.data_processing import load_and_clean_data

def train_model():
    """
    Executes the end-to-end model training pipeline with MLflow tracking.
    
    Steps:
    1. Ingest and validate data.
    2. Split into training and validation sets.
    3. Construct the Scikit-Learn pipeline with preprocessing and XGBoost.
    4. Train the model.
    5. Evaluate performance metrics, focusing on Recall and F1-score due to class imbalance.
    6. Serialize and register the model artifact.
    """
    mlflow.set_experiment("Telco Churn Prediction")
    
    with mlflow.start_run():
        try:
            # 1. Data Ingestion
            logger.info("Starting data ingestion process...")
            data_path = os.path.join(os.path.dirname(__file__), '../data/WA_Fn-UseC_-Telco-Customer-Churn.csv')
            df = load_and_clean_data(data_path)
            logger.info(f"Data loaded successfully. Shape: {df.shape}")
            
            # 2. Split Data
            # We map the target variable to binary integers for XGBoost compatibility
            X = df.drop('Churn', axis=1)
            y = df['Churn'].map({'Yes': 1, 'No': 0})
            
            # Using a fixed random_state ensures reproducibility of the split
            X_train, X_valid, y_train, y_valid = train_test_split(X, y, test_size=0.2, random_state=42)
            
            # 3. Build Pipeline
            logger.info("Constructing training pipeline...")
            xgb_model = get_xgb_model()
            
            # Log hyperparameters for experiment tracking
            params = xgb_model.get_params()
            mlflow.log_params(params)
            
            bundle = Pipeline(steps=[
                ('preprocessor', get_preprocessing_pipeline(X)),
                ('model', xgb_model)
            ])
            
            # 4. Train
            logger.info("Training XGBoost model...")
            bundle.fit(X_train, y_train)
            
            # 5. Evaluate
            logger.info("Evaluating model performance...")
            y_pred = bundle.predict(X_valid)
            
            # Calculate metrics
            accuracy = accuracy_score(y_valid, y_pred)
            precision = precision_score(y_valid, y_pred)
            recall = recall_score(y_valid, y_pred)
            f1 = f1_score(y_valid, y_pred)
            
            # Log metrics to console and MLflow
            # Note: In churn prediction, Recall is often more critical than Precision 
            # because missing a potential churner (False Negative) is more costly than 
            # offering a retention incentive to a loyal customer (False Positive).
            logger.info(f"Validation Accuracy: {accuracy:.4f}")
            logger.info(f"Validation F1 Score: {f1:.4f}")
            logger.info(f"Validation Recall: {recall:.4f}")
            
            mlflow.log_metric("accuracy", accuracy)
            mlflow.log_metric("precision", precision)
            mlflow.log_metric("recall", recall)
            mlflow.log_metric("f1_score", f1)
            
            # 6. Save Model
            logger.info("Serializing model artifact...")
            model_dir = os.path.join(os.path.dirname(__file__), '../models')
            os.makedirs(model_dir, exist_ok=True)
            model_path = os.path.join(model_dir, 'churn_model.pkl')
            joblib.dump(bundle, model_path)
            
            # Log model to MLflow artifact store
            mlflow.sklearn.log_model(bundle, "model")
            logger.info(f"Model saved locally to {model_path} and logged to MLflow.")
            
        except Exception as e:
            logger.error(f"Pipeline failed: {str(e)}")
            raise e

if __name__ == "__main__":
    train_model()
