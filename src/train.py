import os
import joblib
import pandas as pd
import mlflow
import mlflow.sklearn
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# Adjust imports for script execution
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.model_utility import get_preprocessing_pipeline, get_xgb_model
from src.data_processing import load_and_clean_data

def train_model():
    """
    Executes the model training pipeline with MLflow tracking.
    """
    mlflow.set_experiment("Telco Churn Prediction")
    
    with mlflow.start_run():
        # 1. Data Ingestion
        print("Loading data...")
        data_path = os.path.join(os.path.dirname(__file__), '../data/WA_Fn-UseC_-Telco-Customer-Churn.csv')
        df = load_and_clean_data(data_path)
        
        # 2. Split Data
        X = df.drop('Churn', axis=1)
        y = df['Churn'].map({'Yes': 1, 'No': 0})
        
        X_train, X_valid, y_train, y_valid = train_test_split(X, y, test_size=0.2, random_state=42)
        
        # 3. Build Pipeline
        print("Building pipeline...")
        # Get model parameters to log
        xgb_model = get_xgb_model()
        params = xgb_model.get_params()
        mlflow.log_params(params)
        
        bundle = Pipeline(steps=[
            ('preprocessor', get_preprocessing_pipeline(X)),
            ('model', xgb_model)
        ])
        
        # 4. Train
        print("Training model...")
        bundle.fit(X_train, y_train)
        
        # 5. Evaluate
        print("Evaluating model...")
        y_pred = bundle.predict(X_valid)
        accuracy = accuracy_score(y_valid, y_pred)
        precision = precision_score(y_valid, y_pred)
        recall = recall_score(y_valid, y_pred)
        f1 = f1_score(y_valid, y_pred)
        
        print(f"Validation Accuracy: {accuracy:.4f}")
        print(f"Validation F1 Score: {f1:.4f}")
        
        mlflow.log_metric("accuracy", accuracy)
        mlflow.log_metric("precision", precision)
        mlflow.log_metric("recall", recall)
        mlflow.log_metric("f1_score", f1)
        
        # 6. Save Model
        print("Saving model artifact...")
        model_dir = os.path.join(os.path.dirname(__file__), '../models')
        os.makedirs(model_dir, exist_ok=True)
        model_path = os.path.join(model_dir, 'churn_model.pkl')
        joblib.dump(bundle, model_path)
        
        # Log model to MLflow
        mlflow.sklearn.log_model(bundle, "model")
        print(f"Model saved to {model_path} and logged to MLflow.")

if __name__ == "__main__":
    train_model()
