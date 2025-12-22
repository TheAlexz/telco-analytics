# Telco Customer Retention System

## Executive Summary
This repository contains a production-grade end-to-end machine learning system designed to predict customer churn and simulate retention strategies. The system utilizes an XGBoost classifier wrapped in a robust Scikit-Learn pipeline, served via a FastAPI REST interface.

Unlike standard modeling tasks, this project emphasizes **engineering rigor**, **interpretability**, and **business value quantification**. It includes automated testing, modular code structure, and a simulation engine to estimate the financial impact of AI-driven interventions.

## System Architecture

The project is structured to support the full ML lifecycle:

*   **Data Pipeline**: Automated cleaning, imputation, and feature engineering (`src/data_processing.py`).
*   **Model Architecture**: XGBoost Classifier with a `ColumnTransformer` preprocessing step for seamless handling of heterogeneous data (`src/model_utility.py`).
*   **Inference API**: Low-latency REST API built with FastAPI for real-time churn scoring (`src/app.py`).
*   **Simulation Engine**: A logic layer that translates model probabilities into expected revenue outcomes under various intervention policies (`src/retention_simulator.py`).

## Key Technical Decisions

*   **XGBoost**: Selected for its superior performance on tabular data and support for handling missing values natively.
*   **Scikit-Learn Pipelines**: Used to encapsulate preprocessing logic (scaling, encoding) within the model artifact, preventing training-serving skew.
*   **SHAP (SHapley Additive exPlanations)**: Integrated to provide local and global explainability, ensuring the model is not a "black box" to stakeholders.
*   **Type Hinting & Pydantic**: Enforced strict typing across the codebase to catch data validation errors early in the pipeline.

## Model Interpretability & Insights

The model's decision-making process was audited using SHAP values. The analysis reveals the primary drivers of customer attrition:

1.  **Contract Flexibility**: `Month-to-month` contracts are the single strongest predictor of churn. Customers on these plans are significantly more volatile than those on one or two-year contracts.
2.  **Tenure Sensitivity**: There is a sharp inverse relationship between tenure and churn risk. New customers (low tenure) are at the highest risk, stabilizing significantly as they mature.
3.  **Service Type Risk**: Customers with `Fiber optic` internet show a higher propensity to churn compared to DSL users, potentially indicating satisfaction issues with that specific service tier or price point.
4.  **Payment Friction**: The `Electronic check` payment method is associated with higher churn rates, suggesting a correlation between payment convenience and retention.

## Setup and Usage

### Prerequisites
*   Python 3.9+
*   Virtual Environment (recommended)

### Installation
```bash
pip install -r requirements.txt
```

### Testing
Run the automated test suite to verify pipeline integrity:
```bash
pytest tests/
```

### Training
Execute the training pipeline to generate the serialized model artifact:
```bash
# Can be run via the notebook or a script if configured
jupyter nbconvert --to script notebooks/02_model_training_pipeline.ipynb --output ../src/train_pipeline
python src/train_pipeline.py
```

### API Deployment
Launch the inference server:
```bash
uvicorn src.app:app --reload
```
Access the API documentation at `http://localhost:8000/docs`.

### Business Simulation
Run the retention strategy simulator to view projected revenue impacts:
```bash
python src/retention_simulator.py
```