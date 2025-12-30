# Production-Grade Telco Churn Prediction System

![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)
![Docker](https://img.shields.io/badge/docker-ready-blue.svg)
![MLflow](https://img.shields.io/badge/experiment%20tracking-mlflow-blue)
![Tests](https://img.shields.io/badge/tests-passing-green)

## Project Overview

In the telecommunications industry, customer retention is often more cost-effective than acquisition. This project implements an end-to-end MLOps pipeline designed to identify high-risk customers before they churn. 

Unlike standard data science notebooks, this repository focuses on **production readiness**. It demonstrates how to bridge the gap between a research model and a deployable software artifact, emphasizing reproducibility, type safety, and automated validation.

## System Architecture

![Architecture Diagram](docs/architecture_diagram.png)

### Engineering Decisions & Trade-offs

*   **Dependency Management (Poetry)**: I chose Poetry over `pip` to ensure deterministic builds. The lockfile guarantees that the environment used in production matches development exactly, eliminating "it works on my machine" issues.
*   **Data Contracts (Pandera)**: ML pipelines often fail when data quality degrades. I integrated Pandera to enforce schema constraints at runtime. If the input data drifts (e.g., negative tenure, missing critical columns), the pipeline halts immediately rather than producing garbage predictions.
*   **Experiment Tracking (MLflow)**: To move beyond ad-hoc model versioning, I used MLflow. It tracks every hyperparameter change and metric, allowing for full auditability of the model lifecycle.
*   **API Design (FastAPI)**: Chosen for its native Pydantic integration, which provides automatic request validation and documentation (Swagger UI) out of the box.

## Tech Stack

*   **Language**: Python 3.11
*   **Machine Learning**: XGBoost, Scikit-Learn, SHAP (Explainability)
*   **MLOps**: MLflow, Docker, GitHub Actions
*   **Data Validation**: Pandera
*   **API**: FastAPI, Uvicorn

## Getting Started

### Prerequisites
*   Python 3.11+
*   Poetry (for dependency management)
*   Docker (optional, for containerized deployment)

### Local Development Setup

1.  **Clone the repository**
    ```bash
    git clone https://github.com/yourusername/telco-analytics.git
    cd telco-analytics
    ```

2.  **Install dependencies**
    ```bash
    poetry install
    ```

3.  **Activate the virtual environment**
    ```bash
    poetry shell
    ```

### Pipeline Execution

**1. Train & Validate**
Run the training orchestrator. This script handles data ingestion, schema validation, model training, and artifact logging.
```bash
python src/train.py
```
![Data Validation Output](docs/validation_output.png)
*Note: You will see Pandera validation logs ensuring data integrity before training begins.*

**2. Experiment Analysis**
Launch the MLflow dashboard to inspect model performance and compare runs.
```bash
mlflow ui
```
*Navigate to http://127.0.0.1:5000 to view metrics like F1-score and AUC-ROC.*

![MLflow Dashboard](docs/mlflow.png)
*(MLflow UI showing run comparison)*

![SHAP Analysis](docs/shap_plot.png)
*(SHAP summary plot for feature importance)*

**3. Serve Predictions**
Start the inference server locally.
```bash
uvicorn src.app:app --reload
```
*Interactive API docs available at http://127.0.0.1:8000/docs*

![Swagger UI](docs/swagger_ui.png)
*(FastAPI Swagger documentation)*

### Docker Deployment

To simulate a production deployment, build and run the container:

```bash
docker build -t telco-churn-api .
docker run -p 80:80 telco-churn-api
```

## Testing Strategy

Reliability is key in ML systems. This project includes:
*   **Unit Tests**: Verify individual components (e.g., data cleaning functions).
*   **Integration Tests**: Ensure the model pipeline runs end-to-end.

Run the test suite:
```bash
poetry run pytest
```

## Future Roadmap

If I were to extend this project for a large-scale enterprise environment, I would prioritize:
1.  **Model Monitoring**: Integrating tools like EvidentlyAI to detect concept drift in production.
2.  **Feature Store**: Using Feast to serve consistent features for both training and inference.
3.  **Kubernetes**: Helm charts for deploying the API to a K8s cluster with auto-scaling.

## Business Value Simulation

I included a `retention_simulator.py` script to translate model performance into business metrics. It estimates the ROI of targeted retention campaigns based on the model's precision/recall trade-offs.

```bash
python src/retention_simulator.py
```

![Simulation Output](docs/simulation_results.png)
*(Terminal output showing ROI calculation)*
