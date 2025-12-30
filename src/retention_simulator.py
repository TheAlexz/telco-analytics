import pandas as pd
import numpy as np
import joblib
import sys
import os

# Ensure project root is in PYTHONPATH for module resolution
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.data_processing import load_and_clean_data


def run_simulation():
    """
    Executes a comparative analysis of retention strategies.

    Quantifies the expected revenue impact of different intervention policies
    based on model-predicted churn probabilities.
    """
    print("Initializing simulation environment...")
    model_path = os.path.join(os.path.dirname(__file__), "../models/churn_model.pkl")
    data_path = os.path.join(
        os.path.dirname(__file__), "../data/WA_Fn-UseC_-Telco-Customer-Churn.csv"
    )

    model = joblib.load(model_path)
    df = load_and_clean_data(data_path)

    # Subsample for rapid prototyping
    sample_df = df.sample(1000, random_state=42).copy()

    # Generate baseline churn probabilities
    # Pipeline handles raw feature transformation internally
    probs = model.predict_proba(sample_df)[:, 1]
    sample_df["churn_prob"] = probs

    print(f"Simulating retention strategies on N={len(sample_df)} customers...")

    # Simulation Constants
    MONTHLY_REVENUE = sample_df["MonthlyCharges"].values
    DISCOUNT_COST = 10.0  # Marginal cost of retention offer
    RETENTION_BOOST = 0.3  # Efficacy of offer (30% reduction in churn probability)

    results = []

    # Strategy 1: Baseline (No Intervention)
    # Expected Revenue = Σ (Revenue_i * (1 - P(Churn)_i))
    revenue_no_action = np.sum(MONTHLY_REVENUE * (1 - probs))
    churns_no_action = np.sum(probs)
    results.append(
        {
            "Strategy": "Baseline (No Action)",
            "Revenue": revenue_no_action,
            "Churns (Expected)": churns_no_action,
            "Cost": 0,
        }
    )

    # Strategy 2: Universal Discount (Blanket Policy)
    # Apply discount to entire population
    new_probs_blanket = probs * (1 - RETENTION_BOOST)
    revenue_blanket = np.sum(
        (MONTHLY_REVENUE - DISCOUNT_COST) * (1 - new_probs_blanket)
    )
    churns_blanket = np.sum(new_probs_blanket)
    cost_blanket = len(sample_df) * DISCOUNT_COST
    results.append(
        {
            "Strategy": "Universal Discount",
            "Revenue": revenue_blanket,
            "Churns (Expected)": churns_blanket,
            "Cost": cost_blanket,
        }
    )

    # Strategy 3: Precision Targeting (Risk-Threshold Policy)
    # Intervene only when Churn Probability > 0.5
    threshold = 0.5
    mask_target = probs > threshold

    # Adjust probabilities for targeted segment
    probs_target = probs.copy()
    probs_target[mask_target] = probs_target[mask_target] * (1 - RETENTION_BOOST)

    # Adjust revenue for targeted segment (subtract cost)
    revenues_target = MONTHLY_REVENUE.copy()
    revenues_target[mask_target] -= DISCOUNT_COST

    revenue_smart = np.sum(revenues_target * (1 - probs_target))
    churns_smart = np.sum(probs_target)
    cost_smart = np.sum(mask_target) * DISCOUNT_COST

    results.append(
        {
            "Strategy": "Precision Targeting (>50% Risk)",
            "Revenue": revenue_smart,
            "Churns (Expected)": churns_smart,
            "Cost": cost_smart,
        }
    )

    # Aggregate and Display Results
    results_df = pd.DataFrame(results)
    results_df["Revenue"] = results_df["Revenue"].map("${:,.2f}".format)
    results_df["Cost"] = results_df["Cost"].map("${:,.2f}".format)
    results_df["Churns (Expected)"] = results_df["Churns (Expected)"].map(
        "{:.1f}".format
    )

    print("\n--- Simulation Outcomes ---")
    print(results_df.to_string(index=False))

    # Optimal Strategy Selection
    best_strategy = results_df.loc[
        results_df["Revenue"].replace(r"[$,]", "", regex=True).astype(float).idxmax()
    ]
    print(f"\nOptimal Strategy: {best_strategy['Strategy']}")


if __name__ == "__main__":
    run_simulation()
