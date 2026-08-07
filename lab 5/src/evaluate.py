import json
import yaml
import joblib
import pandas as pd

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


def main():

    # Load parameters
    with open("params.yaml", "r") as f:
        params = yaml.safe_load(f)

    min_r2 = params["evaluate"]["min_r2"]

    # Load model
    model = joblib.load("models/model.pkl")

    # Load test data
    test_df = pd.read_csv("data/test.csv")

    X_test = test_df.drop(columns=["medv"])
    y_test = test_df["medv"]

    # Predictions
    predictions = model.predict(X_test)

    # Metrics
    metrics = {
        "mae": float(mean_absolute_error(y_test, predictions)),
        "rmse": float(mean_squared_error(y_test, predictions) ** 0.5),
        "r2": float(r2_score(y_test, predictions))
    }

    # Save metrics
    with open("metrics.json", "w") as f:
        json.dump(metrics, f, indent=4)

    print(metrics)

    # Quality Gate
    if metrics["r2"] < min_r2:
        raise ValueError(
            f"Model R² {metrics['r2']:.4f} is below threshold {min_r2}"
        )

    print("Quality gate passed!")


if __name__ == "__main__":
    main()