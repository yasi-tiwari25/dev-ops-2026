import os
import yaml
import joblib
import pandas as pd

from sklearn.ensemble import RandomForestRegressor


def main():

    # Load parameters
    with open("params.yaml", "r") as f:
        params = yaml.safe_load(f)

    n_estimators = params["train"]["model"]["n_estimators"]
    random_state = params["train"]["model"]["random_state"]

    # Load training data
    train_df = pd.read_csv("data/train.csv")

    X_train = train_df.drop(columns=["medv"])
    y_train = train_df["medv"]

    # Train model
    model = RandomForestRegressor(
        n_estimators=n_estimators,
        random_state=random_state
    )

    model.fit(X_train, y_train)

    # Save model
    os.makedirs("models", exist_ok=True)
    joblib.dump(model, "models/model.pkl")

    print("Model trained successfully.")
    print("Saved to models/model.pkl")


if __name__ == "__main__":
    main()