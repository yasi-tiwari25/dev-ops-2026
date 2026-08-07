import os
import yaml
import pandas as pd

from sklearn.model_selection import train_test_split


def load_dataset():
    return pd.read_csv("data/BostonHousing.csv")


def main():

    with open("params.yaml", "r") as f:
        params = yaml.safe_load(f)

    test_size = params["prepare"]["test_size"]
    random_state = params["prepare"]["random_state"]

    df = load_dataset()

    train_df, test_df = train_test_split(
        df,
        test_size=test_size,
        random_state=random_state
    )

    os.makedirs("data", exist_ok=True)

    train_df.to_csv("data/train.csv", index=False)
    test_df.to_csv("data/test.csv", index=False)

    print("Train and test datasets created successfully.")


if __name__ == "__main__":
    main()