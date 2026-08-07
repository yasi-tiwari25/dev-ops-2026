import os
from huggingface_hub import HfApi

MODEL_PATH = "models/model.pkl"


def main():

    token = os.environ["HF_TOKEN"]
    repo_id = os.environ["HF_REPO_ID"]

    api = HfApi()

    # Create repository if it doesn't exist
    api.create_repo(
        repo_id=repo_id,
        repo_type="model",
        token=token,
        exist_ok=True
    )

    # Upload model
    api.upload_file(
        path_or_fileobj=MODEL_PATH,
        path_in_repo="model.pkl",
        repo_id=repo_id,
        repo_type="model",
        token=token
    )

    print("Model uploaded successfully!")


if __name__ == "__main__":
    main()