# MLOps CI/CD — GitHub Actions + Hugging Face Hub

Every push to `main` trains a Boston Housing Regression model, evaluates it, and — only if it passes the configured **R² quality threshold** — deploys it automatically to Hugging Face Hub.

---

# How it Works

```
push/PR to GitHub
        │
        ▼
   ┌────────┐
   │  test  │   pytest sanity checks
   └───┬────┘
       ▼
┌──────────────────────────┐
│ train_and_evaluate       │
│ prepare → train → eval   │
└──────────┬───────────────┘
           │
           │ fails if R² < params.yaml threshold
           ▼
┌────────────────────────────┐
│ deploy_to_huggingface      │
│ uploads model.pkl to HF    │
└────────────────────────────┘
```

---

# Dataset

This project uses the **Boston Housing** dataset to train a **Random Forest Regressor** for predicting median house prices (`medv`).

---

# Project Structure

```
lab 5
│
├── src
│   ├── prepare.py
│   ├── train.py
│   ├── evaluate.py
│   └── register.py
│
├── tests
│   └── test_pipeline.py
│
├── data
│   ├── BostonHousing.csv
│   ├── train.csv
│   └── test.csv
│
├── models
│   └── model.pkl
│
├── params.yaml
├── requirements.txt
├── metrics.json
└── README.md
```

---

# Pipeline

## 1. Prepare Dataset

```
python src/prepare.py
```

- Loads `BostonHousing.csv`
- Splits dataset into train and test sets
- Saves:
  - `data/train.csv`
  - `data/test.csv`

---

## 2. Train Model

```
python src/train.py
```

- Trains a Random Forest Regressor
- Saves:

```
models/model.pkl
```

---

## 3. Evaluate Model

```
python src/evaluate.py
```

Calculates:

- MAE
- RMSE
- R² Score

Results are saved in

```
metrics.json
```

---

# Quality Gate

The deployment only proceeds if the model satisfies the R² threshold configured in `params.yaml`.

Example:

```yaml
evaluate:
  min_r2: 0.80
```

If the model's R² score is lower than this threshold, the workflow stops and the model is **not deployed**.

---

# Running Locally

Install dependencies

```bash
pip install -r requirements.txt
```

Run the pipeline

```bash
python src/prepare.py
python src/train.py
python src/evaluate.py
```

Run tests

```bash
pytest
```

---

# GitHub Actions

Every push to the `main` branch automatically:

1. Runs tests
2. Prepares the dataset
3. Trains the model
4. Evaluates the model
5. Checks the R² quality gate
6. Uploads the trained model to Hugging Face Hub

---

# Hugging Face Setup

Create the following GitHub Secret:

```
HF_TOKEN
```

Create the following GitHub Variable:

```
HF_REPO_ID=yasi-tiwari25/boston-housing-rf
```

---

# Hugging Face Model

```
https://huggingface.co/yasi-tiwari25/boston-housing-rf

after navigating to link click on files and versions to view model.pkl
```
