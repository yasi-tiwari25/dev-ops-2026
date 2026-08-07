from fastapi import FastAPI, Request, Form
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
import joblib
import pandas as pd
import os

# ==========================
# Create FastAPI App
# ==========================
app = FastAPI(
    title="Boston Housing Price Prediction API",
    description="Predict Boston house prices using a trained Random Forest model",
    version="1.0"
)

templates = Jinja2Templates(directory="templates")

# ==========================
# Load Trained Model
# ==========================
model_path = os.path.join(os.path.dirname(__file__), "model.pkl")

try:
    model = joblib.load(model_path)
except Exception as e:
    model = None
    print(f"Error loading model: {e}")

FEATURE_NAMES = [
    "crim",
    "zn",
    "indus",
    "chas",
    "nox",
    "rm",
    "age",
    "dis",
    "rad",
    "tax",
    "ptratio",
    "b",
    "lstat"
]

# ==========================
# Home Page
# ==========================
@app.get("/", response_class=HTMLResponse)
def home(request: Request):
    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={
            "features": FEATURE_NAMES,
            "prediction": None
        }
    )

# ==========================
# Health Check
# ==========================
@app.get("/health")
def health():
    return {
        "status": "ok",
        "model_loaded": model is not None
    }

# ==========================
# Predict Price
# ==========================
@app.post("/", response_class=HTMLResponse)
@app.post("/", response_class=HTMLResponse)
def predict(
    request: Request,
    crim: float = Form(...),
    zn: float = Form(...),
    indus: float = Form(...),
    chas: float = Form(...),
    nox: float = Form(...),
    rm: float = Form(...),
    age: float = Form(...),
    dis: float = Form(...),
    rad: float = Form(...),
    tax: float = Form(...),
    ptratio: float = Form(...),
    b: float = Form(...),
    lstat: float = Form(...)
):

    input_df = pd.DataFrame([[
        crim,
        zn,
        indus,
        chas,
        nox,
        rm,
        age,
        dis,
        rad,
        tax,
        ptratio,
        b,
        lstat
    ]], columns=FEATURE_NAMES)

    prediction = model.predict(input_df)[0]

    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={
            "features": FEATURE_NAMES,
            "prediction": f"${prediction * 1000:,.2f}"
        }
    )