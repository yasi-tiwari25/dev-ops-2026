from fastapi import FastAPI, Request, Form
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
import joblib
import pandas as pd
import os

app = FastAPI(
    title="Breast Cancer Classification API",
    description="Predict whether a tumor is Benign or Malignant"
)

templates = Jinja2Templates(directory="templates")

# Load model
model_path = os.path.join(os.path.dirname(__file__), "model.pkl")
model = joblib.load(model_path)

FEATURE_NAMES = [
    "mean radius","mean texture","mean perimeter","mean area","mean smoothness",
    "mean compactness","mean concavity","mean concave points","mean symmetry",
    "mean fractal dimension","radius error","texture error","perimeter error",
    "area error","smoothness error","compactness error","concavity error",
    "concave points error","symmetry error","fractal dimension error",
    "worst radius","worst texture","worst perimeter","worst area",
    "worst smoothness","worst compactness","worst concavity",
    "worst concave points","worst symmetry","worst fractal dimension"
]

CLASS_NAMES = ["Malignant", "Benign"]


@app.get("/health")
def health():
    return {"status": "ok"}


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


@app.post("/", response_class=HTMLResponse)
def predict(
    request: Request,

    mean_radius: float = Form(...),
    mean_texture: float = Form(...),
    mean_perimeter: float = Form(...),
    mean_area: float = Form(...),
    mean_smoothness: float = Form(...),
    mean_compactness: float = Form(...),
    mean_concavity: float = Form(...),
    mean_concave_points: float = Form(...),
    mean_symmetry: float = Form(...),
    mean_fractal_dimension: float = Form(...),

    radius_error: float = Form(...),
    texture_error: float = Form(...),
    perimeter_error: float = Form(...),
    area_error: float = Form(...),
    smoothness_error: float = Form(...),
    compactness_error: float = Form(...),
    concavity_error: float = Form(...),
    concave_points_error: float = Form(...),
    symmetry_error: float = Form(...),
    fractal_dimension_error: float = Form(...),

    worst_radius: float = Form(...),
    worst_texture: float = Form(...),
    worst_perimeter: float = Form(...),
    worst_area: float = Form(...),
    worst_smoothness: float = Form(...),
    worst_compactness: float = Form(...),
    worst_concavity: float = Form(...),
    worst_concave_points: float = Form(...),
    worst_symmetry: float = Form(...),
    worst_fractal_dimension: float = Form(...)
):

    values = [[
        mean_radius,
        mean_texture,
        mean_perimeter,
        mean_area,
        mean_smoothness,
        mean_compactness,
        mean_concavity,
        mean_concave_points,
        mean_symmetry,
        mean_fractal_dimension,
        radius_error,
        texture_error,
        perimeter_error,
        area_error,
        smoothness_error,
        compactness_error,
        concavity_error,
        concave_points_error,
        symmetry_error,
        fractal_dimension_error,
        worst_radius,
        worst_texture,
        worst_perimeter,
        worst_area,
        worst_smoothness,
        worst_compactness,
        worst_concavity,
        worst_concave_points,
        worst_symmetry,
        worst_fractal_dimension
    ]]

    df = pd.DataFrame(values, columns=FEATURE_NAMES)

    pred = model.predict(df)[0]

    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={
            "features": FEATURE_NAMES,
            "prediction": CLASS_NAMES[pred]
        }
    )