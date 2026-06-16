from pathlib import Path

import joblib
import pandas as pd

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field


app = FastAPI(
    title="Heart Disease Prediction API",
    description="Predict heart disease risk using a trained Random Forest model.",
    version="2.0"
)


# ==============================
# Load Model and Scaler
# ==============================

BASE_DIR = Path(__file__).resolve().parent.parent

model = joblib.load(BASE_DIR / "models" / "optimized_model.pkl")
scaler = joblib.load(BASE_DIR / "models" / "scaler.pkl")


# ==============================
# Input Schema
# ==============================

class PatientData(BaseModel):

    age: int = Field(
        ...,
        ge=1,
        le=120,
        description="Patient age"
    )

    gender: str = Field(
        ...,
        description="male or female"
    )

    chest_pain_type: str = Field(
        ...,
        description="typical_angina, atypical_angina, non_anginal_pain, asymptomatic"
    )

    resting_blood_pressure: int = Field(
        ...,
        description="Resting blood pressure (mm Hg)"
    )

    cholesterol: int = Field(
        ...,
        description="Serum cholesterol level"
    )

    fasting_blood_sugar: str = Field(
        ...,
        description="normal or high"
    )

    resting_ecg: str = Field(
        ...,
        description="normal, stt_abnormality, left_ventricular_hypertrophy"
    )

    max_heart_rate: int = Field(
        ...,
        description="Maximum heart rate achieved"
    )

    exercise_induced_angina: str = Field(
        ...,
        description="yes or no"
    )

    oldpeak: float = Field(
        ...,
        description="ST depression induced by exercise"
    )

    st_slope: str = Field(
        ...,
        description="upsloping, flat, downsloping"
    )

    major_vessels: int = Field(
        ...,
        ge=0,
        le=4,
        description="Number of major vessels"
    )

    thalassemia: str = Field(
        ...,
        description="normal, fixed_defect, reversible_defect"
    )


# ==============================
# Mapping Dictionaries
# ==============================

gender_map = {
    "female": 0,
    "male": 1
}

cp_map = {
    "typical_angina": 0,
    "atypical_angina": 1,
    "non_anginal_pain": 2,
    "asymptomatic": 3
}

fbs_map = {
    "normal": 0,
    "high": 1
}

restecg_map = {
    "normal": 0,
    "stt_abnormality": 1,
    "left_ventricular_hypertrophy": 2
}

exng_map = {
    "no": 0,
    "yes": 1
}

slope_map = {
    "upsloping": 0,
    "flat": 1,
    "downsloping": 2
}

thal_map = {
    "normal": 1,
    "fixed_defect": 2,
    "reversible_defect": 3
}


# ==============================
# Routes
# ==============================

@app.get("/")
def home():

    return {
        "message": "Heart Disease Prediction API is running"
    }


@app.post("/predict")
def predict(data: PatientData):

    try:

        input_data = {
            "age": data.age,
            "sex": gender_map[data.gender.lower()],
            "cp": cp_map[data.chest_pain_type.lower()],
            "trtbps": data.resting_blood_pressure,
            "chol": data.cholesterol,
            "fbs": fbs_map[data.fasting_blood_sugar.lower()],
            "restecg": restecg_map[data.resting_ecg.lower()],
            "thalachh": data.max_heart_rate,
            "exng": exng_map[data.exercise_induced_angina.lower()],
            "oldpeak": data.oldpeak,
            "slp": slope_map[data.st_slope.lower()],
            "caa": data.major_vessels,
            "thall": thal_map[data.thalassemia.lower()]
        }

    except KeyError as e:

        raise HTTPException(
            status_code=400,
            detail=f"Invalid value provided: {e}"
        )

    input_df = pd.DataFrame([input_data])

    scaled_data = scaler.transform(input_df)

    prediction = model.predict(scaled_data)[0]

    risk = "High Risk" if prediction == 1 else "Low Risk"

    return {
        "prediction": int(prediction),
        "risk": risk
    }