import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import numpy as np
import tensorflow as tf
import joblib
import os

app = FastAPI()

# Izinkan Frontend Netlify mengakses Backend ini
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- LOAD MODEL & SCALER ---
MODEL_PATH = 'stroke_prediction_model (2).h5'
SCALER_PATH = 'scaler (2).joblib'

model = tf.keras.models.load_model(MODEL_PATH)
scaler = joblib.load(SCALER_PATH)

class PatientData(BaseModel):
    gender: str
    age: float
    hypertension: int
    heart_disease: int
    ever_married: str
    work_type: str
    residence_type: str
    avg_glucose_level: float
    bmi: float
    smoking_status: str

@app.get("/")
def home():
    return {"message": "API JanganStroke.COM Aktif"}

@app.post("/predict")
async def predict(data: PatientData):
    try:
        # 1. SCALING (Hanya 3 Fitur Numerik: Age, Glucose, BMI)
        numerics = np.array([[data.age, data.avg_glucose_level, data.bmi]])
        scaled_numerics = scaler.transform(numerics)[0]
        s_age, s_glu, s_bmi = scaled_numerics

        # 2. ENCODING (Drop_First=True Logic)
        gender_male = 1 if data.gender == "Male" else 0
        married_yes = 1 if data.ever_married == "Yes" else 0
        residence_urban = 1 if data.residence_type == "Urban" else 0
        
        # Work Type Mapping
        work_never = 1 if data.work_type == "Never_worked" else 0
        work_private = 1 if data.work_type == "Private" else 0
        work_self = 1 if data.work_type == "Self-employed" else 0
        work_children = 1 if data.work_type == "children" else 0

        # Smoking Status Mapping
        smoke_formerly = 1 if data.smoking_status == "formerly smoked" else 0
        smoke_never = 1 if data.smoking_status == "never smoked" else 0
        smoke_smokes = 1 if data.smoking_status == "smokes" else 0

        # 3. SUSUN 15 FITUR (Urutan disesuaikan dengan preprocessing pandas)
        features = [
            s_age, data.hypertension, data.heart_disease, s_glu, s_bmi,
            gender_male, married_yes, work_never, work_private, work_self,
            work_children, residence_urban, smoke_formerly, smoke_never, smoke_smokes
        ]

        final_input = np.array([features], dtype=np.float32)

        # 4. PREDIKSI
        prediction_prob = model.predict(final_input)
        prob = float(prediction_prob[0][0])
        
        # Threshold 0.4 agar lebih sensitif terhadap risiko tinggi
        is_stroke = prob > 0.4 

        return {
            "prediction": "Stroke" if is_stroke else "Normal",
            "confidence": f"{prob * 100:.2f}%" if is_stroke else f"{(1-prob) * 100:.2f}%"
        }
    except Exception as e:
        return JSONResponse(status_code=500, content={"error": str(e)})

if __name__ == "__main__":
    # Port 7860 wajib untuk Hugging Face Spaces
    uvicorn.run(app, host="0.0.0.0", port=7860)