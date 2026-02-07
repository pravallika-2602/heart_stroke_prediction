from fastapi import FastAPI
from pydantic import BaseModel
import pandas as pd
import joblib
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI(title="Stroke Risk Prediction API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load model and encoders
model = joblib.load("stroke_xgb.pkl")
encoders = joblib.load("encoders.pkl")

class StrokeInput(BaseModel):
    gender: str
    age: int
    hypertension: int
    heart_disease: int
    ever_married: str
    work_type: str
    Residence_type: str
    avg_glucose_level: float
    bmi: float
    smoking_status: str


@app.get("/")
def home():
    return {"message": "Stroke API running 🚀"}


@app.post("/predict")
def predict(data: StrokeInput):

    try:
        input_dict = {
            "gender": encoders["gender"][data.gender],
            "age": data.age,
            "hypertension": data.hypertension,
            "heart_disease": data.heart_disease,
            "ever_married": encoders["ever_married"][data.ever_married],
            "work_type": encoders["work_type"][data.work_type],
            "Residence_type": encoders["Residence_type"][data.Residence_type],
            "avg_glucose_level": data.avg_glucose_level,
            "bmi": data.bmi,
            "smoking_status": encoders["smoking_status"][data.smoking_status]
        }

        df = pd.DataFrame([input_dict])

        feature_order = [
            "gender", "age", "hypertension", "heart_disease",
            "ever_married", "work_type", "Residence_type",
            "avg_glucose_level", "bmi", "smoking_status"
        ]

        df = df[feature_order]

        prediction = int(model.predict(df)[0])

        return {
            "stroke_risk": prediction,
            "risk_level": "High" if prediction == 1 else "Low"
        }

    except KeyError as e:
        return {"error": f"Invalid input value: {str(e)}"}

    except Exception as e:
        return {"error": str(e)}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
