from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
import joblib

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
# Load trained model
model = joblib.load("icecream_sales_model.pkl")

@app.get("/")
def home():
    return {"message": "Ice Cream Sales Prediction API is running"}


@app.get("/predict")
def predict(temperature: float):
    prediction = model.predict([[temperature]])

    return {
        "temperature": temperature,
        "predicted_sales": float(prediction[0])
    }

