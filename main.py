from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import joblib

app = FastAPI()

# Enable CORS so your Vercel frontend is allowed to talk to Render
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Allows all origins (Vercel, custom domain, localhost)
    allow_credentials=True,
    allow_methods=["*"],  # Allows POST, GET, etc.
    allow_headers=["*"],
)

# Load your compressed model
model = joblib.load("bhopal_model.pkl")

class PropertyInput(BaseModel):
    location_code: int
    type_code: int
    area_sqft: float

@app.get("/")
def root():
    return {"status": "Bhopal AI Engine active!"}

@app.post("/predict")
def predict(data: PropertyInput):
    # Features array: [location_code, type_code, area_sqft]
    prediction = model.predict([[data.location_code, data.type_code, data.area_sqft]])
    return {"predicted_price": round(float(prediction[0]), 2)}