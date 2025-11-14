"""
API REST para predicción de poder de superhéroes
Implementado con FastAPI
"""

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
import pickle
import pandas as pd
import os
from typing import Dict

# Inicializar FastAPI
app = FastAPI(
    title="Superhero Power Predictor API",
    description="API para predecir el poder de superhéroes usando ML",
    version="1.0.0"
)

# Variables globales para el modelo
MODEL_DATA = None
MODEL = None


class Features(BaseModel):
    """Schema para las features de entrada"""
    intelligence: float = Field(..., ge=0, le=100, description="Intelligence score")
    strength: float = Field(..., ge=0, le=100, description="Strength score")
    speed: float = Field(..., ge=0, le=100, description="Speed score")
    durability: float = Field(..., ge=0, le=100, description="Durability score")
    combat: float = Field(..., ge=0, le=100, description="Combat score")
    height_cm: float = Field(..., gt=0, description="Height in centimeters")
    weight_kg: float = Field(..., gt=0, description="Weight in kilograms")


class PredictionRequest(BaseModel):
    """Schema para request de predicción"""
    features: Features


class PredictionResponse(BaseModel):
    """Schema para response de predicción"""
    power: float
    model_type: str


def load_model():
    """
    Carga el modelo desde model/model.pkl
    Se ejecuta una sola vez al iniciar la aplicación
    """
    global MODEL_DATA, MODEL
    
    model_path = os.path.join(os.path.dirname(__file__), 'model', 'model.pkl')
    
    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"Model file not found at {model_path}. "
            "Please run 'python api/train_model.py' first."
        )
    
    with open(model_path, 'rb') as f:
        MODEL_DATA = pickle.load(f)
    
    MODEL = MODEL_DATA['model']
    print(f"✓ Model loaded: {MODEL_DATA['model_type']}")
    print(f"  RMSE: {MODEL_DATA['rmse']:.4f}")


@app.on_event("startup")
async def startup_event():
    """Evento que se ejecuta al iniciar la API"""
    print("Starting API...")
    load_model()
    print("API ready!")


@app.get("/health")
async def health_check():
    """
    Endpoint de verificación rápida
    """
    return {"status": "ok"}


@app.get("/info")
async def get_info():
    """
    Endpoint con información del equipo y modelo
    """
    if MODEL_DATA is None:
        raise HTTPException(status_code=500, detail="Model not loaded")
    
    return {
        "team_name": "Equipo Milanesa",
        "model_type": MODEL_DATA['model_type'],
        "best_hyperparameters": MODEL_DATA['best_params'],
        "rmse": round(MODEL_DATA['rmse'], 4),
        "features": MODEL_DATA['feature_names'],
        "preprocessing": MODEL_DATA['preprocessing'],
        "description": (
            "Este modelo predice el poder de superhéroes basándose en "
            "características físicas y habilidades. El modelo fue entrenado "
            "usando los datos del dataset de superhéroes y optimizado mediante "
            "Optimización Bayesiana. No se requiere preprocesamiento adicional "
            "para Random Forest, ya que es invariante a escalas."
        )
    }


@app.post("/predict", response_model=PredictionResponse)
async def predict(request: PredictionRequest):
    """
    Endpoint principal de inferencia
    Recibe features crudas y devuelve predicción de poder
    """
    if MODEL is None:
        raise HTTPException(status_code=500, detail="Model not loaded")
    
    try:
        # Convertir features a DataFrame con el orden correcto
        features_dict = {
            'intelligence': request.features.intelligence,
            'strength': request.features.strength,
            'speed': request.features.speed,
            'durability': request.features.durability,
            'combat': request.features.combat,
            'height_cm': request.features.height_cm,
            'weight_kg': request.features.weight_kg
        }
        
        # Verificar que tenemos todas las features necesarias
        expected_features = MODEL_DATA['feature_names']
        if set(features_dict.keys()) != set(expected_features):
            raise HTTPException(
                status_code=400,
                detail=f"Expected features: {expected_features}"
            )
        
        # Crear DataFrame con el orden correcto
        X = pd.DataFrame([features_dict])[expected_features]
        
        # Realizar predicción
        prediction = MODEL.predict(X)[0]
        
        # Asegurar que la predicción está en rango válido [0, 100]
        prediction = max(0.0, min(100.0, float(prediction)))
        
        return PredictionResponse(
            power=round(prediction, 2),
            model_type=MODEL_DATA['model_type']
        )
        
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.get("/")
async def root():
    """
    Endpoint raíz con información básica
    """
    return {
        "message": "Superhero Power Predictor API",
        "endpoints": {
            "/health": "Health check",
            "/info": "Model and team information",
            "/predict": "Make predictions (POST)",
            "/docs": "Interactive API documentation"
        }
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
