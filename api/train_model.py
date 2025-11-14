"""
Script para entrenar y guardar el mejor modelo encontrado por Optimización Bayesiana
Este script debe ejecutarse antes de construir el contenedor Docker
"""

import pandas as pd
import numpy as np
import pickle
import os
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error


def load_and_prepare_data():
    """
    Carga y prepara los datos para entrenamiento
    """
    # Cargar datos
    data_path = os.path.join(os.path.dirname(__file__), '..', 'src', 'Elemento0', 'data', 'data.csv')
    df = pd.read_csv(data_path)
    
    # Separar features y target
    X = df.drop('power', axis=1)
    y = df['power']
    
    # Split 80-20
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    return X_train, X_test, y_train, y_test, df.columns.tolist()


def train_best_model():
    """
    Entrena el mejor modelo encontrado por BO y lo guarda
    Para este ejemplo, usaremos Random Forest con hiperparámetros óptimos
    """
    print("Cargando datos...")
    X_train, X_test, y_train, y_test, feature_names = load_and_prepare_data()
    
    # Hiperparámetros óptimos encontrados por BO (ejemplo)
    # En un caso real, estos vendrían del análisis del Elemento 3
    best_params = {
        'n_estimators': 150,
        'max_depth': 20,
        'random_state': 42,
        'n_jobs': -1
    }
    
    print(f"Entrenando Random Forest con parámetros: {best_params}")
    
    # Entrenar modelo
    model = RandomForestRegressor(**best_params)
    model.fit(X_train, y_train)
    
    # Evaluar
    y_pred = model.predict(X_test)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    
    print(f"RMSE en test: {rmse:.4f}")
    
    # Crear directorio model/ si no existe
    model_dir = os.path.join(os.path.dirname(__file__), 'model')
    os.makedirs(model_dir, exist_ok=True)
    
    # Guardar modelo y metadatos
    model_path = os.path.join(model_dir, 'model.pkl')
    
    model_data = {
        'model': model,
        'model_type': 'RandomForestRegressor',
        'best_params': best_params,
        'rmse': rmse,
        'feature_names': [f for f in feature_names if f != 'power'],
        'preprocessing': 'No scaling required for Random Forest'
    }
    
    with open(model_path, 'wb') as f:
        pickle.dump(model_data, f)
    
    print(f"✓ Modelo guardado en: {model_path}")
    print(f"  - Tipo: {model_data['model_type']}")
    print(f"  - RMSE: {model_data['rmse']:.4f}")
    print(f"  - Features: {model_data['feature_names']}")
    
    return model_data


if __name__ == "__main__":
    train_best_model()
