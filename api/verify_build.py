#!/usr/bin/env python3
"""
Script de verificación previo a construcción de Docker
Verifica que todos los archivos necesarios existen y son válidos
"""

import os
import sys
import pickle


def check_file_exists(filepath, description):
    """Verifica que un archivo existe"""
    if os.path.exists(filepath):
        print(f"✓ {description}: {filepath}")
        return True
    else:
        print(f"✗ {description} no encontrado: {filepath}")
        return False


def check_model_file():
    """Verifica que el modelo existe y es válido"""
    model_path = "api/model/model.pkl"
    
    if not os.path.exists(model_path):
        print(f"✗ Modelo no encontrado: {model_path}")
        print("  Ejecuta: make train")
        return False
    
    try:
        with open(model_path, 'rb') as f:
            model_data = pickle.load(f)
        
        required_keys = ['model', 'model_type', 'best_params', 'feature_names']
        for key in required_keys:
            if key not in model_data:
                print(f"✗ Modelo inválido: falta clave '{key}'")
                return False
        
        print(f"✓ Modelo válido: {model_path}")
        print(f"  Tipo: {model_data['model_type']}")
        print(f"  RMSE: {model_data.get('rmse', 'N/A'):.4f}")
        return True
    except Exception as e:
        print(f"✗ Error al cargar modelo: {e}")
        return False


def check_data_file():
    """Verifica que el dataset existe"""
    data_path = "src/Elemento0/data/data.csv"
    
    if not os.path.exists(data_path):
        print(f"✗ Dataset no encontrado: {data_path}")
        return False
    
    print(f"✓ Dataset encontrado: {data_path}")
    
    # Verificar que tiene contenido
    try:
        import pandas as pd
        df = pd.read_csv(data_path)
        print(f"  Filas: {len(df)}, Columnas: {len(df.columns)}")
        return True
    except Exception as e:
        print(f"✗ Error al leer dataset: {e}")
        return False


def main():
    print("\n" + "="*60)
    print("VERIFICACIÓN PRE-BUILD")
    print("="*60 + "\n")
    
    checks = []
    
    # Archivos requeridos
    print("Verificando archivos requeridos...\n")
    checks.append(check_file_exists("api/main.py", "API principal"))
    checks.append(check_file_exists("api/requirements.txt", "Requirements"))
    checks.append(check_file_exists("api/train_model.py", "Script de entrenamiento"))
    checks.append(check_file_exists("deployments/Dockerfile", "Dockerfile"))
    checks.append(check_file_exists("Makefile", "Makefile"))
    
    print()
    
    # Dataset
    print("Verificando dataset...\n")
    checks.append(check_data_file())
    
    print()
    
    # Modelo
    print("Verificando modelo entrenado...\n")
    checks.append(check_model_file())
    
    # Resumen
    print("\n" + "="*60)
    print("RESUMEN")
    print("="*60 + "\n")
    
    if all(checks):
        print("✓ Todas las verificaciones pasaron")
        print("\nPuedes continuar con:")
        print("  make build    # Construir imagen Docker")
        print("  make run      # Ejecutar contenedor")
        print("  make test     # Probar endpoints")
        return 0
    else:
        failed = sum(1 for c in checks if not c)
        print(f"✗ {failed} verificación(es) fallaron")
        print("\nPor favor corrige los errores antes de continuar.")
        return 1


if __name__ == "__main__":
    sys.exit(main())
