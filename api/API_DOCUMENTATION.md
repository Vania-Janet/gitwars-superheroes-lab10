# Elemento 4 - Documentación de la API

## 📦 Archivos Creados

### Estructura Completa

```
gitwars-superheroes-lab10/
│
├── api/                           # Directorio de la API
│   ├── main.py                    # API FastAPI con endpoints
│   ├── train_model.py             # Script para entrenar modelo
│   ├── requirements.txt           # Dependencias Python
│   ├── test_api.py                # Script de testing completo
│   ├── verify_build.py            # Verificación pre-build
│   ├── README.md                  # Documentación de la API
│   └── model/                     # Directorio del modelo
│       └── model.pkl              # Modelo entrenado (generado)
│
├── deployments/
│   └── Dockerfile                 # Imagen Docker
│
├── .dockerignore                  # Exclusiones para Docker
├── Makefile                       # Automatización de tareas
└── ELEMENTO4_GUIA.md              # Guía de implementación
```

## 🎯 Endpoints de la API

### 1. GET /health
**Propósito:** Verificación rápida del estado de la API

**Request:**
```bash
curl http://localhost:8000/health
```

**Response:**
```json
{
  "status": "ok"
}
```

---

### 2. GET /info
**Propósito:** Información del equipo y modelo

**Request:**
```bash
curl http://localhost:8000/info
```

**Response:**
```json
{
  "team_name": "Equipo Milanesa",
  "model_type": "RandomForestRegressor",
  "best_hyperparameters": {
    "n_estimators": 150,
    "max_depth": 20,
    "random_state": 42,
    "n_jobs": -1
  },
  "rmse": 5.2341,
  "features": [
    "intelligence",
    "strength",
    "speed",
    "durability",
    "combat",
    "height_cm",
    "weight_kg"
  ],
  "preprocessing": "No scaling required for Random Forest",
  "description": "Este modelo predice el poder de superhéroes..."
}
```

---

### 3. POST /predict
**Propósito:** Predicción del poder de un superhéroe

**Request:**
```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "features": {
      "intelligence": 50,
      "strength": 80,
      "speed": 60,
      "durability": 70,
      "combat": 55,
      "height_cm": 185,
      "weight_kg": 90
    }
  }'
```

**Response:**
```json
{
  "power": 68.45,
  "model_type": "RandomForestRegressor"
}
```

**Validaciones:**
- Todas las features son requeridas
- Valores numéricos: intelligence, strength, speed, durability, combat deben estar en [0, 100]
- height_cm y weight_kg deben ser > 0
- La predicción siempre estará en el rango [0, 100]

---

### 4. GET /docs
**Propósito:** Documentación interactiva de Swagger UI

**Request:**
```bash
# Abrir en navegador
open http://localhost:8000/docs
```

Proporciona interfaz interactiva para probar todos los endpoints.

---

### 5. GET /
**Propósito:** Información general de la API

**Request:**
```bash
curl http://localhost:8000/
```

**Response:**
```json
{
  "message": "Superhero Power Predictor API",
  "endpoints": {
    "/health": "Health check",
    "/info": "Model and team information",
    "/predict": "Make predictions (POST)",
    "/docs": "Interactive API documentation"
  }
}
```

## 🐳 Comandos Docker

### Construcción Manual (sin Makefile)

```bash
# Construir imagen
docker build -f deployments/Dockerfile -t superhero-predictor:latest .

# Ejecutar contenedor
docker run -d --name superhero-api -p 8000:8000 superhero-predictor:latest

# Ver logs
docker logs superhero-api

# Ver logs en tiempo real
docker logs -f superhero-api

# Detener contenedor
docker stop superhero-api

# Eliminar contenedor
docker rm superhero-api

# Eliminar imagen
docker rmi superhero-predictor:latest
```

### Comandos con Makefile (recomendado)

```bash
make train      # Entrenar modelo
make build      # Construir imagen
make run        # Ejecutar contenedor
make status     # Ver estado
make logs       # Ver logs
make test       # Probar endpoints
make stop       # Detener
make clean      # Limpiar todo
```

## 📊 Flujo de Datos

```
Cliente → FastAPI → Validación (Pydantic) → Preprocesamiento → Modelo → Predicción → Response
   ↓
Request JSON
{
  "features": {
    "intelligence": 50,
    ...
  }
}
   ↓
Validación
- Tipos correctos
- Rangos válidos
- Todas las features presentes
   ↓
DataFrame
[intelligence, strength, speed, ...]
   ↓
Random Forest Model
   ↓
Predicción (power)
   ↓
Response JSON
{
  "power": 68.45,
  "model_type": "RandomForestRegressor"
}
```

## 🔒 Características de Seguridad

- **Validación de entrada:** Pydantic valida automáticamente tipos y rangos
- **Manejo de errores:** HTTPException para errores controlados
- **Sanitización:** Clipping de predicciones al rango [0, 100]
- **Timeout:** Configurado en el Dockerfile
- **Healthcheck:** Docker healthcheck cada 30 segundos

## 🎨 Personalización

### Cambiar el Modelo

1. Modificar `api/train_model.py`
2. Cambiar `model_type` y `best_params`
3. Ejecutar `make train`
4. Reconstruir: `make clean && make build`

### Cambiar Puerto

En `Makefile`:
```makefile
PORT = 9000  # Cambiar de 8000 a 9000
```

En `Dockerfile`:
```dockerfile
EXPOSE 9000
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "9000"]
```

### Agregar Nuevas Features

1. Actualizar `Features` class en `api/main.py`
2. Reentrenar modelo con nuevas features
3. Actualizar documentación

## 📈 Métricas y Monitoring

### Ver Uso de Recursos

```bash
# CPU y memoria del contenedor
docker stats superhero-api

# Procesos dentro del contenedor
docker top superhero-api
```

### Ver Logs Estructurados

```bash
# Últimas 50 líneas
docker logs --tail 50 superhero-api

# Últimas líneas con timestamp
docker logs -t --tail 20 superhero-api

# En tiempo real
docker logs -f superhero-api
```

## 🧪 Testing

### Script de Testing Automático

```bash
# Testing completo
python3 api/test_api.py

# O con make
make test
```

### Testing Manual con curl

```bash
# Health check
curl http://localhost:8000/health

# Info
curl http://localhost:8000/info | jq

# Predict
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"features": {"intelligence": 100, "strength": 100, "speed": 100, "durability": 100, "combat": 100, "height_cm": 200, "weight_kg": 150}}' \
  | jq
```

### Testing con Python requests

```python
import requests

# Health check
r = requests.get('http://localhost:8000/health')
print(r.json())

# Predict
r = requests.post('http://localhost:8000/predict', json={
    "features": {
        "intelligence": 50,
        "strength": 80,
        "speed": 60,
        "durability": 70,
        "combat": 55,
        "height_cm": 185,
        "weight_kg": 90
    }
})
print(r.json())
```

## 🐛 Debugging

### El contenedor no arranca

```bash
# Ver logs detallados
docker logs superhero-api

# Verificar que el puerto está libre
lsof -i :8000

# Inspeccionar contenedor
docker inspect superhero-api
```

### La API no responde

```bash
# Verificar que está corriendo
docker ps | grep superhero-api

# Probar desde dentro del contenedor
docker exec -it superhero-api curl http://localhost:8000/health

# Ver procesos
docker exec -it superhero-api ps aux
```

### Errores de modelo

```bash
# Verificar que existe el modelo
ls -lh api/model/model.pkl

# Probar carga del modelo
python3 -c "import pickle; pickle.load(open('api/model/model.pkl', 'rb'))"
```

## 📋 Checklist de Entrega

- [ ] `make train` ejecuta sin errores
- [ ] `api/model/model.pkl` existe y es válido
- [ ] `make verify` pasa todas las verificaciones
- [ ] `make build` construye la imagen exitosamente
- [ ] `make run` inicia el contenedor
- [ ] `curl http://localhost:8000/health` retorna `{"status": "ok"}`
- [ ] `curl http://localhost:8000/info` retorna información correcta
- [ ] `curl POST http://localhost:8000/predict` retorna predicción válida
- [ ] `make evaluate` completa sin errores
- [ ] `make package` genera el tarball
- [ ] Hiperparámetros actualizados del Elemento 3
- [ ] Nombre del equipo actualizado en `main.py`
- [ ] README y documentación completa

## 🎓 Referencias y Recursos

- **FastAPI:** https://fastapi.tiangolo.com/
- **Docker:** https://docs.docker.com/
- **Pydantic:** https://docs.pydantic.dev/
- **Scikit-learn:** https://scikit-learn.org/
- **Make:** https://www.gnu.org/software/make/

---

**Creado para Elemento 4 - Lab 10**
