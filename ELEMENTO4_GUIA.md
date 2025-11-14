# Elemento 4 - Guía de Implementación y Entrega

## 📋 Checklist de Entregables

- [x] `api/main.py` - API REST con FastAPI
- [x] `api/requirements.txt` - Dependencias Python
- [x] `api/train_model.py` - Script para entrenar modelo
- [x] `api/model/model.pkl` - Modelo entrenado (generado por train_model.py)
- [x] `deployments/Dockerfile` - Imagen Docker
- [x] `Makefile` - Automatización de tareas
- [x] `.dockerignore` - Exclusiones para Docker

## 🚀 Flujo de Trabajo

### 1. Preparación Inicial

```bash
# Asegúrate de estar en la rama correcta
git checkout Elemento4/nombre-del-equipo

# O crea la rama si no existe
git checkout -b Elemento4/nombre-del-equipo
```

### 2. Entrenar el Modelo

```bash
# Entrena el modelo con los mejores hiperparámetros del Elemento 3
make train
```

Este comando:
- Lee el dataset de `src/Elemento0/data/data.csv`
- Entrena el modelo con los mejores hiperparámetros
- Guarda el modelo en `api/model/model.pkl`

**IMPORTANTE:** Debes actualizar `api/train_model.py` con los hiperparámetros óptimos encontrados en el Elemento 3.

### 3. Verificar Configuración

```bash
# Verifica que todo está listo para construir
make verify
```

### 4. Construir Imagen Docker

```bash
# Construye la imagen Docker
make build
```

### 5. Ejecutar Contenedor

```bash
# Levanta el contenedor en segundo plano
make run
```

### 6. Probar la API

```bash
# Opción 1: Usar el script de testing
make test

# Opción 2: Tests manuales con curl
curl http://localhost:8000/health
curl http://localhost:8000/info
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"features": {"intelligence": 50, "strength": 80, "speed": 60, "durability": 70, "combat": 55, "height_cm": 185, "weight_kg": 90}}'

# Opción 3: Script de testing completo
python3 api/test_api.py
```

### 7. Verificar Estado

```bash
# Ver estado del contenedor
make status

# Ver logs en tiempo real
make logs
```

### 8. Detener Contenedor

```bash
# Detiene y elimina el contenedor
make stop
```

### 9. Simular Evaluación del Docente

```bash
# Ejecuta el flujo EXACTO que usará el docente
make evaluate
```

Este comando simula el flujo completo:
1. `make build` - Construir imagen
2. `make run` - Ejecutar contenedor
3. Probar los 3 endpoints con curl
4. `make stop` - Detener contenedor

**SI ESTE COMANDO FUNCIONA SIN ERRORES, TU ENTREGA ESTÁ LISTA.**

### 10. Generar Paquete de Entrega

```bash
# Genera el tarball para entregar
make package
```

Esto creará `equipo_<nombre>.tar.gz` con todo lo necesario.

## 📦 Contenido del Paquete

El tarball `equipo_<nombre>.tar.gz` debe incluir:

```
gitwars-superheroes/
├── api/
│   ├── main.py
│   ├── requirements.txt
│   ├── train_model.py
│   └── model/
│       └── model.pkl         # IMPORTANTE: Incluir el modelo entrenado
├── deployments/
│   └── Dockerfile
├── src/
│   ├── Elemento0/
│   │   └── data/
│   │       └── data.csv
│   ├── Elemento1/
│   │   └── orchestrator.py
│   └── Elemento3/
│       └── comparative_analysis.py
├── Makefile
└── README.md
```

## ✅ Verificación Final

Antes de hacer commit y push, verifica:

1. **El modelo está entrenado:**
   ```bash
   ls -lh api/model/model.pkl
   ```
   
2. **El flujo del docente funciona:**
   ```bash
   make evaluate
   ```
   
3. **Todos los endpoints responden correctamente:**
   ```bash
   make test
   ```

4. **El paquete se genera correctamente:**
   ```bash
   make package
   tar -tzf equipo_<nombre>.tar.gz | head -20
   ```

## 🔧 Personalización Requerida

### 1. Actualizar Hiperparámetros Óptimos

En `api/train_model.py`, actualiza la sección:

```python
best_params = {
    'n_estimators': 150,  # Actualizar con tu valor óptimo
    'max_depth': 20,      # Actualizar con tu valor óptimo
    'random_state': 42,
    'n_jobs': -1
}
```

Con los valores encontrados en tu Elemento 3.

### 2. Actualizar Información del Equipo

En `api/main.py`, actualiza el endpoint `/info`:

```python
return {
    "team_name": "Equipo Milanesa",  # CAMBIAR por tu nombre de equipo
    ...
}
```

### 3. Actualizar Nombre en Makefile

En `Makefile`, actualiza la variable:

```makefile
TEAM_NAME = milanesa  # CAMBIAR por tu nombre de equipo
```

## 🐛 Troubleshooting

### Error: "Model file not found"
**Solución:** Ejecuta `make train` antes de `make build`

### Error: "Port 8000 already in use"
**Solución:** 
```bash
make stop
# O manualmente:
docker stop superhero-api
docker rm superhero-api
```

### Error: El contenedor se detiene inmediatamente
**Solución:** Verifica logs con `docker logs superhero-api`

### Error en `/predict`: "Expected features: ..."
**Solución:** Verifica que estás enviando todas las features requeridas

### Docker no encuentra la imagen
**Solución:** 
```bash
make clean
make train
make build
```

## 📝 Comandos del Makefile

| Comando | Descripción |
|---------|-------------|
| `make help` | Muestra todos los comandos disponibles |
| `make train` | Entrena y guarda el modelo |
| `make verify` | Verifica configuración pre-build |
| `make build` | Construye la imagen Docker |
| `make run` | Ejecuta el contenedor |
| `make status` | Muestra estado del contenedor |
| `make logs` | Muestra logs en tiempo real |
| `make test` | Prueba todos los endpoints |
| `make stop` | Detiene el contenedor |
| `make clean` | Limpia recursos Docker |
| `make package` | Genera tarball de entrega |
| `make all` | Ejecuta flujo completo |
| `make evaluate` | Simula evaluación del docente |

## 🎯 Flujo del Docente (Lo que se evaluará)

El docente ejecutará EXACTAMENTE estos comandos:

```bash
# 1. Descomprimir
tar -xzvf equipo_<nombre>.tar.gz

# 2. Entrar al directorio
cd gitwars-superheroes/

# 3. Construir
make build

# 4. Ejecutar
make run

# 5. Probar endpoints
curl http://localhost:8000/health
curl http://localhost:8000/info
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"features": {"intelligence": 50, "strength": 80, "speed": 60, "durability": 70, "combat": 55, "height_cm": 185, "weight_kg": 90}}'

# 6. Detener
make stop
```

**Si CUALQUIERA de estos pasos falla, el PR no será aceptado.**

## 📤 Entrega

1. **Commit y Push:**
   ```bash
   git add .
   git commit -m "Elemento 4: API + Docker + Makefile completado"
   git push origin Elemento4/nombre-del-equipo
   ```

2. **Crear Pull Request:**
   - Título: `Elemento 4 - Nombre del Equipo`
   - Descripción: Incluir screenshot de `make evaluate` exitoso
   - Asignar a reviewer

3. **Generar Tarball (opcional para backup):**
   ```bash
   make package
   # Sube equipo_<nombre>.tar.gz a la plataforma si es necesario
   ```

## ✨ Tips de Éxito

- Ejecuta `make evaluate` antes de crear el PR
- Incluye el modelo entrenado (`model.pkl`) en el commit
- Verifica que el dataset existe en `src/Elemento0/data/data.csv`
- Usa los hiperparámetros REALES del Elemento 3
- Prueba la API manualmente con diferentes valores
- Revisa los logs si algo falla: `make logs`

## 📚 Referencias

- FastAPI: https://fastapi.tiangolo.com/
- Docker: https://docs.docker.com/
- Make: https://www.gnu.org/software/make/manual/

---

**¡Buena suerte con tu entrega! 🚀**
