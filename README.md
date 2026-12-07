# AutoValor Perú

Plataforma académica para estimar el precio de vehículos usados y analizar su segmento mediante cuatro modelos de Machine Learning.

## Modelos
- Random Forest Regressor: estimación del precio en soles.
- Gradient Boosting Regressor: segunda estimación del precio.
- Random Forest Classifier: categoría Económico, Medio o Premium.
- K-Means: agrupación de vehículos en cinco segmentos.

## Datos
Se generan 15 000 registros sintéticos con 10 variables predictoras y precio objetivo. Los datos son exclusivamente académicos y no representan avisos reales ni tasaciones comerciales.

## Ejecutar localmente
```bash
pip install -r backend/requirements.txt
python backend/generate_data.py
python backend/train.py
uvicorn backend.app.main:app --reload
```
Abrir http://127.0.0.1:8000. Documentación API: http://127.0.0.1:8000/docs

## Despliegue en Render
El repositorio incluye `Dockerfile` y `render.yaml`. El contenedor genera los datos sintéticos, entrena los cuatro modelos y luego inicia FastAPI.


## Actualización de resultados y financiamiento
- El resultado de cada análisis muestra información individual de los cuatro modelos: dos estimaciones de regresión, categoría y probabilidades del clasificador, y asignación/distancia al centroide de K-Means.
- El simulador de financiamiento calcula cuota mensual fija con tasa anual ingresada, cuota inicial opcional y plazos de 12, 24, 36, 48 o 60 meses. Es un cálculo referencial y no incluye seguros, comisiones ni TCEA.
- La pestaña Métricas incluye MAE, RMSE, R², métricas de clasificación, matriz de confusión y distribución de clusters.
- Los modelos incluidos fueron serializados con scikit-learn 1.8.0. Instala las dependencias desde `backend/requirements.txt` para mantener compatibilidad.
