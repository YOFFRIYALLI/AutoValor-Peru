from pathlib import Path
import json, joblib, pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
ROOT=Path(__file__).resolve().parents[1]; MODELS=ROOT/'models'; FRONT=ROOT.parent/'frontend'
app=FastAPI(title='AutoValor Perú | API de Inteligencia Artificial',version='1.0.0',description='Cuatro modelos de Machine Learning para analizar vehículos usados.')
app.add_middleware(CORSMiddleware,allow_origins=['*'],allow_credentials=False,allow_methods=['*'],allow_headers=['*'])
models={}; metadata={}
@app.on_event('startup')
def load_models():
    global models,metadata
    files={'rf':'random_forest_regressor.joblib','gb':'gradient_boosting_regressor.joblib','clf':'clasificador_precio.joblib','km':'kmeans_vehiculos.joblib'}
    for k,f in files.items():
        p=MODELS/f
        if p.exists(): models[k]=joblib.load(p)
    p=MODELS/'metadata.json'
    if p.exists(): metadata=json.loads(p.read_text(encoding='utf-8'))
class Vehicle(BaseModel):
    marca:str; modelo:str; anio:int=Field(ge=2005,le=2027); kilometraje_km:int=Field(ge=0,le=500000)
    tipo_carroceria:str; combustible:str; transmision:str; cilindrada_l:float=Field(ge=.8,le=8)
    estado:str; ciudad:str
    def frame(self): return pd.DataFrame([self.model_dump()])
def require(k):
    if k not in models: raise HTTPException(503,detail='Los modelos aún no están entrenados. Ejecuta python backend/train.py.')
def predict_values(v):
    require('rf'); require('gb'); x=v.frame(); a=float(models['rf'].predict(x)[0]); b=float(models['gb'].predict(x)[0]);
    avg=(a+b)/2
    gap=abs(a-b)
    return {'precio_random_forest':round(a,2),'precio_gradient_boosting':round(b,2),'precio_estimado':round(avg,2),'diferencia_modelos':round(gap,2),'diferencia_porcentual':round((gap/avg*100) if avg else 0,2),'promedio_modelos':round(avg,2),'rango_referencia_mae':{'inferior':round(max(0,avg-12874.44),2),'superior':round(avg+12874.44,2),'nota':'Rango orientativo calculado con el MAE promedio de prueba de los dos regresores; no es un intervalo de confianza.'},'interpretacion':'El precio final es el promedio simple de las predicciones de Random Forest y Gradient Boosting.','moneda':'PEN'}
def predict_class(v):
    require('clf'); bundle=models['clf']; probs=bundle['model'].predict_proba(v.frame())[0]
    pred=str(bundle['model'].predict(v.frame())[0])
    ordered=sorted([(str(c),float(p)*100) for c,p in zip(bundle['model'].classes_,probs)],key=lambda z:z[1],reverse=True)
    return {'modelo':'Random Forest Classifier','categoria_precio':pred,'confianza_categoria':round(float(max(probs))*100,2),'segunda_categoria_probable':ordered[1][0] if len(ordered)>1 else None,'probabilidades':{str(c):round(float(p)*100,2) for c,p in zip(bundle['model'].classes_,probs)},'interpretacion':'La categoría se asigna según la clase con mayor probabilidad estimada por el conjunto de árboles.','clases_posibles':['Económico','Medio','Premium']}
def predict_cluster(v):
    require('km'); bundle=models['km']; z=bundle['preprocessor'].transform(v.frame()); c=int(bundle['model'].predict(z)[0])+1
    distances=bundle['model'].transform(z)[0]
    return {'modelo':'K-Means','cluster':c,'segmento':f'Segmento de mercado {c}','total_clusters':5,'distancia_centroide':round(float(distances[c-1]),4),'distancias_clusters':{f'Segmento {i+1}':round(float(d),4) for i,d in enumerate(distances)},'inercia_entrenamiento':round(float(bundle['model'].inertia_),2),'iteraciones':int(bundle['model'].n_iter_),'descripcion':'El vehículo se asigna al centroide más cercano en el espacio de variables transformadas.','interpretacion':'Una distancia menor indica mayor cercanía al centro del grupo; K-Means no predice un precio.'}
@app.get('/',include_in_schema=False)
def home(): return FileResponse(FRONT/'index.html')
@app.get('/health')
def health(): return {'status':'ok','empresa':'AutoValor Perú','modelos_cargados':list(models.keys())}
@app.get('/model-info')
def info():
    if not metadata: raise HTTPException(503,detail='Metadatos no disponibles')
    return metadata
@app.post('/predict/valuation')
def valuation(v:Vehicle): return predict_values(v)
@app.post('/predict/classification')
def classification(v:Vehicle): return predict_class(v)
@app.post('/predict/clustering')
def clustering(v:Vehicle): return predict_cluster(v)
@app.post('/predict/complete')
def complete(v:Vehicle): return {'vehiculo':v.model_dump(),'valuacion':predict_values(v),'clasificacion':predict_class(v),'segmentacion':predict_cluster(v),'resumen':'Se ejecutaron los cuatro modelos: dos regresores para estimar precio, un clasificador de rango y un algoritmo de agrupamiento.'}
@app.get('/sample-vehicle')
def sample(): return {'marca':'Toyota','modelo':'Corolla','anio':2020,'kilometraje_km':45000,'tipo_carroceria':'Sedán','combustible':'Gasolina','transmision':'Automática','cilindrada_l':1.8,'estado':'Bueno','ciudad':'Lima'}
