from pathlib import Path
import json, joblib, pandas as pd, numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier, GradientBoostingRegressor
from sklearn.cluster import KMeans
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, silhouette_score
ROOT=Path(__file__).resolve().parent; DATA=ROOT/'data'/'vehiculos_autovalor_peru.csv'; OUT=ROOT/'models'; OUT.mkdir(exist_ok=True)
FEATURES=['marca','modelo','anio','kilometraje_km','tipo_carroceria','combustible','transmision','cilindrada_l','estado','ciudad']
NUM=['anio','kilometraje_km','cilindrada_l']; CAT=[x for x in FEATURES if x not in NUM]
def preprocessor():
    return ColumnTransformer([('num',Pipeline([('imp',SimpleImputer(strategy='median')),('scale',StandardScaler())]),NUM),('cat',Pipeline([('imp',SimpleImputer(strategy='most_frequent')),('oh',OneHotEncoder(handle_unknown='ignore'))]),CAT)])
def regmetrics(m,a,b,ya,yb):
    pa,pb=m.predict(a),m.predict(b)
    return {'entrenamiento':{'mae':round(mean_absolute_error(ya,pa),2),'rmse':round(mean_squared_error(ya,pa)**.5,2),'r2':round(r2_score(ya,pa),4)},'prueba':{'mae':round(mean_absolute_error(yb,pb),2),'rmse':round(mean_squared_error(yb,pb)**.5,2),'r2':round(r2_score(yb,pb),4)}}
def main():
    if not DATA.exists():
        import generate_data
    d=pd.read_csv(DATA); X=d[FEATURES]; y=d.precio_soles.astype(float)
    Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=.2,random_state=42)
    rf=Pipeline([('prep',preprocessor()),('model',RandomForestRegressor(n_estimators=220,max_depth=18,min_samples_leaf=2,random_state=42,n_jobs=-1))]); rf.fit(Xtr,ytr); mrf=regmetrics(rf,Xtr,Xte,ytr,yte); joblib.dump(rf,OUT/'random_forest_regressor.joblib')
    gb=Pipeline([('prep',preprocessor()),('model',GradientBoostingRegressor(n_estimators=180,learning_rate=.05,max_depth=3,loss='huber',random_state=42))]); gb.fit(Xtr,ytr); mgb=regmetrics(gb,Xtr,Xte,ytr,yte); joblib.dump(gb,OUT/'gradient_boosting_regressor.joblib')
    q1,q2=np.quantile(ytr,[1/3,2/3]); labels=pd.Series(np.where(y<=q1,'Económico',np.where(y<=q2,'Medio','Premium')),index=d.index)
    xc,xcv,yc,ycv=train_test_split(X,labels,test_size=.2,random_state=42,stratify=labels)
    clf=Pipeline([('prep',preprocessor()),('model',RandomForestClassifier(n_estimators=220,max_depth=14,min_samples_leaf=3,class_weight='balanced',random_state=42,n_jobs=-1))]); clf.fit(xc,yc); pred=clf.predict(xcv)
    mclf={'entrenamiento':{'accuracy':round(accuracy_score(yc,clf.predict(xc)),4)},'prueba':{'accuracy':round(accuracy_score(ycv,pred),4),'precision_macro':round(precision_score(ycv,pred,average='macro',zero_division=0),4),'recall_macro':round(recall_score(ycv,pred,average='macro',zero_division=0),4),'f1_macro':round(f1_score(ycv,pred,average='macro',zero_division=0),4),'matriz_confusion':confusion_matrix(ycv,pred,labels=['Económico','Medio','Premium']).tolist()}}
    joblib.dump({'model':clf,'q1':float(q1),'q2':float(q2)},OUT/'clasificador_precio.joblib')
    xk,xkt=train_test_split(X,test_size=.2,random_state=42); prep=preprocessor(); z=prep.fit_transform(xk); zt=prep.transform(xkt); km=KMeans(n_clusters=5,n_init=10,random_state=42); km.fit(z); lab=km.predict(zt); sil=silhouette_score(zt,lab,sample_size=min(2500,len(xkt)),random_state=42); joblib.dump({'preprocessor':prep,'model':km},OUT/'kmeans_vehiculos.joblib')
    counts=pd.Series(lab).value_counts().sort_index().to_dict()
    meta={'empresa':'AutoValor Perú','caso':'Evaluación inteligente del mercado de vehículos usados en Perú','dataset':{'archivo':DATA.name,'registros':len(d),'columnas':len(d.columns),'origen':'Datos sintéticos generados para fines académicos; no representan avisos reales ni tasaciones comerciales.'},'division_datos':'80 % entrenamiento / 20 % prueba','modelos':{'random_forest_regressor':{'nombre':'Random Forest Regressor','tipo':'Regresión','objetivo':'Estimar precio de venta en soles','configuracion':'220 árboles, profundidad máxima 18, mínimo 2 registros por hoja','metricas':mrf},'gradient_boosting_regressor':{'nombre':'Gradient Boosting Regressor','tipo':'Regresión','objetivo':'Estimar precio de venta en soles','configuracion':'180 estimadores, learning_rate 0.05, profundidad 3, pérdida Huber','metricas':mgb},'clasificador_precio':{'nombre':'Random Forest Classifier','tipo':'Clasificación','objetivo':'Clasificar el precio como Económico, Medio o Premium','configuracion':'220 árboles, profundidad máxima 14, mínimo 3 registros por hoja y balanceo de clases','umbrales_entrenamiento':{'economico_hasta':round(float(q1),2),'medio_hasta':round(float(q2),2)},'metricas':mclf},'kmeans_vehiculos':{'nombre':'K-Means','tipo':'Clustering','objetivo':'Agrupar vehículos en 5 segmentos de mercado','configuracion':'5 clusters, k-means++, 10 reinicios, random_state 42','metricas':{'entrenamiento':{'registros':len(xk)},'prueba':{'silhouette':round(float(sil),4),'registros':len(xkt),'muestras_silhouette':min(2500,len(xkt)),'registros_por_cluster':{str(k):int(v) for k,v in counts.items()}}}}},'variables':FEATURES,'nota':'Los datos son sintéticos. Las métricas reflejan el desempeño sobre esta simulación y no constituyen tasaciones reales.'}
    (OUT/'metadata.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2),encoding='utf-8'); print(json.dumps(meta,ensure_ascii=False,indent=2))
if __name__=='__main__': main()
