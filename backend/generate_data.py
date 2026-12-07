from pathlib import Path
import numpy as np, pandas as pd
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'data'/'vehiculos_autovalor_peru.csv'
r=np.random.default_rng(42); n=15000
brands_models={
'Toyota':['Corolla','Yaris','RAV4','Hilux','Etios','Avanza','Rush'],
'Hyundai':['Accent','Tucson','Creta','Elantra','Santa Fe','Venue'],
'Kia':['Rio','Sportage','Cerato','Seltos','Picanto','Sorento'],
'Nissan':['Versa','Sentra','Kicks','Qashqai','X-Trail','Frontier'],
'Chevrolet':['Sail','Tracker','Onix','Captiva','Spark','Colorado'],
'Suzuki':['Swift','Vitara','Baleno','S-Cross','Jimny'],
'Mazda':['Mazda 2','Mazda 3','CX-3','CX-5','CX-9'],
'Volkswagen':['Gol','Polo','Tiguan','T-Cross','Amarok'],
'Honda':['Civic','CR-V','City','HR-V','Pilot'],
'Mitsubishi':['L200','ASX','Outlander','Montero Sport','Xpander'],
'BMW':['Serie 3','X1','X3','Serie 5','X5'],
'Mercedes-Benz':['Clase C','GLA','GLC','Clase E','GLE']}
# Valores referenciales sintéticos para vehículos 2026 en Perú (soles), por modelo.
model_base={
'Toyota':{'Corolla':98000,'Yaris':71000,'RAV4':166000,'Hilux':190000,'Etios':51000,'Avanza':86000,'Rush':99000},
'Hyundai':{'Accent':68000,'Tucson':134000,'Creta':110000,'Elantra':91000,'Santa Fe':174000,'Venue':93000},
'Kia':{'Rio':67000,'Sportage':130000,'Cerato':88000,'Seltos':115000,'Picanto':53000,'Sorento':177000},
'Nissan':{'Versa':71000,'Sentra':90000,'Kicks':112000,'Qashqai':134000,'X-Trail':158000,'Frontier':178000},
'Chevrolet':{'Sail':52000,'Tracker':108000,'Onix':68000,'Captiva':118000,'Spark':47000,'Colorado':166000},
'Suzuki':{'Swift':62000,'Vitara':106000,'Baleno':68000,'S-Cross':115000,'Jimny':112000},
'Mazda':{'Mazda 2':73000,'Mazda 3':102000,'CX-3':110000,'CX-5':158000,'CX-9':195000},
'Volkswagen':{'Gol':54000,'Polo':76000,'Tiguan':150000,'T-Cross':116000,'Amarok':188000},
'Honda':{'Civic':112000,'CR-V':170000,'City':85000,'HR-V':134000,'Pilot':218000},
'Mitsubishi':{'L200':181000,'ASX':126000,'Outlander':164000,'Montero Sport':214000,'Xpander':112000},
'BMW':{'Serie 3':222000,'X1':206000,'X3':282000,'Serie 5':342000,'X5':398000},
'Mercedes-Benz':{'Clase C':234000,'GLA':216000,'GLC':306000,'Clase E':354000,'GLE':410000}}
brand_names=list(brands_models)
brands=r.choice(brand_names,n,p=[.16,.12,.1,.1,.08,.08,.07,.07,.06,.06,.05,.05])
models=[r.choice(brands_models[b]) for b in brands]
year=r.integers(2005,2027,n); km=np.clip((2026-year)*r.normal(12500,4300,n)+r.normal(9000,12000,n),1000,350000).astype(int)
body=r.choice(['Sedán','SUV','Hatchback','Pickup','Coupé'],n,p=[.34,.34,.16,.12,.04])
fuel=r.choice(['Gasolina','Diésel','GLP','Híbrido'],n,p=[.68,.17,.1,.05]); trans=r.choice(['Mecánica','Automática'],n,p=[.57,.43])
engine=r.choice([1.0,1.3,1.5,1.6,1.8,2.0,2.4,2.5,3.0],n,p=[.04,.1,.18,.2,.14,.17,.08,.06,.03])
condition=r.choice(['Excelente','Bueno','Regular'],n,p=[.22,.58,.20]); city=r.choice(['Lima','Arequipa','Trujillo','Cusco','Piura','Chiclayo','Huancayo'],n,p=[.52,.12,.1,.07,.07,.07,.05])
body_factor={'Sedán':1.0,'SUV':1.04,'Hatchback':.96,'Pickup':1.08,'Coupé':1.06}; fuel_factor={'Gasolina':1,'Diésel':1.035,'GLP':.96,'Híbrido':1.10}; cond_factor={'Excelente':1.08,'Bueno':1,'Regular':.82}
base=np.array([model_base[b][m] for b,m in zip(brands,models)])
# Depreciación gradual por antigüedad y kilometraje; evita precios artificialmente bajos.
age=np.maximum(0,2026-year)
age_factor=np.maximum(.32,1-.045*age+.00055*np.minimum(age,10))
km_factor=np.clip(1-np.maximum(0,km-15000)*0.00000085,.70,1.0)
price=base*age_factor*km_factor*np.array([body_factor[x] for x in body])*np.array([fuel_factor[x] for x in fuel])*np.array([cond_factor[x] for x in condition])
price*=np.where(trans=='Automática',1.045,1)*r.normal(1,.065,n)
price=np.clip(price,14000,520000).round(0).astype(int)
df=pd.DataFrame({'marca':brands,'modelo':models,'anio':year,'kilometraje_km':km,'tipo_carroceria':body,'combustible':fuel,'transmision':trans,'cilindrada_l':engine,'estado':condition,'ciudad':city,'precio_soles':price})
OUT.parent.mkdir(parents=True,exist_ok=True); df.to_csv(OUT,index=False,encoding='utf-8'); print(f'Generado {len(df)} registros en {OUT}')
