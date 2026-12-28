import numpy as np,pandas as pd,sys
from ingestion import pack
from pathlib import Path
Path('cache').mkdir(exist_ok=True)
tax=pd.read_csv('raw/taxi.csv',parse_dates=['timestamp']).set_index('timestamp').resample('h').value
tax=tax.sum().where(tax.count()==2).to_frame()
f=pd.read_csv('raw/jfk.csv').query('origin=="JFK"').copy()
f.index=pd.to_datetime(f[['year','month','day','hour']]);f=f[['temp','dewp','humid','wind_speed','visib']].groupby(level=0).mean()
gb=[]
for y in range(2021,2026):
 a=pd.read_csv('raw/'+str(y)+'.csv')
 a['date']=pd.to_datetime(a.SETTLEMENT_DATE,format={2023:'%d-%b-%y',2025:'%Y-%m-%d'}.get(y,'%d-%b-%Y'))
 a=a[a.groupby('date').SETTLEMENT_PERIOD.transform('size')==48].copy()
 a.index=a.date+pd.to_timedelta((a.SETTLEMENT_PERIOD-1)//2,unit='h')
 a=a[['ND','EMBEDDED_WIND_GENERATION']].groupby(level=0)
 gb.append(a.mean().where(a.count()==2))
for name,a,fields,target,cut,m in [('Taxi',tax,[('value',h)for h in range(3,9)],'value','2014-12-01',60),('JFK',f,[(k,8)for k in f.columns],'temp','2013-09-01',100),('Britain',pd.concat(gb),[(k,h)for h in [6,7,8]for k in gb[0].columns],'ND','2024-01-01',700)]:
 ok=pd.Series(True,index=a.index.normalize().unique())
 for k,h in fields+[(target,h)for h in range(9,21)]:ok &=np.isfinite(a[k].reindex(ok.index+pd.Timedelta(hours=h)).to_numpy())
 eligible=ok[ok&(ok.index>=cut)].index
 print(name,ok[ok&(ok.index<cut)].size,len(eligible))
 if '--profile' in sys.argv:continue
 assert len(eligible)>=m
 pack(name,name,a[a.index.normalize()<=eligible[m-1]],fields,target,cut)
