"""Eligible dates and locked cuts. --profile reports only date support and missingness."""
import sys, zipfile
from pathlib import Path
import pandas as pd
import numpy as np
def read(key,member,**kw):
    with zipfile.ZipFile('raw/'+key+'.zip') as f:
        return pd.read_csv(f.open(member),**kw)
def pack(series,group,a,f,target,cut,hol=None):
    a=a.sort_index()
    assert not a.index.duplicated().any()
    days=pd.date_range(a.index.min().normalize(),a.index.max().normalize(),freq='D')
    def at(k,h):
        return a[k].reindex(days+pd.Timedelta(hours=h)).to_numpy(dtype=float)
    x=np.column_stack([at(k,h) for k,h in f])
    y=np.column_stack([at(target,h) for h in range(9,21)])
    keep=np.isfinite(np.c_[x,y]).all(1)
    d=days[keep]; x=x[keep]; y=y[keep]
    pre=d<cut; n=int(pre.sum())
    holiday=d.isin(hol) if hol is not None else np.zeros(len(d),bool)
    cal=np.c_[(d.dayofweek+1)%7,(d.dayofweek<5)&~holiday,holiday,d.month].astype(int)
    print(series,days[0].date(),days[-1].date(),n,len(d)-n,len(days)-len(d),len(f),flush=True)
    if '--profile' in sys.argv:return
    assert n>120 and len(d)-n>40
    def save(name,m,end):
        np.savez_compressed('cache/'+name+'.npz',group=group,date=d[:end].strftime('%Y-%m-%d').to_numpy(dtype='U10'),x=x[:end],y=y[:end],cal=cal[:end],n=m,price=np.ones(len(f),int))
    if '--val' in sys.argv:save(series+'_val',int(.75*n),n)
    else:save(series,n,len(d))
def now(fields):return [(k,8) for k in fields]
def dev():
    a=read('275','hour.csv')
    a.index=pd.to_datetime(a.dteday)+pd.to_timedelta(a.hr,unit='h')
    pack('DC','DC',a,now(['cnt','temp','hum','windspeed','weathersit']),'cnt','2012-07-01',a.index[a.holiday==1].normalize())
def external():
    v=pd.read_csv('raw/vic_elec.csv')
    v.index=pd.DatetimeIndex(pd.to_datetime(v.Time,utc=True)).tz_convert('Australia/Melbourne').tz_localize(None)
    v=v[['Demand','Temperature']]
    h=v.resample('h')
    a=h.mean().where(h.count()==2)
    pack('Victoria','Victoria',a,[(k,h) for h in [6,7,8] for k in ['Demand','Temperature']],'Demand','2014-01-01')
    ped=pd.read_csv('raw/pedestrian.csv')
    ped['stamp']=pd.to_datetime(ped.Date)+pd.to_timedelta(ped.Time,unit='h')
    q=ped.pivot_table(index='stamp',columns='Sensor',values='Count',aggfunc='mean')
    for site,target in [('Cross','Southern Cross Station'),('Market','QV Market-Elizabeth St (West)')]:
        pack(site,'Melbourne',q,now(list(q.columns)),target,'2016-01-01')

    a=pd.read_csv('raw/seattle.csv',parse_dates=['date']).set_index('date')
    pack('Seattle','Seattle',a,[(k,h) for h in [6,7,8] for k in ['fremont_bridge_nb','fremont_bridge_sb']],'fremont_bridge','2022-01-01')
    a=read('panama','continuous dataset.csv',parse_dates=['datetime']).set_index('datetime')
    pack('Panama','Panama',a,now(['nat_demand','T2M_toc','QV2M_toc','W2M_toc','T2M_san','T2M_dav']),'nat_demand','2019-01-01')
    a=read('turkey','T1.csv')
    a.index=pd.to_datetime(a.pop('Date/Time'),format='%d %m %Y %H:%M')
    a.columns=['power','wind','curve','dir']
    # Require six records per hour. Do not use theoretical power as a feature.
    z=a[['power','wind','dir']].resample('h')
    a=z.mean().where(z.count()==6)
    pack('Turbine','Turbine',a,[(k,h) for h in [7,8] for k in ['power','wind','dir']],'power','2018-09-01')
    a=read('india','city_hour.csv',parse_dates=['Datetime']).set_index('Datetime')
    for city in ['Bengaluru','Chennai','Delhi','Hyderabad']:
        pack(city,'India',a[a.City==city],now(['PM2.5','NO','NO2','CO','O3','SO2']),'PM2.5','2019-01-01')
    cities=['Chicago','Denver','Houston','Miami','Toronto']
    frames={k:read('weather',k+'.csv',parse_dates=['datetime']).set_index('datetime') for k in ['temperature','humidity','pressure','wind_speed','wind_direction']}
    for city in cities:
        b=pd.DataFrame({k:f[city] for k,f in frames.items()})
        pack(city,'Weather',b,now(list(frames)),'wind_speed','2016-01-01')
if __name__=='__main__':
    Path('cache').mkdir(exist_ok=True)
    if '--dc' in sys.argv:dev()
    else:external()
