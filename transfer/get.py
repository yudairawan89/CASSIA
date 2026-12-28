import json,subprocess,hashlib
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
src={'taxi':'https://raw.githubusercontent.com/numenta/NAB/master/data/realKnownCause/nyc_taxi.csv','jfk':'https://vincentarelbundock.github.io/Rdatasets/csv/nycflights13/weather.csv'}
def get(k):
 p=Path('raw/'+k+'.csv')
 if not p.exists():subprocess.run(['curl','-fsSL','--retry','2','--max-time','90',src[k],'-o',str(p)],check=True)
 print(k,p.read_bytes()[:180],flush=True)
if __name__=='__main__':
 p=Path('sources.json')
 if not p.exists():
  for a in json.load(open('raw/uk.csv'))['result']['resources']:
   for y in range(2021,2026):
    if a['name'].strip()=='Historic Demand Data '+str(y):src[str(y)]=a['url']
  p.write_text(json.dumps(src,indent=2))
 src=json.loads(p.read_text());Path('raw').mkdir(exist_ok=True)
 with ThreadPoolExecutor(6)as t:list(t.map(get,src))
