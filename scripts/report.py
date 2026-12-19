from pathlib import Path
import csv,numpy as np
for p in sorted(Path('tests').glob('*-visual.csv')):
    data=list(csv.DictReader(p.open()))
    for model in ('learned','control'):
        sample=[x for x in data if x['model']==model]
        err=[float(x['local_error_m']) for x in sample if x['local_error_m']]
        print(p.name,model,len(err),'/',len(sample),'fixes | median, p95 and max local error (m)',np.quantile(err,[.5,.95,1.]) if err else 'none','median ms',np.median([float(x['ms']) for x in sample]))
p=Path('tests/sky.csv')
if p.exists():
    rows=list(csv.DictReader(p.open()))
    for k in list(rows[0])[2:]:
        vals=[abs(float(r[k])) for r in rows if r[k] and float(r['noise_px'])>0]
        print(k, sum(bool(r[k]) for r in rows),'of',len(rows),'solutions; noisy cases',len(vals),'median, p95, max',np.quantile(vals,[.5,.95,1]) if vals else 'none')
