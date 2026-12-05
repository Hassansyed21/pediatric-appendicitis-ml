import json, subprocess, numpy as np, pandas as pd, sys
sys.argv=['x','data/app_data.xlsx']
src=open(__import__('os').path.join(__import__('os').path.dirname(__file__),'..','train.py')).read().split('# final models on all data')[0]
src=src.split('metrics = {"n"')[0]  # definitions only
exec(src)
from sklearn.linear_model import LogisticRegression
out={}
for name,feats in FEATS.items():
    X=X_all[feats]; p=Prep().fit(X); m=lr().fit(p.transform(X),y)
    out[name]=m.predict_proba(p.transform(X))[:,1]
rows=X_all.replace({np.nan:None}).to_dict('records')
json.dump(rows,open('/tmp/appx_rows.json','w'))
js=json.loads(subprocess.check_output(['node','-e',"const M=require('./web/model.json'),P=require('./web/predict.js'),R=require('/tmp/appx_rows.json');console.log(JSON.stringify({b:R.map(r=>P.predict(M.bedside,r).p),u:R.map(r=>P.predict(M.ultrasound,r).p)}))"]))
print('bedside max diff',np.abs(np.array(js['b'])-out['bedside']).max(),'ultrasound max diff',np.abs(np.array(js['u'])-out['ultrasound']).max())
# PAS check vs dataset's PAS where complete
pas=json.loads(subprocess.check_output(['node','-e',"const P=require('./web/predict.js'),R=require('/tmp/appx_rows.json');console.log(JSON.stringify(R.map(r=>P.pas(r))))"]))
d=raw['Paedriatic_Appendicitis_Score']; ok=[i for i,v in enumerate(pas) if v is not None and not np.isnan(d[i])]
diff=np.array([pas[i]-d[i] for i in ok]); print('PAS rows compared',len(ok),'exact',(diff==0).mean().round(3),'mean abs diff',np.abs(diff).mean().round(2))
