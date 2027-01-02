"""Sensitivity of the projected covariance score to the common fixed ridge."""
import bergomi_2f_fit as v
import numpy as np,pandas as pd
data=pd.concat([pd.read_csv(v.P/'bergomi_2f_daily.csv'),pd.read_csv(v.P/'bergomi_1f_joint2_daily.csv')])
rows=[]
for model,d in data.groupby('model',sort=False):
 assert np.array_equal(d.date.to_numpy(),v.dates[:-1].astype(str))
 for ridge in [.01,.03,.10,.30]:
  f=ridge*v.L*v.dt[:,None];a=d.pred1.to_numpy()+f[:,0];b=d.pred2.to_numpy()+f[:,1];c=d.pred12.to_numpy();det=np.maximum(a*b-c*c,1e-18)
  score=np.log(det)+(b*v.q[:,0]+a*v.q[:,1]-2*c*v.z[:,0]*v.z[:,1])/det
  for period,ix in v.periods.items():rows.append(dict(model=model,period=period,ridge=ridge,score=score[ix].mean()))
d=pd.DataFrame(rows);d.to_csv(v.P/'bergomi_2f_ridge_sensitivity.csv',index=False)
print(d[(d.period=='2019–20')].pivot(index='model',columns='ridge',values='score').round(3).to_string())
