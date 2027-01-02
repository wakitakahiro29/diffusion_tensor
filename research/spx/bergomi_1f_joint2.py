"""Re-fit 1F references to the v5 joint2 objective, rather than v3/v4 mode-1 objective."""
import bergomi_2f_fit as v
import numpy as np,pandas as pd,json,time
from scipy.optimize import minimize
from pathlib import Path
out={};rows=[];daily=[]
for nm,mod,params,bounds in [
 ('Bergomi 1F',v.b,v.p1,[(.35,15),(.09,.44),(.15,5.5),(-.97,-.1)]),
 ('Rough 1F',v.rb,v.pr,[(.035,.45),(.09,.44),(.15,4.5),(-.97,-.1),(np.log(.001),np.log(1.))])]:
 coarse=mod.Engine(power=8,stepdays=5,nstate=49,seed=8123);fine=mod.Engine(power=9,stepdays=2.5,nstate=65,seed=8123)
 def goal(p,eng):
  try:
   pred,B,_=mod.project(eng,p);val=v.mse(pred,v.sample)/v.mse0+.7*(v.measure(B)[1][v.train].mean()-v.S0)
   return val if np.isfinite(val) else 1e8
  except (ValueError,FloatingPointError,OverflowError):return 1e8
 x=min([np.array(params['static']),np.array(params['joint'])],key=lambda p:goal(p,coarse));res=minimize(goal,x,args=(coarse,),method='Powell',bounds=bounds,options={'maxfev':160,'xtol':.025,'ftol':.006});x=min([x,res.x],key=lambda p:goal(p,coarse))
 step=np.array([.6,.012,.25,.06] if nm.startswith('Bergomi') else [.04,.012,.25,.06,.4]);best=goal(x,fine)
 for sweep in range(2):
  for k in range(len(x)):
   c=[]
   for sign in [-1,1]:
    y=x.copy();y[k]=np.clip(y[k]+sign*step[k],*bounds[k]);c.append((goal(y,fine),y))
   score,y=min(c,key=lambda z:z[0])
   if score<best:x=y;best=score
  step*=.5
 out[nm]=x.tolist();print(nm,x,best,flush=True)
 eng=mod.Engine(power=11,stepdays=1.25,nstate=101,seed=7365);pred,B,_=mod.project(eng,x);C,S=v.measure(B);vv=np.maximum(C[:,0,0],1e-10);ql=np.log(vv)+v.q[:,0]/vv
 for period,ix in v.periods.items():
  A=v.D[ix].T@v.D[ix]/v.dt[ix].sum();M=(B[ix].T*v.dt[ix])@B[ix]/v.dt[ix].sum();ev,V=np.linalg.eigh(A);e,W=np.linalg.eigh(M);ratio=np.sqrt(C[ix].sum(0).diagonal()/v.q[ix].sum(0));rows.append(dict(model=nm+' joint2',period=period,mode1_ratio=ratio[0],mode2_projected_ratio=ratio[1],agg_mode2_share_pct=100*e[-2]/e.sum(),market_mode2_share_pct=100*ev[-2]/ev.sum(),instant_mode2_share_med_pct=0.,mode1_cos=abs(V[:,-1]@W[:,-1]),mode2_cos=abs(V[:,-2]@W[:,-2]),static_rmse=np.sqrt(v.mse(pred,ix)),qlike1=ql[ix].mean(),score2=S[ix].mean()))
 daily.append(pd.DataFrame({'date':v.dates[:-1].astype(str),'model':nm+' joint2','dt':v.dt,'q1':v.q[:,0],'q2':v.q[:,1],'pred1':C[:,0,0],'pred2':C[:,1,1],'pred12':C[:,0,1],'score2':S,'qlike1':ql}))
json.dump(out,open(v.P/'bergomi_1f_joint2_params.json','w'),indent=2)
pd.DataFrame(rows).to_csv(v.P/'bergomi_1f_joint2_holdout.csv',index=False);pd.concat(daily).to_csv(v.P/'bergomi_1f_joint2_daily.csv',index=False)
print(pd.DataFrame(rows).round(4).to_string(index=False),flush=True)
