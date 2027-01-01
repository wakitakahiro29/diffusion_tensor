"""Leading Heston tangent-orthogonal residual loading. Same fit/geometry as research.py."""
import research as r
import json,numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
params=json.load(open(r.P/'parameters.json'))
pred,b,vs=r.project(r.Y,r.model_curve(params['static']))
def mode(ids,w):
    d=r.Y[ids+1]-r.Y[ids];res=d-(d*b[ids]).sum(1)[:,None]*b[ids];dt=(r.date[ids+1]-r.date[ids]).astype(float)/365
    cv=(res.T*w)@res/(w@dt);e,V=np.linalg.eigh(cv);u=V[:,-1]
    if u[4]<0:u=-u
    load=(u*np.sqrt(e[-1])/r.ROOT).reshape(len(r.D),len(r.K))
    return load,u,e[-1]/e.sum(),100*((w*np.sum(res**2,axis=1)).sum()/(w*np.sum(d**2,axis=1)).sum())
i=np.flatnonzero((r.date[:-1]>=np.datetime64('2019-01-01'))&(r.date[1:]<np.datetime64('2020-01-01')))
j=int(np.flatnonzero(r.date.astype(str)=='2017-12-29')[0]);dist=((r.Y[:-1]-r.Y[j])**2).sum(1);dist[max(0,j-10):j+11]=np.inf
ix=np.argsort(dist)[:100];w=np.exp(-.5*dist[ix]/(dist[ix[-1]]*.65**2))
l1,u1,s1,p1=mode(ix,w);l2,u2,s2,p2=mode(i,np.ones(len(i)))
print('anchor',s1,p1,'2019',s2,p2,'absolute weighted direction cos',abs(u1@u2))
fig,axes=plt.subplots(1,2,figsize=(10,4.3),layout='constrained',sharex=True,sharey=True)
v=max(np.max(abs(l1)),np.max(abs(l2)))
# Equal column widths, maturity coordinates explicitly labelled.
for ax,l,title in zip(axes,[l1,l2],['2017-12-29 neighborhood\n100 neighbors, ±10-session exclusion','2019 holdout\n251 daily transitions']):
    im=ax.imshow(l,origin='lower',aspect='auto',cmap='RdBu_r',vmin=-v,vmax=v)
    ax.set_xticks(range(0,len(r.K),2),[f'{k:.0%}' for k in r.K[::2]]);ax.set_yticks(range(len(r.D)),[f'{x}d' for x in r.D]);ax.set_xlabel('Log-forward moneyness');ax.set_title(title,fontsize=10)
    for m in range(len(r.D)):
        for n in range(len(r.K)):
            ax.text(n,m,f'{l[m,n]:.1f}',va='center',ha='center',fontsize=7,color='white' if abs(l[m,n])>v*.55 else '#152b35')
axes[0].set_ylabel('Residual maturity')
fig.colorbar(im,ax=axes,shrink=.9,label='IV loading (pp / √year)')
fig.suptitle('Leading Heston-orthogonal residual eigenmode',fontsize=13,fontweight='bold')
fig.savefig(r.P/'residual_modes.png',dpi=180,bbox_inches='tight')
df=[]
for name,l in [('2017-12-29 neighborhood',l1),('2019 holdout',l2)]:
    for i,d in enumerate(r.D):
        for j,k in enumerate(r.K):
            df.append({'sample':name,'maturity_days':d,'log_forward_moneyness':k,'loading_pp_sqrt_year':l[i,j]})
pd.DataFrame(df).to_csv(r.P/'residual_modes.csv',index=False)
json.dump({'anchor_residual_mode1_share':s1,'test_residual_mode1_share':s2,'weighted_abs_cosine':abs(u1@u2),'anchor_orth_pct':p1,'test_orth_pct':p2},open(r.P/'residual_modes_summary.json','w'),indent=2)
