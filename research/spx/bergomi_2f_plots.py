"""Common-scale 3D loading comparisons and paired block-bootstrap scores."""
import research as r
import numpy as np,pandas as pd,json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
P=r.P;df=pd.read_csv(P/'bergomi_2f_modes.csv')
M,K=np.meshgrid(r.D,100*r.K,indexing='ij')
def surface(period,nm,mode):
 return df[(df.period==period)&(df.model==nm)&(df['mode']==mode)].sort_values(['maturity_days','log_moneyness']).loading.to_numpy().reshape(M.shape)
for mode in (1,2):
 fig=plt.figure(figsize=(13,9),layout='constrained',facecolor='white')
 values=[];models=['Market','Bergomi 2F','Rough+exp 2F']
 for period in ('2019','2020'):
  for fit in ('static','joint2'):
   values.extend([surface(period,'Market',mode),surface(period,models[1]+' '+fit,mode),surface(period,models[2]+' '+fit,mode)])
 low=min(z.min() for z in values);high=max(z.max() for z in values)
 if mode==2:
  m=np.ceil(max(abs(low),abs(high))/2)*2;zl=(-m,m)
 else:zl=(min(0,5*np.floor(low/5)),5*np.ceil(high/5))
 for j,period in enumerate(('2019','2020')):
  for k,fit in enumerate(('static','joint2')):
   ax=fig.add_subplot(2,2,j*2+k+1,projection='3d')
   for nm,color in zip(models,['#138a79','#426dc1','#c77726']):
    z=surface(period,nm if nm=='Market' else nm+' '+fit,mode)
    if nm=='Market':ax.plot_surface(K,M,z,color=color,edgecolor=color,linewidth=.3,alpha=.4,shade=False)
    else:ax.plot_wireframe(K,M,z,color=color,linewidth=1.05)
   ax.set_title(period+'  /  '+('Static fit' if fit=='static' else 'Joint fit (Mode 1 & 2)'),fontsize=13,fontweight='bold',pad=0)
   ax.set_xlabel('Log-moneyness (%)',labelpad=4);ax.set_ylabel('Maturity (days)',labelpad=8);ax.set_zlabel('IV pp / $\\sqrt{year}$',labelpad=5);ax.set_zlim(*zl);ax.set_xticks([-10,-5,0,5,10]);ax.set_yticks([60,120,240,365,540]);ax.tick_params(labelsize=8);ax.view_init(elev=27,azim=-60);ax.set_box_aspect((1,1.12,.82));ax.set_proj_type('ortho')
   for axis in (ax.xaxis,ax.yaxis,ax.zaxis):axis.pane.fill=False
 fig.suptitle('SPX  |  Mode '+str(mode)+' loading surfaces – 2-factor comparison',fontsize=17,fontweight='bold')
 fig.legend(handles=[Line2D([0],[0],color=c,lw=3,label=nm) for nm,c in zip(models,['#138a79','#426dc1','#c77726'])],loc='lower center',bbox_to_anchor=(.5,-.014),frameon=False,ncol=3,fontsize=11)
 fig.savefig(P/f'Bergomi_2F_mode{mode}_surface.png',dpi=160,bbox_inches='tight');plt.close(fig)
# Paired, chronological circular 20-session blocks. Descriptive, not formal inference.
data=pd.read_csv(P/'bergomi_2f_daily.csv');rows=[];rng=np.random.default_rng(425)
for period in ['2019','2020','2019–20']:
 subset=data[(data.date.str.startswith(period)) if period!='2019–20' else (data.date>='2019-01-01')]
 if period=='2019':subset=subset[subset.date!='2019-12-31'] # match annual intervals in fit
 for a,b in [('Bergomi 2F static','Bergomi 1F static'),('Rough+exp 2F static','Rough 1F static'),('Rough+exp 2F static','Bergomi 2F static'),('Rough+exp 2F joint2','Bergomi 2F joint2')]:
  A=subset[subset.model==a].set_index('date');B=subset[subset.model==b].set_index('date')
  delta=(A[['score2','qlike1']]-B[['score2','qlike1']]).to_numpy();n=len(delta);starts=rng.integers(0,n,(2000,int(np.ceil(n/20))));idx=((starts[:,:,None]+np.arange(20))%n).reshape(2000,-1)[:,:n];means=delta[idx].mean(1)
  for i,metric in enumerate(['score2','qlike1']):
   rows.append(dict(period=period,model=a,reference=b,metric=metric,mean_diff=delta[:,i].mean(),lo=np.quantile(means[:,i],.025),hi=np.quantile(means[:,i],.975),n=n))
pd.DataFrame(rows).to_csv(P/'bergomi_2f_bootstrap.csv',index=False)
