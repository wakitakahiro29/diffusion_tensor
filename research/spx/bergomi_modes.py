import research as r, bergomi as b, numpy as np, json, pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter
P=r.P;D=r.Y[1:]-r.Y[:-1];dt=(r.date[1:]-r.date[:-1]).astype(float)/365
params=json.load(open(P/'bergomi_params.json'));eng=b.Engine(power=11,stepdays=2.5,nstate=91,seed=7365)
_,B,_=b.project(eng,params['static'])
# sqrt(lambda_1) e_1 in original IV coordinates, preserving weighted geometry normalization.
periods=[('2019',np.flatnonzero((r.date[:-1]>=np.datetime64('2019-01-01'))&(r.date[1:]<np.datetime64('2020-01-01')))),('2020',np.flatnonzero(r.date[:-1]>=np.datetime64('2020-01-01')))]
fig=plt.figure(figsize=(12.6,5.6),layout='constrained',facecolor='white');M,K=np.meshgrid(r.D,100*r.K,indexing='ij');rows=[]
for j,(name,ix) in enumerate(periods):
    A=D[ix].T@D[ix]/dt[ix].sum();C=(B[ix].T*dt[ix])@B[ix]/dt[ix].sum();curves=[]
    for model,cov in [('Market',A),('Bergomi 1F',C)]:
        vals,vec=np.linalg.eigh(cov);e=vec[:,-1];e*=np.sign(e@r.ROOT);z=(np.sqrt(vals[-1])*e/r.ROOT).reshape(M.shape);curves.append(z)
        for d,k,a in zip(M.ravel(),K.ravel(),z.ravel()):rows.append(dict(period=name,model=model,maturity_days=d,log_moneyness_pct=k,mode1_loading=a))
    ax=fig.add_subplot(1,2,j+1,projection='3d');ax.set_proj_type('ortho')
    ax.plot_surface(K,M,curves[0],color='#138a79',alpha=.36,linewidth=.3,edgecolor='#138a79',shade=False)
    ax.plot_wireframe(K,M,curves[1],color='#366dd4',linewidth=1.15,rstride=1,cstride=1)
    ax.set_title(name,fontsize=16,fontweight='bold',pad=5);ax.set_xlabel('Log-moneyness (%)',labelpad=8);ax.set_ylabel('Maturity (days)',labelpad=8);ax.set_zlabel('Loading (IV pp / $\\sqrt{year}$)',labelpad=7);ax.set_zticks([0,15,30,45,60]);ax.set_zlim(0,60);ax.set_xticks([-10,-5,0,5,10]);ax.set_yticks([60,120,240,365,540]);ax.view_init(elev=25,azim=-60);ax.set_box_aspect((1,1.13,.85));ax.tick_params(labelsize=9)
    for axis in (ax.xaxis,ax.yaxis,ax.zaxis):axis.pane.fill=False
    print(name,'market range',curves[0].min(),curves[0].max(),'Bergomi range',curves[1].min(),curves[1].max())
fig.suptitle('SPX  |  Mode 1 loading surface: market vs. Bergomi 1F',fontsize=17,fontweight='bold');fig.legend(handles=[Line2D([0],[0],color='#138a79',lw=5,label='Market'),Line2D([0],[0],color='#366dd4',lw=2,label='Bergomi 1F (static fit)')],loc='lower center',bbox_to_anchor=(.5,-.025),frameon=False,ncol=2,fontsize=11)
fig.savefig(P/'Bergomi_mode1_surface.png',dpi=180,bbox_inches='tight');pd.DataFrame(rows).to_csv(P/'bergomi_modes.csv',index=False)
