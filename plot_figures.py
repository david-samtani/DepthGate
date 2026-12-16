import pandas as pd,numpy as np, matplotlib.pyplot as plt,json
from pathlib import Path
R=Path('results')
d=R/'eval/test'
a=pd.read_csv(d/'runs.csv')
w=(100*a.pivot(index='seed',columns='group',values='acc')).round(3)
blue,orange,grey='#11648a','#b54b18','#52606d'
plt.rcParams.update({'font.size':8,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.edgecolor':'#c2cad0','axes.axisbelow':True,'xtick.major.size':0,'ytick.major.size':0,'pdf.fonttype':42})
FIGURES = Path('figures')
FIGURES.mkdir(exist_ok=True)

def save(name):
 plt.savefig(FIGURES / f'{name}.pdf',bbox_inches='tight',pad_inches=.035)
fig,axs=plt.subplots(1,2,figsize=(6.65,1.97),layout='constrained')
for ax,col,title in zip(axs,['train_acc','clip_frac'],['Training accuracy (%)','Steps clipped (%)']):
 for g,c,l in [('standard',grey,'Independent'),('recurrent',orange,'Recurrent'),('gated_dynamic',blue,'Dynamic')]:
  m=np.array([pd.read_csv(R/f'cifar10_{g}_seed{s}/metrics.csv')[col] for s in [42,43,44]])*100
  ax.plot(range(1,301),m.mean(0),color=c,lw=1.25,label=l)
 ax.set(xlim=(0,300),xticks=[0,100,200,300],xlabel='Epoch',ylim=(-4,104),yticks=[0,25,50,75,100]);ax.grid(axis='y',color='#e4e8eb');ax.set_title(title,loc='left',fontsize=9,weight='bold')
axs[0].legend(frameon=False,loc='lower right')
save('training')
fig,ax=plt.subplots(figsize=(3.28,2.16))
ax.axvline(0,color=grey,lw=.8);ax.axhline(44.5,color=grey,ls=':',lw=.8)
for g,c,off,mark,l in [('recurrent',blue,-.14,'o','vs. recurrent'),('gated_shared',orange,.14,'s','vs. shared gate')]:
 v=w.gated_dynamic-w[g];ax.hlines(w.index+off,0,v,color=c,lw=1);ax.scatter(v,w.index+off,s=15,c=c,marker=mark,label=l)
ax.set(xlim=(-.2,1.52),yticks=w.index,ylim=(48.6,41.4),xlabel='Test accuracy gain (percentage points)',ylabel='Seed')
ax.legend(frameon=False,ncol=2,loc='lower center',bbox_to_anchor=(.5,.98),handletextpad=.15,columnspacing=.65);ax.grid(axis='x',color='#e4e8eb')
save('pairs')
fig,ax=plt.subplots(figsize=(3.25,1.86))
b=pd.read_csv(d/'ablation.csv').query("group=='gated_dynamic'").pivot(index='seed',columns='kind',values='acc_drop')*100
for i,k in enumerate(['remove','global_mean','depth_mean','depth_position_mean']):
 v=b[k];ax.barh(i,v.mean(),height=.57,color='#c5dfe9');ax.scatter(v,i+np.linspace(-.13,.13,7),s=8,c=blue);ax.text(v.max()+.45,i,f'{v.mean():.2f}',va='center',size=8)
ax.set(yticks=range(4),yticklabels=['All ones','Neuron','+ Iteration','+ Position'],xlim=(0,18),ylim=(3.6,-.6),xlabel='Test accuracy loss (points)');ax.grid(axis='x',color='#eee')
save('ablation')

# Static gates, three common seeds. The evaluator centers each unit across depth.
sim = np.mean([json.loads((d/'runs'/f'cifar10_gated_seed{s}'/'gates.json').read_text())['similarity'] for s in (42,43,44)],axis=0)
fig,ax=plt.subplots(figsize=(2.88,2.37))
from matplotlib.colors import LinearSegmentedColormap
cm=LinearSegmentedColormap.from_list('similarity',[orange,'#fffdfa',blue])
im=ax.imshow(sim,cmap=cm,vmin=-1,vmax=1)
for (i,j),v in np.ndenumerate(sim):
    ax.text(j,i,f'{v:.2f}'.replace('0.','.').replace('-','−'),ha='center',va='center',color='white' if abs(v)>.60 else '#172330',fontsize=8.2)
ax.set(xticks=range(6),yticks=range(6),xticklabels=range(1,7),yticklabels=range(1,7),xlabel='Iteration',ylabel='Iteration')
ax.spines['bottom'].set_visible(False)
cb=fig.colorbar(im,ax=ax,ticks=[-1,-.5,0,.5,1],pad=.06,fraction=.05)
cb.outline.set_visible(False)
save('static')
