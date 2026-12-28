from pathlib import Path
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np,pandas as pd
root=Path(__file__).resolve().parent
mpl.rcParams.update({'font.family':['Times New Roman','Liberation Serif','DejaVu Serif'],'font.size':10,'pdf.fonttype':42,'axes.unicode_minus':True})
def save(i):
 for ex in ('png','pdf'):plt.savefig(root/f'Fig{i}.{ex}',dpi=500,bbox_inches='tight',pad_inches=.055)
 plt.close()
fig,ax=plt.subplots(figsize=(6.55,2.32))
ax.axis('off');ax.set(xlim=(0,100),ylim=(0,100))
def label(x,y,s,bold=False):
 ax.text(x,y,s,ha='center',va='center',fontweight='bold' if bold else 'normal',linespacing=1.1)
def box(x,y,w,s,dashed=False):
 ax.add_patch(FancyBboxPatch((x-w/2,y-9.7),w,19.4,boxstyle='round,pad=0.15,rounding_size=1',fc='white',lw=.9,ec='k',ls='--' if dashed else '-'))
 label(x,y,s)
def branch(x,y,x1,y1,t):
 mid=(y+y1)/2
 ax.plot([x,x,x1,x1],[y-9.9,mid,mid,y1+9.9],lw=.9,c='k')
 ax.text((x+x1)/2,mid,t,ha='center',va='center',bbox=dict(fc='white',ec='none',pad=1.4))
label(24.8,96,'(a)  Certified reference',1);label(75,96,'(b)  Reordered queries with one credit',1)
ax.axvline(50,.01,.99,c='k',lw=.45)
for x,s in [(23,'Test bit 1'),(75,'Test bit 2')]:box(x,78,18,s)
box(10,44,18,'A\n1 unit');box(33,44,18,'Test bit 2')
box(25,10.5,13,'B\n2 units');box(41,10.5,13,'C\n2 units')
for x,y,l,r in [(23,78,10,33),(33,44,25,41),(75,78,62,88)]:
 for bit,xx in enumerate((l,r)):branch(x,y,xx,y-34 if y==78 else 10.5,str(bit))
box(62,44,20,'A  ·  1 unit\nCertified');box(88,44,20,'A  ·  1 unit\nOne debit',True)
label(62,14,'Inputs 00 and 10\nSaving on 10');label(88,14,'Inputs 01 and 11\nSaving on 11')
save(1)
def style(a,ref=0):
 a.spines[['left','top','right']].set_visible(False);a.spines['bottom'].set_linewidth(.65)
 a.tick_params(axis='y',length=0,pad=5);a.tick_params(axis='x',length=3)
 a.axvline(ref,ls=(0,(3,3)),lw=.7,c='k',zorder=0)
q=pd.read_csv(root/'intervals.csv').query("block==7 and focal=='Pareto' and ref=='Timer'")
fig,axs=plt.subplots(1,3,figsize=(6.55,2.52),gridspec_kw={'wspace':.21})
for i,(m,ttl,tks,lm) in enumerate([('viol_pp','Violation rate (pp)',[0,1,2,3,4],[-.5,4.5]),('cost_pct','Fees (%)',[-2,0,2,4],[-2.2,4.3]),('regret_pct','Regret (%)',[-15,-10,-5,0,5],[-18.5,7.5])]):
 a=axs[i];style(a);r=q[q.metric==m].sort_values('group');ys=np.arange(6,-1,-1)
 a.set(yticks=ys,yticklabels=r.group if not i else ['']*7,ylim=(-.55,6.4),xticks=tks,xlim=lm)
 a.set_title(ttl,fontsize=10,fontweight='bold')
 for y,x,lo,hi in zip(ys,r.estimate,r.lo,r.hi):
  if np.isnan(x):a.text(1,y,'n/a',va='center')
  else:a.errorbar(x,y,xerr=[[x-lo],[hi-x]],fmt='o',color='k',ms=4,capsize=2,lw=1)
fig.subplots_adjust(left=.115,right=.995,top=.88,bottom=.12)
save(2)
x=pd.read_csv(root/'blocks.csv').query("block==20")
fig,axs=plt.subplots(1,2,figsize=(6.55,2.52),sharey=True)
for a,m,t in zip(axs,['input_bytes','decision_us'],['Reduction in probe bytes (%)','Decision time relative to B']):
 style(a,int(m=='decision_us'))
 for run,off,lab,mk,fc in [('active',.14,'Original','s','white'),('fast',-.14,'Cached','o','black')]:
  r=x[(x.run==run)&(x.metric==m)][['lo','reduction','hi']].to_numpy()
  if m=='decision_us':r=1-r[:,::-1]/100
  a.errorbar(r[:,1],np.arange(3,-1,-1)+off,xerr=np.diff(r,axis=1).T,fmt=mk,color='k',mfc=fc,capsize=2,ms=4,lw=1,label=lab)
 a.set_title(t,fontweight='bold',fontsize=10)
 a.set_yticks([3,2,1,0],['Records','Random','Repeated','All pairs']);a.set_ylim(-.52,3.52)
 a.set_xticks([-5,0,5,10] if m=='input_bytes' else list(range(1,9)))
fig.subplots_adjust(bottom=.24,left=.115,right=.99,top=.87,wspace=.14)
fig.legend(*axs[0].get_legend_handles_labels(),loc='lower center',ncol=2,frameon=False,borderaxespad=0)
save(3)
