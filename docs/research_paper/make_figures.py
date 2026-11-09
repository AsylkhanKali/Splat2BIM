"""Regenerate the manuscript charts from the 0929 benchmark outputs."""
import csv
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np

OUT=Path(__file__).resolve().parent/'figures'
R=OUT.parents[2]/'results'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9.4,'axes.spines.top':False,'axes.spines.right':False,
                     'axes.spines.left':False,'axes.spines.bottom':False,'axes.labelcolor':'#283949','text.color':'#182a36',
                     'xtick.color':'#425561','ytick.color':'#425561','svg.fonttype':'none'})
TEAL='#087d79'; NAVY='#324e65'; GOLD='#bc692d'; GREY='#8093a1'
def save(fig,name):
    fig.savefig(OUT/f'{name}.png',dpi=260,facecolor='white',bbox_inches='tight',pad_inches=.07)
    fig.savefig(OUT/f'{name}.svg',facecolor='white',bbox_inches='tight',pad_inches=.07)
    plt.close(fig)

def pipe():
    f,a=plt.subplots(figsize=(7.1,3.05));a.set(xlim=(0,1),ylim=(0,1));a.axis('off')
    def box(x,y,w,h,txt,fill):
        a.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.007,rounding_size=.014',facecolor=fill,edgecolor='#8dabb2',lw=.8))
        a.text(x+w/2,y+h/2,txt,ha='center',va='center',fontsize=9)
    def link(p,q, optional=False):
        a.annotate('',xy=q,xytext=p,arrowprops=dict(arrowstyle='-|>',color='#466579',lw=1,linestyle='--' if optional else '-',shrinkA=1,shrinkB=1))
    a.text(.015,.94,'Primary method: PCA + ICP',fontsize=9.4,weight='bold')
    box(.015,.68,.20,.19,'3DGS centers\n+ LAS points','#ecf3f4')
    box(.30,.68,.19,.19,'Four PCA\npose candidates','#ecf3f4')
    box(.58,.68,.16,.19,'Robust ICP\nsimilarity fit','#daf0eb')
    box(.815,.68,.17,.19,'Transform +\nheld-out error','#daf0eb')
    link((.222,.775),(.292,.775));link((.497,.775),(.572,.775));link((.747,.775),(.807,.775))
    box(.015,.38,.20,.16,'Rendered views\nof both clouds','#f6eee3')
    box(.30,.38,.19,.16,'SegFormer\nclass labels','#f6eee3')
    link((.115,.673),(.115,.547));link((.222,.46),(.292,.46));link((.395,.547),(.395,.673),True);link((.495,.50),(.585,.675),True)
    a.text(.54,.46,'SegFormer ablation only\nRank starts or weight ICP.',fontsize=8.7,ha='left',va='center')
    box(.015,.085,.225,.16,'Calibrated photo +\nreference images','#ecf3f4')
    box(.31,.085,.22,.16,'LAS depth matches\n+ PnP pose','#ecf3f4')
    box(.60,.085,.125,.16,'IFC\ngeometry','#ecf3f4')
    box(.80,.085,.185,.16,'Image overlay /\n3D inspection','#daf0eb')
    link((.247,.165),(.303,.165));link((.731,.165),(.791,.165));link((.901,.673),(.901,.252))
    a.plot([.421,.421,.89],[.077,.025,.025],color='#466579',lw=1);link((.89,.025),(.89,.077))
    save(f,'01_workflow')

def registration():
    f,ax=plt.subplots(figsize=(7.1,2.95))
    u=np.geomspace(.012,35,300)
    for name,label,col,ls in [('pca_only','PCA only',GREY,'--'),('iteration_budget_030','PCA + ICP, cap 30',GOLD,'-.'),('iteration_budget_200','PCA + ICP, cap 200',TEAL,'-')]:
        curves=[]
        for seed in (17,29,43):
            d=np.load(R/f'ablation/{name}/{seed}/errors.npz')['distance_m']
            curves.append(np.searchsorted(np.sort(d),u,side='right')/len(d))
        ax.plot(u,100*np.mean(curves,axis=0),ls,color=col,lw=2,label=label)
    ax.set(xscale='log',xlabel='Distance to nearest LAS point (m, log scale)',ylabel='Held-out centers within distance (%)',ylim=(0,101),xlim=(u.min(),u.max()))
    ax.grid(alpha=.2);ax.legend(frameon=False,loc='lower right',fontsize=8.7)
    save(f,'02_registration')

def semantic():
    f,axes=plt.subplots(1,2,figsize=(7.1,2.5),gridspec_kw={'width_ratios':[1,1.05]});f.subplots_adjust(wspace=.7)
    summ=json.loads((R/'start_selection_0929/summary.json').read_text())['methods']
    a,b=axes
    for i,(k,name) in enumerate([('geometry','Geometry'),('semantic','Same class'),('pooled','Pooled target')]):
        n=summ[k]['top1'];a.barh(2-i,n,color=[NAVY,TEAL,GREY][i],height=.54);a.text(n+.12,2-i,str(n),va='center',fontsize=9)
    a.set(yticks=[2,1,0],yticklabels=['Geometry','Same class','Pooled target'],xlim=(0,12.6),xticks=[0,4,8,12],xlabel='Successful choices / 12')
    a.set_title('A   Choosing a start',loc='left',fontsize=10,weight='bold')
    ort=json.loads((R/'ortho_landmarks_0929/summary.json').read_text())['starts']
    keys=['rgb','known_rgb','within','context']
    for i,k in enumerate(keys):
        b.plot([ort[k]['initial_cm'],ort[k]['final_cm']],[3-i]*2,color='#a8b5bc',lw=1.8)
        b.scatter(ort[k]['initial_cm'],3-i,color=GOLD,s=24,label='Start' if i==0 else None);b.scatter(ort[k]['final_cm'],3-i,color=TEAL,s=24,label='After ICP' if i==0 else None)
    b.set(yticks=[3,2,1,0],yticklabels=['Texture','Classified only','Same class','Local context'],xlabel='Median LAS distance (cm)',xlim=(13,87),ylim=(-1,3.5))
    b.set_title('B   Automatic landmarks',loc='left',fontsize=10,weight='bold')
    b.legend(frameon=False,loc='lower right',fontsize=8)
    save(f,'03_semantics')

def timing():
    f,(a,b)=plt.subplots(1,2,figsize=(7.1,2.85));f.subplots_adjust(wspace=.46)
    fresh=json.loads((R/'timing_0929/summary.json').read_text())['means']
    for y,k in enumerate(['semantic','geometry']):
        item=fresh[k]
        a.barh(y,item['registration_s'],color=NAVY,height=.40,label='Registration' if y==0 else None)
        a.barh(y,item['segmentation_s'],left=item['registration_s'],color=GOLD,height=.40,label='Label preparation' if y==0 else None)
        a.text(item['total_s']+.8,y,f"{item['total_s']:.1f}",va='center',fontsize=8.5)
    a.set(yticks=[0,1],yticklabels=['Semantic','Geometry'],xlim=(0,133),ylim=(-.85,1.55),xlabel='Mean wall time (s)');a.legend(loc='lower left',fontsize=7.7,frameon=False)
    a.set_title('A   Labels generated per run',fontsize=9.8,loc='left',weight='bold')
    cached=json.loads((R/'cached_timing_0929/summary.json').read_text())
    for y,k in enumerate(['total_s','icp_s']):
        v=cached[k];b.plot(v['ci'],[y,y],color=TEAL,lw=2.5);b.scatter(v['difference'],y,color=TEAL,s=35,zorder=3)
        b.text(v['difference'],y+.15,f"{v['difference']:+.2f} s",fontsize=8,ha='center')
    b.axvline(0,color=GREY,ls='--',lw=1);b.set(yticks=[0,1],yticklabels=['Total','ICP'],xlabel='Time with labels minus geometry (s)',xlim=(-1.4,1.8),ylim=(-.5,1.55))
    b.set_title('B   Ready labels, paired differences',fontsize=9.8,loc='left',weight='bold')
    save(f,'04_timing')

def camera():
    rows=list(csv.DictReader((R/'camera_localization/comparison.csv').open()))
    v=[float(r['center_difference_to_colmap_m'])*100 for r in rows]
    f,a=plt.subplots(figsize=(7.1,2.15));x=np.arange(1,13)
    a.vlines(x,0,v,color='#b5c6ce',lw=1.4);a.scatter(x,v,color=NAVY,s=25);a.axhline(np.median(v),color=TEAL,ls='--',lw=1.4,label=f'Median {np.median(v):.1f} cm')
    a.set(xticks=x,ylim=(0,54),xlim=(.5,12.5),xlabel='Query image',ylabel='Center difference (cm)');a.legend(frameon=False,loc='upper left',fontsize=8.5)
    save(f,'05_camera')
if __name__=='__main__':
    pipe();registration();semantic();timing();camera()
