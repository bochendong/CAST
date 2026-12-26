"""Render journal figures from exported audit counts and RDKit drawings."""
from pathlib import Path
import json,csv,os
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
here=Path(__file__).resolve().parent
out=Path(os.environ.get('FIGURES', '.'))
ink='#162F39'; teal='#006D70'; amber='#AE501C'; grey='#49616A'
mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'text.color':ink,'axes.labelcolor':ink,'axes.edgecolor':'#92A3A6','xtick.color':grey,'ytick.color':grey,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'pdf.fonttype':42,'axes.linewidth':.65})
fig,aa=plt.subplots(1,2,figsize=(6.65,2.91))
fig.subplots_adjust(left=.095,bottom=.19,right=.981,top=.746,wspace=.27)
for ax,t in zip(aa,['a   Generation','b   Editing']):
    ax.set_title(t,loc='left',fontsize=10.6,weight='bold',pad=32)
    ax.set_axisbelow(True);ax.set_ylim(0,100);ax.set_yticks(range(0,101,20))
    ax.grid(axis='y',color='#DCE4E4',lw=.6);ax.tick_params(length=0,pad=4,labelsize=8)
aa[0].set_ylabel('Success (%)',labelpad=4)
d=list(csv.DictReader((here/'generation.csv').open()))
g=[r for r in d if r['model']=='CAST' and int(r['arity'])]
x=np.arange(2,8)
for idx,(k,l,c) in enumerate([('strict','Standard',teal),('exact','Exact counts',amber)]):
    vals=np.array([float(r[k]) for r in g])/10
    aa[0].bar(x+(.17 if idx else -.17),vals,.32,color=c,label=l)
aa[0].set_xticks(x);aa[0].set_xlabel('Requested properties',labelpad=6)
tr=np.genfromtxt(here/'thresholds.csv',delimiter=',',skip_header=1)
z=tr[5:10]
b=aa[1]
indices=np.arange(len(z))
for j,(label,col) in enumerate([('CAST',teal),('CAST-Fixed',amber)]):
    b.bar(indices+(j-.5)*.36,z[:,j+1],.34,label=label,color=col)
b.set_xticks(indices, [f'{v:.2f}' for v in z[:,0]])
b.set_xlabel('Minimum source similarity',labelpad=6)
b.get_xticklabels()[2].set_weight('bold')
b.get_xticklabels()[2].set_color(ink)
for j in [2,3]:
    b.text(j,z[j,1]+3,f'{z[j,1]:.2f}',color=teal,fontsize=8,ha='center',weight='bold')
for ax in aa:ax.legend(frameon=False,ncol=2,fontsize=8.3,handlelength=1.3,handletextpad=.45,columnspacing=1,loc='lower left',bbox_to_anchor=(-.02,1.04),borderaxespad=0)
fig.savefig(out/'full_sensitivity.pdf',metadata={'CreationDate':None})
fig.savefig(out/'sensitivity.png',dpi=160)
plt.close(fig)
fig=plt.figure(figsize=(6.52,4.91))
for i,t in enumerate(json.load(open(here/'cases.json'))):
    y=.955-.495*i
    ax=fig.add_axes([.002,y-.395,.43,.336])
    ax.imshow(plt.imread(here/('case%d.png'%i)));ax.axis('off')
    fig.text(.008,y,('a   CAST passes' if not i else 'b   CAST misses three goals'),weight='bold',fontsize=10.3)
    fig.text(.009,y-.427,t['condition_id'],fontsize=8.4,color=grey,family='monospace')
    fig.add_artist(mpl.lines.Line2D([.01,.99],[y+.032]*2,color='#91ACAE',lw=.8))
    for x,h in zip([.45,.702,.844,.985],['Property','Target','CAST','Fixed']):
        fig.text(x,y,h,ha='left' if x<.5 else 'right',weight='bold',fontsize=8.8,color=ink)
    for j,(key,dp) in enumerate(zip(('MW','LogP','QED','TPSA','HBD','HBA','RB'),(2,3,3,2,0,0,0))):
        yc=y-.063-j*.059
        fig.text(.45,yc,key,fontsize=9)
        for x,field in zip([.702,.844,.985],['targets','CAST','Fixed']):
            v=t[field][key]
            miss=abs(t['targets'][key]-v)>[35,1,.1,20,1,1,1][j]
            fig.text(x,yc,f'{v:.{dp}f}'+('*' if miss else ''),fontsize=9,ha='right',weight='bold' if miss else 'normal',color=amber if miss else (teal if field=='CAST' else ink))
fig.savefig(out/'full_generation_cases.pdf')
fig.savefig(here/'examples.png',dpi=150)


p=np.loadtxt(here/'onepass.csv',delimiter=',',skiprows=1)
fig,ax=plt.subplots(figsize=(6.5,2.78))
fig.subplots_adjust(left=.118,bottom=.19,right=.978,top=.84)
ax.set_ylim(-1,9);ax.set_xlim(-.026,.923)
ax.set_yticks(range(0,9,2))
ax.axhline(0,lw=.75,color=ink)
ax.axvline(.65,lw=.9,ls=':',color=grey)
ax.set_axisbelow(True)
ax.grid(axis='y',color='#dfe7e7',lw=.65)
for label,c,marker,k,ls in [('CAST − Joint',amber,'o',5,'-'),('CAST − Specialist',teal,'s',8,'--')]:
    ax.errorbar(p[:,0],p[:,k],yerr=[p[:,k]-p[:,k+1],p[:,k+2]-p[:,k]],fmt=marker,ls=ls,color=c,label=label,lw=1.3,elinewidth=.95,capsize=2.3,markersize=4.2,mfc='white' if k==8 else c)
ax.set_xticks(p[:,0],['0','.15','.20','.30','.40','.50','.60','.65','.70','.80','.90'])
ax.tick_params(length=0,pad=4,labelsize=8.4)
ax.get_xticklabels()[7].set_weight('bold')
ax.set_xlabel('Minimum source similarity',labelpad=6)
ax.set_ylabel('Success-rate difference\n(percentage points)')
ax.legend(loc='lower center',bbox_to_anchor=(.5,1.01),ncol=2,frameon=False)
fig.savefig(out/'onepass_retention.pdf')
fig.savefig(here/'retention.png',dpi=140)
