"""Plot derived CAST probability changes. Run beside the chemical records."""
from pathlib import Path
import gzip,json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
here=Path(__file__).resolve().parent
def plot():
    plt.rcParams.update({'pdf.fonttype':42,'font.size':10,'text.color':'#17373C',
        'axes.labelcolor':'#17373C','xtick.color':'#17373C','ytick.color':'#17373C'})
    rows=[]
    for seed in (36001,36002,36003):
        with gzip.open(here/f'cast_{seed}_edit.json.gz','rt') as f:
            rows.extend(json.load(f))
    fig,axs=plt.subplots(2,1,figsize=(6.35,4.85),sharex=True)
    fig.subplots_adjust(left=.115,right=.975,top=.869,bottom=.154,hspace=.37)
    for ax,key,lab in zip(axs,['GSK3B+','DRD2-'],['a   GSK3B increase','b   DRD2 decrease']):
        for i,(color,label) in enumerate([('#137477','All valid edits'),('#B15224','Strict successes')]):
            values=[abs(d[5][key]) for g,s,d in rows if d and key in d[5] and (i==0 or s)]
            counts=np.histogram(np.round(values,12),[0,.01,.02,.05,.10,np.inf])[0]
            assert sum(counts)==len(values)
            bars=ax.bar(np.arange(5)+(i-.5)*.37,counts*100/len(values),width=.34,label=label,color=color)
            ax.bar_label(bars,fmt='%.1f',padding=2,fontsize=9.6,color=color)
        ax.set_title(lab,loc='left',fontweight='bold',fontsize=11,pad=4)
        ax.set_axisbelow(True)
        ax.grid(axis='y',color='#DBE4E3',lw=.7)
        ax.spines[['right','top','left']].set_visible(False)
        ax.spines['bottom'].set_color('#829596')
        ax.set(ylim=(0,68),yticks=[0,20,40,60],xlim=(-.5,4.5),ylabel='Edits (%)')
        ax.tick_params(length=0,pad=4)
    axs[0].legend(loc='lower right',bbox_to_anchor=(1,1.12),frameon=False,ncol=2,handlelength=1.2)
    axs[-1].set_xticks(range(5),['< 0.01','0.01–0.02','0.02–0.05','0.05–0.10','≥ 0.10'])
    axs[-1].set_xlabel('Absolute change in predicted probability',labelpad=8)
    fig.savefig(here/'activity_changes.pdf',metadata={'CreationDate':None})
if __name__=='__main__':plot()
