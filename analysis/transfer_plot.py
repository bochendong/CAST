"""Figure 3. Paired changes in percentage points from unrounded endpoint counts."""
import os
from pathlib import Path
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from paired_edits import differences
mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':9.4,'pdf.fonttype':42})
ink='#18363D'
fig,axes=plt.subplots(1,2,figsize=(6.62,2.69))
fig.subplots_adjust(left=.155,right=.984,bottom=.216,top=.828,wspace=.133)
for k,(ax,rows) in enumerate(zip(axes,differences())):
    ax.set(xlim=(-7,13.7),ylim=(-.44,3.56),yticks=[],xticks=[-6,-3,0,3,6,9])
    ax.spines[:].set_visible(False)
    ax.tick_params(axis='x',length=0,pad=3,labelsize=8.5,colors='#405C61')
    ax.set_title(['a   Generation','b   Editing'][k],loc='left',fontsize=10.5,weight='bold',color=ink,pad=8.5)
    ax.text(.985,1.094,'Mean',transform=ax.transAxes,color='#52696D',ha='right',va='center',fontsize=8.4)
    for x in [-6,-3,0,3,6,9]:
        ax.axvline(x,color='#799196' if x==0 else '#DCE4E4',lw=.95 if x==0 else .57,zorder=0)
    for j,(label,values) in enumerate(zip(['Joint','Joint-24','CAST-Fixed','CAST'],rows)):
        y=3-j
        bold='bold' if label=='CAST' else 'normal'
        if k==0:
            ax.text(-7.5,y,label,va='center',ha='right',weight=bold,fontsize=9,color=ink)
        d=sum(values)/3
        color='#007775' if d>0 else '#B84E1C'
        ax.barh(y,d,height=.42,color=color,alpha=.26,zorder=1)
        ax.plot([d,d],[y-.215,y+.215],lw=1.5,color=color,zorder=2)
        ax.scatter(values,[y+.14,y,y-.14],s=18,linewidths=.65,edgecolors='white',color=color,zorder=3)
        ax.text(13.5,y,f'{d:+.2f}'.replace('-','−'),ha='right',va='center',fontsize=9.1,weight=bold,color=color)
fig.text(.55,.028,'Change in strict success relative to the specialist (percentage points)',ha='center',fontsize=8.9,color=ink)
fig.savefig(Path(os.environ.get('FIGURES','.'))/'full_transfer.pdf',metadata={'CreationDate':None,'ModDate':None})
