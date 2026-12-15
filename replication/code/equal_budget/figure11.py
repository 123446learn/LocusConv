"""Figure 11. Read summary tables from the matched-budget experiment."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.font_manager as fm
import matplotlib.patches as pa
import matplotlib.pyplot as plt
import matplotlib.colors as mc

W=492.
INK='#142E46';GREY='#445C70';AX='#91A4AD';FADE='#DAE3E9';BAND='#F1F5F8';TEAL='#007B77';BLUE='#2363A1'
NAVY='#163A62';RUST='#B54A26';AMBER='#CD792A';PURPLE='#7456A1';GREEN='#237344'
COLS=['#FFFDFC','#FBE3D8','#F5B397','#DC6B60','#AC2D48','#67001F']
HEAT=mc.LinearSegmentedColormap.from_list('contacts',COLS,N=256)
MISSING='#e5e5e5'
FONT='Arial' if any(f.name=='Arial' for f in fm.fontManager.ttflist) else 'DejaVu Sans'
mpl.rcParams.update({'font.family':FONT,'mathtext.fontset':'stixsans','font.size':8.2,'text.color':INK,'axes.labelcolor':INK,
 'xtick.color':GREY,'ytick.color':GREY,'axes.edgecolor':AX,'axes.linewidth':.5,'axes.spines.right':False,'axes.spines.top':False,
 'xtick.labelsize':7.7,'ytick.labelsize':7.7,'axes.titlesize':9.0,'axes.labelsize':8.0,
 'xtick.major.size':2.3,'ytick.major.size':2.3,'xtick.major.width':.5,'ytick.major.width':.5,
 'xtick.major.pad':3,'ytick.major.pad':3,'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none',
 'figure.facecolor':'white','savefig.facecolor':'white','lines.solid_capstyle':'round','lines.solid_joinstyle':'round'})
def canvas(h):
    fig=plt.figure(figsize=(W/72,h/72));fig.h=h
    fig.bg=fig.add_axes([0,0,1,1]);fig.bg.set(xlim=(0,W),ylim=(h,0));fig.bg.axis('off')
    return fig
def ax(f,x,y,w,h):
    return f.add_axes([x/W,1-(y+h)/f.h,w/W,h/f.h])
def txt(f,x,y,s,size=8.2,c=INK,bold=False,align='left',**kw):
    return f.text(x/W,1-y/f.h,s,ha=align,va='center',size=size,color=c,weight='bold' if bold else 'normal',**kw)
def seg(f,pts,c=AX,lw=.7,ls='-',z=1):
    f.bg.plot(*zip(*pts),c=c,lw=lw,ls=ls,clip_on=False,zorder=z)
def rect(f,x,y,w,h,fc=BAND,ec='none',lw=.5,z=0):
    f.bg.add_patch(pa.Rectangle((x,y),w,h,fc=fc,ec=ec,lw=lw,zorder=z))
def arrow(f,x,y,a,b,c=GREY,lw=1,ls='-',hw=7,style='-|>',z=2):
    f.bg.add_patch(pa.FancyArrowPatch((x,y),(a,b),arrowstyle=style,ls=ls,mutation_scale=hw,lw=lw,color=c,shrinkA=0,shrinkB=0,zorder=z))
def head(f,x,y,l,s,sz=10.0):
    txt(f,x,y,l,11.8,INK,True)
    txt(f,x+16,y,s,sz,INK,True)
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--tables',type=Path,default=Path(__file__).resolve().parent)
parser.add_argument('--out',type=Path,required=True)
opts=parser.parse_args()
T=opts.out
T.mkdir(exist_ok=True,parents=True)
def load(file):
    return pd.read_csv(opts.tables/(file+'.csv')).query("kb==250")
means=load('means').set_index(['study','model']).f1
obj=load('intervals_objective36')
ci=obj.set_index(['study','arm','control'])
assert len(ci)==18
P='Profiled_all';S='BlockShape_all';F='Poisson_all';O='Off_all'
rows=[(P,F,'Pairs − Poisson'),(P,S,'Pairs − P+S'),(P,O,'Pairs − Structure'),(S,F,'P+S − Poisson'),(S,O,'P+S − Structure'),(F,O,'Poisson − Structure')]
f=canvas(224)
head(f,1,10,'A','Exact-bin F1 at 250 kb')
head(f,218,10,'B','Paired F1 differences at equal budgets')
studies=['PP2','HeLa','H9']
arms=['Profiled_all','BlockShape_all','Poisson_all','Off_all','Fit_all','Template','Normal','Linear']
names=['Pairs','Pairs + shares','Full Poisson','Structure only','Calibrated template','Fixed template','Normal map','Normal regression']
lo=ci.simultaneous_low_pp.min();hi=ci.simultaneous_high_pp.max()
limit=max(5,int(np.ceil(max(abs(lo),abs(hi)))))
for j,st in enumerate(studies):
    x=111+39*j
    txt(f,x,33,st,8.4,NAVY,True,'center')
    txt(f,327+64*j,33,st,8.4,NAVY,True,'center')
    for i,(a,label) in enumerate(zip(arms,names)):
        y=53+17*i+(9 if i>=4 else 0)
        c=TEAL if i<4 else BLUE
        if not j:
            if i in (0,2,4,6):rect(f,1,y-7.7,206,15.4,BAND)
            txt(f,4,y,label,8.05,INK)
            if i in (0,4):
                seg(f,[(2,y-9),(206,y-9)],FADE,.7)
        best=max(means[st,b] for b in (arms[:4]if i<4 else arms[4:]))
        v=means[st,a]
        bold=(v==best)
        txt(f,x,y,f'{v:.4f}',8.4,c if bold else INK,bold,'center')
    x0=327+64*j
    seg(f,[(x0,43),(x0,185)],AX,.7,'--')
    for i,(a,b,label) in enumerate(rows):
        y=54+24*i
        row=ci.loc[st,a,b]
        assert np.isclose(row.effect_pp,(means[st,a]-means[st,b])*100,atol=1e-6)
        c={P:TEAL,S:BLUE,F:RUST}[a]
        if not j:
            txt(f,218,y,label,7.85,INK)
        x1,x2,xp=[x0+26*d/limit for d in (row.simultaneous_low_pp,row.simultaneous_high_pp,row.effect_pp)]
        seg(f,[(x1,y+4),(x2,y+4)],c,1.2)
        f.bg.scatter([xp],[y+4],s=18,c=c,edgecolor='white',linewidth=.45,zorder=5)
        txt(f,x0,y-5,('%+.2f'%row.effect_pp).replace('-','−'),7.8,c,True,'center',bbox=dict(facecolor='white',edgecolor='none',pad=0.2))
    seg(f,[(x0-27,187),(x0+27,187)],AX,.6)
    for val in (-limit,0,limit):
        txt(f,x0+24*val/limit,195,str(val).replace('-','−'),7.15,GREY,False,'center')
txt(f,4,33,'Predictor',8.4,NAVY,True)
txt(f,218,33,'Contrast',8.4,NAVY,True)
seg(f,[(212,21),(212,205)],FADE,.7)
seg(f,[(217,114),(490,114)],FADE,.7)
txt(f,4,211,'Bold marks each group maximum.',8,GREY)
txt(f,353,211,'F1 difference (percentage points)',8.3,INK,False,'center')
for ext,dpi in [('pdf',600),('png',600),('small.png',145)]:
    f.savefig(T/('Figure_11.'+ext),dpi=dpi)
plt.close(f)
