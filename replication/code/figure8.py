from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import matplotlib.patches as pa
import matplotlib.colors as mc
P=Path(__file__).resolve().parent
T=P/'art'
T.mkdir(exist_ok=True)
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
def export(f,name):
 for ext,dpi in [('pdf',600),('png',600),('small.png',145)]:
  f.savefig(T/(name+'.'+ext),dpi=dpi)
 plt.close(f)
import json
g=P/'graph_examples';r=P/'route_supports'
sup=pd.read_csv(g/'supports.csv').set_index('graph')
tests=pd.read_csv(g/'forecasts.csv',keep_default_na=False).pivot(index=['graph','readout'],columns='scenario',values='expected_gain')
mask=pd.read_csv(r/'supports.csv')
f=canvas(324)
head(f,1,9,'A','How many allocation directions remain at fixed endpoint totals?')
ang=np.linspace(0,2*np.pi,6)[:5]-np.pi/2
graphs=[
 ('P4','Path', [(-18,9),(-6,-9),(6,9),(18,-9)]),
 ('C3','Triangle',[(0,-13),(14,11),(-14,11)]),
 ('C5','Pentagon',list(zip(14*np.cos(ang),14*np.sin(ang)))),
 ('K22','Square',[(-12,-12),(12,12),(12,-12),(-12,12)]),
 ('Bridge','Bridged pair',[(-6,0),(-21,12),(-21,-12),(6,0),(21,-12),(21,12)]),
 ('C4+C3','Disjoint pair',[(-22,-9),(-5,9),(-5,-9),(-22,9),(12,-10),(3,9),(21,9)]),
 ('K23','2 × 3 table',[(-12,-9),(12,-9),(-18,11),(0,11),(18,11)]),
 ('K4','Complete K4',[(-12,-12),(-12,12),(12,-12),(12,12)])]
for i,(k,label,pts) in enumerate(graphs):
 x=31+61.5*i;y=40;q=sup.loc[k];n=int(q.pairs);c=[GREY,TEAL,BLUE][n]
 points=np.asarray(pts)+[x,y]
 for a,b in json.loads(q.edge_order):seg(f,[points[a-1],points[b-1]],c,1.15)
 f.bg.scatter(*points.T,25,c=c,edgecolors='white',linewidths=.55,zorder=4)
 txt(f,x,66,label,8,INK,False,'center')
 txt(f,x,79,str(n),10.3,c,True,'center')
seg(f,[(2,90),(490,90)],FADE)
head(f,1,103,'B','Expected reduction in test loss per 1,000 counts')
txt(f,490,103,'Positive favors the group means',8.1,GREY,False,'right')
txt(f,3,123,'Graph and readout',8.45,GREY,True)
for x,t in zip([194,308,428],['Stable','No signal','Reversed']):txt(f,x,123,t,8.6,INK,True,'center')
k=[('K22','diagonal','Square, diagonal'),('Bridge','flanking edges','Bridged pair, flanks'),('C4+C3','square diagonal','Disjoint pair, diagonal'),('K23','one group','2 × 3 table, one group'),('K4','opposite edges','Complete K4, opposite'),('K4','adjacent edges','Complete K4, adjacent')]
assert len(tests)==13 and (tests.stable>0).sum()==len(k)
for i,(graph,cond,title) in enumerate(k):
 y=139+15.1*i
 if i%2==0:rect(f,1,y-7.5,490,15,BAND)
 txt(f,4,y,title,8.4)
 for a,x,scale in [('stable',141,40),('no_signal',256,1.3),('reversed',372,130)]:
  z=tests.loc[(graph,cond),a];w=abs(z)*61/scale;clr=TEAL if z>0 else RUST
  l=x if z>0 else x+61-w
  rect(f,l,y-3.5,w,7,clr)
  base=x if z>0 else x+61
  seg(f,[(base,y-6),(base,y+6)],GREY,.5)
  txt(f,x+103 if a!='reversed' else x+112,y,('%+.2f'%z).replace('-','−'),8.25,clr,True,'right')
txt(f,3,233,'Each column has its own scale. Seven designs with no remaining direction tie at zero.',8,GREY)
seg(f,[(2,244),(490,244)],FADE)
head(f,1,257,'C','Which routes can redistribute flights at fixed airport totals?')
ds=list(mask.destination.unique());ori=['EWR','JFK','LGA'];assert len(ds)==21
for j,(tag,label,dims) in enumerate(zip(['complete','active','top2','top1'],['All routes','Active in January','Top two origins','Top origin'],[40,36,19,0])):
 x=7+123*j;cell=5.18;g0=mask[mask.graph==tag]
 assert len(g0)==[63,59,42,21][j]
 txt(f,x+54,275,label,8.5,INK,True,'center')
 for h,o in enumerate(ori):
  used=set(g0[g0.origin==o].destination)
  for m,dest in enumerate(ds):rect(f,x+cell*m,284+cell*h,cell-.55,cell-.55,BLUE if dest in used else '#DFE7EE')
 txt(f,x+54,312,str(len(g0))+' routes   /   '+str(dims)+' free',8.3,TEAL if dims else GREY,True,'center')
export(f,'Figure_8')
