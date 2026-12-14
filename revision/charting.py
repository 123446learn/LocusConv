"""Shared drawing utilities. Layout in printer points with the origin at top left."""
from pathlib import Path
import os,json,sys
import numpy as np,pandas as pd
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt,colors as mc
from matplotlib import patches as pa
from matplotlib.collections import PolyCollection,LineCollection
from matplotlib.lines import Line2D
from matplotlib import font_manager as fm
BASE=Path(__file__).resolve().parents[1]
ROOT=Path(os.environ.get('CONTACT_STUDY',BASE))
LOCAL=BASE/'work' if (BASE/'work/tables').exists() else BASE/'summaries'
EXPORT=Path(os.environ.get('CONTACT_FIGURES',BASE/'figures'))
W=492.
INK='#1C3049';GREY='#465C70';AX='#8599AD';FADE='#D8E2E9';BAND='#F1F5F9'
NAVY='#284E78';BLUE='#315F92';TEAL='#08746F';RUST='#AC4E2B';AMBER='#CD7737'
PURPLE='#73619A';GREEN='#2F7567';ROSE='#AD435F'
P=BLUE;B=TEAL;T=RUST
RPE=BLUE;H9=TEAL;PRED=BLUE;OBS='#273141'
ACT='#E8F2F9';SECOND='#EBF5F2';THIRD='#FCF1E7'
METHODS={'Linear':'Normal regression','Off':'Structure only','Full':'NB counts','Profiled':'Pairs','BinShare':'Bin shares',
         'BlockTotal':'Block total','BlockShape':'Pairs + shares','PairTotal':'Pairs + total','Margins':'Shares + total',
         'Poisson':'All three','MSE':'Squared error','Normal':'Normal input','Template':'Distance template'}
COLS=['#FFFDFC','#FBE3D8','#F5B397','#DC6B60','#AC2D48','#67001F']
HEAT=mc.LinearSegmentedColormap.from_list('contacts',COLS,N=256)
MISSING='#e5e5e5'
FONT='Arial' if any(f.name=='Arial' for f in fm.fontManager.ttflist) else 'DejaVu Sans'
mpl.rcParams.update({'font.family':FONT,'mathtext.fontset':'stixsans','font.size':8.45,'axes.unicode_minus':True,'text.color':INK,'axes.labelcolor':INK,
 'xtick.color':GREY,'ytick.color':GREY,'axes.edgecolor':AX,'axes.linewidth':.5,'axes.spines.right':False,'axes.spines.top':False,
 'xtick.labelsize':8.05,'ytick.labelsize':8.05,'axes.titlesize':9.0,'axes.labelsize':8.0,
 'xtick.major.size':2.3,'ytick.major.size':2.3,'xtick.major.width':.5,'ytick.major.width':.5,
 'xtick.major.pad':3,'ytick.major.pad':3,'pdf.compression':7,'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none',
 'figure.facecolor':'white','savefig.facecolor':'white','lines.solid_capstyle':'round','lines.solid_joinstyle':'round'})
def df(k,sub='tables'):
    d=LOCAL/sub
    return pd.read_csv(d/(k+'.csv'))
def archive(k):
    return df(k,'context')
def summary(k):
    p=LOCAL/'final'/(k+'.csv')
    if p.is_file():return pd.read_csv(p)
    return df(k)
def regional(study,all_models=False):
    if study=='RPE':c,lo='chr1',110
    else:c,lo='chr3',10
    hi=lo+80;nm=study+'_'+c;d=ROOT/('all_results' if all_models else 'results')/nm/'average_maps.npz'
    if not d.exists():d=LOCAL/'maps'/(nm+'.npz')
    with np.load(d) as z:
        x={k:z[k] for k in z.files}
    ij=x['pp'];sel=(ij[:,0]>=lo)&(ij[:,1]<hi)
    pos=(np.arange(lo,hi)+.5)*.025
    x.update(c=c,lo=lo,hi=hi,study=study,pos=pos,sel=sel,sl=slice(lo,hi),limits=(lo*.025,hi*.025))
    x['high']=np.percentile(np.log1p(x['N'][sel]),98)
    assert abs(x['high']-({'RPE':.3219142939504754,'H9':.3794647814070052}[study]))<1.e-12
    assert sel.sum()==({'RPE':2183,'H9':2220}[study])
    return x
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
    txt(f,x,y,l,11.75,BLUE,True)
    txt(f,x+16,y,s,sz,INK,True)
def key(f,x,y,col,s,style='-',size=7.8):
    seg(f,[(x,y),(x+12,y)],col,1.5,style)
    txt(f,x+16,y,s,size,col)
def export(f,name,top=True):
    path=EXPORT if top else EXPORT/'supplement'
    path.mkdir(parents=True,exist_ok=True)
    f.canvas.draw()
    renderer=f.canvas.get_renderer()
    for t in f.texts:
        q=t.get_window_extent(renderer)
        if q.x0<-1 or q.y0<-1 or q.x1>f.bbox.width+1 or q.y1>f.bbox.height+1:raise ValueError((name,t.get_text(),q))
    f.savefig(path/(name+'.pdf'),dpi=600,metadata={'Title':name,'Author':'','Creator':'Matplotlib'})
    f.savefig(path/(name+'.png'),dpi=540)
    preview=BASE/'checks/previews';preview.mkdir(exist_ok=True,parents=True)
    f.savefig(preview/(name+'.png'),dpi=160)
    plt.close(f)
    print('Rendered',name,flush=True)
def diamond(ax,z,pred):
    n=80;lo=z['lo'];m=z['sel'];i,j=z['pp'][m].T-lo
    # The square is mapped linearly to an upright diamond. Pixels are exact polygons.
    x=(i+j+1)/2;y=(j-i)/2
    ax.set(xlim=(0,n),ylim=(-n/2,n/2))
    ax.set_axis_off()
    ax.add_patch(pa.Polygon([[0,0],[40,40],[80,0],[40,-40]],closed=True,fc=MISSING,ec='none'))
    xx=np.r_[x,x];yy=np.r_[y,-y]
    vertices=np.stack([xx,yy],axis=1)[:,None,:]+np.array([[-.5,0],[0,.5],[.5,0],[0,-.5]])[None,:,:]
    score=np.log1p(np.r_[z[pred][m],z['Y'][m]])
    colors=HEAT(score/z['high'])
    # Non-interpolating vector polygons. Tiny same-color seams suppress PDF viewer hairlines.
    ax.add_collection(PolyCollection(vertices,facecolors=colors,edgecolors=colors,linewidths=.028,antialiased=False))
    ax.plot([0,80],[0,0],color='#8092A2',lw=.36,zorder=4)
def ribbon(ax,values,color,mark=None):
    a=np.asarray(values)
    pal=mc.LinearSegmentedColormap.from_list('h',['#F4F8FA',color])
    ax.pcolormesh(np.arange(len(a)+1),[0,1],a[None,:],cmap=pal,rasterized=False,edgecolor='white',lw=.25)
    if mark is not None:ax.add_patch(pa.Rectangle((mark,0),1,1,fill=False,ec=INK,lw=.7))
    ax.set_axis_off()
def combined(st):
    z=regional(st,True)
    with np.load(LOCAL/'maps'/('parts_'+st+'_'+z['c']+'.npz'),allow_pickle=False) as data:
        for name in data.files:z[name]=data[name]
    return z
def subline(f,x1,y,x2):seg(f,[(x1,y),(x2,y)],FADE,.77)
def rule(f,y):subline(f,2,y,490)
def label(f,x,y,s,color=INK,sz=8.1):return txt(f,x,y,s,sz,color,True,'center')
def marker(f,x,y,col,shape='o',sz=5.7,hollow=False):
    f.bg.plot([x],[y],marker=shape,ms=sz,mfc='white' if hollow else col,mec=col if hollow else 'white',mew=1.05 if hollow else .52,ls='none',zorder=4)
