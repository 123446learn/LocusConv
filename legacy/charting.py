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
    txt(f,x,y,l,11.8,INK,True)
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
    f.savefig(path/(name+'.png'),dpi=450)
    preview=EXPORT/'previews';preview.mkdir(exist_ok=True,parents=True)
    f.savefig(preview/(name+'.png'),dpi=153)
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
