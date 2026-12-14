"""Exact graph examples, airline counts and localization contrasts at fixed quotas."""
from charting import *
import argparse
def start(height):
    global f,H
    H=height;f=canvas(height)
def t(x,y,s,sz=9,clr=INK,bold=False,ha='left',**kw):
    return txt(f,x,y,s,sz,clr,bold,ha,**kw)
def area(x,y,w,h):
    return f.add_axes([x/W,1-(y+h)/H,w/W,h/H])
def line(x,y,u,v,c=FADE,lw=.8,z=2,ls='-'):
    f.add_artist(Line2D([x/W,u/W],[1-y/H,1-v/H],color=c,lw=lw,ls=ls,transform=f.transFigure,zorder=z))
def head(x,y,k,title):
    t(x,y,k,12.0,BLUE,True);t(x+18,y,title,10.85,INK,True)
def dot(x,y,c,ms=5.6,marker='o',hollow=False):
    f.add_artist(Line2D([x/W],[1-y/H],marker=marker,ms=ms,linestyle='none',markerfacecolor='white' if hollow else c,
                 markeredgecolor=c,markeredgewidth=1.3,transform=f.transFigure,zorder=4))
def label(x,y,s,c,mark,hollow=False):
    dot(x,y,c,5.2,mark,hollow);t(x+8,y,s,8.5,GREY)
def save(out,num):
    out.mkdir(exist_ok=True,parents=True)
    p=out/f'Figure_S{num}'
    f.savefig(p.with_suffix('.pdf'),dpi=600,metadata={'Title':f'Figure_S{num}','Author':'','Creator':'Matplotlib'})
    f.savefig(p.with_suffix('.png'),dpi=540)
    plt.close(f)
def graph(root,out):
    start(469)
    head(2,10,'A','Redistributing counts at fixed node totals')
    check=pd.read_csv(root/'graph/checks.csv').set_index('case')
    assert [int(check.loc[s,'pattern']) for s in ('Path','Triangle','Square')]==[0,0,1]
    def edges(v,elist,sign=False):
        for j,(a,b) in enumerate(elist):
            x,y=v[a];u,z=v[b]
            col=(P if j%2==0 else T) if sign else AX
            line(x,y,u,z,col,1.95 if sign else 1.48)
        for px,py in v:dot(px,py,NAVY,6.3,'o')
    edges([(35,72),(63,43),(91,72),(119,43)],[(0,1),(1,2),(2,3)])
    edges([(204,77),(232,34),(260,77)],[(0,1),(1,2),(2,0)])
    edges([(369,36),(426,36),(426,77),(369,77)],[(0,1),(1,2),(2,3),(3,0)],True)
    for x,y,s,c in [(397.5,26,'+δ',P),(397.5,87,'+δ',P),(353,56,'−δ',T),(442,56,'−δ',T)]:t(x,y,s,9.6,c,True,'center')
    for x,ttl,n,col in [(77,'Path','0 free directions',GREY),(232,'Triangle','0 free directions',GREY),(397.5,'Four-cycle','1 free direction',P)]:
        t(x,101,ttl,9.6,INK,True,'center');t(x,115,n,9,col,col==P,'center')
    line(157,31,157,117);line(310,31,310,117)
    line(2,130,490,130)
    head(2,145,'B','July route forecasts with identical airport totals')
    t(487,145,'Origin totals',8.5,GREY,True,'right')
    inp=pd.read_csv(root/'flight_inputs/month_07.csv',index_col=0)
    data=pd.read_csv(root/'flights/forecast_07.csv')
    def mat(k):
        a=data.query("model==@k and exposure=='raw'").pivot(index='origin_index',columns='dest_index',values='prediction').to_numpy()
        assert a.shape==(3,21)
        return a
    h=mat('independence');x=mat('carry')
    for d in (0,1):assert np.allclose(h.sum(axis=d),x.sum(axis=d))
    cmap=mc.LinearSegmentedColormap.from_list('air',['#F3F8F9','#ABDBD7','#519CA8','#3B6E99','#203853'],N=256)
    norm=mc.PowerNorm(gamma=.5,vmin=0,vmax=4900)
    for i,(m,desc) in enumerate([(h,'Independent'),(x,'Carry-forward'),(inp.to_numpy(),'Observed')]):
        y=162+50.5*i;t(2,y+20.5,desc,8.45,NAVY if i<2 else INK,True)
        a=area(92,y,350,42)
        assert m.max()<4900
        a.pcolormesh(np.arange(22),np.arange(4),m,norm=norm,cmap=cmap,linewidth=.44,edgecolors='white',rasterized=False)
        a.set_ylim(3,0);a.set_yticks(np.arange(3)+.5,inp.index);a.tick_params(length=0,pad=3,labelsize=8.2)
        if i==2:a.set_xticks(np.arange(21)+.5,inp.columns,rotation=55,ha='right',rotation_mode='anchor')
        else:a.set_xticks([])
        for j,value in enumerate(m.sum(axis=1)):
            t(486,y+7+14*j,format(value,',.1f') if i<2 else format(value,',.0f'),8.45,NAVY if i<2 else GREY,i<2,'right')
        for sp in a.spines.values():sp.set_visible(False)
    a=area(251,334,190,6.7)
    bar=mpl.colorbar.ColorbarBase(a,norm=norm,cmap=cmap,orientation='horizontal',ticks=[0,100,400,1600,4900])
    bar.solids.set_rasterized(False)
    bar.ax.tick_params(labelsize=8.0,length=1.85,pad=1.65);bar.outline.set_visible(False)
    t(238,337.5,'Flight records per route',8.7,GREY,False,'right')
    line(2,362,490,362)
    head(2,377,'C','Month length changes the total term')
    t(486,377,'Loss per 1,000 records',8.7,GREY,False,'right')
    q=pd.read_csv(root/'flights/held_out.csv').query("model=='carry'").set_index('exposure')
    for j,(s,col) in enumerate([('Route pattern',P),('Airport shares',B),('Monthly total',T)]):
        label(105+99*j,397,s,col,'s')
    t(487,397,'Full loss',8.55,INK,True,'right')
    for i,(exp,s) in enumerate([('raw','Carry-forward'),('calendar','Day-adjusted')]):
        yy=418+i*27
        t(2,yy,s,8.9,INK,True)
        xx=103
        for j,(key,col) in enumerate([('pair',P),('share',B),('total',T)]):
            val=q.loc[exp,key];w=87*val
            rect(f,xx,yy-9,w,18,col,'white',.6,1)
            if w>30:t(xx+w/2,yy,f'{val:.3f}',8.8,'white',True,'center')
            else:t(xx+w+6,yy,f'{val:.3f}',8.7,T,True)
            xx+=w
        t(487,yy,f"{q.loc[exp,'full']:.3f}",9.2,INK,True,'right')
    save(out,1)
def transfer(root,out):
    start(465)
    z=pd.read_csv(root/'transfer/all_settings.csv').query("first=='Linear' and second=='BlockShape' and kb==250 and group_mb==10").set_index(['quantity','stratum'])
    data=pd.read_csv(root/'transfer/strata.csv').query("kb==250").set_index(['study','model','stratum'])
    strata=['same','adjacent','other'];titles=['Same bin','One bin away','Other']
    head(2,11,'A','Sources of the H9 localization gap')
    t(485,30,'F1 gap (points)',8.5,GREY,False,'right')
    def forest(ys,xlim,marks,entries,txt,axisy,unit,colors):
        xmin=120;xmax=412
        rect(f,1,ys[0]-8.9,489,17.8,ACT)
        xx=lambda x:xmin+(x-xlim[0])/(xlim[1]-xlim[0])*(xmax-xmin)
        line(xx(0),ys[0]-8,xx(0),ys[-1]+9,AX,1.1,z=1,ls='--')
        for m in marks:
            if m!=0:line(xx(m),ys[0]-8,xx(m),ys[-1]+9,FADE,.65,z=1)
            t(xx(m),axisy,str(m).replace('-','−'),8.25,GREY,False,'center')
        for i,(y,tup,name,col) in enumerate(zip(ys,entries,txt,colors)):
            row=z.loc[tup];p=100*row.estimate;low=row.joint_lo*100;high=row.joint_hi*100
            assert low>xlim[0] and high<xlim[1],(low,high)
            t(3,y,name,9.25,INK,i==0)
            line(xx(low),y,xx(high),y,col,1.4)
            for e in (low,high):line(xx(e),y-3,xx(e),y+3,col,1)
            dot(xx(p),y,col,5.7,'D' if i==0 else 'o')
            t(485,y,('%+.2f'%p).replace('-','−'),9.5,col,True,'right')
        t((xmax+xmin)/2,axisy+15,unit,8.5,GREY,False,'center')
    forest([44,64,84,104],(-5.4,12.0),[-4,0,4,8,12],[('H9_F1',g) for g in ['all']+strata],['Overall']+titles,
           121,'Normal regression minus Pairs + shares (percentage points)',[NAVY,BLUE,TEAL,GREY])
    line(2,149,489,149)
    head(2,165,'B','Recall at a fixed quota for each chromosome')
    label(125,184,'Pairs + shares',BLUE,'o');label(242,184,'Normal regression',RUST,'s',True)
    for i,study in enumerate(['RPE','H9']):
        left=112+i*199;right=left+169
        t((left+right)/2,204,'RPE   ·   900 proposals' if study=='RPE' else 'H9   ·   1,480 proposals',9,INK,True,'center')
        xx=lambda r:left+r*(right-left)
        for u in (0,.25,.50,.75,1.):
            line(xx(u),217,xx(u),295,FADE,.72,z=1)
            t(xx(u),306,str(round(u*100))+'%',8.25,GREY,False,'center')
        for j,(g,title) in enumerate(zip(strata,titles)):
            y=227+29*j
            if i==0:t(3,y,title,9,INK)
            x1=data.loc[(study,'BlockShape',g)].recall;x2=data.loc[(study,'Linear',g)].recall
            line(xx(x1),y,xx(x2),y,AX,1.5)
            for val,col,mark,off in [(x1,BLUE,'o',-9.2),(x2,RUST,'s',9.2)]:
                dot(xx(val),y,col,5.6,mark,mark=='s')
                t(xx(val),y+off,'%.1f'%(100*val),8.15,col,True,'center')
    line(2,321,489,321)
    head(2,337,'C','Change in the recall gap from RPE to H9')
    t(485,357,'Change (points)',8.5,GREY,False,'right')
    forest([372,395,418],(-4.9,40.5),[0,10,20,30,40],[(s,'all') for s in ['change','mix','within']],
           ['Overall change','Group proportions','Within groups'],437,'H9 gap minus RPE gap (percentage points)',[NAVY,GREY,TEAL])
    save(out,3)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('source',type=Path);p.add_argument('out',type=Path);a=p.parse_args()
    graph(a.source,a.out);transfer(a.source,a.out)
    print('Figures S1 and S3 drawn with',FONT)
