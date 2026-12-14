"""Locate the F1 gains and compare a fixed decision against four libraries."""
from charting import *
def fig6():
    f=canvas(241)
    head(f,2,9,'A','Location of the F1 gains',9.5)
    head(f,245,9,'B','Lower flank at 900 RPE minima',9.5)
    for pos,col,m,label in [(6,TEAL,'o','RPE'),(68,BLUE,'s','H9'),(250,BLUE,'o','Normal controls'),(359,RUST,'D','Treated libraries')]:
        f.bg.plot(pos,30,color=col,marker=m,ms=5,mew=0)
        txt(f,pos+7,30,label,8.05,col,True)
    q=df('components','components').query("kb==250 and Mb==10 and metric=='f1' and first=='Profiled' and second=='Off'")
    left=ax(f,61,43,134,149)
    left.set(ylim=(4,0),xlim=(-1,7),yticks=[],xticks=[0,2,4,6])
    left.spines['left'].set_visible(False)
    left.tick_params(axis='x',labelsize=7.65)
    for x in [0,2,4,6]:left.axvline(x,ls='-' if x==0 else (0,(2,2)),lw=.65,color=AX if x==0 else FADE)
    left.axhspan(3.03,3.96,color=BAND,zorder=-1)
    for j,(st,lab) in enumerate([('same','Same bin'),('one','25 kb'),('other','Other'),('all','Total')]):
        txt(f,2,43+(j+.5)*149/4,lab,8.25,INK,j==3)
        for k,(cohort,col,shape) in enumerate([('RPE',TEAL,'o'),('H9',BLUE,'s')]):
            z=q[(q.study==cohort)&(q.stratum==st)].iloc[0]
            y=j+.32+.36*k
            left.plot([100*z.lo,100*z.hi],[y,y],c=col,lw=1.32)
            left.plot([100*z.delta],[y],marker=shape,ms=5.4,mec='white',mew=.5,color=col)
            txt(f,225,43+y*149/4,f'{z.delta*100:+.2f}',8.0,col,True,'right')
    txt(f,126,222,'Pair term − structure (F1 points)',8.1,GREY,align='center')
    seg(f,[(236,22),(236,227)],FADE,.7)
    t=df('library_summary','local_checks').query("kb==250 and draw==0 and metric=='flank'").set_index('model')
    labs=[('Normal','Normal input'),('Template','Template'),('Linear','Normal regression'),
          ('Off','Structure only'),('Full','Joint NB'),('MSE','Squared error'),
          ('Profiled','Pair term'),('Margins','Margin term'),('Poisson','Joint Poisson')]
    a=ax(f,329,43,156,149)
    a.set(ylim=(9,0),xlim=(45,90),yticks=[],xticks=[50,60,70,80,90])
    a.spines['left'].set_visible(False)
    a.tick_params(axis='x',labelsize=7.65)
    a.grid(axis='x',lw=.5,color=FADE,linestyle=(0,(3,2)))
    a.axhline(3,color=AX,lw=.55)
    for i,(m,lbl) in enumerate(labs):
        u=100*t.loc[m,'C'];v=100*t.loc[m,'T']
        y=i+.5;yy=43+y*149/9
        txt(f,246,yy,lbl,7.85,INK,m in ('Profiled','Linear'))
        a.plot([u,v],[y,y],lw=1.4,color='#BBC8D1')
        for x,clr,shape in [(u,BLUE,'o'),(v,RUST,'D')]:
            a.plot([x],[y],marker=shape,mec='white',mew=.55,ms=5.3,c=clr,zorder=5)
            side=x==max(u,v)
            a.text(x+(1.25 if side else -1.25),y,f'{x:.1f}',size=7.05,ha='left' if side else 'right',va='center',color=clr,
                   weight='bold' if m in ('Profiled','Linear') else 'normal')
    txt(f,397,222,'Agreement with each state (%)',8.1,GREY,align='center')
    export(f,'Figure_6')
if __name__=='__main__':fig6()
