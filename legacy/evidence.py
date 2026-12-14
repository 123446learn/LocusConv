"""Effect plots with paired intervals, component-specific errors and fixed quotas."""
from charting import *
def fig3():
    f=canvas(266)
    head(f,2,9,'A','Contribution to exact localization at 250 kb')
    txt(f,489,9,'F1 percentage points',8.25,GREY,False,'right')
    e=df('average_effects','nested').query("group_mb==10 and metric=='f1' and kb==250")
    changes=df('effects','nested').query("group_mb==10 and metric=='f1' and kb==250")
    labels=[('pair','Pair pattern',TEAL),('bin_share','Bin shares',RUST),('block_total','Block total',NAVY)]
    for j,st in enumerate(['RPE','H9']):
        xx=78+210*j
        txt(f,xx+76,26,st,9.2,INK,True,'center')
        a=ax(f,xx,35,155,81)
        ticks=[-3,0,3,6]
        a.set(xlim=(-3.35,6.35),ylim=(2.5,-.5),yticks=[],xticks=ticks)
        a.tick_params(labelsize=7.65,pad=2)
        a.spines['left'].set_visible(False);a.spines['bottom'].set_visible(False)
        for x in ticks:
            a.axvline(x,ls='-' if x==0 else (0,(2,2)),lw=.85 if x==0 else .5,c=AX if x==0 else FADE,zorder=1)
        for i,(name,label,col) in enumerate(labels):
            yy=35+(i+.5)*27
            if j==0:txt(f,2,yy,label,8.8,col,True)
            row=e[(e.study==st)&(e.added==name)].iloc[0]
            x,lo,hi=100*row[['delta','simultaneous_lo','simultaneous_hi']].values.astype(float)
            values=100*changes[(changes.study==st)&(changes.added==name)].delta.to_numpy()
            assert len(values)==4 and np.isclose(x,values.mean())
            if i==0:a.axhspan(-.45,.45,facecolor='#ECF6F4',zorder=0)
            a.plot([lo,hi],[i-.12]*2,lw=1.7,color=col)
            a.scatter([x],[i-.12],marker='o',s=35,facecolor=col,edgecolor='white',linewidth=.75,zorder=4)
            for k,r in enumerate(sorted(values)):
                low,high=i+.11,i+.31
                if k>0 and r-sorted(values)[k-1]<.085:low=i+.26;high=i+.405
                if k<3 and sorted(values)[k+1]-r<.085:low=i+.055;high=i+.19
                a.vlines(r,low,high,color=col,linewidth=1.14)
            txt(f,xx+188,yy,f'{x:+.2f}'.replace('-','−'),8.9,col,True,'right')
    seg(f,[(3,139),(489,139)],FADE,.7)
    head(f,2,154,'B','Pair vs. structure by chromosome',9.6)
    head(f,252,154,'C','Effect of adding the block total',9.6)
    p=summary('paired_chromosome')
    p=p[(p.kb==250)&(p['first']=='Profiled')&(p.second=='Off')]
    p=p.assign(k=p.chrom.str[3:].astype(int))
    xs=[];ys=[];labels=[];cols=[]
    for j,(st,base) in enumerate([('RPE',0),('H9',7)]):
        v=p[p.study==st].sort_values('k')
        xs.extend(base+np.arange(len(v)));ys.extend(v.f1.values*100)
        labels.extend(v.k.astype(str));cols.extend([TEAL if j==0 else BLUE]*len(v))
        txt(f,83+111*j,172,st,8.3,TEAL if j==0 else BLUE,True,'center')
    a=ax(f,29,183,204,52)
    a.set(xlim=(-.55,11.55),ylim=(0,7.7),yticks=[0,2,4,6],xticks=xs,xticklabels=labels)
    a.grid(axis='y',color=FADE,lw=.45);a.set_axisbelow(True)
    a.vlines(xs,0,ys,colors=cols,lw=1.55)
    a.scatter(xs,ys,s=22,fc=cols,ec='white',lw=.55,zorder=4)
    a.set_ylabel('F1 gain (pp)',size=7.75,labelpad=2)
    txt(f,131,258,'Chromosome',7.85,GREY,False,'center')
    r=df('errors','nested').set_index(['study','model'])
    effects=df('effects','nested').query("metric=='log1p_cpm_rmse' and group_mb==10 and added=='block_total'")
    for label,xx in [('Study',252),('Shares',285),('Before',325),('After',361),('Change',422)]:
        txt(f,xx,172,label,7.95,INK,True)
    a=ax(f,401,179,84,62)
    a.set(xlim=(-.145,.043),ylim=(3.5,-.5),yticks=[],xticks=[-.12,-.06,0],xticklabels=['−.12','−.06','0'])
    a.spines['left'].set_visible(False);a.spines['bottom'].set_visible(False)
    a.tick_params(labelsize=7.05,pad=1.0)
    a.axvline(0,color=AX,lw=.75)
    for i,st in enumerate(['RPE','H9']):
        for j,(first,second) in enumerate([('PairTotal','Profiled'),('Poisson','BlockShape')]):
            k=i*2+j;yy=179+15.5*(k+.5)
            e=effects[(effects.study==st)&(effects['first']==first)&(effects.second==second)].iloc[0]
            v=r.loc[(st,second),'log1p_cpm_rmse'];u=r.loc[(st,first),'log1p_cpm_rmse']
            assert abs(e.delta-u+v)<1.e-12
            c=TEAL if e.delta<0 else RUST
            if not j:txt(f,252,yy,st,8.3,INK,True)
            txt(f,285,yy,['Off','On'][j],8.0,INK)
            txt(f,325,yy,f'{v:.4f}',7.95,GREY)
            txt(f,361,yy,f'{u:.4f}',8.0,c,True)
            a.plot([e.simultaneous_lo,e.simultaneous_hi],[k,k],lw=1.55,c=c)
            a.scatter([e.delta],[k],marker='o' if not j else 'D',s=19,fc=c,ec='white',lw=.4,zorder=4)
    seg(f,[(252,210),(391,210)],FADE,.6)
    txt(f,371,258,'RMSE in ln(1 + CPM) before and after adding the total',7.7,GREY,False,'center')
    export(f,'Figure_3')
def fig5():
    f=canvas(379)
    methods=[('Linear','Normal regression'),('Off','Structure only'),('Full','Joint NB'),('Profiled','Pair pattern'),('BlockShape','Pair + shares'),('Poisson','Joint Poisson')]
    head(f,2,10,'A','Boundary recovery at a fixed budget')
    for x,color,label in [(232,NAVY,'At a normal boundary'),(345,'#8ABCE0','No normal call in that bin')]:
        rect(f,x,6.5,7,7,color)
        txt(f,x+11,10,label,8.0,GREY)
    counts=df('fixed_counts','screen').query('kb==250').set_index(['study','model'])
    for k,(st,x,cap) in enumerate([('RPE',95,900),('H9',300,1480)]):
        txt(f,x,26,st+'    '+format(cap,',')+' candidates',8.8,INK,True)
        for j,(m,label) in enumerate(methods):
            y=48+j*15.6
            if k==0:
                if j==4:rect(f,0,y-7.8,492,15.6,BAND)
                txt(f,2,y,label,8.1,INK,j in [3,4])
            row=counts.loc[(st,m)]
            assert row.proposals==cap and row.same+row.one_bin+row.other==row.hits
            a,b=int(row.same),int(row.hits-row.same)
            unit=172/600
            rect(f,x,y-5.9,a*unit,11.8,NAVY,'white',.28)
            txt(f,x+a*unit/2,y,str(a),7.7,'white',True,'center')
            rect(f,x+a*unit,y-5.9,b*unit,11.8,'#8ABCE0','white',.28)
            if b>55:
                txt(f,x+(a+b/2)*unit,y,str(b),7.7,INK,True,'center')
            else:
                seg(f,[(x+(a+b/2)*unit,y-4.8),(x+(a+b/2)*unit,y-9.5),(x+(a+b)*unit+6,y-9.5)],BLUE,.6)
                txt(f,x+(a+b)*unit+8,y-9.5,str(b),7.5,BLUE,True)
            txt(f,x+(a+b)*unit+4,y,str(int(row.hits)),7.8,GREY,True)
    seg(f,[(3,138),(489,138)],FADE,.72)
    dy=147
    head(f,2,10+dy,'B','RPE hits in both treatment libraries')
    head(f,255,10+dy,'C','H9 contact ratios by distance')
    u=df('observed','screen');u=u[u.kb==250].set_index('model')
    cols=[TEAL,'#ECB777','#A4B4C3']
    for k,(label,x) in enumerate([('Neither',3),('One',55),('Both',94)]):
        rect(f,x,41+dy,7,7,cols[k]);txt(f,x+11,44+dy,label,7.8)
    txt(f,3,28+dy,'Same-bin calls in controls C1 and C4',8.0,GREY)
    for j,(m,label) in enumerate(methods):
        row=u.loc[m]
        y=68+20*j+dy
        txt(f,2,y,label,7.95,INK,j in [3,4])
        xx=78
        for i,v in enumerate([row.t2c0,row.t2c1,row.t2c2]):
            span=v/320*143
            rect(f,xx,y-6,span,12,cols[i],'white',.35)
            if i==0 and v>55:txt(f,xx+span/2,y,str(int(v)),7.65,'white',True,'center')
            if i==0 and v<=55:
                seg(f,[(xx+span/2,y-5.8),(xx+span/2,y-10),(xx+16,y-10)],TEAL,.6)
                txt(f,xx+18,y-10,str(int(v)),7.45,TEAL,True)
            xx+=span
        txt(f,xx+4,y,str(int(row.both_t)),7.6,GREY,True)
    a=ax(f,78,174+dy,143,6)
    a.set(xlim=(0,320),yticks=[],xticks=[0,100,200,300])
    a.spines['left'].set_visible(False)
    a.tick_params(axis='x',labelsize=7.4)
    txt(f,123,204+dy,'Positions among 900 candidates',8.0,GREY,align='center')
    r=archive('adapt_rate_summary')
    r=r[(r.upper-r.lower<850)&r.budget_name.isin(['10Mb','Zero'])].copy()
    v=r[r.model=='Mixed'].sort_values('lower');ag=r[r.model=='Spatial'].sort_values('lower')
    assert len(v)==len(ag)==4
    a=ax(f,283,59+dy,199,120)
    xs=np.arange(4)
    a.set(xlim=(-.23,3.25),ylim=(.1,1.12),yticks=[.2,.4,.6,.8,1],xticks=xs,xticklabels=['50–150','175–300','325–450','475–950'])
    a.tick_params(axis='x',labelsize=7.5)
    a.grid(axis='y',color=FADE,lw=.5);a.set_axisbelow(True)
    a.axhline(1,lw=.75,ls=(0,(3,3)),color=GREY)
    for d,c,marker,s,lab in [(v.T_N,INK,'o',.9,'Measured'),(v.P_N,RUST,'^',1.25,'RPE network'),(ag.P_N,TEAL,'s',1.2,'Adapted')]:
        if marker=='o':
            a.plot(xs,d,lw=1.18,c=c,marker='o',mec=c,mfc='white',mew=.93,ms=8.3,zorder=3)
        else:
            a.plot(xs,d,lw=s,ls=(0,(4,2)) if marker=='s' else '-',c=c,marker=marker,mec='white',mew=.56,ms=4.7 if marker=='s' else 5.5,zorder=4)
    for x,col,mark,lab in [(256,INK,'o','Measured'),(323,RUST,'^','RPE network'),(401,TEAL,'s','10 Mb with source')]:
        seg(f,[(x,29+dy),(x+12,29+dy)],col,1,ls=(0,(4,2)) if mark=='s' else '-')
        if mark=='o':
            f.bg.plot(x+6,29+dy,color=col,marker=mark,ms=8.3,mfc='white',mec=col,mew=.93,zorder=3)
        else:
            f.bg.plot(x+6,29+dy,color=col,marker=mark,ms=4.7 if mark=='s' else 5.5,mec='white',mew=.56,zorder=3)
        txt(f,x+15,29+dy,lab,7.65,col,True)
    txt(f,256,44+dy,'Mean contact after depletion / normal mean',8.0,GREY)
    txt(f,385,204+dy,'Genomic separation (kb)',8.0,GREY,align='center')
    export(f,'Figure_5')
if __name__=='__main__':fig3();fig5()
