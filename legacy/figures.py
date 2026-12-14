"""Illustrations constructed from the equations, measured contacts and frozen model outputs."""
from charting import *
from metrics import calls
def fig1():
    f=canvas(255)
    head(f,2,10,'A','Boundaries after NIPBL depletion')
    head(f,251,10,'B','Distance to a normal boundary')
    z=regional('RPE')
    a=ax(f,34,40,196,54)
    for name,col,lw in [('N',GREY,1.05),('Y',TEAL,1.5)]:
        key(f,34 if name=='N' else 123,26,col,('Normal' if name=='N' else 'Depleted'))
        y=z[name+'_10'];ids=calls(y,z['valid_10'])
        a.plot(z['pos'],y[z['sl']],color=col,lw=lw)
        ids=np.array([i for i in sorted(ids) if z['lo']<=i<z['hi']],dtype=int)
        a.scatter((ids+.5)*.025,y[ids]-.105,marker='^',fc=col,ec='white',lw=.25,s=17,zorder=8)
    a.set(xlim=z['limits'],ylim=(-1.22,.67),yticks=[-1,-.5,0,.5],xticks=np.arange(2.75,4.76,.5))
    a.set_ylabel('Insulation',labelpad=1)
    a.grid(axis='y',color=FADE,lw=.4,zorder=-2)
    txt(f,133,116,'RPE chr1 (Mb)',8,GREY,align='center')
    comps=df('components','positions')
    cols=[TEAL,BLUE,'#DFE6EC']
    for xx,col,s in zip([253,315,382],cols,['Same bin','25 kb','≥50 kb or absent']):
        rect(f,xx,23,7,7,col);txt(f,xx+10,26.5,s,7.7)
    for i,st in enumerate(['RPE','H9']):
        q=comps.query("study==@st and kb==250 and model=='Full'").sort_values('group')
        y=41+32*i
        txt(f,253,y+8,st,8.4,INK,True)
        left=281
        for j,n in enumerate(q.ref.values):
            length=207*n/q.ref.sum()
            rect(f,left,y,length,16.5,cols[j],'white',.5)
            txt(f,left+length/2,y+8.4,str(int(n)),8.2,'white' if j<2 else INK,True,'center')
            left+=length
        pct=100*q.ref.values[:2].sum()/q.ref.sum()
        txt(f,281,y+23.3,f'{pct:.1f}% within one bin',7.85,GREY)
    txt(f,370,116,'Reference positions at the 250 kb half-window',7.6,GREY,align='center')
    seg(f,[(3,130),(489,130)],FADE,.75)
    head(f,2,145,'C','A change at six contacts')
    head(f,251,145,'D','Information in two profiles')
    grid=np.array([[-1,1,0],[1,0,-1],[0,-1,1]])
    for r in range(3):
        for j in range(3):
            x=28+21*j;y=172+21*r;s=grid[r,j]
            rect(f,x,y,20,20,{1:TEAL,-1:RUST,0:BAND}[s])
            txt(f,x+10,y+10,{-1:'−ε',0:'0',1:'+ε'}[s],9,'white' if s else AX,True,'center')
        txt(f,22,182+21*r,['i','i + 1','i + 2'][r],7.3,GREY,align='right')
        txt(f,38+21*r,164,['j','j + 1','j + 2'][r],7.3,GREY,align='center')
    txt(f,59,246,'j = i + 5',7.7,GREY,align='center')
    txt(f,106,171,'Unchanged quantities',8.3,INK,True)
    for k,s in enumerate(['Each endpoint total','Each distance total','Both insulation profiles','Adjacent slopes']):
        txt(f,106,187+14*k,s,8.1,GREY)
    txt(f,253,165,'2,960 log rates in a complete block',8.4,INK,True)
    xx=253
    for col,v in zip([PURPLE,AMBER,BLUE],[100,138,2722]):
        ww=234*v/2960;rect(f,xx,176,ww,12,col,'white',.45);xx+=ww
    for k,(col,name,n) in enumerate([(PURPLE,'Endpoint scaling','100'),(AMBER,'Profile contrasts','≤138'),(BLUE,'Other pair directions','≥2,722')]):
        yy=201+18*k;rect(f,253,yy-3.6,7,7,col);txt(f,265,yy,name,8.2)
        txt(f,486,yy,n,8.6,col,True,'right')
    export(f,'Figure_1')
def maps(methods,file,top=True,tag='AB',sample=None,scale='ln(1 + CPM)',fmt='%.2f'):
    f=canvas(326)
    for j,study in enumerate(['RPE','H9']):
        z=regional(study,all_models=True) if sample is None else sample(study)
        y=8+161*j
        if j:seg(f,[(3,y-9),(489,y-9)],FADE,.7)
        head(f,2,y,tag[j],study+'  '+z['c']+'    '+f"{z['limits'][0]:.2f}–{z['limits'][1]:.2f} Mb",9.6)
        key(f,259,y,TEAL,'Prediction')
        key(f,335,y,INK,'Measured')
        txt(f,463,y,scale,7.3,GREY,False,'center')
        lo,hi=z['limits']
        vs=['Y']+list(methods)
        curves=np.array([z[m+'_10'][z['sl']] for m in vs])
        ylow,yhigh=np.nanmin(curves),np.nanmax(curves)
        pad=.1*(yhigh-ylow)
        l0=np.floor((ylow-pad)*10)/10;h0=np.ceil((yhigh+pad)*10)/10
        ticks=[lo,(lo+hi)/2,hi]
        for k,(name,label) in enumerate(methods.items()):
            x=31+k*135
            txt(f,x+60,y+17,label,8.45,INK,True,'center')
            b=ax(f,x,y+25,120,61);diamond(b,z,name)
            a=ax(f,x,y+94,120,32)
            a.axhline(0,lw=.42,color=AX,zorder=0,ls='--')
            a.plot(z['pos'],z['Y_10'][z['sl']],lw=.92,color=INK,zorder=2)
            a.plot(z['pos'],z[name+'_10'][z['sl']],lw=1.12,color=TEAL,zorder=3)
            a.set(xlim=z['limits'],ylim=(l0,h0),yticks=([l0,0,h0] if l0<-.24 and h0>.24 else [l0,h0]),
                  xticks=ticks,xticklabels=[f'{v:.2f}' for v in ticks])
            a.tick_params(labelsize=7.1,pad=2,width=.4)
            a.get_xticklabels()[0].set_ha('left');a.get_xticklabels()[-1].set_ha('right')
            if k:a.tick_params(labelleft=False)
        txt(f,12,y+46,'Pred.',7.2,TEAL,True,'center')
        txt(f,12,y+64,'Meas.',7.2,INK,True,'center')
        b=ax(f,446,y+28,6,53)
        cm=mpl.cm.ScalarMappable(norm=mc.Normalize(0,z['high']),cmap=HEAT)
        cb=f.colorbar(cm,cax=b,extend='max',ticks=np.linspace(0,z['high'],3),format=fmt)
        cb.solids.set_rasterized(False)
        cb.ax.tick_params(labelsize=7.2,width=.4,pad=3)
        txt(f,446,y+98,'250 kb',7.35,INK)
        txt(f,446,y+109,'insulation',7.35,INK)
        txt(f,446,y+135,'Mb',7.4,GREY)
    export(f,file,top)
def display_rows():
    from nested_maps import combined
    methods={'Linear':'Normal regression','Off':'Structure only','Profiled':'Pair pattern','BlockShape':'Pair + shares'}
    for study in ['RPE','H9']:
        z=combined(study)
        nc=sorted(i for i in calls(z['N_10'],z['valid_10']) if z['lo']<=i<z['hi'])
        anchor=int(nc[0])
        assert anchor-4>=z['lo'] and anchor+4<z['hi']
        records=[]
        for m in ['Y','N',*methods]:
            data=z[m+'_10']
            found=sorted(i for i in calls(data,z['valid_10']) if abs(i-anchor)<=4)
            assert len(found)==1
            for k in range(-4,5):
                i=anchor+k
                assert np.isfinite(data[i])
                records.append(dict(study=study,chrom=z['c'],model=m,anchor_bin=anchor,anchor_bp=anchor*25000+12500,
                    bin25=i,center_bp=i*25000+12500,offset_kb=k*25,insulation=data[i],called=int(i in found)))
        yield z,methods,pd.DataFrame(records)
def fig4():
    f=canvas(368)
    tables=[]
    for j,(z,methods,data) in enumerate(display_rows()):
        tables.append(data)
        st=z['study'];anchor=int(data.iloc[0].anchor_bin)
        center=(anchor+.5)*.025
        y=10+184*j
        if j:seg(f,[(3,y-10),(489,y-10)],FADE,.7)
        head(f,2,y,'AB'[j],st+'  '+z['c']+'    '+f"{z['limits'][0]:.2f}–{z['limits'][1]:.2f} Mb",9.45)
        key(f,253,y,TEAL,'Prediction')
        key(f,325,y,INK,'Measured')
        txt(f,462,y,'ln(1 + CPM)',7.8,GREY,False,'center')
        lo,hi=z['limits']
        for k,(name,label) in enumerate(methods.items()):
            x=31+k*101;w=88
            txt(f,x+w/2,y+18,label,8.15,INK,True,'center')
            b=ax(f,x,y+27,w,49)
            diamond(b,z,name)
            middle=x+(center-lo)*w/(hi-lo)
            half=w*.1125/(hi-lo)
            seg(f,[(middle-half,y+70),(middle-half,y+74),(middle+half,y+74),(middle+half,y+70)],AMBER,1.12)
            a=ax(f,x,y+101,w,46)
            a.axhline(0,lw=.45,color=AX,zorder=0,ls='--')
            a.axvspan(-12.5,12.5,facecolor='#FAEED9',zorder=0)
            for m,col,marker in [('Y',INK,'o'),(name,TEAL,'^')]:
                d=data[data.model==m];p=d[d.called==1]
                a.plot(d.offset_kb,d.insulation,lw=1.07,color=col,zorder=2)
                a.scatter(p.offset_kb,p.insulation,marker=marker,s=47 if m=='Y' else 28,fc=col,ec='white',lw=.5,zorder=4)
            lim=(-.9,.5) if st=='RPE' else (-.3,.7)
            a.set(xlim=(-100,100),ylim=lim,yticks=[lim[0],0,lim[1]],xticks=[-100,0,100],xticklabels=['−100','0','+100'])
            a.tick_params(labelsize=7.25,pad=2,width=.4)
            a.get_xticklabels()[0].set_ha('left');a.get_xticklabels()[-1].set_ha('right')
            if k:a.tick_params(labelleft=False)
        txt(f,12,y+43,'Pred.',7.3,TEAL,True,'center')
        txt(f,12,y+61,'Meas.',7.3,INK,True,'center')
        b=ax(f,444,y+30,6,43)
        cm=mpl.cm.ScalarMappable(norm=mc.Normalize(0,z['high']),cmap=HEAT)
        cb=f.colorbar(cm,cax=b,extend='max',ticks=np.linspace(0,z['high'],3),format='%.2f')
        cb.solids.set_rasterized(False)
        cb.ax.tick_params(labelsize=7.4,width=.4,pad=3)
        txt(f,31,y+89,'Insulation at 250 kb near the first normal boundary',8.1,INK,True)
        rect(f,232,y+85.5,7,7,'#FAEED9',AMBER,.55)
        txt(f,244,y+89,f'Normal bin at {center:.4f} Mb',7.95,GREY)
        for i,(mark,lab,color) in enumerate([('^','Pred.',TEAL),('o','Meas.',INK)]):
            xy=y+116+13*i
            f.bg.scatter([446],[xy],marker=mark,s=24,c=color)
            txt(f,453,xy,lab,7.5,color,True)
        txt(f,226,y+168,'Offset from the normal boundary (kb)',8.15,GREY,align='center')
    out=pd.concat(tables,ignore_index=True)
    saved=pd.read_csv(LOCAL/'positions/figure4_calls.csv')
    pd.testing.assert_frame_equal(saved,out,rtol=1.e-12,atol=1.e-12)
    export(f,'Figure_4')
def supplementary_maps():
    for i,m in enumerate([{'Profiled':'Pair term','Margins':'Margin term','Poisson':'Joint Poisson'},
        {'Normal':'Normal','Template':'Distance template','MSE':'Squared error'},
        {'End':'Endpoint gradient','Pair':'NB complement','Full':'Joint NB'},
        {'EndNorm':'Scaled endpoint','PairNorm':'Scaled NB complement','Off':'Structure only'},
        {'RandEnd':'Shuffled endpoint','RandPair':'Shuffled NB complement','Full':'Joint NB'},
        {'Window':'Profile space','Hidden':'Residual pair space','Pair':'NB complement'},
        {'WindowNorm':'Scaled profile','HiddenNorm':'Scaled residual','Pair':'NB complement'},
        {'ShamWindow':'Shuffled profile','ShamHidden':'Shuffled residual','Pair':'NB complement'},
        {'RepeatOff':'Refit, structure','RepeatFull':'Refit, joint','Recombined':'Recombined Poisson'}]):
        maps(m,f'Figure_S{i+1}',False)
if __name__=='__main__':
    for name in sys.argv[1:]:globals()[name]()
