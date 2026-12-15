"""Whole-chromosome readouts and the same fixed windows as Figure 5."""
from pathlib import Path
import os,sys
sys.path.insert(0,os.environ.get('LOCUS_LEGACY',str(Path(__file__).resolve().parent)))
from charting import *
O=Path(__file__).resolve().parent
c=pd.read_csv(O/'cnn_seed.csv');d=pd.read_csv(O/'depth_draws.csv')
f=canvas(296);entries=['Off','Profiled','BlockShape'];names=['Structure only','Pairs','Pairs + shares']
txt(f,1,9,'A',10,INK,True);txt(f,16,9,'Two-scale CNN',9,INK,True)
txt(f,491,9,'Prediction above measurement    ·    25 kb bins',8,GREY,False,'right')
for j,s in enumerate(names):
 txt(f,118+134*j,26,s,8.6,INK,True,'center')
for k,(st,i,n,tag,lab) in enumerate([('RPE',110,2183,'chr1','2.75–4.75'),('H9',10,2220,'chr3','0.25–2.25')]):
 with np.load(O/'cnn'/f'{st}_panel.npz')as z: data=dict(z)
 high=float(np.quantile(np.log1p(data['N']),.98));assert len(data['N'])==n
 data.update(lo=i,sel=np.ones(n,bool),high=high)
 y=33+k*70
 for j,m in enumerate(entries):
  a=ax(f,54+j*134,y,128,65)
  diamond(a,data,m)
 txt(f,2,y+18,st,9,NAVY,True)
 txt(f,2,y+31,tag,7.8,GREY)
 txt(f,2,y+43,lab,7.2,GREY)
 txt(f,2,y+53,'Mb',7.2,GREY)
 cb=ax(f,460,y+8,5,49);cb.imshow(np.linspace(1,0,256)[:,None],aspect='auto',cmap=HEAT,interpolation='nearest');cb.axis('off')
 txt(f,469,y+9,f'{high:.2f}',7.4,GREY)
 txt(f,469,y+57,'0',7.4,GREY)
txt(f,490,26,'ln(1 + CPM)',7.4,GREY,False,'right')
seg(f,[(2,176),(490,176)],FADE,.6)
txt(f,1,189,'B',10,INK,True);txt(f,16,189,'Adding pairs to structural training',9,INK,True)
txt(f,490,189,'Exact F1 gain (percentage points)',8,GREY,False,'right')
q=ax(f,155,201,323,73);q.set_xlim(-.22,6.35);q.set_ylim(-.55,2.55)
q.set_xticks(np.arange(7));q.set_yticks([]);q.spines[['left','bottom']].set_visible(False)
q.grid(axis='x',color=FADE,lw=.62,zorder=0);q.axvline(0,color=AX,lw=.8)
q.tick_params(axis='x',length=0,pad=3)
for j,(st,color,lab) in enumerate([('RPE',BLUE,'Two-scale CNN, RPE'),('H9',TEAL,'Two-scale CNN, H9'),('thinned',RUST,'LocusConv, thinned RPE')]):
 if j!=2:u=c.query('kb == 250 and study == @st').pairs_pp.to_numpy()
 else:u=d.query('kb == 250 and draw>0').pairs_pp.to_numpy()
 y=2-j
 txt(f,2,214+23.55*j,lab,8,INK,False)
 txt(f,145,214+23.55*j,f'{len(u)} '+('seeds'if j<2 else 'draws'),7.6,GREY,False,'right')
 q.plot([u.min(),u.max()],[y,y],lw=.85,color=color,zorder=2)
 u=np.sort(u)
 delta=np.zeros(len(u));prev=[]
 for ii,xx in enumerate(u):
  for dy in (0,-.205,.205,-.35,.35):
   if abs(xx-u.mean())<.145 and abs(dy)<.205:continue
   if all(abs(xx-px)>.098 or abs(dy-py)>.16 for px,py in prev):break
  delta[ii]=dy;prev.append((xx,dy))
 q.scatter(u,y+delta,s=14,c='white',edgecolors=color,lw=.7,zorder=3)
 q.scatter([u.mean()],[y],marker='D',c=color,s=36,edgecolor='white',lw=.7,zorder=4)
 q.text(u.mean() if j<2 else 4.0,y+(.41 if j<2 else 0),f'+{u.mean():.2f}',ha='center',va='center',color=color,weight='bold',size=7.8)
f.bg.scatter([6],[288],s=23,marker='D',color=NAVY)
txt(f,15,288,'Mean gain',7.6,GREY)
f.bg.scatter([75],[288],s=14,facecolors='white',edgecolors=GREY,lw=.7)
txt(f,84,288,'Seed or draw',7.6,GREY)
f.savefig(O/'Figure_S4.pdf',dpi=600)
f.savefig(O/'Figure_S4.png',dpi=600)
f.savefig(O/'view.png',dpi=160)
