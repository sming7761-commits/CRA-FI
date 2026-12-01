"""CRA-FI mathematical architecture, 180 x 116 mm, editable vector output.

Two visual cores: complete-rank-atom refinement and shared-history evidence.
Geometry is an exact deterministic two-score example; signal/feature glyphs
are explicitly schematic. No experimental results are generated or altered.
"""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle, Rectangle, FancyArrowPatch
from matplotlib.colors import to_rgb

OUT=Path(__file__).resolve().parent/'figures';OUT.mkdir(exist_ok=True)
BLUE,TEAL,PURPLE,ORANGE,RED,GRAY='#4F81BD','#60A89D','#A18BC3','#E5AD63','#D98282','#CDD5DF'
INK,MUTED='#243D54','#667582'
def pale(c,a=.90):return tuple(a+(1-a)*v for v in to_rgb(c))
plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Arial','DejaVu Sans'],'font.size':7.6,'mathtext.fontset':'dejavusans',
                     'pdf.fonttype':42,'svg.fonttype':'none','savefig.facecolor':'white'})
fig=plt.figure(figsize=(180/25.4,116/25.4));a=fig.add_axes([0,0,1,1]);a.set(xlim=(0,180),ylim=(0,116));a.axis('off')
def t(x,y,s,fs=7.6,c=INK,ha='left',va='top',weight='normal',**kw):
 return a.text(x,y,s,fontsize=fs,color=c,ha=ha,va=va,fontweight=weight,linespacing=1.18,**kw)
def ln(xs,ys,c=INK,lw=.7,**kw):a.plot(xs,ys,color=c,lw=lw,**kw)
def ar(x,y,X,Y,c=INK,lw=.7,style='-|>',ms=6,**kw):
 a.add_patch(FancyArrowPatch((x,y),(X,Y),arrowstyle=style,mutation_scale=ms,lw=lw,color=c,shrinkA=0,shrinkB=0,**kw))
def region(x,y,w,h,col,label):
 a.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.1,rounding_size=1.3',facecolor=pale(col,.94),edgecolor=pale(col,.35),lw=.65,linestyle=(0,(3,2))))
 t(x+2,y+h-2,label,8.2,weight='bold')
def node(x,y,label,col=BLUE,r=2.1,fs=7.6):
 a.add_patch(Circle((x,y),r,facecolor=pale(col,.75),edgecolor=col,lw=.8));t(x,y,label,fs,c=INK,ha='center',va='center')
def squares(x,y,n=4,col=BLUE,w=1.45):
 for k in range(n):a.add_patch(Rectangle((x+k*(w+.55),y),w,w,facecolor=pale(col,.3 if k%2 else .6),edgecolor=col,lw=.35))
def atomline(xs,y,cols,roots):
 for i,(l,r) in enumerate(zip(xs[:-1],xs[1:])):
  ln([l+.65,r-.65],[y,y],cols[i%len(cols)],3.1,solid_capstyle='butt')
 for k,x in enumerate(xs):
  col=ORANGE if any(abs(x-q)<1e-8 for q in roots) else INK
  a.scatter([x],[y],s=12,facecolors='white',edgecolors=col,lw=.8,zorder=5)
  a.scatter([x],[y],s=3.5,color=col,zorder=6)

# a: One healthy reference and one prespecified online input, shared by all hypotheses.
region(1,6,32,105,BLUE,'a  Signals & models')
t(3,102,r'$E_{1:N}$',8.2,c=BLUE);t(15,102,'healthy reference',6.7,c=MUTED)
xx=np.linspace(4,29,18);yy=94+np.array([0,.4,-.8,1.3,.6,-.2,.8,-1.1,.2,.5,-.6,.9,.2,-.5,.5,-.3,.7,.1])
a.scatter(xx,yy,s=4.5,color=BLUE)
t(3,89,r'$Z_t=Y_t-f_0(U_t,\mathrm{past})$',6.8)
xx=np.linspace(4,29,60);ln(xx,81+1.3*np.sin(np.linspace(0,10,60))+.4*np.cos(np.linspace(0,33,60)),BLUE,.85)
t(3,77,'Prespecified two-level input',6.7,c=MUTED)
u=np.resize([0,1],12);a.step(np.linspace(5,28,12),69+2*u,where='post',color=TEAL,lw=1.0)
t(3,66,r'$q_t:\ -1, +1, -1, +1,\ldots$',6.7,c=TEAL)
for y,j,col,op,formula in [(55,'H',BLUE,'0',r'$r_H=Z_t$'),(38,'B',PURPLE,r'$-b$',r'$r_B=Z_t-b$'),(21,'G',RED,r'$+\gamma U$',r'$r_G=Z_t+\gamma U_t$')]:
 node(5.3,y,j,col,r=2.2)
 ar(8,y,16,y,col)
 node(19,y,op,col,r=2.7,fs=6.7)
 ar(22,y,26,y,col)
 t(29,y,rf'$r_{j}$',6.3,c=col,ha='center',va='center')
 t(4,y-5,formula,7.0,c=col)
# Only two inputs enter the complete-atom calculation: scores and corrected residuals.
ar(33,95,40,95,BLUE);ar(33,80,40,80,INK)

# b: Exact bias geometry; root events, open cells, singletons and inherited full state.
region(40,42,66,69,BLUE,'b  Complete rank atoms')
t(43,102,r'$r_t(b)=Z_t-b,\quad b=Z_t-E_i$',7.2)
lo,hi=-2.,-.15;E=np.array([-.4,.4]);Z1,Z2=-.2,-.8
roots1=[x for x in Z1-E if lo<x<hi];roots2=[x for x in Z2-E if lo<x<hi]
assert np.allclose(roots1,[-.6]) and np.allclose(sorted(roots2),[-1.2,-.4])
def bx(b):return 48+(b-lo)/(hi-lo)*53
old=sorted([lo,hi,*roots1]);new=sorted([lo,hi,*roots1,*roots2])
t(42,90,r'$t=1$',6.7,c=MUTED)
atomline([bx(b) for b in old],87,[BLUE,PURPLE],[bx(b) for b in roots1])
t(bx(-.6),84,r'$-0.6$',6.6,ha='center')
squares(63,78,col=BLUE);squares(93,78,col=PURPLE)
t(55,80,r'$\xi_1$',7,c=BLUE);t(87,80,r'$\xi_1^{\prime}$',7,c=PURPLE)
# Representative links go to the two open child cells of each old open cell.
for x in (59,79):ar(67,77,x,71,BLUE,.6)
for x in (91,98):ar(97,77,x,71,PURPLE,.6)
t(42,70,r'$t=2$',6.7,c=MUTED)
atomline([bx(b) for b in new],68,[TEAL,BLUE,PURPLE,RED],[bx(b) for b in roots2])
for b in (-1.2,-.6,-.4):t(bx(b),65,str(b),6.4,ha='center')
for x,col in [(55,BLUE),(75,BLUE),(87,PURPLE),(97,PURPLE)]:squares(x,59,n=3,col=col,w=1.05)
# Enlarged local split, showing a point atom plus two open children.
a.add_patch(FancyBboxPatch((45,45),31,11,boxstyle='round,pad=.1,rounding_size=.7',facecolor='white',edgecolor=GRAY,lw=.6))
t(46,55,'Local split',6.4,c=MUTED)
ln([60,73],[53,53],BLUE,2);ar(66,51.5,66,49.7,ORANGE,.6,ms=4)
atomline([60,66,73],47.7,[BLUE,TEAL],[66])
ln([bx(-1.2),bx(-1.2)],[66,57],ORANGE,.6,ls=(0,(2,2)))
t(79,54,'Full state',6.7,c=MUTED);squares(81,48,n=3,col=BLUE);ar(88,49,93,49,GRAY,.6,ms=4);squares(96,48,n=3,col=BLUE)

ln([106,108.5,108.5],[83,83,98],INK,.7);ar(108.5,98,111,98,INK)

# c: Raw history is shared; the contrast never receives an independent reference.
region(111,42,68,69,TEAL,'c  Shared-history input-aware evidence')
rank=[1,3,2,3,1,2];N=2
for k,R in enumerate(rank):
 x=119+6*k;a.add_patch(Rectangle((x,96),4.6,4.5,facecolor=pale(BLUE,.75),edgecolor=BLUE,lw=.5));t(x+2.3,98.2,str(R),7.2,ha='center',va='center')
t(157,98,r'$\cdots$',8)
t(114,103,r'$R_{1:t}$',7.4,c=BLUE)
ar(140,95,140,91.5,BLUE)
t(114,90.5,r'$h_t=(R_t-1)/N-1/2$',7.4)
t(114,84,r'$\mu_{t-1}=\frac{\sum_{s<t}h_s}{N+t}$',7.6)
ar(135,81,142.5,77,GRAY,.65)
node(145,77,r'$-$',TEAL,r=2.3,fs=9)
ar(145,88,145,79.4,BLUE,.6)
t(150,78,r'$z_t=h_t-\mu_{t-1}$',7.3)
ln([124,145],[73,73],TEAL,.75);ln([145,165],[73,73],PURPLE,.75)
ar(145,74.5,145,73,GRAY,.6,ms=4)
ar(124,73,124,69,TEAL);ar(165,73,165,69,PURPLE)
t(124,68,'Location',7,c=TEAL,ha='center');t(165,68,'Input contrast',7,c=PURPLE,ha='center')
# Deterministic rank-feature glyphs, normalized only for drawing; no wealth trace.
h=np.array(rank)/N-1/N-.5
mu=np.array([sum(h[:i])/(N+i+1) for i in range(len(h))]);z=h-mu;q=np.resize([-1,1],len(z))
for center,values,col,label in [(124,z,TEAL,r'$z_t$'),(165,q*z,PURPLE,r'$q_tz_t$')]:
 xx=center+np.linspace(-7,7,len(values));ln([center-8,center+8],[60,60],GRAY,.5)
 for x,v in zip(xx,values):ln([x,x],[60,60+2.2*v],col,.7)
 a.scatter(xx,60+2.2*values,s=4,color=col)
 t(center,57.5,label,7.8,ha='center',c=col)
 ar(center,53.5,center,51.5,col,.6)
 t(center,50.5,r'$M_t^L$' if center==124 else r'$M_t^C$',8.8,ha='center',c=col)
# Mixing stays inside the module; each channel has an explicit fixed half weight.
node(136,46.3,'0.5',TEAL,r=2.3,fs=6.5);node(156,46.3,'0.5',PURPLE,r=2.3,fs=6.5)
ar(128,48.5,133.5,46.3,TEAL,.65);ar(161.5,48.5,158.5,46.3,PURPLE,.65)
node(146,46.3,'+',ORANGE,r=2.1,fs=8)
ar(138.4,46.3,143.6,46.3,TEAL,.65);ar(153.6,46.3,148.4,46.3,PURPLE,.65)
t(148,44.5,r'$W_t$',7.8)
# W feeds historical exclusion; this routed connector avoids the two core panels.
ln([146,146,99],[44.1,38.8,38.8],INK,.75);ar(99,38.8,99,35,INK,.75)

# d: Generic nested sets illustrate irreversible pruning, not measured intervals.
region(40,2,73,33,ORANGE,'d  Historical exclusion')
for row,(y,segs) in enumerate([(24,[(0,1)]),(17,[(.10,.52),(.65,.9)]),(10,[(.18,.46)])]):
 t(42,y+1.6,rf'$t_{row}$',6.5,c=MUTED)
 ln([49,103],[y,y],GRAY,3.2)
 for l,r in segs:ln([49+54*l,49+54*r],[y,y],TEAL if row!=1 else BLUE,3.2,solid_capstyle='butt')
 if row: t(106,y,'×',8,c=RED,ha='center',va='center')
t(49,5.4,r'$C_{j,t}=\{\theta:\max_{s\leq t}W_{j,s}(\theta)<1/\alpha\}$',6.7)
t(97,30.5,'prune',6.6,c=MUTED)
# Only surviving histories are refined at the following step.
ln([40,36,36],[17,17,50],MUTED,.7,ls=(0,(3,2)));ar(36,50,40,50,MUTED,.7)
t(35.2,31,'next t',6.2,c=MUTED,rotation=90,ha='right',va='center')
ar(113,19,119,19,INK,.8)

# e: Four different kinds of class-set output, with no forced classification.
region(119,2,60,33,PURPLE,'e  Set-valued diagnosis')
for x,y,formula,label,col in [(122,25,r'$\{H\}$','Healthy',TEAL),(151,25,r'$\{B\}$ / $\{G\}$','Unique fault',PURPLE),(122,12,r'$\{H,B\}$','Ambiguous',ORANGE),(151,12,r'$\varnothing$','Incompatible',RED)]:
 a.add_patch(FancyBboxPatch((x-1,y-7),25,10,boxstyle='round,pad=.1,rounding_size=1',facecolor='white',edgecolor=pale(col,.2),lw=.6))
 t(x+1,y+1,formula,7.6,c=col);t(x+1,y-3.5,label,6.6,c=MUTED)

fig.savefig(OUT/'Figure1.pdf',bbox_inches=None)
fig.savefig(OUT/'Figure1.svg',bbox_inches=None)
fig.savefig(OUT/'Figure1.png',dpi=600,bbox_inches=None)
plt.close(fig)
print('Figure1: 180 x 116 mm, mathematical architecture, editable PDF/SVG and 600 dpi PNG.')
