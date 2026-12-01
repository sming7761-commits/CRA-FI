"""Five figures from frozen CSV/trace sources; separate editable vector panels."""
import sys,csv,json,math
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle,FancyBboxPatch,FancyArrowPatch,Patch
from matplotlib.collections import PolyCollection
from matplotlib.lines import Line2D
sys.path.insert(0,str(Path(__file__).resolve().parent))
from nature_style import panel,apply_style,landed_report

ROOT=Path(__file__).resolve().parent;OUT=ROOT/'figures';PAN=OUT/'panels'
PAN.mkdir(parents=True,exist_ok=True)
METHODS=['CRA_InputAware','Grid9_InputAware','Grid65_InputAware','Plugin_InputAware','Gaussian_GLR_set']
SHORT=['CRA-FI','Grid9','Grid65','Plug-in','GLR']
COL=dict(zip(METHODS,['#176B87','#D18A24','#8371B5','#C15D55','#444A50']))
OUTCOME={'correct':'#167D7F','wrong':'#C3564D','ambiguous':'#D7DFE2','empty':'#343A40'}
ASSEMBLY={}

def records(name):
    with (ROOT/'results'/name).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
ROWS=records('final_comparison.csv');SUMMARY=records('final_summary.csv')
for r in ROWS:
    for k in ('N','constant','rep','time','correct','wrong','ambiguous','empty','true_excluded'):r[k]=int(r[k])
    for k in ('amplitude','seconds'):r[k]=float(r[k])

def select(method,law,truth,amp,group='main'):
    return [r for r in ROWS if r['method']==method and r['noise']==law and r['truth']==truth and r['amplitude']==amp and r['group']==group]

def wilson(k,n):
    z=1.959964;p=k/n;d=1+z*z/n
    return ((p+z*z/(2*n)-z*math.sqrt(p*(1-p)/n+z*z/(4*n*n)))/d,
            (p+z*z/(2*n)+z*math.sqrt(p*(1-p)/n+z*z/(4*n*n)))/d)

def begin(name,w=86,h=67,letter='',label=''):
    spec=panel(placed_mm=w,height_mm=h,body_pt=9.)
    apply_style(spec)
    plt.rcParams.update({'savefig.bbox':None,'font.family':'sans-serif','font.sans-serif':['Arial','DejaVu Sans'],'pdf.fonttype':42,'svg.fonttype':'none'})
    fig,ax=plt.subplots(figsize=spec.figsize)
    fig.subplots_adjust(left=.20 if w<100 else .09,right=.97,bottom=.22,top=.85)
    for side in ('top','right'):ax.spines[side].set_visible(False)
    if letter:fig.text(.025,.95,letter,fontweight='bold',fontsize=10.5,va='top')
    if label:fig.text(.09 if w<100 else .055,.95,label,fontsize=9.,va='top')
    return fig,ax,spec

def save(name,fig,spec):
    _,bad=landed_report(fig,spec,verbose=False)
    if bad:raise ValueError(f'Out-of-range figure typography: {name}')
    for ext in ('pdf','svg','png'):fig.savefig(PAN/f'{name}.{ext}',dpi=240,bbox_inches=None)
    plt.close(fig)

def architecture():
    import runpy
    runpy.run_path(str(ROOT/'draw_figure1.py'),run_name='__main__')

def identifiability():
    f,a,p=begin('f2a',letter='a',label='Noiseless residual responses')
    x=np.linspace(.8,2.2,80)
    a.plot(x,np.full_like(x,-.7),color='#176B87',lw=1.5,label=r'Bias $b=-0.7$')
    a.plot(x,-.7*x,color='#8371B5',ls='--',lw=1.5,label=r'Gain loss $\gamma=0.7$')
    a.scatter([1,2],[-.7,-.7],color='#176B87',s=22)
    a.scatter([1,2],[-.7,-1.4],color='#8371B5',marker='s',s=18)
    a.axvline(1,color='#B8C3CA',lw=.7);a.set(xlabel='Input level',ylabel='Residual shift',xticks=[1,2],ylim=(-1.65,-.4))
    a.text(1.03,-.58,'Same shift at input 1',fontsize=8)
    a.legend(frameon=False,fontsize=7.8,loc='lower left');save('f2a',f,p)
    f,a,p=begin('f2b',letter='b',label='Matched input comparison (n = 64)')
    for j,(truth,amp,color) in enumerate([('B',-.7,'#176B87'),('G',.7,'#8371B5')]):
        vals=[];los=[];his=[]
        for const in (1,0):
            rr=[r for r in ROWS if r['method']=='CRA_InputAware' and r['noise']=='gaussian' and r['N']==128 and r['constant']==const and r['truth']==truth and r['amplitude']==amp and r['rep']<64]
            k=sum(r['correct'] for r in rr);lo,hi=wilson(k,len(rr));vals.append(100*k/len(rr));los.append(100*lo);his.append(100*hi)
        xx=np.array([0,1])+(j-.5)*.045
        a.errorbar(xx,vals,yerr=[np.array(vals)-los,np.array(his)-vals],color=color,marker='o' if j==0 else 's',capsize=2,lw=1.1,label='Bias' if truth=='B' else 'Gain loss')
    a.set(xticks=[0,1],xticklabels=['Constant','Alternating'],ylabel='Correct unique isolation (%)',ylim=(-5,110),xlim=(-.25,1.25))
    a.legend(frameon=False,fontsize=8,loc='upper left');save('f2b',f,p)
    ASSEMBLY['Figure2']={'width':180,'height':67,'panels':[('f2a',0,0,86,67),('f2b',94,0,86,67)]}

def outcomes():
    ps=[]
    for idx,law in enumerate(('gaussian','t5','exp','skew_mix')):
        group='main' if idx<2 else 'noise_extension';n=128 if idx<2 else 64
        name=f'f3{chr(97+idx)}';label={'gaussian':'Gaussian','t5':'t(5)','exp':'Centered exponential','skew_mix':'Skew mixture'}[law]
        f,a,p=begin(name,86,70,chr(97+idx),f'{label} (n = {n})')
        f.subplots_adjust(left=.15,right=.99,bottom=.22,top=.83)
        for row,(truth,amp) in enumerate([('H',0.),('B',-1.),('G',.7)]):
            for col,m in enumerate(METHODS):
                rr=select(m,law,truth,amp,group);left=col
                for outcome in ('correct','ambiguous','wrong','empty'):
                    fraction=sum(r[outcome] for r in rr)/len(rr)
                    if fraction:a.add_patch(Rectangle((left,row-.38),fraction,.76,color=OUTCOME[outcome],ec='white',lw=.3))
                    left+=fraction
                k=sum(r['correct'] for r in rr)
                a.text(col+.5,row,f'{100*k/len(rr):.0f}',ha='center',va='center',fontsize=8,color='#122D36',bbox=dict(facecolor='white',edgecolor='none',pad=.4,alpha=.85))
        a.set(xlim=(0,5),ylim=(2.6,-.6),xticks=np.arange(5)+.5,xticklabels=['CRA','9pt','65pt','Point','GLR'],yticks=[0,1,2],yticklabels=['H','B(-1)','G(0.7)'])
        a.tick_params(axis='both',length=0)
        for spine in a.spines.values():spine.set_visible(False)
        save(name,f,p);ps.append((name,(idx%2)*94,(idx//2)*78,86,70))
    # A separate legend is assembled with the panel PDFs.
    f,a,p=begin('f3legend',180,13);a.set_position([0,0,1,1]);a.axis('off')
    a.legend(handles=[Patch(color=OUTCOME[k],label=v) for k,v in [('correct','Correct singleton'),('ambiguous','Ambiguous'),('wrong','Wrong singleton'),('empty','Empty set')]],loc='center',ncol=4,frameon=False,fontsize=8)
    save('f3legend',f,p);ps.append(('f3legend',0,148,180,13))
    ASSEMBLY['Figure3']={'width':180,'height':161,'panels':ps}

def geometry():
    ex=json.loads((ROOT/'results/feature_path.json').read_text(encoding='utf-8'));ev=ex['event'];j=ev['excluded_class'];tt=ev['time'];trace=ex['trace']
    f,a,p=begin('f4a',180,65,'a','Continuous compatibility between grid points')
    polygons=[];points=[]
    for tr in trace:
        t=tr['time']
        for l,r,lc,rc in tr['sets']['CRA_InputAware'][j]:
            if l==r:points.append((t,l))
            else:polygons.append([(t-1,l),(t,l),(t,r),(t-1,r)])
    a.add_collection(PolyCollection(polygons,facecolor='#176B87',edgecolor='none',alpha=.85,antialiased=False))
    if points:a.scatter(*np.array(points).T,s=2,color='#D18A24')
    for x in np.linspace(.15,1,9):a.axhline(x,color='#D18A24',lw=.55,ls=':',alpha=.8)
    a.axvline(tt,color='#C3564D',lw=1.2)
    a.set(xlim=(0,100),ylim=(.15,1.),xlabel='Common observation prefix',ylabel=r'Candidate gain loss $\gamma$')
    a.text(tt+2,.9,f'Grid9 empty at t = {tt}',fontsize=8.5,color='#A03C35')
    a.text(3,.95,'Healthy episode; gain-loss candidates shown',fontsize=8.5,color='#122D36')
    save('f4a',f,p)
    f,a,p=begin('f4b',86,66,'b',f'Exact surviving set at t = {tt}')
    cells=trace[tt-1]['sets']['CRA_InputAware'][j]
    for ci,(l,r,lc,rc) in enumerate(cells):
        yy=.95+ci*.17
        a.plot([l,r],[yy,yy],color='#176B87',lw=4,solid_capstyle='butt')
        a.scatter([l,r],[yy,yy],s=20,facecolors=['#176B87' if lc else 'white','#176B87' if rc else 'white'],edgecolors='#176B87',lw=.8,zorder=5)
    coarse=np.linspace(.15,1,9);fine=np.linspace(.15,1,65)
    a.scatter(coarse,np.zeros_like(coarse),marker='x',s=30,color=COL['Grid9_InputAware'])
    a.scatter(fine,np.full_like(fine,-.55),marker='|',s=35,color=COL['Grid65_InputAware'])
    a.set(xlim=(.54,.71),xticks=[.55,.60,.65,.70],ylim=(-.9,1.6),yticks=[-.55,0,1.12],yticklabels=['Grid65','Grid9','CRA set'],xlabel=r'Candidate gain loss $\gamma$')
    a.tick_params(axis='y',length=0);save('f4b',f,p)
    f,a,p=begin('f4c',86,66,'c','Candidate classes on the same prefix')
    for m in METHODS[:3]:
        tx=[tr['time'] for tr in trace];yy=[len(tr['labels'][m]) for tr in trace]
        a.step(tx,yy,where='post',color=COL[m],lw=1.2,label=dict(zip(METHODS,SHORT))[m],ls='-' if m==METHODS[0] else '--' if m==METHODS[1] else ':')
    a.axvline(tt,color='#C3564D',lw=.7)
    a.set(xlim=(48,59),xticks=[49,51,53,55,57,59],ylim=(1.65,3.3),yticks=[2,3],xlabel='Common observation prefix',ylabel='Candidate class count')
    a.text(48.3,3.12,'CRA / Grid65',fontsize=8,color=COL['CRA_InputAware'])
    a.text(53.25,1.8,'Grid9',fontsize=8,color=COL['Grid9_InputAware']);save('f4c',f,p)
    ASSEMBLY['Figure4']={'width':180,'height':139,'panels':[('f4a',0,0,180,65),('f4b',0,73,86,66),('f4c',94,73,86,66)]}

def efficiency():
    ps=[]
    for idx,law in enumerate(('gaussian','t5')):
        name=f'f5{chr(97+idx)}';f,a,p=begin(name,86,65,chr(97+idx),('Gaussian' if idx==0 else 't(5)')+r': gain loss $\gamma=0.7$')
        for m in METHODS:
            rr=select(m,law,'G',.7);tx=np.arange(0,321);ys=[sum(r['correct'] and r['time']<=t for r in rr)/len(rr)*100 for t in tx]
            a.step(tx,ys,where='post',color=COL[m],lw=1.3,label=dict(zip(METHODS,SHORT))[m])
        a.set(xlim=(0,320),ylim=(-3,103),xlabel='Observations',ylabel='Correctly isolated by t (%)')
        if idx==0:a.legend(frameon=False,fontsize=7,loc='upper left',ncol=2)
        save(name,f,p);ps.append((name,idx*94,0,86,65))
    f,a,p=begin('f5c',86,70,'c','Gaussian gain: update cost')
    groups=[[r['seconds']*1000 for r in select(m,'gaussian','G',.7)] for m in METHODS]
    bp=a.boxplot(groups,patch_artist=True,widths=.55,showfliers=False,medianprops={'color':'white','lw':1.2})
    for patch,m in zip(bp['boxes'],METHODS):patch.set_facecolor(COL[m]);patch.set_linewidth(.7)
    a.set(xticks=range(1,6),xticklabels=['CRA','9pt','65pt','Point','GLR'],yscale='log',ylabel='Candidate-update time (ms)')
    save('f5c',f,p);ps.append(('f5c',0,73,86,70))
    f,a,p=begin('f5d',86,70,'d','Weak bias: true-class exclusion')
    for i,m in enumerate(METHODS):
        for law,offset,marker in [('gaussian',-.13,'o'),('t5',.13,'s')]:
            rr=select(m,law,'B',-.4);k=sum(r['true_excluded'] for r in rr);n=len(rr);lo,hi=wilson(k,n);v=100*k/n
            a.errorbar(v,i+offset,xerr=[[v-100*lo],[100*hi-v]],fmt=marker,ms=3.5,color=COL[m],capsize=1.5,lw=.8)
    a.axvline(5,color='#AEB7BD',ls=':',lw=.8)
    a.set(yticks=range(5),yticklabels=SHORT,ylim=(4.5,-.5),xlabel='True-class exclusion (%)',xlim=(-1,35))
    save('f5d',f,p);ps.append(('f5d',94,73,86,70))
    ASSEMBLY['Figure5']={'width':180,'height':143,'panels':ps}

if __name__=='__main__':
    architecture();identifiability();outcomes();geometry();efficiency()
    (OUT/'assembly.json').write_text(json.dumps(ASSEMBLY,indent=2),encoding='utf-8')
    print('FIGURE_PANELS_COMPLETE',len(list(PAN.glob('*.pdf'))))
