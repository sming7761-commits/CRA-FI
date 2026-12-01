"""One declared CPU benchmark; paired inputs/noise across five comparators."""
from core import *
import argparse, csv, json, math, os
from collections import defaultdict

OUT=Path(os.environ.get('CRA_FI_RESULTS',str(Path(__file__).resolve().parent/'results')))
METHODS=('CRA','Grid9','Grid65','Plugin','Gaussian_GLR_set')

def noise(rng,law,n):
    if law=='gaussian': return rng.normal(size=n)
    if law=='t5': return rng.standard_t(5,n)*np.sqrt(.6)
    if law=='exp': return rng.exponential(size=n)-1.
    mix=np.where(rng.random(n)<.85,rng.normal(-.35,.6,n),rng.normal(1.98333333333333,.6,n))
    return mix/np.sqrt(.36+.85*.35**2+.15*1.98333333333333**2)

def glr_cutoff(n,T,constant,draws=4096):
    # Null simulation under Gaussian innovations including reference variance
    # estimation. This is a finite-horizon calibration, not an anytime theorem.
    rng=np.random.default_rng(700000+n+int(constant))
    m=1 if constant else 2
    sums=np.zeros((draws,m)); counts=np.zeros(m)
    maximum=np.zeros(draws)
    variance=rng.chisquare(n-1,draws)/(n-1)
    for t in range(T):
        g=0 if constant else t%2
        sums[:,g]+=rng.normal(size=draws);counts[g]+=1
        value=np.sum(sums[:,counts>0]**2/counts[counts>0],axis=1)/variance
        maximum=np.maximum(maximum,value)
    return float(np.quantile(maximum,.95,method='higher'))

def glr(ref,z,u,q,save_trace=False):
    tick=perf_counter(); levels=np.unique(u); sums=np.zeros(2); n=np.zeros(2)
    # Bias slope is -1; gain slope is u; both constant in a stratum.
    bounds={j:list(DOMAINS[j]) for j in LABELS}; trace=[];maxstep=0.
    variance=float(np.var(ref,ddof=1)); first=0; labels='HBG'
    for t,(zz,uu) in enumerate(zip(z,u),1):
        step=perf_counter();g=int(np.searchsorted(levels,uu));sums[g]+=zz;n[g]+=1
        for j in list(bounds):
            slopes=np.zeros(len(levels)) if j=='H' else -np.ones(len(levels)) if j=='B' else levels
            active=n[:len(levels)]>0
            a=float(np.sum(n[:len(levels)]*slopes**2))
            b=float(2*np.dot(sums[:len(levels)],slopes))
            c=float(np.sum(sums[:len(levels)][active]**2/n[:len(levels)][active])-q*variance)
            if a==0:
                if c>0: del bounds[j]
            else:
                disc=b*b-4*a*c
                if disc<0: del bounds[j];continue
                low=(-b-np.sqrt(disc))/(2*a); high=(-b+np.sqrt(disc))/(2*a)
                bounds[j]=[max(bounds[j][0],low),min(bounds[j][1],high)]
                if bounds[j][0]>bounds[j][1]: del bounds[j]
        labels=''.join(j for j in LABELS if j in bounds)
        if save_trace: trace.append(dict(time=t,labels=labels))
        maxstep=max(maxstep,perf_counter()-step)
        if len(labels)<=1: first=t;break
    return dict(method='Gaussian_GLR_set',labels=labels,time=first or len(z),isolated=int(len(labels)==1),
                seconds=perf_counter()-tick,max_step_seconds=maxstep,state_updates=0,
                peak_state_bytes=0,terminal_atoms=0,trace=trace,remaining=bounds)

def configurations(reps):
    rows=[]
    # Main amplitudes and noise laws, one reference budget; no full-factor scan.
    for law in ('gaussian','t5'):
        for truth,amp in [('H',0.),('B',-.4),('B',-1.),('G',.3),('G',.7)]:
            rows.append((law,128,False,truth,amp,reps,'main'))
    # Exact observational equivalence at U=1, paired B=-.7 and G=.7.
    for truth,amp in [('B',-.7),('G',.7)]: rows.append(('gaussian',128,True,truth,amp,reps//2,'identifiability'))
    rows.append(('gaussian',128,False,'B',-.7,reps//2,'identifiability_varying'))
    for n in (64,256):
        for truth,amp in [('B',-.4),('G',.3)]: rows.append(('gaussian',n,False,truth,amp,reps//2,'reference_budget'))
    for law in ('exp','skew_mix'):
        for truth,amp in [('H',0.),('B',-1.),('G',.7)]: rows.append((law,128,False,truth,amp,reps//2,'noise_extension'))
    return rows

def write_csv(path,rows):
    with path.open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)

def read_records():
    with (OUT/'episodes.csv').open(encoding='utf-8-sig') as f: records=list(csv.DictReader(f))
    for r in records:
        for k in ('N','constant','rep','seed','correct','wrong','ambiguous','empty','true_excluded','unknown','time','state_updates','peak_state_bytes','terminal_atoms'):
            r[k]=int(r[k])
        for k in ('amplitude','seconds','max_step_seconds'):r[k]=float(r[k])
    return records

def wilson(k,n):
    z=1.95996398454;p=k/n;d=1+z*z/n
    return ((p+z*z/(2*n)-z*math.sqrt(p*(1-p)/n+z*z/(4*n*n)))/d,
            (p+z*z/(2*n)+z*math.sqrt(p*(1-p)/n+z*z/(4*n*n)))/d)

def summarize(records):
    groups=defaultdict(list)
    for r in records:
        key=tuple(r[k] for k in ('group','noise','N','constant','truth','amplitude','method'))
        groups[key].append(r)
    rows=[]
    for key,rs in groups.items():
        row=dict(zip(('group','noise','N','constant','truth','amplitude','method'),key));row['episodes']=len(rs)
        for metric in ('correct','wrong','ambiguous','empty','true_excluded','unknown'):
            total=sum(r[metric] for r in rs);lo,hi=wilson(total,len(rs))
            row.update({metric:total,metric+'_rate':total/len(rs),metric+'_lo':lo,metric+'_hi':hi})
        correct_times=[r['time'] for r in rs if r['correct']]
        row['median_correct_isolation_time']=float(np.median(correct_times)) if correct_times else ''
        row['restricted_time_mean']=float(np.mean([r['time'] if r['correct'] else 320 for r in rs]))
        row['median_seconds']=float(np.median([r['seconds'] for r in rs]))
        row['max_step_seconds']=max(r['max_step_seconds'] for r in rs)
        row['max_state_bytes']=max(r['peak_state_bytes'] for r in rs)
        rows.append(row)
    return rows

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--reps',type=int,default=128)
    parser.add_argument('--resume',action='store_true');args=parser.parse_args()
    OUT.mkdir(exist_ok=True)
    from check_core import check
    checks=check()
    configs=configurations(args.reps);T=320
    # Warm up all kernels before timing, including both signed slopes.
    rng=np.random.default_rng(42)
    diagnose(rng.normal(size=8),rng.normal(size=4),np.array([1.,2.,1.,2.]))
    diagnose(rng.normal(size=8),rng.normal(size=4),np.array([1.,2.,1.,2.]),'Grid9')
    qs={(n,c):glr_cutoff(n,T,c) for _,n,c,_,_,_,_ in configs}
    protocol=dict(seed=20261130,T=T,alpha=.05,domains=DOMAINS,methods=METHODS,
                  reps=args.reps,inputs=[1.,2.],glr_null_calibration_draws=4096,
                  glr_cutoffs={str(k):v for k,v in qs.items()},checks=checks,
                  implementation='binary64 signed event geometry / float PRM states',
                  constant_input_cutoff=20,two_input_cutoff=40,
                  configurations=configs)
    (OUT/'protocol.json').write_text(json.dumps(protocol,indent=2),encoding='utf-8')
    records=read_records() if args.resume and (OUT/'episodes.csv').exists() else []
    existing={tuple(r[k] for k in ('group','noise','N','constant','truth','amplitude','rep','method')) for r in records}
    samples=json.loads((OUT/'example_paths.json').read_text(encoding='utf-8')) if args.resume and (OUT/'example_paths.json').exists() else {}
    wall=perf_counter()
    for ci,(law,n,constant,truth,amp,reps,group) in enumerate(configs):
        for rep in range(reps):
            # Seed independent of true class: matched B/G constant cases have
            # exactly the same innovations and observations, not just a law.
            seed=20261130+rep+10000*({'gaussian':0,'t5':1,'exp':2,'skew_mix':3}[law])+100*n
            rng=np.random.default_rng(seed)
            ref=noise(rng,law,n);eps=noise(rng,law,T)
            u=np.ones(T) if constant else np.resize([1.,2.],T)
            z=eps if truth=='H' else eps+amp if truth=='B' else eps-amp*u
            for method in METHODS:
                if (group,law,n,int(constant),truth,amp,rep,method) in existing:continue
                save=(rep==0 and law=='gaussian' and n==128 and (constant or amp in (-1.,.7))) and method=='CRA'
                try:
                    r=glr(ref,z,u,qs[n,constant]) if method=='Gaussian_GLR_set' else diagnose(ref,z,u,method,save)
                    status='OK';unknown=0
                except ArithmeticError as e:
                    r=dict(labels='HBG',time=T,isolated=0,seconds=0.,max_step_seconds=0.,state_updates=0,peak_state_bytes=0,terminal_atoms=0,trace=[],remaining={})
                    status=str(e);unknown=1
                labels=r['labels']
                record=dict(group=group,noise=law,N=n,constant=int(constant),truth=truth,amplitude=amp,rep=rep,seed=seed,method=method,
                            labels=labels,correct=int(labels==truth),wrong=int(len(labels)==1 and labels!=truth),
                            ambiguous=int(len(labels)>1),empty=int(len(labels)==0),true_excluded=int(truth not in labels),unknown=unknown,status=status,
                            **{k:r[k] for k in ('time','seconds','max_step_seconds','state_updates','peak_state_bytes','terminal_atoms')})
                records.append(record)
                if save:
                    samples[f'{group}_{truth}_{amp}']=dict(reference=ref.tolist(),z=z.tolist(),u=u.tolist(),**r)
        write_csv(OUT/'episodes.csv',records)
        write_csv(OUT/'summary.csv',summarize(records))
        print('CONFIG_COMPLETE',ci+1,len(configs),law,n,constant,truth,amp,reps,'elapsed',round(perf_counter()-wall,1),flush=True)
    (OUT/'example_paths.json').write_text(json.dumps(samples,separators=(',',':')),encoding='utf-8')
    print('CRA_FI_COMPLETE',len(records),'records',round(perf_counter()-wall,1),'seconds',flush=True)

if __name__=='__main__':main()
