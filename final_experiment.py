"""Frozen-backend baselines, common-prefix grid omissions, small locked confirmation.

Original CSVs are read only. Deployed first-decision results and counterfactual
common-prefix continuation are recorded separately.
"""
from experiment import *
from joint_evidence import *
import hashlib

FINAL_METHODS=('CRA_InputAware','Grid9_InputAware','Grid65_InputAware','Plugin_InputAware','Gaussian_GLR_set')
CONFIRM_SEED=202612010
CONFIRM_REPS=32
CONFIRM_AMPLITUDES={'B':-.973,'G':.643}

@njit(cache=True)
def update_discrete(states,alive,theta,reference,z,slope,q,clock,cutoff):
    work=0
    for i in range(len(theta)):
        if alive[i]:
            rank=1+np.searchsorted(reference,z+slope*theta[i],'right')
            values=evidence_values(states[i],rank,len(reference),clock,q,True)
            for c in range(2):
                for k in range(4):states[i,c,k]=values[c*4+k]
            alive[i]=values_wealth(values,True)<cutoff
            work+=1
    return work

@njit(cache=True)
def contains_points(left,right,theta):
    out=np.zeros(len(theta),np.bool_)
    for i,x in enumerate(theta):
        j=np.searchsorted(left,x,'left')
        if j<len(left) and left[j]==x and right[j]==x:out[i]=True
        elif j>0 and left[j-1]<x<right[j-1]:out[i]=True
    return out

class DiscreteCandidate:
    def __init__(self,label,reference,method,fit=None):
        self.label=label;self.reference=np.sort(reference)
        self.theta=np.array([0.]) if label=='H' else np.array([fit[label]]) if method=='Plugin_InputAware' else np.linspace(*DOMAINS[label],9 if method=='Grid9_InputAware' else 65)
        self.states=initial(len(self.theta));self.alive=np.ones(len(self.theta),bool)
        self.work=0
    def active(self):return bool(self.alive.any())
    def update(self,z,u,q,clock):
        slope=-1. if self.label=='B' else u if self.label=='G' else 0.
        self.work+=update_discrete(self.states,self.alive,self.theta,self.reference,z,slope,q,clock,20.)
    def intervals(self):return [[float(a),float(a),True,True] for a in self.theta[self.alive]]

def replay(ref,z,u,metadata,record_trace=False):
    fit_tick=perf_counter()
    fit={'B':float(np.clip(np.mean(z[:32]),*DOMAINS['B'])),
         'G':float(np.clip(-np.dot(u[:32],z[:32])/np.dot(u[:32],u[:32]),*DOMAINS['G']))}
    fit_seconds=perf_counter()-fit_tick
    methods=('CRA_InputAware','Grid9_InputAware','Grid65_InputAware','Plugin_InputAware')
    candidates={m:{j:JointCandidate(j,ref,True) if m=='CRA_InputAware' else DiscreteCandidate(j,ref,m,fit) for j in LABELS} for m in methods}
    outcomes={};elapsed={m:0. for m in methods};maxstep={m:0. for m in methods};updates_at_stop={}
    trace=[];omission=[];first_omission={};mismatch=0
    # Timer includes each plug-in fit's 32-observation prefix in observation
    # time; computing the tiny fit itself is accounted separately below.
    elapsed['Plugin_InputAware']+=fit_seconds
    levels=np.unique(u)
    for t,(zz,uu) in enumerate(zip(z,u)):
        q=-1. if uu==levels[0] else 1.
        for m in methods:
            if m=='Plugin_InputAware' and t<32:continue
            tick=perf_counter()
            for c in candidates[m].values():
                if c.active():c.update(zz,uu,q,t-32 if m=='Plugin_InputAware' else t)
            labels=''.join(j for j,c in candidates[m].items() if c.active())
            seconds=perf_counter()-tick
            # Continue all methods to the common T only for set comparison;
            # deployment cost freezes at first decision.
            if m not in outcomes:
                elapsed[m]+=seconds;maxstep[m]=max(maxstep[m],seconds)
                if len(labels)<=1:
                    outcomes[m]=(labels,t+1)
                    updates_at_stop[m]=sum(c.work for c in candidates[m].values())
        for gm in ('Grid9_InputAware','Grid65_InputAware'):
            for j in LABELS:
                cc,gg=candidates['CRA_InputAware'][j],candidates[gm][j]
                actual=contains_points(cc.left,cc.right,gg.theta) if cc.exact_partition else np.full(len(gg.theta),cc.active(),bool)
                mismatch+=int(np.count_nonzero(actual!=gg.alive))
                if cc.active() and not gg.active():
                    key=(gm,j)
                    if key not in first_omission:
                        first_omission[key]=t+1
                        omission.append(dict(**metadata,grid=gm,excluded_class=j,time=t+1,
                                             true_class=int(j==metadata['truth']),cra_stopped=int('CRA_InputAware' in outcomes),
                                             grid_stopped=int(gm in outcomes)))
        if record_trace:
            trace.append(dict(time=t+1,labels={m:''.join(j for j,c in candidates[m].items() if c.active()) for m in methods},
                sets={m:{j:c.intervals() for j,c in candidates[m].items()} for m in methods if m!='Plugin_InputAware'}))
    rows=[]
    for m in methods:
        labels,tt=outcomes.get(m,(''.join(j for j,c in candidates[m].items() if c.active()),len(z)))
        truth=metadata['truth']
        rows.append(dict(**metadata,method=m,labels=labels,time=tt,correct=int(labels==truth),
            wrong=int(len(labels)==1 and labels!=truth),ambiguous=int(len(labels)>1),empty=int(not labels),
            true_excluded=int(truth not in labels),seconds=elapsed[m],max_step_seconds=maxstep[m],
            state_updates=updates_at_stop.get(m,sum(c.work for c in candidates[m].values())),unknown=0,
            peak_state_bytes=0,terminal_atoms=0,status='OK'))
    return rows,omission,mismatch,trace

def data_for(base):
    rng=np.random.default_rng(base['seed']);ref=noise(rng,base['noise'],base['N']);eps=noise(rng,base['noise'],320)
    u=np.ones(320) if base['constant'] else np.resize([1.,2.],320)
    truth,amp=base['truth'],base['amplitude']
    z=eps if truth=='H' else eps+amp if truth=='B' else eps-amp*u
    return ref,z,u

def main():
    old=read_records();cases=[{k:r[k] for k in ('group','noise','N','constant','truth','amplitude','rep','seed')} for r in old if r['method']=='CRA']
    # Locked before viewing any confirmation output. Every fault amplitude is
    # checked to be outside BOTH uniform grids; no amplitude selection by outcome.
    for j,a in CONFIRM_AMPLITUDES.items():
        for k in (9,65):assert np.min(abs(np.linspace(*DOMAINS[j],k)-a))>1e-8
    confirm=[]
    for li,law in enumerate(('gaussian','t5')):
        for truth,amp in [('H',0.),*CONFIRM_AMPLITUDES.items()]:
            for rep in range(CONFIRM_REPS):
                confirm.append(dict(group='confirmation',noise=law,N=128,constant=0,truth=truth,amplitude=amp,rep=rep,seed=CONFIRM_SEED+li*1000+rep))
    protocol=dict(alpha=.05,threshold=20,mixture=[.5,.5],T=320,existing_episodes=len(cases),
        confirmation_reps=CONFIRM_REPS,confirmation_amplitudes=CONFIRM_AMPLITUDES,
        confirmation_seed_base=CONFIRM_SEED,confirmation_episodes=len(confirm),
        original_sha256=hashlib.sha256((OUT/'episodes.csv').read_bytes()).hexdigest(),
        joint_sha256=hashlib.sha256((OUT/'joint_episodes.csv').read_bytes()).hexdigest(),
        common_prefix='All candidate processes continue to T; deployed decisions/costs freeze at first singleton or empty set',
        plugin='32 online samples fit severity; no ranks from prefix enter evidence; testing restarts at local clock zero',
        gaussian_glr='Original finite-horizon Gaussian-null thresholds reused; quadratic continuous-domain intersections')
    (OUT/'final_protocol.json').write_text(json.dumps(protocol,indent=2),encoding='utf-8')
    warm=dict(group='warmup',noise='gaussian',N=4,constant=0,truth='H',amplitude=0.,rep=-1,seed=0)
    replay(np.array([-1.,0.,.5,1.]),np.zeros(4),np.array([1.,2.,1.,2.]),warm)
    rows=[];events=[];snapshots={};mismatches=0;wall=perf_counter();previous=None
    qs=json.loads((OUT/'protocol.json').read_text(encoding='utf-8'))['glr_cutoffs']
    for i,base in enumerate(cases+confirm):
        key=tuple(base[k] for k in ('group','noise','N','constant','truth','amplitude'))
        ref,z,u=data_for(base)
        rr,ev,mm,trace=replay(ref,z,u,base,False)
        rows.extend(rr);events.extend(ev);mismatches+=mm
        # First actual omission is retained deterministically for the feature
        # figure. Replaying this ONE path later exports its full sets.
        if ev and 'first_omission' not in snapshots:snapshots['first_omission']=dict(metadata=base,event=ev[0])
        if base['group']=='confirmation':
            q=qs[str((128,False))]
            g=glr(ref,z,u,q)
            labels=g['labels'];truth=base['truth']
            rows.append(dict(**base,method='Gaussian_GLR_set',labels=labels,time=g['time'],correct=int(labels==truth),wrong=int(len(labels)==1 and labels!=truth),ambiguous=int(len(labels)>1),empty=int(not labels),true_excluded=int(truth not in labels),seconds=g['seconds'],max_step_seconds=g['max_step_seconds'],state_updates=0,unknown=0,peak_state_bytes=0,terminal_atoms=0,status='OK'))
        if previous is not None and key!=previous:
            write_csv(OUT/'final_new_records.csv',rows)
            if events:write_csv(OUT/'grid_omissions.csv',events)
            print('FINAL_PROGRESS',i,len(cases)+len(confirm),'elapsed',round(perf_counter()-wall,1),'set_mismatches',mismatches,flush=True)
        previous=key
    write_csv(OUT/'final_new_records.csv',rows)
    if events:write_csv(OUT/'grid_omissions.csv',events)
    if snapshots:
        b=snapshots['first_omission']['metadata'];ref,z,u=data_for(b)
        _,_,mm,tr=replay(ref,z,u,b,True)
        snapshots['first_omission'].update(reference=ref.tolist(),z=z.tolist(),u=u.tolist(),trace=tr)
    (OUT/'final_examples.json').write_text(json.dumps(snapshots,separators=(',',':')),encoding='utf-8')
    protocol['set_membership_mismatches']=mismatches;protocol['seconds']=perf_counter()-wall
    protocol['omission_events']=len(events)
    (OUT/'final_protocol.json').write_text(json.dumps(protocol,indent=2),encoding='utf-8')
    assert protocol['original_sha256']==hashlib.sha256((OUT/'episodes.csv').read_bytes()).hexdigest()
    assert protocol['joint_sha256']==hashlib.sha256((OUT/'joint_episodes.csv').read_bytes()).hexdigest()
    print('FINAL_EXPERIMENT_COMPLETE',len(rows),'new records',len(events),'grid omissions',mismatches,'set mismatches',round(perf_counter()-wall,1),'seconds',flush=True)

if __name__=='__main__':main()
