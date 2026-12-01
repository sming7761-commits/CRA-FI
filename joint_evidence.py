"""One evidence change: pooled ranks with location/encoded-contrast mixture.

Atom refinement, inheritance, tie convention and pruning are the same as core.py.
The contrast center is taken from SHARED raw h history, not from q*h history.
"""
from core import *

@njit(cache=True,inline='always')
def evidence_values(state,rank,n,tzero,q,joint):
    h=(rank-1.)/n-.5
    center=state[0,3]/(n+tzero+1)
    z=h-center
    seen=state[0,3]+h
    bound=min(1.,.75/(.5+abs(center)))
    next_bound=min(1.,.75/(.5+abs(seen/(n+tzero+2))))
    lam=max(-bound,min(bound,state[0,1]));factor=1.+lam*z
    gradient=z/factor;curvature=state[0,2]+gradient*gradient
    m0=state[0,0]*factor
    l0=max(-next_bound,min(next_bound,lam+4.5*gradient/curvature))
    m1,l1,a1=state[1,0],state[1,1],state[1,2]
    if joint:
        feature=q*z;lam=max(-bound,min(bound,l1));factor=1.+lam*feature
        gradient=feature/factor;a1+=gradient*gradient
        m1*=factor;l1=max(-next_bound,min(next_bound,lam+4.5*gradient/a1))
    return m0,l0,curvature,seen,m1,l1,a1,seen

@njit(cache=True)
def evidence_step(state,rank,n,tzero,q,joint):
    values=evidence_values(state,rank,n,tzero,q,joint)
    out=np.empty((2,4))
    for c in range(2):
        for k in range(4):out[c,k]=values[c*4+k]
    return out

@njit(cache=True,inline='always')
def emit_values(output,index,values):
    for c in range(2):
        for k in range(4):output[index,c,k]=values[c*4+k]

@njit(cache=True,inline='always')
def values_wealth(values,joint):
    return .5*(values[0]+values[4]) if joint else values[0]

@njit(cache=True,inline='always')
def mixed_wealth(state,joint):
    return .5*(state[0,0]+state[1,0]) if joint else state[0,0]

@njit(cache=True)
def refine_joint(left,right,states,roots,n,clock,cutoff,positive,q,joint):
    # Same sorted point/open-cell refinement as core.refine; only the state
    # transition and rejection statistic have changed.
    events=np.unique(roots)
    cap=len(left)+2*len(events)
    ol,ore=np.empty(cap),np.empty(cap)
    os=np.empty((cap,2,4))
    out=work=0
    for i in range(len(left)):
        l,r=left[i],right[i]
        if l==r:
            rank=event_rank(roots,l,positive,True,n)
            ns=evidence_values(states[i],rank,n,clock,q,joint)
            work+=1
            if values_wealth(ns,joint)<cutoff:
                ol[out],ore[out]=l,r
                emit_values(os,out,ns)
                out+=1
            continue
        start=l
        j=np.searchsorted(events,l,'right')
        while True:
            end=events[j] if j<len(events) and events[j]<r else r
            rank=1+np.searchsorted(roots,start,'right') if positive else 1+n-np.searchsorted(roots,start,'right')
            ns=evidence_values(states[i],rank,n,clock,q,joint)
            work+=1
            if values_wealth(ns,joint)<cutoff:
                ol[out],ore[out]=start,end
                emit_values(os,out,ns)
                out+=1
            if end==r:break
            ns=evidence_values(states[i],event_rank(roots,end,positive,True,n),n,clock,q,joint)
            work+=1
            if values_wealth(ns,joint)<cutoff:
                ol[out],ore[out]=end,end
                emit_values(os,out,ns)
                out+=1
            start=end;j+=1
    return ol[:out],ore[:out],os[:out],work

class JointCandidate(Candidate):
    def __init__(self,label,reference,joint,cutoff=20.):
        super().__init__(label,'CRA',reference,cutoff)
        self.joint=joint

    def update(self,z,u,q,clock):
        slope=-1. if self.label=='B' else u if self.label=='G' else 0.
        if self.exact_partition:
            roots=np.sort((self.reference-z)/slope)
            unique=np.unique(roots)
            if len(unique)>1 and np.any(np.diff(unique)<16*np.finfo(float).eps*np.maximum(1.,np.abs(unique[:-1]))):
                raise ArithmeticError('Unresolved nearby event coordinates')
            self.left,self.right,self.states,work=refine_joint(self.left,self.right,self.states,roots,self.n,clock,self.cutoff,slope>0,q,self.joint)
            self.peak_bytes=max(self.peak_bytes,self.left.nbytes+self.right.nbytes+self.states.nbytes)
        else:
            rank=1+np.searchsorted(self.reference,z,side='right')
            self.states[0]=evidence_step(self.states[0],rank,self.n,clock,q,self.joint)
            self.alive[0]=mixed_wealth(self.states[0],self.joint)<self.cutoff
            work=1
            self.peak_bytes=max(self.peak_bytes,self.states.nbytes+self.alive.nbytes+self.theta.nbytes)
        self.work+=work

def diagnose_joint(ref,z,u,joint=True,save_trace=False):
    started=perf_counter();levels=np.unique(u)
    if len(levels)>2 or np.any(u==0):raise ValueError('Requires one or two prespecified nonzero input levels')
    candidates={j:JointCandidate(j,ref,joint,1/ALPHA) for j in LABELS}
    trace=[];first=0;max_step=0.;labels='HBG'
    for t,(zz,uu) in enumerate(zip(z,u)):
        tick=perf_counter()
        # A single constant level is encoded -1; contrast then mirrors location.
        q=-1. if uu==levels[0] else 1.
        for c in candidates.values():
            if c.active():c.update(zz,uu,q,t)
        labels=''.join(j for j,c in candidates.items() if c.active())
        max_step=max(max_step,perf_counter()-tick)
        if save_trace:
            trace.append(dict(time=t+1,labels=labels,**{j+'_atoms':c.size() for j,c in candidates.items()},
                              **{j+'_cells':c.intervals() for j,c in candidates.items()}))
        if len(labels)<=1:first=t+1;break
    return dict(method='CRA_InputAware' if joint else 'CRA_Pooled',labels=labels,time=first or len(z),
                isolated=int(len(labels)==1),seconds=perf_counter()-started,max_step_seconds=max_step,
                state_updates=sum(c.work for c in candidates.values()),peak_state_bytes=sum(c.peak_bytes for c in candidates.values()),
                terminal_atoms=sum(c.size() for c in candidates.values()),trace=trace,
                remaining={j:c.intervals() for j,c in candidates.items()} if save_trace else {})
