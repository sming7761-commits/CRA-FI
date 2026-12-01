"""CRA-FI: signed-score atoms; two local PRM clocks; irreversible pruning.

PRM recurrence follows the authors' preceding complete-rank-atom work.
Geometry uses binary64 event coordinates, NOT a certified exact-arithmetic solver.
The mathematical partition includes points, endpoints and open intervals.
"""
from pathlib import Path
import numpy as np
from numba import njit
from time import perf_counter

DOMAINS = {'H': (0., 0.), 'B': (-2., -.15), 'G': (.15, 1.)}
LABELS = ('H', 'B', 'G')
ALPHA = .05

@njit(cache=True, inline='always')
def step_state(state, rank, n, tzero):
    m, lam, curvature, seen = state
    center = seen/(n+tzero+1)
    bound = min(1., .75/(.5+abs(center)))
    lam = max(-bound, min(bound, lam))
    z = (rank-1.)/n-.5-center
    factor = 1.+lam*z
    g = z/factor
    curvature += g*g
    seen += (rank-1.)/n-.5
    bound2 = min(1., .75/(.5+abs(seen/(n+tzero+2))))
    return m*factor, max(-bound2, min(bound2, lam+4.5*g/curvature)), curvature, seen

@njit(cache=True, inline='always')
def event_rank(roots, x, positive, is_point, n):
    # All comparisons at a repeated root count the ties, in both directions.
    if positive:
        return 1+np.searchsorted(roots, x, 'right' if is_point else 'left')
    return 1+n-np.searchsorted(roots, x, 'left' if is_point else 'right')

@njit(cache=True)
def refine(left, right, states, roots, group, n, clock, cutoff, positive):
    events = np.unique(roots)
    cap = len(left)+2*len(events)
    ol, ore = np.empty(cap), np.empty(cap)
    os = np.empty((cap, 2, 4))
    out = work = 0
    for i in range(len(left)):
        l, r = left[i], right[i]
        if l == r:
            rank = event_rank(roots, l, positive, True, n)
            ns = step_state(states[i, group], rank, n, clock)
            work += 1
            if ns[0] < cutoff:
                ol[out], ore[out] = l, r
                os[out] = states[i]
                os[out, group] = ns
                out += 1
            continue
        start = l
        j = np.searchsorted(events, l, 'right')
        while True:
            end = events[j] if j < len(events) and events[j] < r else r
            # Rank strictly to the right of start, avoids midpoint rounding.
            rank = 1+np.searchsorted(roots, start, 'right') if positive else 1+n-np.searchsorted(roots, start, 'right')
            ns = step_state(states[i, group], rank, n, clock)
            work += 1
            if ns[0] < cutoff:
                ol[out], ore[out] = start, end
                os[out] = states[i]
                os[out, group] = ns
                out += 1
            if end == r:
                break
            ns = step_state(states[i, group], event_rank(roots, end, positive, True, n), n, clock)
            work += 1
            if ns[0] < cutoff:
                ol[out], ore[out] = end, end
                os[out] = states[i]
                os[out, group] = ns
                out += 1
            start = end
            j += 1
    return ol[:out], ore[:out], os[:out], work

@njit(cache=True)
def update_fixed(states, alive, ranks, group, n, clock, cutoff):
    work = 0
    for i in range(len(alive)):
        if alive[i]:
            states[i, group] = step_state(states[i, group], ranks[i], n, clock)
            alive[i] = states[i, group, 0] < cutoff
            work += 1
    return work

def initial(k):
    s = np.zeros((k, 2, 4))
    s[:, :, 0] = s[:, :, 2] = 1.
    return s

class Candidate:
    def __init__(self, label, method, reference, cutoff, fit=None):
        self.label, self.method = label, method
        self.reference = np.sort(reference)
        self.n, self.cutoff = len(reference), cutoff
        lo, hi = DOMAINS[label]
        self.exact_partition = method == 'CRA' and label != 'H'
        if self.exact_partition:
            self.left, self.right = np.array([lo, lo, hi]), np.array([lo, hi, hi])
            self.states = initial(3)
        else:
            self.theta = np.array([0.]) if label == 'H' else np.array([fit[label]]) if method == 'Plugin' else np.linspace(lo, hi, int(method[4:]))
            self.states, self.alive = initial(len(self.theta)), np.ones(len(self.theta), bool)
        self.work = self.peak_bytes = 0

    def active(self):
        return len(self.left) > 0 if self.exact_partition else bool(self.alive.any())

    def update(self, z, u, group, clock):
        slope = -1. if self.label == 'B' else u if self.label == 'G' else 0.
        if self.exact_partition:
            roots = np.sort((self.reference-z)/slope)
            # Near-distinct binary64 events cannot be safely resolved silently.
            unique = np.unique(roots)
            if len(unique)>1 and np.any(np.diff(unique) < 16*np.finfo(float).eps*np.maximum(1.,np.abs(unique[:-1]))):
                raise ArithmeticError('Unresolved nearby event coordinates')
            self.left,self.right,self.states,work = refine(self.left,self.right,self.states,roots,group,self.n,clock,self.cutoff,slope>0)
            self.peak_bytes=max(self.peak_bytes,self.left.nbytes+self.right.nbytes+self.states.nbytes)
        else:
            ranks = 1+np.searchsorted(self.reference,z+slope*self.theta,side='right')
            work=update_fixed(self.states,self.alive,ranks,group,self.n,clock,self.cutoff)
            self.peak_bytes=max(self.peak_bytes,self.states.nbytes+self.alive.nbytes+self.theta.nbytes)
        self.work += work

    def intervals(self):
        if self.exact_partition:
            # Compress only the exported set, never merge wealth states.
            pieces=[]
            for l,r in zip(self.left,self.right):
                closed=l==r
                if pieces and pieces[-1][1]==l and (pieces[-1][3] or closed):
                    pieces[-1][1]=float(r);pieces[-1][3]=bool(closed)
                else: pieces.append([float(l),float(r),bool(closed),bool(closed)])
            return pieces
        return [[float(v),float(v),True,True] for v in self.theta[self.alive]]

    def size(self):
        return len(self.left) if self.exact_partition else int(self.alive.sum())

def diagnose(ref,z,u,method='CRA',save_trace=False):
    started=perf_counter()
    levels=np.unique(u)
    if len(levels)>2 or np.any(u==0):
        raise ValueError('First implementation requires one or two nonzero input levels')
    cutoff=len(levels)/ALPHA
    start=0; fit=None
    if method=='Plugin':
        start=32
        fit={'B':float(np.clip(np.mean(z[:start]),*DOMAINS['B'])),
             'G':float(np.clip(-np.dot(u[:start],z[:start])/np.dot(u[:start],u[:start]),*DOMAINS['G']))}
    candidates={j:Candidate(j,method,ref,cutoff,fit) for j in LABELS}
    clocks=np.zeros(2,np.int64); trace=[]; max_step=0.
    first=0; decision=''
    for t in range(start,len(z)):
        tick=perf_counter(); g=int(np.searchsorted(levels,u[t]))
        for c in candidates.values():
            if c.active(): c.update(z[t],u[t],g,int(clocks[g]))
        clocks[g]+=1
        labels=''.join(j for j,c in candidates.items() if c.active())
        if save_trace:
            trace.append({'time':t+1,'labels':labels,**{j+'_atoms':c.size() for j,c in candidates.items()},
                          **{j+'_cells':c.intervals() for j,c in candidates.items()}})
        max_step=max(max_step,perf_counter()-tick)
        if len(labels)<=1:
            first=t+1; decision=labels
            break
    else:
        decision=''.join(j for j,c in candidates.items() if c.active())
    return dict(method=method,labels=decision,time=first if first else len(z),isolated=int(len(decision)==1),
                seconds=perf_counter()-started,max_step_seconds=max_step,
                state_updates=sum(c.work for c in candidates.values()),
                peak_state_bytes=sum(c.peak_bytes for c in candidates.values()),
                terminal_atoms=sum(c.size() for c in candidates.values()),trace=trace,
                remaining={j:c.intervals() for j,c in candidates.items()} if save_trace else {})
