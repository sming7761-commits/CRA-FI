"""Small exact-rational rank/state checks; no Monte Carlo acceptance gate."""
from fractions import Fraction as F
import sys
from pathlib import Path
from core import *
sys.path.insert(0,str(Path(__file__).resolve().parent/'reference'))
from atom_exact import State, advance

def check():
    count=0
    for ref in ([0.,0.,1.,-1.],[-1.,-.5,.5,1.]):
        for label in ('B','G'):
            c=Candidate(label,'CRA',np.array(ref),40.)
            history=[]; clocks=[0,0]
            for z,u,g in [(0.,1.,0),(.5,2.,1),(-.5,1.,0),(1.,2.,1),(0.,1.,0)]:
                c.update(z,u,g,clocks[g]); clocks[g]+=1; history.append((z,u,g))
                for l,r,states in zip(c.left,c.right,c.states):
                    a=F(float(l)) if l==r else (F(float(l))+F(float(r)))/2
                    ss=[State(),State()]; tt=[0,0]
                    for zz,uu,gg in history:
                        residual=F(zz)-a if label=='B' else F(zz)+F(uu)*a
                        rank=1+sum(F(e)<=residual for e in ref)
                        ss[gg]=advance(ss[gg],rank,len(ref),tt[gg]); tt[gg]+=1
                    expected=np.array([[float(s.wealth),float(s.lam),float(s.curvature),float(s.seen)] for s in ss])
                    assert np.allclose(expected,states,rtol=2e-13,atol=2e-13),(label,l,r,expected,states)
                    count+=1
    # Pruning and a non-pruned grid have identical decisions at every grid point.
    rng=np.random.default_rng(918)
    ref=rng.normal(size=32); z=rng.normal(-.7,1,80); u=np.resize([1.,2.],80)
    for label in ('B','G'):
        c=Candidate(label,'CRA',ref,2.); grid=Candidate(label,'Grid65',ref,2.)
        clocks=[0,0]
        for zz,uu in zip(z,u):
            g=int(uu==2.)
            c.update(zz,uu,g,clocks[g]); grid.update(zz,uu,g,clocks[g]);clocks[g]+=1
            for a,live in zip(grid.theta,grid.alive):
                found=any(l==r==a or l<a<r for l,r in zip(c.left,c.right))
                assert found==live
                count+=1
    print('EXACT_RATIONAL_AND_PRUNING_CHECKS_PASS',count,flush=True)
    return count

if __name__=='__main__': check()
