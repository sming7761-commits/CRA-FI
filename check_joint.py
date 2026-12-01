"""Only the new shared-center evidence and its state inheritance are checked."""
from joint_evidence import *
from fractions import Fraction as F
from itertools import product

def rational_step(state,rank,n,t,q,joint):
    h=F(rank-1,n)-F(1,2);mu=state[0][3]/(n+t+1)
    seen=state[0][3]+h;bound=min(F(1),F(3,4)/(F(1,2)+abs(mu)))
    bound2=min(F(1),F(3,4)/(F(1,2)+abs(seen/(n+t+2))))
    out=[]
    for c,(w,lam,a,s) in enumerate(state):
        if c==1 and not joint:out.append((w,lam,a,seen));continue
        feature=(h-mu)*(1 if c==0 else q)
        lam=max(-bound,min(bound,lam));factor=1+lam*feature
        g=feature/factor;a+=g*g
        out.append((w*factor,max(-bound2,min(bound2,lam+F(9,2)*g/a)),a,seen))
    return out

def fresh():return [(F(1),F(0),F(1),F(0)) for _ in range(2)]

def check():
    count=0;error=0.
    # Dirichlet-predictive rank probabilities; both channels and their mixture
    # have unit expected multiplier in the SAME full rank-history filtration.
    n=2
    for length in range(4):
        for hist in product(range(1,n+2),repeat=length):
            state=fresh()
            for t,rank in enumerate(hist):state=rational_step(state,rank,n,t,(-1)**(t+1),True)
            for q in (-1,1):
                expected=[F(0),F(0)]
                for rank in range(1,n+2):
                    p=F(1+hist.count(rank),n+1+length)
                    ns=rational_step(state,rank,n,length,q,True)
                    for c in range(2):expected[c]+=p*ns[c][0]/state[c][0]
                    actual=evidence_step(np.array([[float(v) for v in s] for s in state]),rank,n,length,float(q),True)
                    target=np.array([[float(v) for v in s] for s in ns])
                    error=max(error,float(np.max(np.abs(actual-target))))
                    assert np.allclose(actual,target,rtol=1e-12,atol=1e-12)
                    count+=1
                assert expected==[F(1),F(1)]
    # New state inheritance, including repeated ties and endpoint events.
    ref=np.array([-1.,0.,0.,1.]);history=[(0.,1.),(.5,2.),(-.5,1.),(1.,2.)]
    for label in ('B','G'):
        for joint in (False,True):
            c=JointCandidate(label,ref,joint)
            for t,(z,u) in enumerate(history):
                c.update(z,u,-1. if u==1 else 1.,t)
                for l,r,state in zip(c.left,c.right,c.states):
                    theta=F(float(l)) if l==r else (F(float(l))+F(float(r)))/2
                    expected=fresh()
                    for tt,(zz,uu) in enumerate(history[:t+1]):
                        residual=F(zz)-theta if label=='B' else F(zz)+F(uu)*theta
                        rank=1+sum(F(float(e))<=residual for e in ref)
                        expected=rational_step(expected,rank,len(ref),tt,-1 if uu==1 else 1,joint)
                    assert np.allclose(state,np.array([[float(v) for v in s] for s in expected]),atol=1e-12,rtol=1e-12)
                    count+=1
    # Constant q=-1 makes the contrast ONS state mirror the location state.
    state=initial(1)[0]
    for t,rank in enumerate([1,3,2,3,1,1,2,3]):
        state=evidence_step(state,rank,2,t,-1.,True)
        assert np.isclose(state[0,0],state[1,0],rtol=1e-13)
        count+=1
    print('NEW_EVIDENCE_CHECKS_PASS',count,'max_float_error',error,flush=True)
    return dict(comparisons=count,max_float_error=error,conditional_multiplier_identity='exact rational',old_suite_rerun=False)

if __name__=='__main__':check()
