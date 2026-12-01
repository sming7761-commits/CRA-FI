"""Replay existing episodes for exactly two new backends; old CSVs unchanged."""
from experiment import *
from joint_evidence import diagnose_joint
from check_joint import check
import hashlib

def main():
    checks=check()
    original=read_records();cases=[r for r in original if r['method']=='CRA']
    source_hash=hashlib.sha256((OUT/'episodes.csv').read_bytes()).hexdigest()
    protocol=dict(source='episodes.csv',source_sha256=source_hash,episodes=len(cases),
                  T=320,alpha=.05,threshold=20,mixture_weights=[.5,.5],
                  new_methods=['CRA_Pooled','CRA_InputAware'],old_results_reused=['CRA','Gaussian_GLR_set'],
                  input_encoding='lowest scheduled level -1; higher level +1; constant input -1',
                  center='shared sum of RAW h over all preceding online ranks / (N+t)',
                  contrast='q_t times centered raw-rank feature; q not included in center history',
                  checks=checks,parameter_search=False)
    (OUT/'joint_protocol.json').write_text(json.dumps(protocol,indent=2),encoding='utf-8')
    # Compile and warm up the two new paths before measuring.
    rng=np.random.default_rng(9)
    for joint in (False,True):diagnose_joint(rng.normal(size=8),rng.normal(size=4),np.array([1.,2.,1.,2.]),joint)
    rows=[];samples={};wall=perf_counter();previous=None
    for i,base in enumerate(cases):
        key=tuple(base[k] for k in ('group','noise','N','constant','truth','amplitude'))
        if previous is not None and key!=previous:
            write_csv(OUT/'joint_episodes.csv',rows)
            print('JOINT_CONDITION_COMPLETE',previous,'elapsed',round(perf_counter()-wall,1),flush=True)
        previous=key
        rng=np.random.default_rng(base['seed']);ref=noise(rng,base['noise'],base['N']);eps=noise(rng,base['noise'],320)
        u=np.ones(320) if base['constant'] else np.resize([1.,2.],320)
        truth,amp=base['truth'],base['amplitude']
        z=eps if truth=='H' else eps+amp if truth=='B' else eps-amp*u
        for joint in (False,True):
            save=base['rep']==0 and base['noise']=='gaussian' and base['N']==128 and (base['constant'] or amp in (-1.,.7))
            try:
                r=diagnose_joint(ref,z,u,joint,save);status='OK';unknown=0
            except ArithmeticError as e:
                r=dict(labels='HBG',time=320,seconds=0.,max_step_seconds=0.,state_updates=0,peak_state_bytes=0,terminal_atoms=0,trace=[])
                status=str(e);unknown=1
            labels=r['labels'];method='CRA_InputAware' if joint else 'CRA_Pooled'
            row=dict(base)
            row.update(method=method,labels=labels,correct=int(labels==truth),wrong=int(len(labels)==1 and labels!=truth),
                       ambiguous=int(len(labels)>1),empty=int(len(labels)==0),true_excluded=int(truth not in labels),unknown=unknown,status=status,
                       **{k:r[k] for k in ('time','seconds','max_step_seconds','state_updates','peak_state_bytes','terminal_atoms')})
            rows.append(row)
            if save:samples[f'{method}_{base["group"]}_{truth}_{amp}']=r
    write_csv(OUT/'joint_episodes.csv',rows)
    (OUT/'joint_example_paths.json').write_text(json.dumps(samples,separators=(',',':')),encoding='utf-8')
    assert source_hash==hashlib.sha256((OUT/'episodes.csv').read_bytes()).hexdigest()
    print('JOINT_COMPLETE',len(rows),'new records',round(perf_counter()-wall,1),'seconds; ORIGINAL_CSV_UNCHANGED',flush=True)

if __name__=='__main__':main()
