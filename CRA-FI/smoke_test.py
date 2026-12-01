"""Small installation/replay check; never writes the archived results."""
from pathlib import Path
import csv, json, hashlib, importlib
import numpy as np
from final_experiment import replay, data_for
from experiment import glr, diagnose

ROOT=Path(__file__).resolve().parent

def main():
    frozen=ROOT/'results'
    before={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in frozen.glob('*.csv')}
    for name in ('core','joint_evidence','check_core','check_joint','analyze_joint','final_analysis','matplotlib','pypdf'):
        importlib.import_module(name)
    with (frozen/'final_comparison.csv').open(encoding='utf-8-sig') as f:
        records=list(csv.DictReader(f))
    assert len(records)==11520
    assert all(sum(int(r[k]) for k in ('correct','wrong','ambiguous','empty'))==1 for r in records)
    base=next(r for r in records if r['method']=='CRA_InputAware' and r['noise']=='gaussian'
              and r['group']=='main' and r['truth']=='G' and float(r['amplitude'])==.7 and int(r['rep'])==0)
    meta={k:base[k] for k in ('group','noise','N','constant','truth','amplitude','rep','seed')}
    for k in ('N','constant','rep','seed'):meta[k]=int(meta[k])
    meta['amplitude']=float(meta['amplitude'])
    ref,z,u=data_for(meta)
    rows,_,mismatches,_=replay(ref,z,u,meta)
    assert mismatches==0
    for r in rows:
        expected=next(x for x in records if x['method']==r['method'] and
                      all(str(x[k])==str(base[k]) for k in meta))
        assert (r['labels'],r['time'])==(expected['labels'],int(expected['time']))
    q=json.loads((frozen/'protocol.json').read_text())['glr_cutoffs'][str((128,False))]
    result=glr(ref,z,u,q)
    expected=next(x for x in records if x['method']=='Gaussian_GLR_set' and
                  all(str(x[k])==str(base[k]) for k in meta))
    assert (result['labels'],result['time'])==(expected['labels'],int(expected['time']))
    # Exercise the retained stratified ablation paths only on a short prefix.
    for method in ('CRA','Grid9','Grid65','Plugin'):
        diagnose(ref[:12],z[:40],u[:40],method)
    from joint_evidence import diagnose_joint
    diagnose_joint(ref[:12],z[:40],u[:40],False)
    after={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in frozen.glob('*.csv')}
    assert before==after
    print('SMOKE PASS: imports, 11520 archived rows, five-method frozen-episode replay,')
    print('short ablation paths and unchanged archived CSVs. No formal experiment suite rerun.')

if __name__=='__main__':main()
