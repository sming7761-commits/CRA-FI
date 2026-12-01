"""Final paper tables and brief interpretation; all outcomes retained."""
from final_experiment import *

def load_csv(path):
    with path.open(encoding='utf-8-sig') as f:rows=list(csv.DictReader(f))
    integer=('N','constant','rep','seed','time','correct','wrong','ambiguous','empty','true_excluded','state_updates','unknown','peak_state_bytes','terminal_atoms')
    for r in rows:
        for k in integer:
            if k in r:r[k]=int(r[k])
        for k in ('amplitude','seconds','max_step_seconds'):
            if k in r:r[k]=float(r[k])
    return rows

CASE=('group','noise','N','constant','truth','amplitude','rep')
def key(r):return tuple(r[k] for k in CASE)

def main():
    new=load_csv(OUT/'final_new_records.csv');old=read_records()
    rows=new+[r for r in old if r['method']=='Gaussian_GLR_set']
    assert len(rows)==11520 and len({(key(r),r['method']) for r in rows})==11520
    from analyze_joint import read_new
    prior={key(r):r for r in read_new() if r['method']=='CRA_InputAware'}
    replayed=[r for r in new if r['method']=='CRA_InputAware' and r['group']!='confirmation']
    assert all((r['labels'],r['time'])==(prior[key(r)]['labels'],prior[key(r)]['time']) for r in replayed)
    summary=summarize(rows)
    for r in summary:r['mean_update_seconds']=r.pop('median_seconds')
    # Table field remains a median despite the generic legacy summarizer;
    # give it its accurate name for paper consumption.
    for r in summary:r['median_seconds']=r.pop('mean_update_seconds')
    write_csv(OUT/'final_summary.csv',summary)
    write_csv(OUT/'final_comparison.csv',rows)
    bymethod={(key(r),r['method']):r for r in new}
    events=load_csv(OUT/'grid_omissions.csv')
    for e in events:
        c=bymethod[key(e),'CRA_InputAware'];g=bymethod[key(e),e['grid']]
        cstop=c['time'] if len(c['labels'])<=1 else 321
        gstop=g['time'] if len(g['labels'])<=1 else 321
        e['before_both_first_decisions']=int(e['time']<=min(cstop,gstop))
    write_csv(OUT/'grid_omissions.csv',events)
    sample=json.loads((OUT/'final_examples.json').read_text(encoding='utf-8'))['first_omission']
    sample['selection']='First observed grid omission in fixed episode order; a geometric illustration, not a representative success case'
    sample['decisions']=[r for r in new if key(r)==key(sample['metadata'])]
    (OUT/'feature_path.json').write_text(json.dumps(sample,separators=(',',':')),encoding='utf-8')
    totals={m:{k:sum(r[k] for r in rows if r['method']==m and r['group']!='confirmation') for k in ('correct','wrong','ambiguous','empty','true_excluded')} for m in FINAL_METHODS}
    confirm={m:{k:sum(r[k] for r in rows if r['method']==m and r['group']=='confirmation') for k in ('correct','wrong','ambiguous','empty','true_excluded')} for m in FINAL_METHODS}
    stats=dict(existing=totals,confirmation=confirm,episodes=2304,grid_omissions={})
    for m in ('Grid9_InputAware','Grid65_InputAware'):
        ee=[e for e in events if e['grid']==m and e['before_both_first_decisions']]
        stats['grid_omissions'][m]=dict(class_prefix_events=len(ee),episodes=len({key(e) for e in ee}),
                                       true_class_events=sum(int(e['true_class']) for e in ee))
    (OUT/'paper_numbers.json').write_text(json.dumps(stats,indent=2),encoding='utf-8')
    print('FINAL_ANALYSIS',json.dumps(stats,ensure_ascii=False))

if __name__=='__main__':main()
