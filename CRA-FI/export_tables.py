"""Generate the two external manuscript tables from the selected CSV results."""
from pathlib import Path
import csv,json,statistics,os
R=Path(__file__).resolve().parent
DATA=Path(os.environ.get('CRA_FI_RESULTS',str(R/'results')))
F=DATA.parent if DATA.name=='results' else DATA
TABLE_DIR=DATA
def load(name):
    with (DATA/name).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
summary=load('final_summary.csv');rows=load('final_comparison.csv');nums=json.loads((DATA/'paper_numbers.json').read_text())
methods=['CRA_InputAware','Grid9_InputAware','Grid65_InputAware','Plugin_InputAware','Gaussian_GLR_set']
short=['CRA-FI','Grid9','Grid65','Plug-in','Gaussian GLR']

def find(law,truth,amp,m,group):
    return next(x for x in summary if x['noise']==law and x['truth']==truth and float(x['amplitude'])==amp and x['method']==m and x['group']==group)

table2=[r'\begin{table}[!htbp]\centering\footnotesize',
    r'\caption{Final-backend diagnostic outcomes. Entries are correct/wrong/ambiguous/empty counts, with every episode in the denominator. R denotes replayed development scenarios; C denotes new-seed confirmation. The five methods receive identical observations within a scenario.}\label{tab:performance}',
    r'\setlength{\tabcolsep}{3pt}\begin{tabular}{lllrrrrr}\toprule',
    r'Noise & Truth & Set ($n$) & CRA-FI & Grid9 & Grid65 & Plug-in & GLR\\\midrule']
for law in ('gaussian','t5','exp','skew_mix'):
    configs=[('H',0.),('B',-.4),('B',-1.),('G',.3),('G',.7)] if law in ('gaussian','t5') else [('H',0.),('B',-1.),('G',.7)]
    for truth,amp in configs:
        group='main' if law in ('gaussian','t5') else 'noise_extension'
        rr=[find(law,truth,amp,m,group) for m in methods]
        ln={'gaussian':'Gaussian','t5':r'$t_5$','exp':'Exponential','skew_mix':'Skew mixture'}[law]
        label='H' if truth=='H' else f'{truth}({amp:g})'
        vals=['/'.join(x[k] for k in ('correct','wrong','ambiguous','empty')) for x in rr]
        table2.append(f'{ln} & {label} & R ({rr[0]["episodes"]}) & '+' & '.join(vals)+r'\\')
table2.append(r'\midrule')
for law in ('gaussian','t5'):
    for truth,amp in [('H',0.),('B',-.973),('G',.643)]:
        rr=[find(law,truth,amp,m,'confirmation') for m in methods]
        ln='Gaussian' if law=='gaussian' else r'$t_5$';label='H' if truth=='H' else f'{truth}({amp:g})'
        table2.append(f'{ln} & {label} & C (32) & '+' & '.join('/'.join(x[k] for k in ('correct','wrong','ambiguous','empty')) for x in rr)+r'\\')
table2 += [r'\bottomrule\end{tabular}\end{table}']
(TABLE_DIR/'table2.tex').write_text('\n'.join(table2),encoding='utf-8')
table3=[r'\begin{table}[!htbp]\centering\small',
 r'\caption{Time and computational cost in the Gaussian and $t_5$ main conditions (1,280 episodes per method). The time score assigns 320 observations to every episode without a correct singleton. Correct-time medians describe successful cases only. Rank-method timings sum candidate updates through the first decision and exclude common-prefix continuation; GLR timings cover its analytic interval solver. These are local elapsed-time measurements.}\label{tab:cost}',
 r'\setlength{\tabcolsep}{4pt}\begin{tabular}{lrrrr}\toprule',
 r'Method & \shortstack{Update/solver\\time (ms)} & \shortstack{Correct-time\\median} & \shortstack{Mean time\\score} & \shortstack{Median cell\\updates}\\\midrule']
for m,label in zip(methods,short):
    rr=[x for x in rows if x['method']==m and x['group']=='main']
    ms=statistics.median(float(x['seconds']) for x in rr)*1000
    ct=statistics.median(int(x['time']) for x in rr if int(x['correct']))
    score=statistics.mean(int(x['time']) if int(x['correct']) else 320 for x in rr)
    work=statistics.median(int(x['state_updates']) for x in rr)
    table3.append(f'{label} & {ms:.2f} & {ct:g} & {score:.1f} & '+(f'{work:,.0f}' if work else '--')+r'\\')
table3 += [r'\bottomrule\end{tabular}\end{table}']
(TABLE_DIR/'table3.tex').write_text('\n'.join(table3),encoding='utf-8')

