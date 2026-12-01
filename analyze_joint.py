"""Paired evidence comparison and manuscript tables; never rewrites old results."""
from experiment import *

ORDER=('CRA','CRA_Pooled','CRA_InputAware','Gaussian_GLR_set')

def read_new():
    with (OUT/'joint_episodes.csv').open(encoding='utf-8-sig') as f:rows=list(csv.DictReader(f))
    for r in rows:
        for k in ('N','constant','rep','seed','correct','wrong','ambiguous','empty','true_excluded','unknown','time','state_updates','peak_state_bytes','terminal_atoms'):r[k]=int(r[k])
        for k in ('amplitude','seconds','max_step_seconds'):r[k]=float(r[k])
    return rows

def main():
    old=read_records();new=read_new();rows=[r for r in old if r['method'] in ('CRA','Gaussian_GLR_set')]+new
    assert len(new)==4224,'The fixed replay has not completed'
    keys=[tuple(r[k] for k in ('group','noise','N','constant','truth','amplitude','rep','method')) for r in rows]
    assert len(keys)==len(set(keys))
    assert all(sum(r[k] for k in ('correct','wrong','ambiguous','empty'))==1 for r in rows)
    summary=summarize(rows)
    grouped=defaultdict(list)
    for r in rows:grouped[tuple(r[k] for k in ('group','noise','N','constant','truth','amplitude','method'))].append(r)
    for row in summary:
        rs=grouped[tuple(row[k] for k in ('group','noise','N','constant','truth','amplitude','method'))]
        timing=[r for r in rs if r['rep']!=0]
        row['median_seconds']=float(np.median([r['seconds'] for r in timing]))
        row['max_step_seconds']=max(r['max_step_seconds'] for r in timing)
        row['median_state_updates']=float(np.median([r['state_updates'] for r in rs]))
    write_csv(OUT/'joint_comparison.csv',summary)
    bycase=defaultdict(dict)
    for r in rows:bycase[tuple(r[k] for k in ('group','noise','N','constant','truth','amplitude','rep'))][r['method']]=r
    paired_groups=defaultdict(list)
    for key,methods in bycase.items():
        assert set(methods)==set(ORDER)
        for comparator in ('CRA','CRA_Pooled','Gaussian_GLR_set'):
            paired_groups[key[:-1]+(comparator,)].append((methods['CRA_InputAware'],methods[comparator]))
    paired=[]
    for key,pairs in paired_groups.items():
        row=dict(zip(('group','noise','N','constant','truth','amplitude','comparator'),key))
        row.update(episodes=len(pairs),joint_only_correct=sum(a['correct'] and not b['correct'] for a,b in pairs),
                   comparator_only_correct=sum(b['correct'] and not a['correct'] for a,b in pairs),
                   joint_wrong=sum(a['wrong'] for a,b in pairs),comparator_wrong=sum(b['wrong'] for a,b in pairs),
                   labels_disagree=sum(a['labels']!=b['labels'] for a,b in pairs))
        row['correct_difference_pp']=100*(row['joint_only_correct']-row['comparator_only_correct'])/len(pairs)
        paired.append(row)
    write_csv(OUT/'joint_paired.csv',paired)
    inputs=[]
    for constant in (0,1):
        for truth,amp in [('B',-.7),('G',.7)]:
            for method in ORDER:
                rs=[r for r in rows if r['noise']=='gaussian' and r['N']==128 and r['constant']==constant and r['truth']==truth and r['amplitude']==amp and r['rep']<64 and r['method']==method]
                assert len(rs)==64
                inputs.append(dict(constant=constant,truth=truth,amplitude=amp,method=method,episodes=64,
                    **{k:sum(r[k] for r in rs) for k in ('correct','wrong','ambiguous','empty','true_excluded')}))
    write_csv(OUT/'joint_input_comparison.csv',inputs)
    def cell(law,truth,amp,method,group='main'):
        return next(r for r in summary if r['noise']==law and r['truth']==truth and r['amplitude']==amp and r['method']==method and r['group']==group)
    lines=['# CRA-FI：一次输入感知证据改进的实际结果','',
      '原有2,112段、10,560条记录全部保留。本轮仅回放同一批输入与底噪，为普通合并和输入感知两个新证据增加4,224条记录。'
      '旧CRA与GLR直接复用；没有改幅值、T=320、α=0.05或混合权重。','',
      '## 主比较：正确唯一隔离 / 全部诊断段','',
      '|噪声|类别|幅值|原CRA|普通合并|输入感知|Gaussian GLR|','|---|---|---:|---:|---:|---:|---:|']
    tex=[r'\subsection{Input-aware evidence and diagnostic power}',
         'The replay retained every original observation budget and used a fixed equal-weight portfolio. '
         'Table~\\ref{tab:joint} separates the effect of pooling ranks from that of encoding input level.',
         r'\begin{table}[H]\centering\small',r'\caption{Correct unique isolations out of 128 episodes per main condition. '
         r'All methods may retain ambiguity. Stratified denotes the original CRA-FI.}\label{tab:joint}',
         r'\begin{tabular}{llrrrrr}\toprule',r'Noise & Class & Severity & Stratified & Pooled & Input-aware & GLR\\\midrule']
    for law in ('gaussian','t5'):
        for truth,amp in [('H',0.),('B',-.4),('B',-1.),('G',.3),('G',.7)]:
            rs=[cell(law,truth,amp,m) for m in ORDER]
            lines.append('|'+ '|'.join([law,truth,str(amp)]+[f'{r["correct"]}/{r["episodes"]}' for r in rs])+'|')
            tex.append(('Gaussian' if law=='gaussian' else r'$t_5$')+f' & {truth} & {amp:g} & '+' & '.join(str(r['correct']) for r in rs)+r'\\')
    tex += [r'\bottomrule\end{tabular}\end{table}']
    tex += [r'\begin{table}[H]\centering\small',
         r'\caption{Input-aware outcomes and time score in the main conditions. '
         r'Wrong denotes wrong unique isolation. The time score assigns $T=320$ '
         r'to every episode without correct unique isolation.}\label{tab:risk}',
         r'\begin{tabular}{llrrrrr}\toprule',
         r'Noise & Class & Severity & Wrong & Ambiguous & Empty & Mean time score\\\midrule']
    for law in ('gaussian','t5'):
        for truth,amp in [('H',0.),('B',-.4),('B',-1.),('G',.3),('G',.7)]:
            r=cell(law,truth,amp,'CRA_InputAware')
            tex.append(('Gaussian' if law=='gaussian' else r'$t_5$')+f' & {truth} & {amp:g} & {r["wrong"]} & {r["ambiguous"]} & {r["empty"]} & {r["restricted_time_mean"]:.1f}'+r'\\')
    tex += [r'\bottomrule\end{tabular}\end{table}']
    joint=[r for r in rows if r['method']=='CRA_InputAware']
    totals={m:{k:sum(r[k] for r in rows if r['method']==m) for k in ('correct','wrong','ambiguous','empty','true_excluded','unknown')} for m in ORDER}
    lines+=['','## 全部条件的结果计数','',
            '|方法|正确唯一|错误唯一|歧义|空集|真类排除|数值未决|','|---|---:|---:|---:|---:|---:|---:|']
    for m,d in totals.items():lines.append('|'+ '|'.join([m]+[str(d[k]) for k in ('correct','wrong','ambiguous','empty','true_excluded','unknown')])+'|')
    lines+=['','不同条件复用底噪，总计数是描述性汇总，不作为2,112个相互独立样本计算总体二项区间。'
            '各条件的比例及Wilson区间在 joint_comparison.csv；配对正确数与差值在 joint_paired.csv。','',
            '## 恒定输入与同幅值变化输入','',
            '|输入|真类|方法|正确唯一|错误唯一|歧义|空集|','|---|---|---|---:|---:|---:|---:|']
    for r in inputs:
        if r['method'] in ('CRA','CRA_InputAware'):
            lines.append('|'+ '|'.join(['恒定' if r['constant'] else '变化',r['truth'],r['method']]+[str(r[k]) for k in ('correct','wrong','ambiguous','empty')])+'|')
    lines+=['','## 其他噪声：改进后的正确唯一隔离','',
            '|噪声|真类|幅值|原CRA|普通合并|输入感知|GLR|','|---|---|---:|---:|---:|---:|---:|']
    for law in ('exp','skew_mix'):
        for truth,amp in [('H',0.),('B',-1.),('G',.7)]:
            rs=[cell(law,truth,amp,m,'noise_extension') for m in ORDER]
            lines.append('|'+ '|'.join([law,truth,str(amp)]+[f'{r["correct"]}/{r["episodes"]}' for r in rs])+'|')
    gauss_b=cell('gaussian','B',-1.,'CRA_InputAware');gauss_g=cell('gaussian','G',.7,'CRA_InputAware')
    tex += [f'For Gaussian bias of $b=-1$, input-aware evidence correctly isolated {gauss_b["correct"]}/128 episodes, '
            f'compared with 24/128 for the stratified baseline. For gain loss $\\gamma=0.7$, the corresponding '
            f'counts were {gauss_g["correct"]}/128 and 37/128. '
            'The Gaussian GLR comparator remained a stronger isolator in these conditions.']
    weak=[cell(law,truth,amp,'CRA_InputAware') for law in ('gaussian','t5') for truth,amp in [('B',-.4),('G',.3)]]
    tex += ['The weak-severity conditions remained difficult: the input-aware correct-isolation counts '
            'were '+', '.join(str(r['correct'])+'/128' for r in weak)+
            ' for Gaussian bias, Gaussian gain, $t_5$ bias and $t_5$ gain, respectively. '
            'Thus the evidence redesign must be assessed together with the remaining ambiguity rather than by wrong-isolation counts alone.']
    constant=[r for r in inputs if r['constant'] and r['method']=='CRA_InputAware']
    tex += [r'\subsection{Ambiguity and diagnostic risk}',
            'The observationally identical constant-input controls retained ambiguity in '
            + ' and '.join(str(r['ambiguous'])+'/64' for r in constant)+
            ' episodes for the two true-class labels. '
            f'Across all replayed conditions, input-aware evidence produced {totals["CRA_InputAware"]["wrong"]} wrong singletons, '
            f'{totals["CRA_InputAware"]["empty"]} empty sets and {totals["CRA_InputAware"]["ambiguous"]} ambiguous outcomes. '
            'These are descriptive counts across paired scenarios, not independent-binomial evidence for a zero error probability.']
    tex += [r'\subsection{Noise-law comparisons and computational cost}',
            'For gain loss at $\\gamma=0.7$, input-aware evidence correctly isolated all 64 episodes '
            'under centered exponential noise and all 64 under the skew mixture; the original counts '
            'were 59/64 and 44/64. For bias at $b=-1$, it correctly isolated 53/64 in each noise family, '
            'compared with 52/64 and 33/64 originally. Gaussian GLR correctly isolated '
            '64/64 gain episodes in each family and 61/64 and 62/64 bias episodes, respectively.']
    times={m:float(np.median([r['seconds'] for r in rows if r['group']=='main' and r['rep']>0 and r['method']==m])) for m in ORDER}
    tex += [f'Across the main conditions, the measured median CPU elapsed time per episode was '
            f'{times["CRA_InputAware"]:.3f} s for input-aware evidence, {times["CRA"]:.3f} s for the stratified '
            f'baseline and {times["Gaussian_GLR_set"]:.3f} s for Gaussian GLR. '
            'These measurements include each method\'s first-decision stopping rule and exclude JIT warmup.']
    (OUT/'joint_results.tex').write_text('\n'.join(tex)+'\n',encoding='utf-8')
    lines+=['','## 数据与计算口径','',
            f'- 主条件单段运行时间中位数：原CRA {times["CRA"]:.3f}s，普通合并 {times["CRA_Pooled"]:.3f}s，输入感知 {times["CRA_InputAware"]:.3f}s，GLR {times["Gaussian_GLR_set"]:.3f}s；包含各自首次决策停止规则。',
            '- 新增机制仅完成352项针对性核对；没有重跑原10,542项旧检查。',
            '- 新增Numba内核最终使用标量元组，避免每个原子创建临时数组；本轮正式结果统一使用该实现。',
            '- 时间排除JIT预热；计算汇总对所有方法都排除rep=0的示例导出段，诊断计数保留全部段。',
            '- 数学表示精确；程序仍为浮点事件和浮点财富，不声称逐轨迹精确算术认证。',
            '- 真实幅值保留概率、错误唯一隔离概率控制来自共同秩信息结构及Ville界，不来自本轮的小样本错误率。']
    lines+=['','## 数学依据与方法定版','',
            '两通道均使用共同的未编码秩历史 S，特征为 z 与 qz，固定等权相加。'
            '共同秩信息结构下，两通道分别为非负鞅，其混合沿用阈值20；不需要独立性或额外分配误报预算。',
            '方法稿还给出一个任务相关结果：两输入下，位置与输入对比的总体秩效应同时为零，当且仅当两个残余位置偏移均为零。'
            '错误类别的紧幅值域上具有正的总体效应分离；这是总体可分离性，不是固定N和T下的功效保证。',
            '最终证据后端固定为输入感知等权混合。普通合并作为消融，原分层版作为历史基准；本轮不再搜索其他特征、权重或财富后端。'
            '弱偏置仍困难，GLR仍有性能优势，正文保留这些结果。下一阶段仅围绕已固定方法完成正式比较、图表和文章，不重启选题筛选。','',
            '## 工业数据核查','',
            '- [DAMADICS机制资料](https://onlinelibrary.wiley.com/doi/10.1155/2011/453169)提供CV等输入及X、F等输出，'
            '但不能仅按故障名称断言满足本稿的标量创新偏置/固定增益损失模型；已有F2特征也未保留同步输入。',
            '- [TCLab官方执行器监控示例](https://apmonitor.com/pds/index.php/Main/ActuatorMonitor)提供温度及加热输入，'
            '其公开示例标签是开/关加热状态，尚不能当作真实偏置和连续增益损失的配对真值。',
            '本轮未找到并完成机制核实的真实工业隔离案例，因此未生成工业实验结果。'
            '将软件注入偏置/增益损失的回放称为真实工业故障会改变证据性质，本轮没有这样处理。']
    (Path(__file__).parent/'JOINT_RESULTS.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print('JOINT_ANALYSIS_COMPLETE',len(rows),'comparison records',totals)

if __name__=='__main__':main()
