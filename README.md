# CRA-FI

**Exact sequential fault isolation under continuous fault-severity uncertainty**  
Yiming Sun and Chunyan Wang · manuscript prepared for *Signal Processing*

CRA-FI maintains a set of compatible physical fault classes and continuous
severity values. It combines complete historical rank atoms with a fixed
half-location, half-input-contrast wealth mixture. The code includes the
actual study implementations and archived episode-level results; it does
not require a checkout of the earlier EP-PRM project or external datasets.

This is a **source-available research release**, not a permissively licensed
open-source package. The authors reserve rights to original material. See
[COPYRIGHT](COPYRIGHT) before using, modifying or redistributing it. The
third-party style module retains its MIT license. Public visibility or a
citation does not by itself grant a reuse license.

## Method and scope

The candidate dictionary contains healthy innovations (`H`), negative additive
bias (`B`, severity [-2, -0.15]), and input-gain loss (`G`, severity [0.15, 1]).
A prespecified two-level input supplies diagnostic excitation. Both wealth
channels center their features with the **same raw rank history**; their
wealths are averaged, not multiplied. Historical threshold crossings remove
severities permanently, including any descendant atoms. Singleton, ambiguous
and empty class sets have different decision meanings.

The risk statement assumes a known nominal predictor, a fixed diagnostic
start, one stable in-dictionary fault and severity, deterministic inputs,
and continuous iid corrected innovations matching the independent healthy
reference. It is marginal over the reference. The partition/state-transfer
results use exact arithmetic; the production implementation uses binary64.

## Install

Tested with 64-bit Python 3.13.15 on Windows, NumPy 2.5.5, Numba 0.68.1,
Matplotlib 3.11.2 and pypdf 6.21.4. Dependencies were installed into a fresh
virtual environment for the release check. Other platforms have not been
independently validated. No GPU or training service is used.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
python reproduce.py smoke
```

The smoke check reads all 11,520 final comparison records, replays one frozen
320-step episode with the five final methods, exercises the short ablation
paths, and confirms that archived CSVs are unchanged. It does not rerun the
formal suite. The first invocation includes Numba compilation.

## Repository structure

| File or directory | Purpose |
| --- | --- |
| `core.py` | Signed-score root geometry, complete atoms, original stratified evidence and retained baseline implementations |
| `joint_evidence.py` | Shared-history pooled and input-aware evidence; continuous severity and irreversible pruning |
| `experiment.py` | Noise generators, original paired protocol, continuous-domain Gaussian GLR and fixed calibration seeds |
| `run_joint.py` | Pooled/input-aware evidence ablation on the archived episode protocol |
| `final_experiment.py` | Same-backend CRA, Grid9, Grid65, plug-in, common-prefix analysis and locked new-seed confirmation |
| `final_analysis.py`, `export_tables.py` | Aggregate recorded outcomes and rebuild the manuscript tables |
| `make_figures.py`, `assemble_figures.py` | Figure panels and editable vector assembly |
| `draw_figure1.py` | Mathematical architecture schematic; no experimental outcomes generated |
| `results/` | Archived per-episode records, fixed protocols, figure trace data and derived tables |
| `figures/` | Paper PDF/SVG figures |
| `reference/atom_exact.py` | Self-contained rational reference from the authors' earlier EP-PRM framework |
| `check_core.py`, `check_joint.py` | Focused reference checks used by full regeneration |
| `smoke_test.py`, `reproduce.py` | Installation check and output-isolated reproduction entry points |

## Reproduce summaries without new simulation

```bash
python reproduce.py summaries --output reproduced
```

Use an absent or empty output directory. The command copies the released
records there, recomputes summaries, common-prefix omission counts and the
two external manuscript tables, and leaves `results/` unchanged.

## Full experiment regeneration (optional, CPU)

```bash
python reproduce.py full --output reproduced_full
```

This explicitly runs the complete original paired protocol, evidence
ablation, matched-backend comparison and locked confirmation. It is not
needed to read the archived results. The original GLR cutoff calibration
uses 4,096 Gaussian null simulations per input/reference configuration.
The confirmation fixes b=-0.973, gamma=0.643 and new seeds before evaluation;
no outcome-based parameter selection is performed. Runtime measurements
will vary with hardware, operating system and software. Do not interpret
elapsed times as bitwise reproducibility targets.

The generated output directory contains the complete run products. The
manuscript plotting scripts default to the shipped `results/`; to plot a
fully regenerated run, work in a separate copy and replace that copy's
`results/` with the generated results. Do not replace the archived originals.

## Regenerate the paper figures

```bash
python make_figures.py
python assemble_figures.py
```

Figure 1 is generated directly; Figures 2–5 are assembled from individual
panels. PDF and SVG text remain editable. Arial reproduces the paper's
intended typography; DejaVu Sans is a fallback where Arial is unavailable.
No licensed fonts or reference-paper figures are redistributed.
To redraw only the architecture, use `python draw_figure1.py`.

## Archived results

The development/replay suite contains 2,112 condition-specific episodes
from 512 independent base seeds. Fault scenarios share noise within a seed.
The locked confirmation contains 192 scenarios from 64 new base seeds,
not 192 mutually independent base-noise realizations. N=128 and T=320 are
the main budgets; the protocol files specify the other declared conditions.

Counts below are correct singleton / wrong singleton / ambiguous / empty.

| Final method | Replay, n=2,112 | Confirmation, n=192 |
| --- | ---: | ---: |
| CRA input-aware | 830 / 11 / 1270 / 1 | 112 / 1 / 79 / 0 |
| Grid9 input-aware | 900 / 10 / 1199 / 3 | 118 / 1 / 73 / 0 |
| Grid65 input-aware | 836 / 10 / 1263 / 3 | 113 / 1 / 78 / 0 |
| Plug-in input-aware | 969 / 96 / 1028 / 19 | 125 / 6 / 60 / 1 |
| Continuous Gaussian GLR | 1142 / 16 / 935 / 19 | 149 / 3 / 40 / 0 |

The fine grid closely matches CRA decisions in these data, and neither grid
has more aggregate wrong singletons than CRA. The exact method preserves
the specified continuum compatibility semantics; it does not establish
universal classification dominance. The Gaussian GLR remains the strongest
overall comparator. `grid_omissions.csv` distinguishes common-prefix events
before both deployed decisions from counterfactual continuation.
`feature_path.json` is the deterministic first-omission example used by
Figure 4; its true class is healthy and the displayed alternatives are gain-loss
amplitudes. The plot is not a true-severity coverage success case.

## Provenance, citation and release

Fixed seeds and calibration choices are in `protocol.json`,
`joint_protocol.json` and `final_protocol.json`. `environment.json` records
the earlier benchmark environment; its timing note applies to that earlier
baseline stage, whereas final costs are the first-decision update times in
`final_comparison.csv`. The checksum manifest covers the distributed files.

The preceding complete-rank-atom framework is cited in `references.bib` and
is distinct from this fault-isolation study. `CITATION.cff` describes this
software and the unpublished CRA-FI manuscript; no publication DOI or
acceptance is claimed. The intended repository is
https://github.com/sming7761-commits/CRA-FI . This archive itself does not
publish a repository or establish that the URL is already accessible.
