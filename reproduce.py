"""Reproduce into a separate output directory; shipped results stay read-only."""
import argparse, os, shutil, subprocess, sys
from pathlib import Path

ROOT=Path(__file__).resolve().parent

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=('smoke','summaries','full'))
    p.add_argument('--output',default='reproduced')
    a=p.parse_args()
    if a.mode=='smoke':
        subprocess.run([sys.executable,str(ROOT/'smoke_test.py')],check=True);return
    out=Path(a.output).resolve()
    if out==(ROOT/'results').resolve():raise SystemExit('Choose an output other than the shipped results directory.')
    if out.exists() and any(out.iterdir()):raise SystemExit('Output must be absent or empty; previous files will not be overwritten.')
    out.mkdir(parents=True,exist_ok=True)
    env=os.environ.copy();env['CRA_FI_RESULTS']=str(out)
    def run(name,*args):subprocess.run([sys.executable,str(ROOT/name),*args],env=env,check=True)
    if a.mode=='full':
        run('experiment.py','--reps','128')
        run('run_joint.py')
        run('final_experiment.py')
    else:
        for f in (ROOT/'results').iterdir():
            if f.suffix in ('.csv','.json'):shutil.copy2(f,out/f.name)
    run('final_analysis.py')
    run('export_tables.py')
    print('Derived results:',out)

if __name__=='__main__':main()
