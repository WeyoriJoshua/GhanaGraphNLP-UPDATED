"""One-command Batch A runner: verify code, execute/resume, audit, bundle."""
import argparse, hashlib, os, subprocess, sys
from pathlib import Path

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--archive',type=Path,default=Path('New folder.zip'));p.add_argument('--cache',type=Path,default=Path('outputs/P2_REV_02B_full'));p.add_argument('--normalization',type=Path,default=Path('outputs/P2_REV_04B_normalization/NORMALIZATION_STATUS.json'));p.add_argument('--output',type=Path,default=Path('outputs/P2_REV_BATCH_A'));p.add_argument('--engine',type=Path,default=Path('P2_REV_02A_engine'));p.add_argument('--allow-smoke',action='store_true');a=p.parse_args()
    here=Path(__file__).resolve().parent
    for line in (here/'SHA256SUMS.txt').read_text(encoding='utf-8').splitlines():
        h,n=line.split('  ',1)
        if hashlib.sha256((here/n).read_bytes()).hexdigest()!=h:raise RuntimeError('Package integrity failed: '+n)
    for f in [a.archive,a.cache/'CONFIG.json',a.cache/'RUN_STATUS.json',a.normalization,a.engine/'score_engine.py']:
        if not f.is_file():raise FileNotFoundError(f'Expected prior artifact: {f}')
    env=os.environ.copy()
    for n in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:env[n]='1'
    args=[sys.executable,'-u',str(here/'batch_a.py'),str(a.archive),str(a.cache),'--normalization',str(a.normalization),'--output',str(a.output),'--engine',str(a.engine),'--bootstrap','2000']
    if a.allow_smoke:args.append('--allow-smoke')
    subprocess.run(args,check=True,env=env)
    out=a.output.parent/(a.output.name+'_RESULTS.zip')
    subprocess.run([sys.executable,'-u',str(here/'verify_results.py'),str(out),'--attach'],check=True,env=env)
    print('\nBATCH_A_VERIFIED_RESULTS:',out.resolve(),flush=True)
if __name__=='__main__':main()
