import argparse,os,subprocess,sys
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--start',type=int,required=True);p.add_argument('--end',type=int,required=True);a=p.parse_args()
# Each task covers at most 100 frames, one of the two baselines or the four historical diagnostics.
blocks=(a.end-a.start+100)//100;idx=int(os.environ['SLURM_ARRAY_TASK_ID']);group=idx//blocks;block=idx%blocks
assert 0<=group<3
start=a.start+block*100;end=min(a.end,start+99)
cmd=[sys.executable,str(Path(__file__).with_name('run.py')),'--start',str(start),'--end',str(end)]
if group<2:cmd+=['--mode','baseline','--method',['sad','linear_hamiltonian'][group]]
else:cmd+=['--mode','diagnostics']
subprocess.run(cmd,check=True)
