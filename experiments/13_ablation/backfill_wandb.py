"""Backfill a finished/inactive arm only; never run alongside its writer."""
import argparse,json
from pathlib import Path
import wb
p=argparse.ArgumentParser();p.add_argument('--output',required=True);a=p.parse_args()
out=Path(a.output);cfg=json.loads((out/'config.json').read_text())
run=wb.start(out,cfg['arm'],cfg['phase'],cfg)
for f in sorted(out.glob('result_*.json')):
 row=json.loads(f.read_text())
 if row['step']>=run.step:wb.log(run,row)
run.finish()
