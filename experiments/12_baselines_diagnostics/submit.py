"""Submit additive, dependency-gated backfill and future comparison jobs exactly once."""
import json,subprocess
from pathlib import Path
out=Path('/scratch/wz2999/experiments/hres_diagnostics');manifest=out/'jobs.json';assert not manifest.exists(),'Inspect existing manifest before submitting again'
main=json.loads(Path('/scratch/wz2999/experiments/hres_md10ps_h200/jobs.json').read_text());jobs={int(x['end']):str(x['job']) for x in main['segments']}
record=dict(pilot='19603415',audit='19603416',snapshot_end=1900,target_end=10000,stages=[])
def save():manifest.write_text(json.dumps(record,indent=2)+'\n')
def submit(script,deps,args=(),extra=()):
 cmd=['sbatch','--parsable','--dependency=afterok:'+':'.join(deps),*extra,'experiments/12_baselines_diagnostics/'+script,*args]
 r=subprocess.run(cmd,text=True,capture_output=True,check=True);return r.stdout.strip().split(';')[0]
save();previous=record['pilot']
for start,end in [(1,1900),(1901,2000)]+[(n-499,n) for n in range(2500,10001,500)]:
 blocks=(end-start+100)//100;deps=[previous]
 if end>=2000:deps.append(jobs[end])
 array=submit('array.sbatch',deps,['--start',str(start),'--end',str(end)],['--array',f'0-{3*blocks-1}%4'])
 stage=dict(start=start,end=end,array_job=array);record['stages'].append(stage);save()
 summary=submit('summary.sbatch',[array,record['audit']],extra=['--time=00:30:00']);stage['summary_job']=summary;previous=summary;save();print(start,end,array,summary,flush=True)
record['status']='submitted; later stages depend on production trajectory and previous diagnostic stage';save()
