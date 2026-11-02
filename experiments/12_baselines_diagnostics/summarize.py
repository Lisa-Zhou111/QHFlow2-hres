"""Matched-frame comparisons and within-method correlations, no independent-frame p-values."""
import argparse,json,csv
from pathlib import Path
import numpy as np
from scipy.stats import pearsonr,spearmanr
from core import METHODS,atomic_json
p=argparse.ArgumentParser();p.add_argument('--output',default='/scratch/wz2999/experiments/hres_diagnostics');a=p.parse_args();root=Path(a.output)
by={m:{int(p.stem):json.loads(p.read_text()) for p in (root/'records'/m).glob('*.json')} for m in METHODS}
common=sorted(set.intersection(*(set(d) for d in by.values()))-{1})
metrics=['initial_h_rmse_hartree','h_orthogonal_rmse_hartree','h_ov_error_norm','h_gap_weighted_ov_norm','initial_density_error','initial_scf_residual_norm','initial_scf_residual_orthogonal_per_electron','initial_fock_rmse_hartree']
summary=[];corr=[]
for m in METHODS:
 rows=[by[m][i] for i in common];good=[r for r in rows if r['converged']]
 s=dict(method=m,attempted=len(rows),converged=len(good),consistent=sum(r['consistent'] for r in rows),force_checked=sum(r['force_checked'] for r in rows),convergence_rate=len(good)/len(rows) if rows else None,cycles_mean_success=float(np.mean([r['cycles'] for r in good])) if good else None,cycles_mean_all_attempts=float(np.mean([r['cycles'] for r in rows])) if rows else None)
 for k in metrics:
  vals=[r[k] for r in rows if r.get(k) is not None];s[k+'_mean']=float(np.mean(vals)) if vals else None
 summary.append(s)
 for k in metrics:
  rr=[r for r in good if r.get(k) is not None];x=np.array([r[k] for r in rr]);y=np.array([r['cycles'] for r in rr]);valid=len(rr)>=3 and np.ptp(x)>0 and np.ptp(y)>0
  corr.append(dict(method=m,metric=k,n=len(rr),pearson=float(pearsonr(x,y).statistic) if valid else None,spearman=float(spearmanr(x,y).statistic) if valid else None,scope='within method; converged frames only; descriptive serially correlated trajectory'))
paired=[]
for m in METHODS[1:]:
 rr=[(by['online'][i],by[m][i]) for i in common if by['online'][i]['converged'] and by[m][i]['converged']]
 d=np.array([x['cycles']-y['cycles'] for x,y in rr]);paired.append(dict(comparator=m,n=len(rr),online_fewer=int((d<0).sum()),equal=int((d==0).sum()),online_more=int((d>0).sum())))
trend=[]
for start in range(1,max(common,default=0)+1,500):
 for m in METHODS:
  rows=[by[m][i] for i in common if start<=i<start+500];good=[r for r in rows if r['converged']]
  if rows:trend.append(dict(method=m,start=start,end=start+499,n=len(rows),cycles_mean=float(np.mean([r['cycles'] for r in good])) if good else None,H_mean=float(np.mean([r['initial_h_rmse_hartree'] for r in rows])) if rows[0]['initial_h_rmse_hartree'] is not None else None,D_mean=float(np.mean([r['initial_density_error'] for r in rows])),residual_mean=float(np.mean([r['initial_scf_residual_orthogonal_per_electron'] for r in rows]))))
checks=[json.loads(p.read_text()) for p in (root/'ao_checks').glob('*.json')]
quality=dict(ao_checked_frames=len(checks),oracle_density_error_max=max((x['converged_h_to_d']['initial_density_error'] for x in checks),default=None),overlap_condition_max=max((x['overlap_condition'] for x in checks),default=None),signature_count=len(set(x['signature'] for x in checks)))
report=dict(common_frames=common,common_n=len(common),coverage={m:len(by[m]) for m in METHODS},methods=summary,correlations=corr,paired=paired,trend=trend,conversion_checks=quality,limitations=['Same trajectory, teacher-forced previous converged state','Step 1 extrapolation fallback excluded from comparisons','SAD and previous D have no predicted H: H RMSE is null, not zero','Initial residual uses physical F[D0], not predicted H','Old methods reuse historical SCF results; new baseline timing is not directly paired with historical timing','Force consistency checked only on selected new-baseline frames','No correlation significance claims: serial dependence and shared geometries'])
audit=root/'training_audit.json'
if audit.exists():report['training_audit']=json.loads(audit.read_text())
atomic_json(root/'diagnostic_summary.json',report)
flat=[dict(method=m,**{k:v for k,v in r.items() if k!='method' and not isinstance(v,(dict,list))}) for m in METHODS for r in by[m].values()]
if flat:
 fields=sorted(set().union(*(set(r) for r in flat)))
 with (root/'per_frame_diagnostics.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(flat)
def fmt(v):return '—' if v is None else f'{v:.6g}'
lines=['# Online SCF: added baselines and diagnosis','',f'Matched evaluated frames: {len(common)}. Frame IDs: '+(', '.join(map(str,common)) if len(common)<30 else f'{min(common)}–{max(common)} (matched IDs in diagnostic_summary.json)'),'','| Method | Converged / attempted | Mean SCF cycles (successes) | H RMSE / Ha | Initial D error | Initial physical residual (orthogonal / electron) |','|---|---:|---:|---:|---:|---:|']
for s in summary:lines.append(f"| {s['method']} | {s['converged']}/{s['attempted']} | {fmt(s['cycles_mean_success'])} | {fmt(s['initial_h_rmse_hartree_mean'])} | {fmt(s['initial_density_error_mean'])} | {fmt(s['initial_scf_residual_orthogonal_per_electron_mean'])} |")
lines+=['','## Within-method correlations with SCF cycles','','| Method | Metric | N | Pearson | Spearman |','|---|---|---:|---:|---:|']
for c in corr:lines.append(f"| {c['method']} | {c['metric']} | {c['n']} | {fmt(c['pearson'])} | {fmt(c['spearman'])} |")
lines+=['','## Conversion checks','',f"AO signature count: {quality['signature_count']}; checked frames: {quality['ao_checked_frames']}.",f"Maximum converged-H to saved-D error: {fmt(quality['oracle_density_error_max'])}.",f"Maximum overlap condition number: {fmt(quality['overlap_condition_max'])}.",'','## Limits','']+['- '+x for x in report['limitations']]
if len(common)<30:lines+=['','**Pilot only: this sample is too small for a stable correlation or performance conclusion.**']
if audit.exists():
 lines+=['','## Checkpoint audit','']
 for r in report['training_audit']['reports']:
  lines += [f"Checkpoint {r['step']}: next-frame prediction reproduced={r['next_prediction_reproduced']}, maximum difference={r['next_prediction_reproduction_max_abs_hartree']:.3g} Ha.",f"Same-frame H RMSE before/after original update: {r['pre_training_same_frame']['initial_h_rmse_hartree']:.6g} / {r['post_training_same_frame']['initial_h_rmse_hartree']:.6g}; D error: {r['pre_training_same_frame']['initial_density_error']:.6g} / {r['post_training_same_frame']['initial_density_error']:.6g}.",f"Gradients exist in eval mode: {r['eval_mode_gradients_present']}; finite: {r['all_gradients_finite']}. No production parameters changed."]
(root/'results.md').write_text('\n'.join(lines)+'\n')
print(json.dumps(dict(common_n=len(common),methods=summary,conversion_checks=quality)),flush=True)
