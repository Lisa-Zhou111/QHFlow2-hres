import json,statistics
from pathlib import Path
root=Path('/scratch/wz2999/experiments/ablation');report={};passed=True
for arm in 'ABCDE':
 rows=[json.loads((root/'pilot'/arm/f'result_{i:05d}.json').read_text()) for i in range(1,51)]
 ok=all(r['converged'] and r['consistent'] for r in rows);s=dict(converged=sum(r['converged'] for r in rows),consistent=sum(r['consistent'] for r in rows),mean_cycles=statistics.mean(r['cycles'] for r in rows))
 if arm!='E':
  ratios=[r['loss_ratio'] for r in rows];s.update(median_loss_ratio=statistics.median(ratios),fraction_loss_decreased=sum(x<1 for x in ratios)/50,max_gradient_norm=max(r['gradient_norm_max'] for r in rows),mean_clip_fraction=statistics.mean(r['gradient_clip_fraction'] for r in rows),min_predicted_gap=min(r['predicted_gap_hartree'] for r in rows))
  ok &= all(r['gradients_finite'] for r in rows) and 0<s['max_gradient_norm']<1e8 and s['min_predicted_gap']>1e-7
  if arm in 'BCD':ok &= s['median_loss_ratio']<1 and s['fraction_loss_decreased']>=.6 and s['mean_clip_fraction']<.95
 s['passed']=ok;report[arm]=s;passed &=ok
out=dict(passed=passed,arms=report,note='Gate checks within-frame post-update loss, not held-out generalization. Full300 restarts same initial weights for all A-D.');(root/'pilot_gate.json').write_text(json.dumps(out,indent=2));print(json.dumps(out),flush=True)
assert passed,'Pilot gate failed: inspect before submitting/releasing full experiment'
