import json,os
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import spearmanr
from scipy.linalg import eigh
from core import *
lib.num_threads(4)
root=Path('/scratch/wz2999/experiments/hres_diagnostics');out=root/'analysis_00002_01000';out.mkdir(exist_ok=True)
by={m:{int(p.stem):json.loads(p.read_text()) for p in (root/'records'/m).glob('*.json')} for m in METHODS}
ids=list(range(2,1001));assert all(set(ids)<=set(by[m]) for m in METHODS)
keys=['initial_h_rmse_hartree','h_orthogonal_rmse_hartree','h_ov_error_norm','h_gap_weighted_ov_norm','h_vv_error_norm','initial_density_error','initial_scf_residual_orthogonal_per_electron','cycles']
summary={m:{k:float(np.mean([by[m][i][k] for i in ids])) if by[m][2].get(k) is not None else None for k in keys} for m in METHODS}
for m in METHODS:
 summary[m].update(converged=sum(by[m][i]['converged'] for i in ids),consistent=sum(by[m][i]['consistent'] for i in ids),max_final_energy_error=max(by[m][i]['energy_error_hartree'] for i in ids))
correlations={m:{k:float(spearmanr([by[m][i][k] for i in ids],[by[m][i]['cycles'] for i in ids]).statistic) for k in keys[:-1] if by[m][2].get(k) is not None} for m in METHODS}
ab=[]
for step in [100,500,1000]:
 ctx=prepare(step);n=ctx['nocc'];c=ctx['cr'];s=ctx['s'];ref=np.diag(ctx['er']);ne=ctx['mol'].nelectron
 for method in ['online','previous_hamiltonian','linear_hamiltonian']:
  dm,h,meta=guess(ctx,method);err=c.T@(h-ctx['f']['hamiltonian_hartree'])@c
  for mode in ['full','only_ov','only_vv','without_ov','without_vv']:
   e=err.copy()
   if mode=='only_ov':e[:n,:n]=0;e[n:,n:]=0
   if mode=='only_vv':e[:n,:]=0;e[:,:n]=0
   if mode=='without_ov':e[:n,n:]=0;e[n:,:n]=0
   if mode=='without_vv':e[n:,n:]=0
   ev,u=eigh(ref+e);p=2*u[:,:n]@u[:,:n].T;pref=np.diag([2]*n+[0]*(len(ev)-n))
   ab.append(dict(step=step,method=method,mode=mode,density_error=float(np.linalg.norm(p-pref)/ne),virtual_electrons=float(np.trace(p[n:,n:])),predicted_gap=float(ev[n]-ev[n-1])))
checks=[json.loads((root/'ao_checks'/f'{i:05d}.json').read_text()) for i in ids]
audit=json.loads((root/'training_audit.json').read_text())
quality=dict(max_oracle_D_error=max(x['converged_h_to_d']['initial_density_error'] for x in checks),max_overlap_condition=max(x['overlap_condition'] for x in checks),max_conversion_difference=max(by[m][i].get('pyscf_conversion_max_difference',0) for m in METHODS for i in ids))
result=dict(frames=ids,summary=summary,spearman=correlations,ablations=ab,quality=quality,training_audit=audit)
atomic_json(out/'analysis.json',result)
labels=dict(online='Online NN',frozen='Frozen NN',previous_density='Previous D',previous_hamiltonian='Previous H',sad='SAD',linear_hamiltonian='Linear H')
colors=dict(zip(METHODS,plt.cm.tab10.colors[:6]))
fig,axes=plt.subplots(2,2,figsize=(11,8))
for ax,k,title in zip(axes.flat,[keys[0],keys[5],keys[6],'cycles'],['AO Hamiltonian RMSE (Ha)','Initial density error','Physical SCF residual (orthogonal / electron)','SCF cycles']):
 for m in METHODS:
  if summary[m].get(k) is None:continue
  x=np.array(ids);y=np.array([by[m][i][k] for i in ids]);groups=np.arange(len(x))//50
  ax.plot([x[groups==g].mean() for g in np.unique(groups)],[y[groups==g].mean() for g in np.unique(groups)],label=labels[m],color=colors[m])
 ax.set(title=title,xlabel='Frame (1 fs per step)');ax.grid(alpha=.2)
axes[0,0].legend(fontsize=8);fig.suptitle('Matched frames 2-1000; 50-frame means');fig.tight_layout();fig.savefig(out/'trends.png',dpi=160);plt.close(fig)
fig,axes=plt.subplots(1,3,figsize=(14,4))
for ax,k,title in zip(axes, [keys[0],keys[5],keys[6]],['H RMSE (Ha)','Density error','Physical residual / electron']):
 for m in METHODS:
  if summary[m].get(k) is None:continue
  ax.scatter([by[m][i][k] for i in ids],[by[m][i]['cycles'] for i in ids],s=5,alpha=.2,color=colors[m],label=labels[m])
 ax.set(xlabel=title,ylabel='SCF cycles');ax.grid(alpha=.2)
axes[-1].legend(fontsize=7);fig.tight_layout();fig.savefig(out/'errors_vs_cycles.png',dpi=160);plt.close(fig)
fig,axes=plt.subplots(1,3,figsize=(13,4),sharey=True)
for ax,step in zip(axes,[100,500,1000]):
 rows=[r for r in ab if r['step']==step and r['method']=='online'];ax.bar([r['mode'] for r in rows],[r['density_error'] for r in rows],color='#377eb8');ax.tick_params(axis='x',rotation=45);ax.set_title(f'Online NN: frame {step}')
axes[0].set_ylabel('Density error');fig.suptitle('Oracle MO-block interventions (diagnostic only, not deployable)');fig.tight_layout();fig.savefig(out/'block_interventions.png',dpi=160);plt.close(fig)
def fmt(v):return '-' if v is None else f'{v:.6g}'
lines=['# Online SCF diagnostic analysis','', 'Fixed matched sample: frames 2-1000, 999 frames. Snapshot excludes extrapolation fallback at frame 1.','', '| Method | Converged | Mean cycles | AO H RMSE / Ha | Orthogonal H RMSE / Ha | D error | Physical residual / electron |','|---|---:|---:|---:|---:|---:|---:|']
for m,r in summary.items():lines.append('| '+ ' | '.join([labels[m],str(r['converged'])+'/999']+[fmt(r[k]) for k in ['cycles',keys[0],keys[1],keys[5],keys[6]]])+' |')
lines+=['','## Spearman correlations with SCF cycles','', '| Method | H AO | H orthogonal | OV | Gap-weighted OV | VV | D | Residual |','|---|---:|---:|---:|---:|---:|---:|---:|']
for m,r in correlations.items():lines.append('| '+labels[m]+' | '+' | '.join(fmt(r.get(k)) for k in keys[:-1])+' |')
lines+=['','## Oracle block interventions','', '| Frame | Method | Retained / removed error | D error | Electrons in reference virtual subspace | Gap / Ha |','|---|---|---|---:|---:|---:|']
for r in ab:lines.append('| '+' | '.join(str(r[k]) if isinstance(r[k],str) else fmt(r[k]) for k in ['step','method','mode','density_error','virtual_electrons','predicted_gap'])+' |')
lines+=['','## Verified numerical checks','',json.dumps(quality),'','All metrics are computed against the same-geometry converged reference. Density error = ||S^(1/2)(D-Dref)S^(1/2)||F/94. Physical residual = ||S^(-1/2)(F[D]DS-SDF[D])S^(-1/2)||F/94. H orthogonal RMSE uses S^(-1/2) deltaH S^(-1/2).','', 'Interventions replace selected error blocks in the converged reference MO basis and rediagonalize. They isolate effects on initial density on only three selected frames; they do not establish SCF speed or a usable predictor.','', 'Correlations are descriptive within method; temporal dependence and training drift preclude causal claims. Historical and new SCF timings are not directly comparable. Same-trajectory teacher-forced replay, not independent NN MD. Final-force checks for new baselines are selected-frame only.','', '![Trends](trends.png)','![Errors vs cycles](errors_vs_cycles.png)','![Block interventions](block_interventions.png)']
(out/'analysis_report.md').write_text('\n'.join(lines)+'\n')
print(json.dumps(result),flush=True)
