"""Log per-frame result JSONs (<out>/<arm>/result_XXXXX.json) of experiments 40-45 to W&B, one run per arm.

Only scalar fields are logged, with step = frame. Already-logged frames are remembered in
<arm dir>/wandb_logged.txt, so the script can be rerun (e.g. in a loop while a job runs) without duplicating steps.
At the end of each pass the run summary gets the mean of the main metrics over all logged frames.
"""
import argparse, json, time
from pathlib import Path
import wandb

ENTITY = 'jl16678-new-york-university'; PROJECT = 'aspirin-poly4-d-loss'
S = Path('/scratch/wz2999/experiments')
EXPS = {
    '40': dict(group='replay-100-aurora-hessian', root=S / 'poly4_aurora_hessian/cycles',
               arms=['aux', 'aux_fullK', 'aux_solved', 'exact_cap', 'exact_solved'], note='exp 40 cycles mode: A vs exact H (exact cost not charged), poly4 start, frames 5-100'),
    '41': dict(group='replay-100-aurora-xc-deep', root=S / 'poly4_aurora_xc_deep',
               arms=['coul', 'full', 'coulXC', 'fullXC', 'deep_v2/full', 'deep_v2/full_deep', 'deep_v2/coulXC_deep', 'deep_v2/fullXC_deep', 'deep_v2/exact_deep'],
               note='exp 41: XC-restored aux operators and deep inner solve (deep arms from deep_v2, relative curvature guard), poly4 start, frames 5-100'),
    '42': dict(group='replay-100-aurora-alpha', root=S / 'poly4_aurora_alpha',
               arms=['full', 'alpha0', 'alpha0.5', 'alpha0.75', 'alpha0.9', 'alpha1'], note='exp 42: A + alpha (H - A), deep solve, exact cost not charged, poly4 start, frames 5-100'),
    '43': dict(group='replay-100-aurora-lowrank', root=S / 'poly4_aurora_lowrank',
               arms=['full', 'full_deep', 'kry1', 'kry2', 'kry4', 'kry1_deep', 'kry2_deep', 'kry4_deep', 'gap1_deep', 'gap2_deep', 'gap4_deep'],
               note='exp 43: k exact response builds per frame as L-BFGS pairs (charged), poly4 start, frames 5-100'),
    '45': dict(group='replay-3000-hpd-aurora-kry1', root=S / 'hpd_aurora_kry1', arms=['full', 'kry1'],
               note="exp 45: AURORA aux-full (+kry1) on hpd_start(coeffs='online'), frames 7-3000 (full to 1000); dataset in data/"),
}
SUMMARY_KEYS = ['cycles', 'ks_builds', 'scf_seconds', 'total_seconds', 'seed_seconds', 'energy_error', 'converged', 'krylov', 'exact_hops']


def sync(exp, spec):
    root = spec['root']; n_new = 0
    for arm in spec['arms']:
        d = root / arm
        if not d.exists(): continue
        state = d / 'wandb_logged.txt'
        logged = set(int(x) for x in state.read_text().split()) if state.exists() else set()
        files = sorted(d.glob('result_*.json'), key=lambda f: int(f.stem.split('_')[1]))
        rows = [json.loads(f.read_text()) for f in files]
        new = [r for r in rows if int(r['step']) not in logged and int(r['step']) > max(logged or [-1])]
        if not new and logged: continue
        rid = f"exp{exp}-{arm.replace('/', '-').replace('_', '-').replace('.', 'p').lower()}"
        run = wandb.init(entity=ENTITY, project=PROJECT, id=rid, name=f'exp{exp} {arm}', group=spec['group'], job_type='replay', resume='allow',
                         config=dict(experiment=exp, arm=arm, note=spec['note'], result_dir=str(d)), reinit='create_new',
                         settings=wandb.Settings(init_timeout=90), dir=str(S / 'hres_md10ps_h200/tmp'))
        run.define_metric('frame'); run.define_metric('*', step_metric='frame')
        for r in new:
            vals = {k: (float(v) if isinstance(v, bool) else v) for k, v in r.items() if isinstance(v, (int, float, bool)) and k != 'step'}
            vals['frame'] = int(r['step']); run.log(vals)
            logged.add(int(r['step']))
        for k in SUMMARY_KEYS:
            xs = [float(r[k]) for r in rows if isinstance(r.get(k), (int, float, bool))]
            if xs: run.summary[f'mean_{k}'] = sum(xs) / len(xs)
        run.summary['frames_logged'] = len(logged)
        run.finish()
        state.write_text(' '.join(map(str, sorted(logged))))
        n_new += len(new); print(f'exp{exp} {arm}: +{len(new)} frames (total {len(logged)})', flush=True)
    return n_new


p = argparse.ArgumentParser()
p.add_argument('--exps', default='40,41,42,43,45')
a = p.parse_args()
for e in a.exps.split(','): sync(e, EXPS[e])
print('SYNC_DONE', flush=True)
