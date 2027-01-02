"""Experiment 49 (Track 2, stage 2.0): what is a single predicted number worth? Curvature-only oracle for kry1.

Same solver, start and frames as experiment 46 (hpd_start online, AURORA aux-full without XC, kry1 pair injected at
the SCF start, history cap 5; frames 7-300, development set). y is built from the exact H.d1 stored by experiment 45,
but only through ONE scalar, the exact curvature kappa_H = d1.H.d1 (kappa_A = d1.A.d1):
  curvscale[<s>]  y = (s kappa_H / kappa_A) A d1        rescale A d1 so that d1.y = s kappa_H
  curvshift[<s>]  y = A d1 + (s kappa_H - kappa_A) d1   correct A d1 along d1 only (rank-1), d1.y = s kappa_H
  exact           y = H d1 (experiment 46's beta1)      full-vector oracle, the upper bound
  full            no pair (AURORA alone)
s = 1 is a perfect scalar prediction; s = 0.98 / 1.02 emulate a 2% error of a scalar model.
The exact product is not charged (loaded before the timer): every arm emulates a predictor of negligible cost.
Stored vectors are rotated into the live orbital basis and checked as in experiment 46.
conv_tol 1e-9, conv_tol_grad None. Rotating arm order.
"""

import argparse, gc, inspect, importlib, json, sys, time, zlib
from pathlib import Path
import numpy as np
import cupy as cp
import gpu4pyscf  # noqa
from pyscf import gto, dft, lib
sys.path.insert(0, '/scratch/wz2999/software/pyaies_2056af1/scf/aurora/cpugpu')
sys.path.insert(0, '/home/wz2999/projects/QHFlow2-hres/src')
import pyscf_aurora  # noqa
from online_hres.hpd_start import hpd_start
AUR = importlib.import_module('pyscf_aurora.aurora')
import wandb
ENTITY = 'jl16678-new-york-university'; PROJECT = 'aspirin-poly4-d-loss'; GROUP = 'replay-300-kry1-curvature-oracle'

_src = inspect.getsource(AUR.kernel); _old = 'history: list[tuple[np.ndarray, np.ndarray, Any]] = []'
assert _src.count(_old) == 1
PROBE = {'fn': None}
def _probe(env):
    fn = PROBE['fn']; PROBE['fn'] = None
    out_ = fn(env) if fn is not None else None
    return out_ if isinstance(out_, list) else []
AUR._probe = _probe
exec(compile(_src.replace(_old, 'history = _probe(locals())'), AUR.__file__, 'exec'), AUR.__dict__)

p = argparse.ArgumentParser()
p.add_argument('--output', required=True); p.add_argument('--baseline', required=True)
p.add_argument('--data', default='/scratch/wz2999/experiments/hpd_aurora_kry1/data')
p.add_argument('--start', type=int, default=7); p.add_argument('--end', type=int, default=300)
p.add_argument('--arms', default=None)
a = p.parse_args()
assert a.start >= 7
out = Path(a.output); out.mkdir(parents=True, exist_ok=True); base = Path(a.baseline); data_dir = Path(a.data)
lib.num_threads(3)
z = np.load(base / 'frame_000.npz')['atomic_numbers']

ARMS = {'full': None, 'exact': ('beta', 1.0)}
for kind in ('curvscale', 'curvshift'):
    for sc in (1.0, 0.98, 1.02): ARMS[kind if sc == 1.0 else f'{kind}{sc:g}'] = (kind, sc)
NAMES = a.arms.split(',') if a.arms else list(ARMS)
assert all(n in ARMS for n in NAMES) and 'full' in NAMES and 'exact' in NAMES
PAST = {}


def past_frame(fr):
    if fr not in PAST:
        with np.load(base / f'frame_{fr:03d}.npz') as f:
            PAST[fr] = (f['hamiltonian_hartree'].copy(), f['density'].copy(), f['overlap'].copy())
    return PAST[fr]


def sync(): cp.cuda.Stream.null.synchronize()


def atomic_json(path, obj):
    tmp = path.with_suffix('.tmp'); tmp.write_text(json.dumps(obj)); tmp.replace(path)


def _pcg(op, b, d, tol=1e-6, maxiter=100):
    x = cp.zeros_like(b); r = b.copy(); z_ = r / d; pv = z_.copy(); rz = float(r @ z_); bn = float(cp.linalg.norm(b))
    for _ in range(maxiter):
        q = op(pv); alpha = rz / float(pv @ q); x += alpha * pv; r -= alpha * q
        if float(cp.linalg.norm(r)) <= tol * bn: break
        z_ = r / d; rz2 = float(r @ z_); pv = z_ + (rz2 / rz) * pv; rz = rz2
    return x


def seed(env, arm, stored, s_ao, info):
    """Inside the timed kernel: live d1 = A^-1 g / |A^-1 g|, y from the stored exact H d1 (rotated), corrupted."""
    t0 = time.perf_counter()
    C = cp.asarray(env['mo_coeff']); occ = cp.asarray(env['mo_occ']); fock = cp.asarray(env['fock'])
    cur = env['curvature']; cur._ensure_aux(C, occ); aux = cur._aux; aux.fidelity_mode = 'full'
    fb = aux._fock_blocks(fock, C); d = cp.asarray(aux.diagonal(fock, C, 0.05))
    A = lambda v: cp.asarray(aux._base(v, fb)[0], dtype=cp.float64)
    g, _hd = AUR._g_hdiag_rhf_like(C, occ, fock); g = cp.asarray(g, dtype=cp.float64).reshape(-1)
    u = _pcg(A, g, d); v = u / cp.linalg.norm(u); av = A(v)
    # rotate stored vectors (vir-major (nvir, nocc)) into the live orbital basis
    no = int((cp.asnumpy(occ) > 0).sum()); Cl = cp.asnumpy(C); Cs = stored['mo_coeff0']
    P = Cl.T @ s_ao @ Cs; Po = P[:no, :no]; Pv = P[no:, no:]; nv = Cl.shape[1] - no
    rot = lambda x: cp.asarray((Pv @ x.reshape(nv, no) @ Po.T).reshape(-1))
    hd1 = rot(stored['h_d1']); d1s = rot(stored['d1']); gs = rot(stored['g'])
    info.update(check_d1=float(cp.linalg.norm(d1s - v)), check_g=float(cp.linalg.norm(gs - g) / cp.linalg.norm(g)),
                check_rot_orth=float(max(np.abs(Po @ Po.T - np.eye(no)).max(), np.abs(Pv @ Pv.T - np.eye(nv)).max())))
    # use the stored direction (rotated) so y and d1 refer to the same vector; it equals the live d1 to PCG accuracy
    v = d1s / cp.linalg.norm(d1s); av = A(v)
    kind, par = ARMS[arm]
    if kind == 'beta':
        y = av + par * (hd1 - av)
    else:
        kap_h = float(v @ hd1); kap_a = float(v @ av)
        if kind == 'curvscale': y = (par * kap_h / kap_a) * av
        else: y = av + (par * kap_h - kap_a) * v
        info.update(kappa_h=kap_h, kappa_a=kap_a)
    corr = hd1 - av
    info.update(seed_seconds=time.perf_counter() - t0, y_relerr=float(cp.linalg.norm(y - hd1) / cp.linalg.norm(hd1)),
                y_relerr_of_correction=float(cp.linalg.norm(y - hd1) / cp.linalg.norm(corr)),
                a_relerr=float(cp.linalg.norm(corr) / cp.linalg.norm(hd1)),
                curv_y_over_h=float((v @ y) / (v @ hd1)))
    return [(v, y, None)]


def solve(step, arm):
    gc.collect(); cp.get_default_memory_pool().free_all_blocks()
    cur = np.load(base / f'frame_{step:03d}.npz')
    mol = gto.M(atom=list(zip(z.tolist(), cur['coordinates_angstrom'])), basis='6-31g*', unit='Angstrom', cart=False, charge=0, spin=0, verbose=0)
    stored = dict(np.load(data_dir / f'frame_{step:05d}.npz')) if arm != 'full' else None
    t0 = time.perf_counter()
    s = mol.intor('int1e_ovlp')
    past = [past_frame(step - j) for j in range(1, 8)]
    hg, hinfo = hpd_start(s, [x[0] for x in past], [x[1] for x in past], [x[2] for x in past], coeffs='online')
    mfc = dft.RKS(mol); mfc.xc = 'b3lyp'; mfc.grids.level = 3; mfc.max_memory = 6000; mfc.max_cycle = 100
    mfc.conv_tol = 1e-9; mfc.conv_tol_grad = None; mfc.chkfile = None; mfc.verbose = 0
    e, c = mfc.eig(hg, s); dm = mfc.make_rdm1(c, mfc.get_occ(e, c))
    t_start = time.perf_counter() - t0
    mf = mfc.to_gpu(); mf.grids.level = 3; mf.conv_tol = 1e-9; mf.conv_tol_grad = None; mf.max_cycle = 100
    count = dict(veff=0); veff = mf.get_veff
    def counted(*args, **kw):
        count['veff'] += 1; return veff(*args, **kw)
    mf.get_veff = counted
    mf = mf.aurora(); mf.aurora_backend = 'gpu'; mf.aurora_curvature = 'adaptive'
    mf.aurora_hessian_fidelity = 'aux-full'; mf.aurora_open_shell_exchange_mode = 'full'
    info = {'step': step}
    if arm != 'full':
        assert int(stored['frame']) == step
        mf.aurora_restricted_history_size = 5
        PROBE['fn'] = lambda env: seed(env, arm, stored, s, info)
    sync(); t1 = time.perf_counter(); mf.kernel(dm0=cp.asarray(dm)); sync(); t = time.perf_counter() - t1
    PROBE['fn'] = None
    st = mf.aurora_stats; mh = list(st.get('macro_history', ()))
    info.pop('step')
    return dict(step=step, arm=arm, converged=bool(mf.converged), cycles=int(st['cycles']), ks_builds=count['veff'],
                krylov=int(st.get('krylov_iterations', 0)), start_seconds=t_start, scf_seconds=t, total_seconds=t_start + t,
                energy=float(mf.e_tot), energy_error=abs(float(mf.e_tot) - float(cur['energy_hartree'])),
                grad_history=[float(x['gradient_norm']) for x in mh], stops=[str(x['stop_reason']) for x in mh],
                history_restarts=int(st.get('history_restarts', 0)), rejected=int(st.get('rejected_steps', 0)),
                start_source=hinfo.get('source'), start_fallback=bool(hinfo.get('fallback')), **info)


for arm in NAMES: (out / arm).mkdir(exist_ok=True)
RUNS = {}
for arm in NAMES:
    try:
        r_ = wandb.init(entity=ENTITY, project=PROJECT, id=f"exp49-{arm.replace('.', 'p')}", name=f'exp49 {arm}', group=GROUP, job_type='replay', resume='allow',
                        config=dict(experiment=49, arm=arm, perturbation=ARMS[arm], start='hpd_online', aurora='aux-full no XC', frames=f'{a.start}-{a.end}'),
                        dir=str(out / arm), reinit='create_new', settings=wandb.Settings(init_timeout=90))
        r_.define_metric('frame'); r_.define_metric('*', step_metric='frame'); RUNS[arm] = r_
    except Exception as exc: print('WANDB_INIT_ERROR', arm, type(exc).__name__, flush=True)
got = [int(f.stem.split('_')[1]) for f in (out / NAMES[-1]).glob('result_*.json')]
done = max(got or [a.start - 1]); print('RESUME_AFTER', done, flush=True)
first = True
for step in range(done + 1, a.end + 1):
    for j in range(1, 8): past_frame(step - j)
    order = NAMES[step % len(NAMES):] + NAMES[:step % len(NAMES)]
    rows = {arm: solve(step, arm) for arm in order}
    for arm in NAMES: rows[arm]['energy_gap_vs_full'] = abs(rows[arm]['energy'] - rows['full']['energy'])
    if first:  # pre-flight: stored data maps onto the live run; beta1 reproduces experiment 45's kry1
        for arm in NAMES:
            r = rows[arm]
            print('CHECK', arm, {k: (round(r[k], 6) if isinstance(r.get(k), float) else r.get(k)) for k in ('converged', 'cycles', 'check_d1', 'check_g', 'check_rot_orth', 'y_relerr', 'y_relerr_of_correction', 'a_relerr', 'curv_y_over_h', 'seed_seconds', 'energy_gap_vs_full', 'start_source')}, flush=True)
            assert r['converged'] and r['energy_error'] < 1e-8 and r['start_source'] == 'online' and not r['start_fallback'], arm
            if arm != 'full': assert r['check_g'] < 1e-6 and r['check_d1'] < 1e-4 and r['check_rot_orth'] < 1e-8, arm
        ref45 = json.loads((Path(a.data).parent / 'kry1' / f'result_{step:05d}.json').read_text())
        print('CHECK exact vs exp45 kry1 cycles', rows['exact']['cycles'], ref45['cycles'], flush=True)
        for arm in NAMES:
            if ARMS[arm] and ARMS[arm][0].startswith('curv'):
                assert abs(rows[arm]['curv_y_over_h'] - ARMS[arm][1]) < 1e-8, (arm, rows[arm]['curv_y_over_h'])
        first = False
    for arm in NAMES:
        atomic_json(out / arm / f'result_{step:05d}.json', rows[arm])
        if arm in RUNS:
            try: RUNS[arm].log({'frame': step, **{k: (float(v) if isinstance(v, bool) else v) for k, v in rows[arm].items() if isinstance(v, (int, float, bool)) and k != 'step'}})
            except Exception as exc: print('WANDB_LOG_ERROR', type(exc).__name__, flush=True)
    for fr in [f for f in PAST if f < step - 6]: del PAST[fr]
    print('STEP', step, *[f"{arm} {rows[arm]['cycles']}{'' if rows[arm]['converged'] else '!NC'}" for arm in NAMES], flush=True)
for r_ in RUNS.values(): r_.finish()
print('COMPLETE', flush=True)
