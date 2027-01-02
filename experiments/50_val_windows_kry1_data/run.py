"""Experiment 50: the experiment 45 run and dataset on the VALIDATION windows (frames after 5500).

Identical solver, start, arms, charging and dataset format to experiment 45 (below); only the frames differ.
Windows (data-splits plan, "5 windows after frame 5500"): 5501-5560, 6401-6460, 7301-7360, 8201-8260, 9101-9160,
evenly spaced over the rest of the 10 ps trajectory; each window's first frame uses the 7 preceding reference frames
for the online H_pd start, as everywhere else. Both arms (AURORA alone, AURORA + kry1) run on every frame.
Use: model selection for a learned kry1 and confirming the start/kry1 choices. Not a test set.

Experiment 45 description follows.
AURORA + kry1 on the new default start (hpd_start coeffs='online'), with a per-frame dataset for a learned kry1.

Solver: AURORA aux-full as run on GPU (gap + J_aux + full K_aux, no XC), adaptive shallow inner solve, plus the kry1
seed of experiment 43: at the SCF start (inside the timed kernel) v1 = A^-1 g / |A^-1 g| (PCG on A), one exact
orbital-Hessian application H v1 (gpu4pyscf gen_g_hop_rhf, CHARGED) and the pair (v1, H v1) injected as the first
L-BFGS pair (history cap 4 + 1).
Start: hpd_start(S, H_past, D_past, S_past, coeffs='online') on the reference past frames (newest first, 7 frames),
charged as start time (outside the SCF timer, as experiment 44). Frames from 7 (online needs 7 past frames).
Arms: full (AURORA alone, same start; reference for the kry1 gain, frames <= --full-end) and kry1 (all frames).
conv_tol 1e-9, conv_tol_grad None (PySCF defaults). Rotating arm order.

Dataset (kry1 arm, data/frame_XXXXX.npz, written after the timer; float64):
  frame, atomic_numbers, coords_angstrom              geometry
  h_start (AO)                                        H_pd from hpd_start
  eps_hstart                                          eigenvalues of H_pd (generalised, with S)
  mo_coeff0, mo_occ0, fock0 (AO)                      orbitals and Fock AURORA starts from (define g, A, H)
  fock_mo_diag0                                       diag(C0^T F0 C0) (orbital energies in the start basis)
  g                                                   AURORA gradient at the start, (nvir*nocc,) vir-major
  a_diag                                              AURORA's preconditioner diagonal of A (shift 0.05)
  u = A^-1 g (unnormalised), d1 = u/|u|               kry1 direction
  a_d1 = A d1, h_d1 = H d1                            aux operator and exact orbital Hessian on d1
  mo_coeff_conv, mo_energy_conv, e_conv               converged solution of this run
  xstar                                               Thouless vector of the converged orbitals in the start basis,
                                                      O_vo O_oo^-1 with O = C0^T S C*  (vir-major, same as g)
"""

import argparse, gc, inspect, importlib, json, sys, time
import wandb
ENTITY = 'jl16678-new-york-university'; PROJECT = 'aspirin-poly4-d-loss'; GROUP = 'val-300-hpd-aurora-kry1'
from pathlib import Path
import numpy as np
import cupy as cp
import gpu4pyscf  # noqa
from gpu4pyscf.scf import soscf as gsoscf
from pyscf import gto, dft, lib
sys.path.insert(0, '/scratch/wz2999/software/pyaies_2056af1/scf/aurora/cpugpu')
sys.path.insert(0, '/home/wz2999/projects/QHFlow2-hres/src')
import pyscf_aurora  # noqa
from online_hres.hpd_start import hpd_start
AUR = importlib.import_module('pyscf_aurora.aurora')

# ---- hook at the start of the kernel (as experiments 39-43) ----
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
p.add_argument('--windows', default='5501-5560,6401-6460,7301-7360,8201-8260,9101-9160')
p.add_argument('--no-data', action='store_true')
a = p.parse_args()
FRAMES = [f for w in a.windows.split(',') for f in range(int(w.split('-')[0]), int(w.split('-')[1]) + 1)]
assert min(FRAMES) > 5500 and max(FRAMES) <= 10000 and len(set(FRAMES)) == len(FRAMES)
out = Path(a.output); out.mkdir(parents=True, exist_ok=True); base = Path(a.baseline)
(out / 'data').mkdir(exist_ok=True)
lib.num_threads(3)
z = np.load(base / 'frame_000.npz')['atomic_numbers']
NAMES = ['full', 'kry1']
PAST = {}


def past_frame(fr):
    if fr not in PAST:
        with np.load(base / f'frame_{fr:03d}.npz') as f:
            assert np.array_equal(f['atomic_numbers'], z)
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


def seed_kry1(env, info, keep):
    """Inside the timed kernel, before the first macro: (v1, H v1) as the first L-BFGS pair."""
    t0 = time.perf_counter()
    C = cp.asarray(env['mo_coeff']); occ = cp.asarray(env['mo_occ']); fock = cp.asarray(env['fock'])
    cur = env['curvature']; cur._ensure_aux(C, occ); aux = cur._aux; aux.fidelity_mode = 'full'
    fb = aux._fock_blocks(fock, C); d = cp.asarray(aux.diagonal(fock, C, 0.05))
    A = lambda v: cp.asarray(aux._base(v, fb)[0], dtype=cp.float64)
    g, _hd = AUR._g_hdiag_rhf_like(C, occ, fock); g = cp.asarray(g, dtype=cp.float64).reshape(-1)
    hop = gsoscf.gen_g_hop_rhf(env['plain_mf'], C, occ, fock_ao=fock)[1]
    u = _pcg(A, g, d); v = u / cp.linalg.norm(u)
    hv = cp.asarray(hop(v), dtype=cp.float64).reshape(-1)
    sync(); info['seed_seconds'] = time.perf_counter() - t0
    t1 = time.perf_counter(); av = A(v); sync(); info['extra_a_seconds'] = time.perf_counter() - t1  # ~2 ms, inside the SCF timer
    if keep is not None:
        keep.update(mo_coeff0=C, mo_occ0=occ, fock0=fock, g=g, a_diag=d, u=u, d1=v, a_d1=av, h_d1=hv)
    info.update(seed_builds=1, seed_curv_ratio=float((v @ av) / (v @ hv)))
    return [(v, hv, None)]


def solve(step, arm, want_data):
    gc.collect(); cp.get_default_memory_pool().free_all_blocks()
    cur = np.load(base / f'frame_{step:03d}.npz')
    mol = gto.M(atom=list(zip(z.tolist(), cur['coordinates_angstrom'])), basis='6-31g*', unit='Angstrom', cart=False, charge=0, spin=0, verbose=0)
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
    info = {}; keep = {} if want_data else None
    if arm == 'kry1':
        mf.aurora_restricted_history_size = 5
        PROBE['fn'] = lambda env: seed_kry1(env, info, keep)
    sync(); t1 = time.perf_counter(); mf.kernel(dm0=cp.asarray(dm)); sync(); t = time.perf_counter() - t1
    PROBE['fn'] = None
    st = mf.aurora_stats; mh = list(st.get('macro_history', ()))
    row = dict(step=step, arm=arm, converged=bool(mf.converged), cycles=int(st['cycles']), ks_builds=count['veff'],
               krylov=int(st.get('krylov_iterations', 0)), start_seconds=t_start, scf_seconds=t, total_seconds=t_start + t,
               energy=float(mf.e_tot), energy_error=abs(float(mf.e_tot) - float(cur['energy_hartree'])),
               grad_history=[float(x['gradient_norm']) for x in mh], stops=[str(x['stop_reason']) for x in mh],
               history_restarts=int(st.get('history_restarts', 0)), start_source=hinfo.get('source'), start_fallback=bool(hinfo.get('fallback')),
               start_coeffs=[float(x) for x in np.ravel(hinfo.get('coeffs', []))], **info)
    data = None
    if keep is not None:
        C0 = cp.asnumpy(keep['mo_coeff0']); occ0 = cp.asnumpy(keep['mo_occ0']); F0 = cp.asnumpy(keep['fock0'])
        no = int((occ0 > 0).sum()); Cs = cp.asnumpy(cp.asarray(mf.mo_coeff))
        O = C0.T @ s @ Cs[:, :no]; xstar = O[no:] @ np.linalg.inv(O[:no])
        fmo = C0.T @ F0 @ C0
        data = dict(frame=step, atomic_numbers=z, coords_angstrom=cur['coordinates_angstrom'], h_start=hg,
                    mo_coeff0=C0, mo_occ0=occ0, fock0=F0, eps_hstart=e, fock_mo_diag0=np.diag(fmo).copy(),
                    **{k_: cp.asnumpy(keep[k_]) for k_ in ('g', 'a_diag', 'u', 'd1', 'a_d1', 'h_d1')},
                    mo_coeff_conv=Cs, mo_energy_conv=cp.asnumpy(cp.asarray(mf.mo_energy)), e_conv=float(mf.e_tot),
                    xstar=xstar.reshape(-1))
        # consistency of conventions (cheap): g = +-2 F_vo in the stored (vir-major) order; direction vs x*
        gvo = 2.0 * fmo[no:, :no].reshape(-1)
        row['g_order_relerr'] = float(min(np.linalg.norm(data['g'] - gvo), np.linalg.norm(data['g'] + gvo)) / np.linalg.norm(gvo))
        row['cos_d1_xstar'] = float(data['d1'] @ data['xstar'] / np.linalg.norm(data['xstar']))
        row['ad1_hd1_relerr'] = float(np.linalg.norm(data['a_d1'] - data['h_d1']) / np.linalg.norm(data['h_d1']))
    return row, data


for arm in NAMES: (out / arm).mkdir(exist_ok=True)
RUNS = {}
for arm in NAMES:
    try:
        r_ = wandb.init(entity=ENTITY, project=PROJECT, id=f'exp50-{arm}', name=f'exp50 {arm} (validation windows)', group=GROUP, job_type='replay',
                        resume='allow', config=dict(experiment=50, arm=arm, start='hpd_online', aurora='aux-full no XC', windows=a.windows),
                        dir=str(out / arm), reinit='create_new', settings=wandb.Settings(init_timeout=90))
        r_.define_metric('frame'); r_.define_metric('*', step_metric='frame'); RUNS[arm] = r_
    except Exception as exc: print('WANDB_INIT_ERROR', arm, type(exc).__name__, flush=True)
done = {int(f.stem.split('_')[1]) for f in (out / 'kry1').glob('result_*.json')}
print('RESUME_DONE', len(done), flush=True)
first = not done
for step in [f for f in FRAMES if f not in done]:
    for j in range(1, 8): past_frame(step - j)  # loaded before any timer starts
    names = list(NAMES)
    order = names[step % len(names):] + names[:step % len(names)]
    rows = {}; data = None
    for arm in order:
        rows[arm], dat = solve(step, arm, want_data=(arm == 'kry1' and not a.no_data))
        if dat is not None: data = dat
    if 'full' in rows:
        rows['kry1']['energy_gap_vs_full'] = abs(rows['kry1']['energy'] - rows['full']['energy'])
    if first:  # pre-flight on the first frame; stop on failure
        for arm in names:
            r = rows[arm]
            print('CHECK', arm, {k: r.get(k) for k in ('converged', 'cycles', 'ks_builds', 'start_source', 'start_fallback', 'seed_seconds', 'extra_a_seconds', 'seed_curv_ratio',
                                                      'g_order_relerr', 'cos_d1_xstar', 'ad1_hd1_relerr', 'energy_error', 'energy_gap_vs_full', 'start_seconds')}, flush=True)
            assert r['converged'] and r['energy_error'] < 1e-8 and r['start_source'] == 'online' and not r['start_fallback'], f'pre-flight failed: {arm}'
        if data is not None:
            assert rows['kry1']['g_order_relerr'] < 1e-6, 'g is not 2 F_vo in vir-major order'
        first = False
    if data is not None:
        tmp = out / 'data' / f'frame_{step:05d}.tmp.npz'; np.savez(tmp, **data); tmp.replace(out / 'data' / f'frame_{step:05d}.npz')
    for arm in names:
        atomic_json(out / arm / f'result_{step:05d}.json', rows[arm])
        if arm in RUNS:
            try: RUNS[arm].log({'frame': step, **{k: (float(v) if isinstance(v, bool) else v) for k, v in rows[arm].items() if isinstance(v, (int, float, bool)) and k != 'step'}})
            except Exception as exc: print('WANDB_LOG_ERROR', type(exc).__name__, flush=True)
    for fr in [f for f in PAST if f < step - 6 or f > step]: del PAST[fr]
    print('STEP', step, *[f"{arm} {rows[arm]['cycles']}/{rows[arm]['ks_builds']}{'' if rows[arm]['converged'] else '!NC'}" for arm in names],
          'gap %.1e' % rows['kry1'].get('energy_gap_vs_full', 0.0), flush=True)
for r_ in RUNS.values(): r_.finish()
print('COMPLETE', flush=True)
