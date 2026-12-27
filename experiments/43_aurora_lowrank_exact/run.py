"""Non-learned baseline for an operator correction: k exact response builds per frame, injected as low-rank curvature.

At the SCF start of every frame (inside the timed SCF), k exact orbital-Hessian applications H v_j (gpu4pyscf
gen_g_hop_rhf h_op, ~0.45 s each, CHARGED) are made on k directions and given to AURORA as initial L-BFGS pairs
(s, y) = (v_j, H v_j) through the kernel hook of experiments 39-42. On top of H0 = A (AURORA's auxiliary operator,
aux-full as run on GPU: gap + J_aux + full K_aux, no XC) the damped L-BFGS update makes the model reproduce H on
span{v_j} (a symmetric low-rank correction), the package transports the pairs between macros and Powell-damps them.
The history cap is raised to 4 + k so the injected pairs are not pushed out by the first secants.
Directions (k = 1, 2, 4):
  kry  v_1 = A^-1 g (AURORA's own first-step direction), v_{j+1} = A^-1 (H - A) v_j (Gram-Schmidt): the Neumann /
       Krylov terms of the exact Newton step -H^-1 g = -(A + R)^-1 g; each exact build also yields the next direction
  gap  the k lowest-curvature directions of A: two sweeps of block inverse iteration with A, started from the k
       smallest orbital-gap rotations (the low-gap subspace)
A^-1 by PCG on A (cheap, ~1.6 ms per application), all inside the timer.
Inner solve: deep (maxiter 60, rel. 1e-6, scale-invariant curvature guard of experiment 41) for every kry/gap arm;
kry arms also shallow (AURORA's own adaptive depth) because the L-BFGS two-loop applies the pairs exactly even when
the H0 solve is shallow. References: full (AURORA as run), full_deep (A, deep).
Same replay as experiments 38-42: poly4 start, conv_tol 1e-9, conv_tol_grad None, frames 5-100, rotating arm order.
"""

import argparse, gc, inspect, importlib, json, sys, time
from math import comb
from pathlib import Path
from time import perf_counter
import numpy as np
import cupy as cp
import gpu4pyscf  # noqa
from gpu4pyscf.scf import soscf as gsoscf
from pyscf import gto, dft, lib
from pyscf.dft import numint as cpu_numint
sys.path.insert(0, '/scratch/wz2999/software/pyaies_2056af1/scf/aurora/cpugpu')
import pyscf_aurora  # noqa
AUR = importlib.import_module('pyscf_aurora.aurora')
CURV = importlib.import_module('pyscf_aurora.curvature')

# ---- patch 1: hook at the start of the kernel (as experiments 39/40) ----
_src = inspect.getsource(AUR.kernel); _old = 'history: list[tuple[np.ndarray, np.ndarray, Any]] = []'
assert _src.count(_old) == 1
PROBE = {'fn': None}
def _probe(env):
    fn = PROBE['fn']; PROBE['fn'] = None
    out_ = fn(env) if fn is not None else None
    return out_ if isinstance(out_, list) else []
AUR._probe = _probe
exec(compile(_src.replace(_old, 'history = _probe(locals())'), AUR.__file__, 'exec'), AUR.__dict__)

# ---- patch 2: pass the DFT object to the curvature on GPU when XC is switched on ----
SW = {'xc': False, 'deep': None}
_src2 = inspect.getsource(AUR._make_curvature); _old2 = 'dft_mf=mf if (is_dft and not gpu_backend) else None'
assert _src2.count(_old2) == 2
def _xc_dft(mf, is_dft, gpu_backend):
    if SW['xc']: return mf if is_dft else None
    return mf if (is_dft and not gpu_backend) else None
AUR._xc_dft = _xc_dft
exec(compile(_src2.replace(_old2, 'dft_mf=_xc_dft(mf, is_dft, gpu_backend)'), AUR.__file__, 'exec'), AUR.__dict__)

# ---- patch 3: CPU implementation of the package's coarse-grid LDA XC diagonal ----
XCSTAT = {}
def _refresh_xc_cpu(self):
    if not self.is_dft or self.xc_curvature_mode == 'none':
        self._xc_cache = None; self._xc_diag = None; return
    assert self.xc_curvature_mode == 'diagonal', self.xc_curvature_mode
    t0 = perf_counter()
    ni = cpu_numint.NumInt(); mol = self.mol
    c = cp.asnumpy(cp.asarray(self._coeffs[0])); no = self.nocc[0]
    occa = np.zeros(c.shape[1]); occa[:no] = 1.0
    grids = self._xc_grids
    rho, vxc, fxc = ni.cache_xc_kernel(mol, grids, self.xc_auxiliary, [c, c], [occa, occa], 1)
    fxc = np.asarray(fxc); kernel = fxc[0, 0, 0, 0] if fxc.ndim == 5 else fxc[0]
    coords = np.asarray(grids.coords); weights = np.asarray(grids.weights)
    diag = np.zeros((c.shape[1] - no, no))
    for p0 in range(0, coords.shape[0], 4096):
        p1 = min(coords.shape[0], p0 + 4096)
        mo = cpu_numint.eval_ao(mol, coords[p0:p1], deriv=0) @ c
        diag += 2.0 * ((mo[:, no:] ** 2).T @ ((weights[p0:p1] * kernel[p0:p1])[:, None] * mo[:, :no] ** 2))
    d = cp.asarray(np.clip(diag, -1.5, 1.5))
    self._xc_cache = None; self._xc_diag = (d, d)
    self.xc_refresh_calls += 1; self.xc_time += perf_counter() - t0
    XCSTAT.update(norm=float(np.linalg.norm(diag)), mean=float(diag.mean()), min=float(diag.min()), clipped=int((np.abs(diag) > 1.5).sum()),
                  ngrid=int(coords.shape[0]), seconds=perf_counter() - t0)
CURV.UnifiedAuxiliaryCurvature._refresh_xc_kernel = _refresh_xc_cpu

# ---- patch 4: deep inner solve ----
_policy = AUR.adaptive_krylov_policy
def _policy_switch(*args, **kw):
    if SW['deep'] is not None: return SW['deep']
    return _policy(*args, **kw)
AUR.adaptive_krylov_policy = _policy_switch
DEEP = (60, 1, 1e-6)

# ---- patch 5 (deep arms only): scale-invariant curvature guard in AURORA's PCG ----
# optimizer.pcg flags 'nonpositive-curvature' when p'Hp <= 1e-14*max(1, |p||Hp|): an ABSOLUTE 1e-14 floor once the
# norms are small. With SCF gradients 1e-3..1e-5 a deep solve reaches |p| ~ 1e-9 and p'Hp ~ 1e-18 near its tolerance,
# so positive curvature is misread as indefinite and the package retries with a diagonal shift ('aux-shift'), giving
# poor steps (first v1 job, 28064514: deep arms 6-7 cycles, exact_deep 5). For the deep arms the floor is dropped:
# threshold = 1e-14*|p||Hp| (relative). Shallow arms keep the package's guard unchanged.
OPT = importlib.import_module('pyscf_aurora.optimizer')
_src5 = inspect.getsource(OPT.pcg)
_old5 = 'threshold = 1e-14 * max(1.0, float(np.linalg.norm(p) * np.linalg.norm(hp)))'
assert _src5.count(_old5) == 1
OPT._REL_CURV = {'on': False}
exec(compile(_src5.replace(_old5, 'threshold = 1e-14 * (float(np.linalg.norm(p) * np.linalg.norm(hp)) if _REL_CURV["on"] else max(1.0, float(np.linalg.norm(p) * np.linalg.norm(hp))))'), OPT.__file__, 'exec'), OPT.__dict__)

p = argparse.ArgumentParser()
p.add_argument('--output', required=True); p.add_argument('--baseline', required=True); p.add_argument('--end', type=int, default=100)
p.add_argument('--start', type=int, default=5)
p.add_argument('--arms', default=None, help='comma-separated subset (must include full)'); p.add_argument('--no-probe', action='store_true')
a = p.parse_args()
out = Path(a.output); out.mkdir(parents=True, exist_ok=True); base = Path(a.baseline)
lib.num_threads(3)
z = np.load(base / 'frame_000.npz')['atomic_numbers']; HC = {}; AX = 0.2

ARMS = {'full': dict(fid='aux-full', exch='full', xc=False, deep=False, exact=False, dirs=None, k=0),
        'full_deep': dict(fid='aux-full', exch='full', xc=False, deep=True, exact=False, dirs=None, k=0)}
for _k in (1, 2, 4):
    ARMS[f'kry{_k}_deep'] = dict(fid='aux-full', exch='full', xc=False, deep=True, exact=False, dirs='kry', k=_k)
    ARMS[f'kry{_k}'] = dict(fid='aux-full', exch='full', xc=False, deep=False, exact=False, dirs='kry', k=_k)
    ARMS[f'gap{_k}_deep'] = dict(fid='aux-full', exch='full', xc=False, deep=True, exact=False, dirs='gap', k=_k)
NAMES = a.arms.split(',') if a.arms else list(ARMS)
assert 'full' in NAMES and all(n in ARMS for n in NAMES)


def ham(fr):
    if fr not in HC:
        with np.load(base / f'frame_{fr:03d}.npz') as f: HC[fr] = f['hamiltonian_hartree'].copy()
    return HC[fr]


def sync(): cp.cuda.Stream.null.synchronize()


def atomic_json(path, obj):
    tmp = path.with_suffix('.tmp'); tmp.write_text(json.dumps(obj)); tmp.replace(path)


def setup(step, spec):
    gc.collect(); cp.get_default_memory_pool().free_all_blocks()
    cur = np.load(base / f'frame_{step:03d}.npz')
    mol = gto.M(atom=list(zip(z.tolist(), cur['coordinates_angstrom'])), basis='6-31g*', unit='Angstrom', cart=False, charge=0, spin=0, verbose=0)
    s = mol.intor('int1e_ovlp'); n = min(5, step)
    hg = np.sum([(-1)**(j + 1) * comb(n, j) * ham(step - j) for j in range(1, n + 1)], axis=0)
    mfc = dft.RKS(mol); mfc.xc = 'b3lyp'; mfc.grids.level = 3; mfc.max_memory = 6000; mfc.max_cycle = 100
    mfc.conv_tol = 1e-9; mfc.conv_tol_grad = None; mfc.chkfile = None; mfc.verbose = 0
    e, c = mfc.eig(hg, s); dm = mfc.make_rdm1(c, mfc.get_occ(e, c))
    mf = mfc.to_gpu(); mf.grids.level = 3; mf.conv_tol = 1e-9; mf.conv_tol_grad = None; mf.max_cycle = 100
    count = dict(veff=0); veff = mf.get_veff
    def counted(*args, **kw):
        count['veff'] += 1; return veff(*args, **kw)
    mf.get_veff = counted
    mf = mf.aurora(); mf.aurora_backend = 'gpu'; mf.aurora_curvature = 'adaptive'
    mf.aurora_hessian_fidelity = spec['fid']; mf.aurora_open_shell_exchange_mode = spec['exch']
    return mf, cp.asarray(dm), count, cur


def _pcg(op, b, d, tol=1e-6, maxiter=100):
    x = cp.zeros_like(b); r = b.copy(); z_ = r / d; pv = z_.copy(); rz = float(r @ z_); bn = float(cp.linalg.norm(b))
    for _ in range(maxiter):
        q = op(pv); alpha = rz / float(pv @ q); x += alpha * pv; r -= alpha * q
        if float(cp.linalg.norm(r)) <= tol * bn: break
        z_ = r / d; rz2 = float(r @ z_); pv = z_ + (rz2 / rz) * pv; rz = rz2
    return x


def seed_pairs(env, spec, info):
    """Runs inside the timed kernel, before the first macro. Returns the injected history."""
    t0 = time.perf_counter()
    C = cp.asarray(env['mo_coeff']); occ = cp.asarray(env['mo_occ']); fock = cp.asarray(env['fock'])
    cur = env['curvature']; cur._ensure_aux(C, occ); aux = cur._aux; aux.fidelity_mode = 'full'
    fb = aux._fock_blocks(fock, C); d = cp.asarray(aux.diagonal(fock, C, 0.05))
    A = lambda v: cp.asarray(aux._base(v, fb)[0], dtype=cp.float64)
    g, _hd = AUR._g_hdiag_rhf_like(C, occ, fock); g = cp.asarray(g, dtype=cp.float64).reshape(-1)
    hop = gsoscf.gen_g_hop_rhf(env['plain_mf'], C, occ, fock_ao=fock)[1]
    H = lambda v: cp.asarray(hop(v), dtype=cp.float64).reshape(-1)
    k = spec['k']; pairs = []; vs = []
    def orth(v):
        for u in vs: v = v - (u @ v) * u
        return v / cp.linalg.norm(v)
    if spec['dirs'] == 'kry':
        v = orth(_pcg(A, g, d))
        for j in range(k):
            hv = H(v); pairs.append((v, hv)); vs.append(v)
            if j < k - 1: v = orth(_pcg(A, hv - A(v), d))
    else:
        idx = cp.argsort(d)[:k]; V = cp.zeros((d.size, k)); V[idx, cp.arange(k)] = 1.0
        for _ in range(2):
            V = cp.stack([_pcg(A, V[:, i], d) for i in range(k)], 1); V, _r = cp.linalg.qr(V)
        for i in range(k):
            v = V[:, i]; hv = H(v); pairs.append((v, hv)); vs.append(v)
    info.update(seed_seconds=time.perf_counter() - t0, seed_builds=k, seed_curv_ratio=[float((p[0] @ A(p[0])) / (p[0] @ p[1])) for p in pairs])
    return [(p[0], p[1], None) for p in pairs]


def solve(step, arm):
    spec = ARMS[arm]; SW['xc'] = spec['xc']; SW['deep'] = DEEP if spec['deep'] else None; OPT._REL_CURV['on'] = spec['deep']; XCSTAT.clear()
    try:
        mf, dm0, count, cur = setup(step, spec); counter = {'hop': 0}; info = {}
        if spec['dirs']:
            mf.aurora_restricted_history_size = 4 + spec['k']
            PROBE['fn'] = lambda env: seed_pairs(env, spec, info)
        def cb(env):
            if env['cycle'] == 1:
                aux = getattr(env['curvature'], '_aux', None)
                info.update(aux_exchange_mode=getattr(aux, 'exchange_mode', None), aux_is_dft=getattr(aux, 'is_dft', None),
                            aux_fidelity=getattr(aux, 'fidelity_mode', None), aux_xc_mode=getattr(aux, 'xc_curvature_mode', None),
                            xc_diag_present=getattr(aux, '_xc_diag', None) is not None)
        mf.callback = cb
        sync(); t0 = time.perf_counter(); mf.kernel(dm0=dm0); sync(); t = time.perf_counter() - t0
    finally:
        SW['xc'] = False; SW['deep'] = None; OPT._REL_CURV['on'] = False
    st = mf.aurora_stats; mh = list(st.get('macro_history', ()))
    return dict(step=step, arm=arm, converged=bool(mf.converged), cycles=int(st['cycles']), ks_builds=count['veff'], exact_hops=counter['hop'],
                krylov=int(st.get('krylov_iterations', 0)), krylov_per_macro=[int(x['krylov_iterations']) for x in mh], scf_seconds=t,
                energy=float(mf.e_tot), energy_error=abs(float(mf.e_tot) - float(cur['energy_hartree'])),
                grad_history=[float(x['gradient_norm']) for x in mh], stops=[str(x['stop_reason']) for x in mh],
                history_restarts=int(st.get('history_restarts', 0)), xc_stats=dict(XCSTAT), **info), mf


# ---- operator probe (every 10th frame) ----
def rel(x, y): return float(cp.linalg.norm(x - y) / cp.linalg.norm(y))


for arm in NAMES: (out / arm).mkdir(exist_ok=True)
done = min(max([int(f.stem.split('_')[1]) for f in (out / arm).glob('result_*.json')] or [a.start - 1]) for arm in NAMES)
print('RESUME_AFTER', done, flush=True)
first = True
for step in range(done + 1, a.end + 1):
    rows = {}; cstar = None
    order = NAMES[step % len(NAMES):] + NAMES[:step % len(NAMES)]
    for arm in order:
        rows[arm], mf = solve(step, arm)
        if arm == 'full': cstar = cp.asarray(mf.mo_coeff).copy()
    e_ref = rows['full']['energy']
    for arm in NAMES:
        rows[arm]['energy_gap_vs_full'] = abs(rows[arm]['energy'] - e_ref)
    if first:  # pre-flight on the first frame: XC really on/off, exchange as intended, deep really deep; stop on failure
        for arm in NAMES:
            r = rows[arm]; spec = ARMS[arm]
            print('CHECK', arm, 'seed', {k_: r.get(k_) for k_ in ('seed_seconds', 'seed_builds', 'seed_curv_ratio')}, 'nonpositive-curvature stops', sum('nonpositive' in x for x in r['stops']), '/', len(r['stops']), {k: r.get(k) for k in ('converged', 'cycles', 'aux_exchange_mode', 'aux_is_dft', 'aux_fidelity', 'xc_diag_present', 'krylov_per_macro')},
                  'xc', r['xc_stats'], 'gap %.1e' % r['energy_gap_vs_full'], flush=True)
            ok = r['converged'] and r['energy_gap_vs_full'] < 1e-8 and not r['xc_diag_present'] and r['aux_exchange_mode'] == 'full'
            assert ok, f'pre-flight failed for {arm}'
        first = False
    if False:  # no operator probe in this experiment
        pr = probe_ops(step, cstar); atomic_json(out / f'probe_{step:03d}.json', pr)
        print('PROBE', step, 'xstar rel_err', {k: round(v['rel_err'], 4) for k, v in pr['xstar'].items()}, 'rayleigh', {k: round(v['rayleigh'], 3) for k, v in pr['xstar'].items()}, flush=True)
    for arm in NAMES: atomic_json(out / arm / f'result_{step:05d}.json', rows[arm])
    for frame in [f for f in HC if f < step - 4]: del HC[frame]
    print('STEP', step, *[f"{arm} {rows[arm]['cycles']}/{rows[arm]['ks_builds']}/{rows[arm]['krylov']}{'' if rows[arm]['converged'] else '!NC'}" for arm in NAMES],
          'maxgap %.1e' % max(rows[arm]['energy_gap_vs_full'] for arm in NAMES), flush=True)
print('COMPLETE', flush=True)
