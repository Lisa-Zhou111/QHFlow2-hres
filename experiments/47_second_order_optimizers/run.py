"""Experiment 47: other second-order / quasi-Newton SCF optimizers vs AURORA, plus ADIIS/EDIIS+CDIIS.

Every arm starts each frame from the same orbitals: hpd_start(coeffs='online') H_pd, diagonalised with S (aufbau),
computed once per frame outside the timers. Convergence: |dE| < 1e-9 and |g| < sqrt(1e-9) (PySCF defaults).
Arms (see second_order.py for the methods):
  cdiis      gpu4pyscf RKS kernel, stock CDIIS
  adiis      ADIIS blended with CDIIS (Garza-Scuseria), as mf.DIIS in the same kernel
  ediis      EDIIS blended with CDIIS
  aurora     AURORA aux-full, no XC (the fixed setting)
  kry1       AURORA + kry1 (one exact H.d1 per frame, charged)
  gdm_m<m>   geometric direct minimisation, L-BFGS memory m
  arh_m<m>   augmented Roothaan-Hall, subspace m
  ncg_k<k>   truncated Newton-CG, at most k exact Hessian products per macro
  ah_def     gpu4pyscf Newton (augmented Hessian) from the start orbitals, default settings
  ah_fast    same, max_cycle_inner 2, ah_max_cycle 4
  ah_diis2   2 CDIIS cycles, then gpu4pyscf Newton
Pilot 2 (senior's update) adds, all inside AURORA's own step control (same first/max step radius, no line search):
  lbfgs_gap        plain L-BFGS: AURORA with the fixed 'gap' fidelity (B0 = exact orbital-gap diagonal), history 4
  lbfgs_id         plain L-BFGS with B0 = gamma I (gamma = y.y/s.y of the newest pair; median gap before any pair)
  lbfgs_*_kry1     + kry1 with d1 = B0^-1 g (one exact H d1, injected as the first pair, history 5)
  pncg_k<k>_<when> Newton-CG on the exact H, preconditioner A^-1 (inner CG on AURORA's aux-full operator), <= k exact
                   H.v per macro-step; when = first (macro 1 only, then plain AURORA) or all; _inj: the CG pairs
                   (p_i, H p_i) also enter AURORA's L-BFGS history; pncg_diag_*: diagonal preconditioner instead of A
  pah_k<k>_<when>  augmented-Hessian (Davidson) step on the exact H with (A - lambda)^-1 as preconditioner, same caps;
                   pah_diag_*: diagonal (exact hdiag) preconditioner
  gdm_m8_kry1, arh_m8_tr (ARH trust-region fix), arh_m8_tr_kry1
Counts: KS builds (get_veff calls), exact Hessian products (h_op / response builds), rejected steps; SCF wall time;
g0 = |g| at the start orbitals, g1 = |g| after the first step.
"""

import argparse, gc, inspect, importlib, json, math, sys, time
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
from online_hres import second_order as SO
AUR = importlib.import_module('pyscf_aurora.aurora')
import wandb
ENTITY = 'jl16678-new-york-university'; PROJECT = 'aspirin-poly4-d-loss'

_src = inspect.getsource(AUR.kernel); _old = 'history: list[tuple[np.ndarray, np.ndarray, Any]] = []'
assert _src.count(_old) == 1
PROBE = {'fn': None}
def _probe(env):
    fn = PROBE['fn']; PROBE['fn'] = None
    out_ = fn(env) if fn is not None else None
    return out_ if isinstance(out_, list) else []
AUR._probe = _probe
exec(compile(_src.replace(_old, 'history = _probe(locals())'), AUR.__file__, 'exec'), AUR.__dict__)
CURV = importlib.import_module('pyscf_aurora.curvature')
from pyscf_aurora.optimizer import KrylovInfo

# MODE: per-run switches read by the hooks below (reset before every AURORA-based run). None of the hooks changes
# anything when MODE is empty, so the aurora/kry1 arms run the stock code.
MODE = {}
_ORIG_AD_REBUILD = CURV.AdaptiveFidelityCurvature.rebuild_multisecant
_ORIG_AD_SOLVE = CURV.AdaptiveFidelityCurvature.solve
_ORIG_AUX_SOLVE = CURV.UnifiedAuxiliaryCurvature.solve


def _identity_diag(hdiag):
    h = cp.asarray(hdiag, dtype=cp.float64).reshape(-1)
    return cp.full_like(h, MODE['gamma'])


def ad_rebuild(self, history, fock, mo_coeff, *, hdiag=None):
    MODE['history'] = history
    if MODE.get('b0') == 'id' and hdiag is not None:
        if 'gamma' not in MODE:
            MODE['gamma'] = float(cp.median(cp.maximum(cp.abs(cp.asarray(hdiag)), 0.05)))
        if history:
            s_, y_ = cp.asarray(history[-1][0]).ravel(), cp.asarray(history[-1][1]).ravel(); sy = float(s_ @ y_)
            if sy > 1e-12: MODE['gamma'] = float(y_ @ y_) / sy
        MODE.setdefault('gammas', []).append(MODE['gamma'])
        hdiag = _identity_diag(hdiag)
    return _ORIG_AD_REBUILD(self, history, fock, mo_coeff, hdiag=hdiag)


def ad_solve(self, gradient, fock, mo_coeff, *, hdiag=None, **kw):
    if MODE.get('b0') == 'id' and hdiag is not None: hdiag = _identity_diag(hdiag)
    return _ORIG_AD_SOLVE(self, gradient, fock, mo_coeff, hdiag=hdiag, **kw)


def aux_solve(self, gradient, fock, mo_coeff, **kw):
    spec = MODE.get('inner')
    MODE['macro'] = MODE.get('macro', 0) + 1
    if spec is None or (spec['first'] and MODE['macro'] > 1):
        return _ORIG_AUX_SOLVE(self, gradient, fock, mo_coeff, **kw)
    t0 = time.perf_counter(); floor = kw['diagonal_floor']
    C = cp.asarray(mo_coeff); F = cp.asarray(fock); g = cp.asarray(gradient, dtype=cp.float64).ravel()
    fb = self._fock_blocks(fock, mo_coeff); d = cp.asarray(self.diagonal(fock, mo_coeff, floor), dtype=cp.float64).ravel()
    A = lambda v: cp.asarray(self._base(v, fb)[0], dtype=cp.float64).ravel()
    _g, hop, hd = gsoscf.gen_g_hop_rhf(MODE['mf'], C, MODE['occ'], fock_ao=F)
    H = lambda v: cp.asarray(hop(v), dtype=cp.float64).ravel()
    if spec['prec'] == 'A': M = SO.make_precond(A, d, 'A')
    else: M = SO.make_precond(None, cp.maximum(cp.asarray(hd, dtype=cp.float64).ravel(), floor), 'diag')
    if spec['method'] == 'cg': x, info, pairs = SO.newton_cg_inner(g, H, M, spec['k'])
    else: x, info, pairs = SO.ah_inner(g, H, M, spec['k'])
    fallback = not bool(cp.isfinite(x).all()) or float(g @ x) >= 0
    if fallback: x = M(-g)
    nx = float(cp.linalg.norm(x)); tr = kw.get('trust_radius'); capped = bool(tr and nx > tr)
    if capped: x = x * (tr / nx)
    if spec.get('inject') and MODE.get('history') is not None:
        for pv, qv in pairs: MODE['history'].append((pv, qv, None))
    self.last_step_response[:] = self._base(x, fb)[1]
    MODE.setdefault('inner_log', []).append(dict(macro=MODE['macro'], seconds=time.perf_counter() - t0, step=nx, capped=capped,
                                                 fallback=fallback, **{k_: v_ for k_, v_ in info.items()}))
    return x, KrylovInfo(iterations=int(info['iterations']), relres=float(info['relres']),
                         stop_reason=f"exact-{spec['method']}-{info['stop']}", negative_curvature=info['stop'] == 'negcurv')


CURV.AdaptiveFidelityCurvature.rebuild_multisecant = ad_rebuild
CURV.AdaptiveFidelityCurvature.solve = ad_solve
CURV.UnifiedAuxiliaryCurvature.solve = aux_solve

ARMS = {'cdiis': dict(kind='cdiis'), 'adiis': dict(kind='blend', mode='adiis'), 'ediis': dict(kind='blend', mode='ediis'),
        'aurora': dict(kind='aurora'), 'kry1': dict(kind='kry1')}
for m in (4, 8, 16):
    ARMS[f'gdm_m{m}'] = dict(kind='gdm', memory=m)
    ARMS[f'arh_m{m}'] = dict(kind='arh', memory=m)
for k in (2, 4, 8): ARMS[f'ncg_k{k}'] = dict(kind='ncg', kmax=k)
ARMS['ah_def'] = dict(kind='ah'); ARMS['ah_fast'] = dict(kind='ah', max_cycle_inner=2, ah_max_cycle=4)
ARMS['ah_diis2'] = dict(kind='ah', diis_first=2)
# pilot 2
ARMS['arh_m8_tr'] = dict(kind='arh', memory=8, fixed_tr=True)
ARMS['arh_m8_tr_kry1'] = dict(kind='arh', memory=8, fixed_tr=True, kry1=True)
ARMS['gdm_m8_kry1'] = dict(kind='gdm', memory=8, kry1=True)
for b0 in ('gap', 'id'):
    ARMS[f'lbfgs_{b0}'] = dict(kind='lbfgs', b0=b0)
    ARMS[f'lbfgs_{b0}_kry1'] = dict(kind='lbfgs', b0=b0, kry1=True)
for meth, nm in (('cg', 'pncg'), ('ah', 'pah')):
    for k in (1, 2, 3):
        for when in ('first', 'all'):
            ARMS[f'{nm}_k{k}_{when}'] = dict(kind='inner', method=meth, k=k, first=(when == 'first'), prec='A')
    ARMS[f'{nm}_diag_k2_all'] = dict(kind='inner', method=meth, k=2, first=False, prec='diag')
ARMS['pncg_k2_first_inj'] = dict(kind='inner', method='cg', k=2, first=True, prec='A', inject=True)
# full run: plain L-BFGS with AURORA's energy-rejection backtracking (halve the step, up to 4 times); dropped after
# frame 7 if it fails there (DROP_IF_FAIL)
ARMS['lbfgs_gap_ls'] = dict(kind='lbfgs', b0='gap', ls=True)
ARMS['lbfgs_gap_ls_kry1'] = dict(kind='lbfgs', b0='gap', ls=True, kry1=True)
FULL = ['cdiis', 'adiis', 'aurora', 'kry1', 'lbfgs_gap_ls', 'lbfgs_gap_ls_kry1', 'pncg_k2_first', 'pncg_k3_first',
        'pah_k2_first', 'pncg_diag_k2_all', 'ah_def', 'gdm_m8', 'arh_m8']
PILOT2 = ['cdiis', 'aurora', 'kry1', 'lbfgs_gap', 'lbfgs_id', 'lbfgs_gap_kry1', 'lbfgs_id_kry1',
          *[f'pncg_k{k}_{w}' for k in (1, 2, 3) for w in ('first', 'all')], 'pncg_k2_first_inj', 'pncg_diag_k2_all',
          *[f'pah_k{k}_{w}' for k in (1, 2, 3) for w in ('first', 'all')], 'pah_diag_k2_all',
          'gdm_m8_kry1', 'arh_m8_tr', 'arh_m8_tr_kry1']

p = argparse.ArgumentParser()
p.add_argument('--output', required=True); p.add_argument('--baseline', required=True)
p.add_argument('--start', type=int, default=7); p.add_argument('--end', type=int, default=50)
p.add_argument('--arms', default=None); p.add_argument('--group', default='pilot-50-second-order-2'); p.add_argument('--tag', default='pilot')
a = p.parse_args()
NAMES = ({'pilot2': PILOT2, 'full': FULL}.get(a.arms) or a.arms.split(',')) if a.arms else list(ARMS)
assert all(n in ARMS for n in NAMES) and 'aurora' in NAMES
out = Path(a.output); out.mkdir(parents=True, exist_ok=True); base = Path(a.baseline)
lib.num_threads(3)
z = np.load(base / 'frame_000.npz')['atomic_numbers']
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


def seed_kry1(env, info):
    t0 = time.perf_counter()
    C = cp.asarray(env['mo_coeff']); occ = cp.asarray(env['mo_occ']); fock = cp.asarray(env['fock'])
    cur = env['curvature']; cur._ensure_aux(C, occ); aux = cur._aux; aux.fidelity_mode = 'full'
    fb = aux._fock_blocks(fock, C); d = cp.asarray(aux.diagonal(fock, C, 0.05))
    A = lambda v: cp.asarray(aux._base(v, fb)[0], dtype=cp.float64)
    g, _hd = AUR._g_hdiag_rhf_like(C, occ, fock); g = cp.asarray(g, dtype=cp.float64).reshape(-1)
    hop = gsoscf.gen_g_hop_rhf(MODE['mf'], C, occ, fock_ao=fock)[1]
    u = _pcg(A, g, d); v = u / cp.linalg.norm(u); hv = cp.asarray(hop(v), dtype=cp.float64).reshape(-1)
    info.update(seed_seconds=time.perf_counter() - t0)
    return [(v, hv, None)]


def seed_kry1_diag(env, info, b0, floor=0.05):
    """kry1 for plain L-BFGS: d1 = B0^-1 g / |.| with the arm's own B0 (gap diagonal, or identity -> g/|g|)."""
    t0 = time.perf_counter()
    C = cp.asarray(env['mo_coeff']); occ = cp.asarray(env['mo_occ']); fock = cp.asarray(env['fock'])
    g, hd = AUR._g_hdiag_rhf_like(C, occ, fock); g = cp.asarray(g, dtype=cp.float64).reshape(-1)
    u = g / cp.maximum(cp.abs(cp.asarray(hd, dtype=cp.float64).reshape(-1)), floor) if b0 == 'gap' else g
    v = u / cp.linalg.norm(u)
    hop = gsoscf.gen_g_hop_rhf(MODE['mf'], C, occ, fock_ao=fock)[1]; hv = cp.asarray(hop(v), dtype=cp.float64).reshape(-1)
    info.update(seed_seconds=time.perf_counter() - t0)
    return [(v, hv, None)]


def frame_start(step):
    cur = np.load(base / f'frame_{step:03d}.npz')
    mol = gto.M(atom=list(zip(z.tolist(), cur['coordinates_angstrom'])), basis='6-31g*', unit='Angstrom', cart=False, charge=0, spin=0, verbose=0)
    s = mol.intor('int1e_ovlp')
    past = [past_frame(step - j) for j in range(1, 8)]
    hg, hinfo = hpd_start(s, [x[0] for x in past], [x[1] for x in past], [x[2] for x in past], coeffs='online')
    mfc = dft.RKS(mol); mfc.xc = 'b3lyp'; mfc.grids.level = 3; mfc.max_memory = 6000; mfc.max_cycle = 100
    mfc.conv_tol = 1e-9; mfc.conv_tol_grad = None; mfc.chkfile = None; mfc.verbose = 0
    e, c = mfc.eig(hg, s); occ = mfc.get_occ(e, c); dm = mfc.make_rdm1(c, occ)
    assert hinfo.get('source') == 'online' and not hinfo.get('fallback')
    return cur, mol, mfc, c, occ, dm


def start_gnorm(start):
    """|g| at the start orbitals (one extra KS build per frame, outside all timers)."""
    cur, mol, mfc, c, occ, dm = start
    mf, _count, _cache = gpu_mf(mfc); pt = SO.Problem(mf, occ).evaluate(cp.asarray(c))
    return float(cp.linalg.norm(pt.g))


def gpu_mf(mfc):
    mf = mfc.to_gpu(); mf.grids.level = 3; mf.conv_tol = 1e-9; mf.conv_tol_grad = None; mf.max_cycle = 100
    count = dict(veff=0, response=0); cache = {}
    veff = mf.get_veff
    def counted(*args, **kw):
        count['veff'] += 1; v = veff(*args, **kw); cache['v'] = v; return v
    mf.get_veff = counted
    response = mf.gen_response
    def counted_response(*args, **kw):
        vind = response(*args, **kw)
        def cv(dm1):
            count['response'] += 1; return vind(dm1)
        return cv
    mf.gen_response = counted_response
    return mf, count, cache


def solve(step, arm, start):
    gc.collect(); cp.get_default_memory_pool().free_all_blocks()
    cur, mol, mfc, c, occ, dm = start; spec = ARMS[arm]; kind = spec['kind']
    mf, count, cache = gpu_mf(mfc); info = {}; log = []
    sync(); t0 = time.perf_counter()
    if kind in ('cdiis', 'blend'):
        if kind == 'blend': mf.DIIS = SO.make_blend_diis(spec['mode'], cache)
        cyc = []
        mf.callback = lambda env: cyc.append(dict(cycle=int(env['cycle']) + 1, e=float(env['e_tot']), gnorm=float(env['norm_gorb'])))
        mf.kernel(dm0=cp.asarray(dm)); conv = bool(mf.converged); e_tot = float(mf.e_tot); cycles = len(cyc); log = cyc
        gfin = cyc[-1]['gnorm'] if cyc else None
    elif kind in ('aurora', 'kry1', 'lbfgs', 'inner'):
        MODE.clear(); MODE.update(mf=mf, occ=cp.asarray(occ))
        mf = mf.aurora(); mf.aurora_backend = 'gpu'; mf.aurora_curvature = 'adaptive'
        mf.aurora_hessian_fidelity = 'gap' if kind == 'lbfgs' else 'aux-full'; mf.aurora_open_shell_exchange_mode = 'full'
        if kind == 'kry1':
            mf.aurora_restricted_history_size = 5; PROBE['fn'] = lambda env: seed_kry1(env, info)
        if kind == 'lbfgs':
            MODE['b0'] = spec['b0']
            if spec.get('ls'): mf.aurora_energy_reject = True; mf.aurora_max_reject = 4
            if spec.get('kry1'):
                mf.aurora_restricted_history_size = 5; PROBE['fn'] = lambda env: seed_kry1_diag(env, info, spec['b0'])
        if kind == 'inner':
            MODE['inner'] = spec
            if spec.get('inject'): mf.aurora_restricted_history_size = 4 + spec['k']
        try:
            mf.kernel(dm0=cp.asarray(dm))
        finally:
            PROBE['fn'] = None
            mode_log = {k_: MODE[k_] for k_ in ('inner_log', 'gammas') if k_ in MODE}; MODE.clear()
        st = mf.aurora_stats; conv = bool(mf.converged); e_tot = float(mf.e_tot); cycles = int(st['cycles'])
        mh = list(st.get('macro_history', ()))
        log = [dict(cycle=i + 1, gnorm=float(x['gradient_norm']), e=float(x['energy']), stop=str(x['stop_reason'])) for i, x in enumerate(mh)]
        gfin = log[-1]['gnorm'] if log else None; info.update(mode_log)
    elif kind in ('gdm', 'arh', 'ncg'):
        prob = SO.Problem(mf, occ)
        C0 = cp.asarray(c)
        if kind == 'gdm': pt, conv, log = SO.gdm(prob, C0, memory=spec['memory'], kry1=spec.get('kry1', False))
        elif kind == 'arh': pt, conv, log = SO.arh(prob, C0, memory=spec['memory'], fixed_tr=spec.get('fixed_tr', False), kry1=spec.get('kry1', False))
        else: pt, conv, log = SO.newton_cg(prob, C0, kmax=spec['kmax'])
        e_tot = pt.e; cycles = len(log); gfin = float(cp.linalg.norm(pt.g)); info.update(rejected=prob.n_reject, hop_setups=prob.n_hop_setup)
    elif kind == 'ah':
        mo = cp.asarray(c); mo_occ = cp.asarray(occ); pre = 0
        if spec.get('diis_first'):
            mf.max_cycle = spec['diis_first']; mf.kernel(dm0=cp.asarray(dm)); pre = spec['diis_first']
            mo = mf.mo_coeff; mo_occ = mf.mo_occ; mf.max_cycle = 100
        mfn = mf.newton()
        for key in ('max_cycle_inner', 'ah_max_cycle'):
            if key in spec: setattr(mfn, key, spec[key])
        mac = []
        mfn.callback = lambda env: mac.append(dict(cycle=int(env['imacro']) + 1, e=float(env['e_tot']), gnorm=float(env['norm_gorb'])))
        mfn.kernel(mo_coeff=mo, mo_occ=mo_occ); conv = bool(mfn.converged); e_tot = float(mfn.e_tot)
        cycles = pre + len(mac); log = mac; gfin = mac[-1]['gnorm'] if mac else None; info.update(diis_cycles=pre)
    sync(); t = time.perf_counter() - t0
    g1 = log[0].get('gnorm') if log else None
    return dict(step=step, arm=arm, kind=kind, converged=bool(conv), cycles=int(cycles), ks_builds=count['veff'],
                hops=count['response'], scf_seconds=t, energy=e_tot, energy_error=abs(e_tot - float(cur['energy_hartree'])),
                final_gnorm=gfin, g1=g1, log=log, **info)


def preflight(start):
    """FD check of the conventions used by the direct solvers: dE = 2 g.x + x.h.x."""
    cur, mol, mfc, c, occ, dm = start
    mf, count, cache = gpu_mf(mfc); prob = SO.Problem(mf, occ); C0 = cp.asarray(c)
    pt = prob.evaluate(C0); x = -pt.g / prob.h_diag(pt); x *= 1e-3 / float(cp.linalg.norm(x))
    ep = prob.evaluate(prob.rotate(C0, x)[0]).e; em = prob.evaluate(prob.rotate(C0, -x)[0]).e
    g_, hop, _hd = gsoscf.gen_g_hop_rhf(mf, C0, cp.asarray(occ), fock_ao=pt.F)
    hx = cp.asarray(hop(x.ravel())).ravel()
    slope_fd = (ep - em) / 2.0; slope = 2.0 * float(cp.vdot(pt.g, x))
    curv_fd = ep + em - 2 * pt.e; curv = 2.0 * float(cp.vdot(x.ravel(), hx))
    U = prob.rotate(C0, x)[1]; Xt = prob.transport(pt.g, U)
    res = dict(slope_ratio=slope_fd / slope, curv_ratio=curv_fd / curv, g_match=float(cp.linalg.norm(cp.asarray(g_).ravel() - pt.g.ravel()) / cp.linalg.norm(pt.g)),
               transport_norm_ratio=float(cp.linalg.norm(Xt) / cp.linalg.norm(pt.g)))
    print('PREFLIGHT', res, flush=True)
    assert abs(res['slope_ratio'] - 1) < 1e-3 and abs(res['curv_ratio'] - 1) < 2e-2 and res['g_match'] < 1e-8 and abs(res['transport_norm_ratio'] - 1) < 1e-10, res


DROPPED_FILE = out / 'dropped_arms.json'
if DROPPED_FILE.exists():
    NAMES = [n for n in NAMES if n not in json.loads(DROPPED_FILE.read_text())]
    print('DROPPED_EARLIER', json.loads(DROPPED_FILE.read_text()), flush=True)
DROP_IF_FAIL = [n for n in NAMES if ARMS[n].get('ls')]
assert NAMES[-1] not in DROP_IF_FAIL
for arm in NAMES: (out / arm).mkdir(exist_ok=True)
RUNS = {}
for arm in NAMES:
    try:
        r_ = wandb.init(entity=ENTITY, project=PROJECT, id=f"exp47-{a.tag}-{arm.replace('_', '-')}", name=f'exp47 {arm} [{a.tag}]', group=a.group,
                        job_type='replay', resume='allow', config=dict(experiment=47, arm=arm, **ARMS[arm], start='hpd_online', frames=f'{a.start}-{a.end}'),
                        dir=str(out / arm), reinit='create_new', settings=wandb.Settings(init_timeout=90))
        r_.define_metric('frame'); r_.define_metric('*', step_metric='frame'); RUNS[arm] = r_
    except Exception as exc: print('WANDB_INIT_ERROR', arm, type(exc).__name__, flush=True)

got = [int(f.stem.split('_')[1]) for f in (out / NAMES[-1]).glob('result_*.json')]
done = max(got or [a.start - 1]); print('RESUME_AFTER', done, flush=True)
first = done < a.start
for step in range(done + 1, a.end + 1):
    for j in range(1, 8): past_frame(step - j)
    start = frame_start(step); g0 = start_gnorm(start)
    if first: preflight(start)
    order = NAMES[step % len(NAMES):] + NAMES[:step % len(NAMES)]
    rows = {}
    for arm in order:
        try: rows[arm] = solve(step, arm, start)
        except Exception as exc:
            rows[arm] = dict(step=step, arm=arm, kind=ARMS[arm]['kind'], converged=False, error=f'{type(exc).__name__}: {exc}'[:300])
            print('ARM_ERROR', step, arm, rows[arm]['error'], flush=True)
    for arm in NAMES:
        rows[arm]['g0'] = g0
        if 'energy' in rows[arm]: rows[arm]['energy_gap_vs_aurora'] = abs(rows[arm]['energy'] - rows['aurora']['energy'])
    if first:
        for arm in NAMES:
            r = rows[arm]
            print('CHECK', arm, {k: r.get(k) for k in ('converged', 'cycles', 'ks_builds', 'hops', 'scf_seconds', 'energy_error', 'g0', 'g1', 'final_gnorm', 'rejected', 'error')},
                  [x.get('stop') for x in r.get('log', [])][:3], flush=True)
        bad = [arm for arm in NAMES if not rows[arm].get('converged') or rows[arm].get('energy_error', 1) > 1e-8]
        print('CHECK_FAILED_ARMS', bad, flush=True)
        assert 'aurora' not in bad and 'cdiis' not in bad, bad
        drop = [n for n in bad if n in DROP_IF_FAIL]
        if drop:
            atomic_json(DROPPED_FILE, drop); print('DROPPED', drop, flush=True)
        first = False
    for arm in NAMES:
        atomic_json(out / arm / f'result_{step:05d}.json', rows[arm])
        if arm in RUNS:
            try: RUNS[arm].log({'frame': step, **{k: (float(v) if isinstance(v, bool) else v) for k, v in rows[arm].items() if isinstance(v, (int, float, bool)) and k != 'step'}})
            except Exception as exc: print('WANDB_LOG_ERROR', type(exc).__name__, flush=True)
    for fr in [f for f in PAST if f < step - 6]: del PAST[fr]
    if DROPPED_FILE.exists():
        _dr = json.loads(DROPPED_FILE.read_text()); _rows_names = list(NAMES); NAMES = [n for n in NAMES if n not in _dr]
    else: _rows_names = NAMES
    print('STEP', step, *[f"{arm} {rows[arm].get('cycles', '-')}/{rows[arm].get('ks_builds', '-')}+{rows[arm].get('hops', 0)}{'' if rows[arm].get('converged') else '!NC'}" for arm in _rows_names], flush=True)
for r_ in RUNS.values(): r_.finish()
print('COMPLETE', flush=True)
