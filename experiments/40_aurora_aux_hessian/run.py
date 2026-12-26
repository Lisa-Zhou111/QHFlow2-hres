"""How accurate is AURORA's auxiliary base operator A compared with the exact orbital Hessian H?

Same replay setting as experiments 38/39 (aspirin, B3LYP/6-31G*, poly4 start dm0 = aufbau(H_base), conv_tol 1e-9,
conv_tol_grad None, pyscf_aurora 0.11.4 unmodified on disk, GPU backend, aurora_curvature 'adaptive').
A hook (the kernel's `history = []` line replaced by `history = _probe(locals())`, as in experiment 39) gives access to
AURORA's curvature object, orbitals and KS matrix at the start of a kernel.

Exact H: gpu4pyscf soscf.gen_g_hop_rhf h_op (the operator Newton/CIAH uses; full B3LYP response on the target grid),
same coordinates and units as AURORA (g = 2 F_vo; A = 2(F_vv x - x F_oo) + auxiliary response).

--mode ops    (frames 5..60 step 5) at two points per frame, the SCF start (C0) and the converged orbitals (C*):
   * accuracy of A on probe vectors: true starting error x*, gradient g, diagonal-preconditioned g, random vectors
     (plain and 1/gap weighted): ||(A-H)v||/||Hv||, cos(Av,Hv), Rayleigh ratio v'Av/v'Hv
   * which physics the residual is made of: H = gap + J + K(exact exchange, a_x=0.2) + XC kernel (exact, by
     subtraction) vs A = gap + J_aux + K_aux(diagonal; or full if switched on) + XC(LDA diagonal)
   * first step from C0: -H^-1 g, -A^-1 g (solved), AURORA-like 2-iteration PCG on A, and A with full exchange;
     cosine/distance to x* and the true |g| and dE after taking each step (one KS build each)
   * generalised eigenvalues of (H, A) on a ~25-dim subspace, low-rank structure of R = A - H (random sketch)
   * finite-difference check of H at C*
--mode cycles (frames 5..END) cycle ceilings, all from the same start, all with AURORA's L-BFGS:
   aux          AURORA as in exp 38/39 (A, inner PCG capped at 2)
   aux_solved   A, inner solve converged (separates operator error from the inner cap)
   aux_fullK    A with the full auxiliary exchange coupling actually enabled (aurora_open_shell_exchange_mode 'full')
   exact_cap    A replaced by exact H, inner cap 2 (a perfect NN correction, same solver)
   exact_solved exact H, inner solve converged (exact Newton step every macro + L-BFGS)
   Exact-H response builds are counted separately and not charged: the arms are ceilings, not methods.
"""
import argparse, gc, inspect, importlib, json, os, socket, sys, time
from math import comb
from pathlib import Path
import numpy as np
import cupy as cp
import scipy.linalg
import gpu4pyscf  # noqa
from gpu4pyscf.scf import soscf as gsoscf
from pyscf import gto, dft, lib
sys.path.insert(0, '/scratch/wz2999/software/pyaies_2056af1/scf/aurora/cpugpu')
import pyscf_aurora  # noqa
AUR = importlib.import_module('pyscf_aurora.aurora')
ORIGINAL_KERNEL = AUR.kernel
_src = inspect.getsource(AUR.kernel); _old = 'history: list[tuple[np.ndarray, np.ndarray, Any]] = []'
assert _src.count(_old) == 1
PROBE = {'fn': None}


def _probe(env):
    fn = PROBE['fn']; PROBE['fn'] = None
    if fn is not None:
        fn(env)
    return []


AUR._probe = _probe
exec(compile(_src.replace(_old, 'history = _probe(locals())'), AUR.__file__, 'exec'), AUR.__dict__)

p = argparse.ArgumentParser()
p.add_argument('--mode', choices=['ops', 'cycles'], required=True); p.add_argument('--output', required=True)
p.add_argument('--baseline', required=True); p.add_argument('--end', type=int, default=100); p.add_argument('--tag', default='v1')
p.add_argument('--frames', default=None, help='ops mode: comma-separated frames')
a = p.parse_args()
out = Path(a.output); out.mkdir(parents=True, exist_ok=True); base = Path(a.baseline)
lib.num_threads(3)
z = np.load(base / 'frame_000.npz')['atomic_numbers']
HC = {}
AX = 0.2  # B3LYP exact-exchange fraction


def ham(fr):
    if fr not in HC:
        with np.load(base / f'frame_{fr:03d}.npz') as f: HC[fr] = f['hamiltonian_hartree'].copy()
    return HC[fr]


def sync():
    cp.cuda.Stream.null.synchronize()


def atomic_json(path, obj):
    tmp = path.with_suffix('.tmp'); tmp.write_text(json.dumps(obj)); tmp.replace(path)


def setup(step, fidelity='aux-full', exchange='auto', inner=None):
    gc.collect(); cp.get_default_memory_pool().free_all_blocks()
    cur = np.load(base / f'frame_{step:03d}.npz')
    mol = gto.M(atom=list(zip(z.tolist(), cur['coordinates_angstrom'])), basis='6-31g*', unit='Angstrom', cart=False, charge=0, spin=0, verbose=0)
    s = mol.intor('int1e_ovlp')
    n = min(5, step); hg = np.sum([(-1)**(j + 1) * comb(n, j) * ham(step - j) for j in range(1, n + 1)], axis=0)
    mfc = dft.RKS(mol); mfc.xc = 'b3lyp'; mfc.grids.level = 3; mfc.max_memory = 6000; mfc.max_cycle = 100
    mfc.conv_tol = 1e-9; mfc.conv_tol_grad = None; mfc.chkfile = None; mfc.verbose = 0
    e, c = mfc.eig(hg, s); dm = mfc.make_rdm1(c, mfc.get_occ(e, c))
    mf = mfc.to_gpu(); mf.grids.level = 3; mf.conv_tol = 1e-9; mf.conv_tol_grad = None; mf.max_cycle = 100
    count = dict(veff=0)
    veff = mf.get_veff
    def counted(*args, **kw):
        count['veff'] += 1; return veff(*args, **kw)
    mf.get_veff = counted
    mf = mf.aurora(); mf.aurora_backend = 'gpu'; mf.aurora_curvature = 'adaptive'; mf.aurora_hessian_fidelity = fidelity
    mf.aurora_open_shell_exchange_mode = exchange
    if inner:
        mf.aurora_rks_max_cycle_inner = inner; mf.aurora_max_cycle_inner = max(inner, int(mf.aurora_max_cycle_inner)); mf.aurora_residual_tol = 1e-5
    return mf, cp.asarray(dm), count, cur


# ---------------------------------------------------------------- helpers working inside the kernel (cupy) ----------
def pcg(op, b, d, tol, maxiter):
    x = cp.zeros_like(b); r = b.copy(); z_ = r / d; pv = z_.copy(); rz = float(r @ z_); bn = float(cp.linalg.norm(b)); it = 0
    for it in range(1, maxiter + 1):
        q = op(pv); alpha = rz / float(pv @ q); x += alpha * pv; r -= alpha * q
        if float(cp.linalg.norm(r)) <= tol * bn: break
        z_ = r / d; rz2 = float(r @ z_); pv = z_ + (rz2 / rz) * pv; rz = rz2
    return x, it


def thouless(c_from, c_to, s, occ):
    o = occ > 0; v = ~o; m = c_from.T @ s @ c_to[:, o]
    return (m[v] @ cp.linalg.inv(m[o])).reshape(-1)


def cosv(x, y):
    return float(x @ y / (cp.linalg.norm(x) * cp.linalg.norm(y)))


def rel(x, y):
    return float(cp.linalg.norm(x - y) / cp.linalg.norm(y))


class Operators:
    """A (AURORA auxiliary base operator, with switchable pieces) and exact H with its J/K/XC split."""

    def __init__(self, env):
        self.env = env; self.C = cp.asarray(env['mo_coeff']); self.occ = cp.asarray(env['mo_occ']); self.fock = cp.asarray(env['fock'])
        self.mf = env['mf']; self.plain = env['plain_mf']; self.cur = env['curvature']
        o = self.occ > 0; self.Co = self.C[:, o]; self.Cv = self.C[:, ~o]; self.no = int(o.sum()); self.nv = int((~o).sum())
        fm = self.C.T @ self.fock @ self.C; self.foo = fm[:self.no, :self.no]; self.fvv = fm[self.no:, self.no:]
        self.g, self.hop, self.hdiag = gsoscf.gen_g_hop_rhf(self.plain, self.C, self.occ, fock_ao=self.fock)
        self.cur._ensure_aux(self.C, self.occ); self.aux = self.cur._aux; self.fb = self.aux._fock_blocks(self.fock, self.C)
        self.d = cp.asarray(self.aux.diagonal(self.fock, self.C, 0.05))
        self.nH = 0

    def gap(self, x):
        X = x.reshape(self.nv, self.no); return (2 * (self.fvv @ X - X @ self.foo)).reshape(-1)

    def A(self, x, fidelity='coulomb', exchange='diagonal', xc=True, kscale=None):
        aux = self.aux; saved = (aux.fidelity_mode, aux.exchange_mode, aux.xc_curvature_mode, aux.exchange_scale)
        aux.fidelity_mode = fidelity; aux.exchange_mode = exchange
        if not xc: aux.xc_curvature_mode = 'none'
        if kscale is not None: aux.exchange_scale = kscale
        try:
            y, _ = aux._base(x, self.fb)
        finally:
            aux.fidelity_mode, aux.exchange_mode, aux.xc_curvature_mode, aux.exchange_scale = saved
        return cp.asarray(y, dtype=cp.float64)

    def A_parts(self, x):
        a_def = self.A(x)                                   # what AURORA used in exp 38/39 (both 'aux-full' and 'aux-coulomb')
        a_nox = self.A(x, xc=False)
        a_j = self.A(x, xc=False, kscale=0.0)
        a_kf = self.A(x, fidelity='full', exchange='full', xc=False) - a_j
        return dict(total=a_def, gap=self.gap(x), J=a_j - self.gap(x), Kdiag=a_nox - a_j, Kfull=a_kf, XC=a_def - a_nox,
                    total_fullK=a_j + a_kf + (a_def - a_nox), total_auxfull_flag=self.A(x, fidelity='full'))

    def H(self, x):
        self.nH += 1; return cp.asarray(self.hop(x)).reshape(-1)

    def H_parts(self, x):
        h = self.H(x); X = x.reshape(self.nv, self.no)
        dm1 = self.Cv @ (2 * X) @ self.Co.T; dm1 = dm1 + dm1.T
        vj, vk = self.plain.get_jk(self.plain.mol, dm1, hermi=1)
        hj = (2 * self.Cv.T @ cp.asarray(vj) @ self.Co).reshape(-1); hk = (2 * self.Cv.T @ (-0.5 * AX * cp.asarray(vk)) @ self.Co).reshape(-1)
        gp = self.gap(x)
        return dict(total=h, gap=gp, J=hj, K=hk, XC=h - gp - hj - hk)

    def evaluate(self, step):
        env = self.env
        u = AUR._structured_occvir_rotation(step, self.occ); mo = env['orbital_adapter'].rotate_mo(self.C, u)
        e, gr, *_ = AUR._evaluate(env['mf'], mo, self.occ, env['h1e'], env['s1e'])
        return float(e), float(cp.linalg.norm(cp.asarray(gr)))


def ops_analysis(env, target_c, point, seed):
    t0 = time.perf_counter(); O = Operators(env); res = dict(point=point)
    s1e = cp.asarray(env['s1e']); occ = O.occ
    xstar = thouless(O.C, cp.asarray(target_c), s1e, occ); res['xstar_norm'] = float(cp.linalg.norm(xstar)); res['g_norm'] = float(cp.linalg.norm(O.g))
    rng = np.random.default_rng(seed); n = O.nv * O.no
    gapdiag = cp.maximum(cp.abs(O.hdiag), 0.05)
    probes = {'xstar': xstar}
    if point == 'start':
        probes['g'] = O.g.copy(); probes['Pg'] = O.g / O.d
    for i in range(6): probes[f'rand{i}'] = cp.asarray(rng.standard_normal(n))
    for i in range(6): probes[f'randw{i}'] = cp.asarray(rng.standard_normal(n)) / gapdiag
    pv = {}
    for name, v in probes.items():
        v = v / cp.linalg.norm(v); Ap = O.A_parts(v); Hp = O.H_parts(v); hn = float(cp.linalg.norm(Hp['total']))
        row = dict(rel_err=rel(Ap['total'], Hp['total']), cos=cosv(Ap['total'], Hp['total']), rayleigh=float(v @ Ap['total'] / (v @ Hp['total'])),
                   rel_err_fullK=rel(Ap['total_fullK'], Hp['total']), rayleigh_fullK=float(v @ Ap['total_fullK'] / (v @ Hp['total'])),
                   auxfull_flag_vs_default=rel(Ap['total_auxfull_flag'], Ap['total']),
                   gap_check=float(cp.linalg.norm(Ap['gap'] - Hp['gap']) / hn),
                   err_J=float(cp.linalg.norm(Ap['J'] - Hp['J']) / hn), err_Kdiag=float(cp.linalg.norm(Ap['Kdiag'] - Hp['K']) / hn),
                   err_Kfull=float(cp.linalg.norm(Ap['Kfull'] - Hp['K']) / hn), err_XC=float(cp.linalg.norm(Ap['XC'] - Hp['XC']) / hn),
                   mag_gap=float(cp.linalg.norm(Hp['gap']) / hn), mag_J=float(cp.linalg.norm(Hp['J']) / hn),
                   mag_K=float(cp.linalg.norm(Hp['K']) / hn), mag_XC=float(cp.linalg.norm(Hp['XC']) / hn))
        pv[name] = row
    res['probes'] = pv
    # subspace generalized eigenvalues of (H, A) and low-rank sketch of R = A - H
    basis = [probes[k] for k in probes]
    w = O.g / O.d if point == 'start' else probes['randw0']
    for _ in range(8):
        w = O.H(w / cp.linalg.norm(w)) / O.d; basis.append(w)
    W, _ = cp.linalg.qr(cp.stack([b / cp.linalg.norm(b) for b in basis], 1))
    HW = cp.stack([O.H(W[:, i]) for i in range(W.shape[1])], 1); AW = cp.stack([O.A(W[:, i]) for i in range(W.shape[1])], 1)
    Hs = cp.asnumpy(W.T @ HW); As = cp.asnumpy(W.T @ AW); Hs = (Hs + Hs.T) / 2; As = (As + As.T) / 2
    res['sym_check_H'] = float(np.linalg.norm(cp.asnumpy(W.T @ HW) - cp.asnumpy(W.T @ HW).T) / np.linalg.norm(Hs))
    res['sym_check_A'] = float(np.linalg.norm(cp.asnumpy(W.T @ AW) - cp.asnumpy(W.T @ AW).T) / np.linalg.norm(As))
    try:
        lam = scipy.linalg.eigh(Hs, As, eigvals_only=True); res['genev_min'] = float(lam.min()); res['genev_max'] = float(lam.max())
        res['genev_frac_0.8_1.25'] = float(np.mean((lam > 0.8) & (lam < 1.25))); res['genev'] = lam.tolist()
    except Exception as exc:
        res['genev_error'] = str(exc)
    res['subspace_dim'] = int(W.shape[1])
    om = cp.stack([cp.asarray(rng.standard_normal(n)) for _ in range(12)], 1); om /= cp.linalg.norm(om, axis=0)
    R = cp.stack([O.A(om[:, i]) - O.H(om[:, i]) for i in range(12)], 1)
    sv = cp.asnumpy(cp.linalg.svd(R, compute_uv=False)); res['R_sketch_sv_rel'] = (sv / sv[0]).tolist()
    res['R_sketch_rel_fro'] = float(cp.linalg.norm(R) / cp.linalg.norm(cp.stack([O.H(om[:, i]) for i in range(12)], 1)))
    if point == 'start':
        e_start = float(env['e_tot']); res['e_start'] = e_start
        steps = {}
        steps['exactH'], it_h = pcg(O.H, -O.g, O.d, 1e-6, 100)
        steps['A_solved'], _ = pcg(O.A, -O.g, O.d, 1e-8, 300)
        steps['A_cap2'], _ = pcg(O.A, -O.g, O.d, 1e-30, 2)
        steps['A_fullK_solved'], _ = pcg(lambda v: O.A(v, fidelity='full', exchange='full'), -O.g, O.d, 1e-8, 300)
        steps['H_cap2'], _ = pcg(O.H, -O.g, O.d, 1e-30, 2)
        res['exactH_cg_iters'] = it_h
        st = {}
        for k, dx in steps.items():
            e1, g1 = O.evaluate(dx)
            st[k] = dict(norm=float(cp.linalg.norm(dx)), cos_xstar=cosv(dx, xstar), dist_xstar=rel(dx, xstar), g_after=g1, dE_after=e1 - e_start)
        res['steps'] = st
    else:
        # finite-difference check of H (and A) at the converged point, where frame transport is negligible
        v = probes['randw0'] / cp.linalg.norm(probes['randw0']); eps = 1e-3
        gp_ = []
        for sgn in (1, -1):
            u = AUR._structured_occvir_rotation(sgn * eps * v, occ); mo = env['orbital_adapter'].rotate_mo(O.C, u)
            _, gr, *_r = AUR._evaluate(env['mf'], mo, occ, env['h1e'], env['s1e']); gp_.append(cp.asarray(gr).reshape(-1))
        fd = (gp_[0] - gp_[1]) / (2 * eps); hv = O.H(v); av = O.A(v)
        res['fd_vs_H'] = rel(hv, fd); res['fd_vs_A'] = rel(av, fd)
    res['H_applications'] = O.nH; res['seconds'] = time.perf_counter() - t0
    return res


def run_ops():
    frames = [int(f) for f in a.frames.split(',')] if a.frames else list(range(5, 61, 5))
    for step in frames:
        mf, dm0, count, cur = setup(step); mf.kernel(dm0=dm0); assert mf.converged
        cstar = cp.asarray(mf.mo_coeff).copy(); c0_holder = {}
        rows = {'step': step, 'base_cycles': int(mf.aurora_stats['cycles'])}
        mf2, dm0, _, _ = setup(step)
        PROBE['fn'] = lambda env: rows.__setitem__('start', ops_analysis(env, cstar, 'start', step)) or c0_holder.__setitem__('c0', cp.asarray(env['mo_coeff']).copy())
        mf2.max_cycle = 1; mf2.kernel(dm0=dm0)
        mf3, _, _, _ = setup(step)
        PROBE['fn'] = lambda env: rows.__setitem__('converged', ops_analysis(env, c0_holder['c0'], 'converged', step + 1000))
        mf3.max_cycle = 1; mf3.kernel(mo_coeff=cstar, mo_occ=cp.asarray(mf.mo_occ))
        atomic_json(out / f'ops_{step:03d}.json', rows)
        s_ = rows['start']; c_ = rows['converged']
        print('OPS', step, 'start xstar rel_err %.3f rayleigh %.3f | rand %.3f randw %.3f | genev [%.3f, %.3f] | steps' % (
            s_['probes']['xstar']['rel_err'], s_['probes']['xstar']['rayleigh'], s_['probes']['rand0']['rel_err'], s_['probes']['randw0']['rel_err'],
            s_.get('genev_min', np.nan), s_.get('genev_max', np.nan)),
            {k: '%.2e' % v['g_after'] for k, v in s_['steps'].items()}, '| conv xstar rel_err %.3f fd_vs_H %.1e fd_vs_A %.2f' % (
            c_['probes']['xstar']['rel_err'], c_['fd_vs_H'], c_['fd_vs_A']), flush=True)
    print('OPS_COMPLETE', flush=True)


# ---------------------------------------------------------------- cycles mode -------------------------------------------
ARMS = {
    'aux': dict(fidelity='aux-full', exchange='auto', inner=None, exact=False),
    'aux_solved': dict(fidelity='aux-full', exchange='auto', inner=40, exact=False),
    'aux_fullK': dict(fidelity='aux-full', exchange='full', inner=None, exact=False),
    'exact_cap': dict(fidelity='aux-full', exchange='auto', inner=None, exact=True),
    'exact_solved': dict(fidelity='aux-full', exchange='auto', inner=40, exact=True),
}


def install_exact(env, counter):
    cur = env['curvature']; occ = cp.asarray(env['mo_occ']); plain = env['plain_mf']
    cur._ensure_aux(cp.asarray(env['mo_coeff']), occ); aux = cur._aux; ctx = {}
    orig_solve = aux.solve
    def solve(gradient, fock, mo_coeff, **kw):
        c = cp.asarray(mo_coeff); ctx['hop'] = gsoscf.gen_g_hop_rhf(plain, c, occ, fock_ao=cp.asarray(fock))[1]
        return orig_solve(gradient, fock, mo_coeff, **kw)
    def base(x, fblocks):
        counter['hop'] += 1
        hx = cp.asarray(ctx['hop'](cp.asarray(x, dtype=cp.float64))).reshape(-1)
        xa, xb = aux._unpack(x)
        gp = aux._pack(fblocks[0][0] @ xa - xa @ fblocks[0][1], fblocks[1][0] @ xb - xb @ fblocks[1][1])
        return hx, hx - gp
    aux.solve = solve; aux._base = base


def run_cycles():
    names = list(ARMS)
    for arm in names: (out / arm).mkdir(exist_ok=True)
    done = min(max([int(f.stem.split('_')[1]) for f in (out / arm).glob('result_*.json')] or [4]) for arm in names)
    for step in range(done + 1, a.end + 1):
        rows = {}
        order = names[step % len(names):] + names[:step % len(names)]
        for arm in order:
            spec = ARMS[arm]; mf, dm0, count, cur = setup(step, spec['fidelity'], spec['exchange'], spec['inner'])
            counter = {'hop': 0}
            if spec['exact']:
                PROBE['fn'] = lambda env, c=counter: install_exact(env, c)
            sync(); t0 = time.perf_counter(); mf.kernel(dm0=dm0); sync(); t = time.perf_counter() - t0
            st = mf.aurora_stats; mh = list(st.get('macro_history', ()))
            rows[arm] = dict(step=step, arm=arm, converged=bool(mf.converged), cycles=int(st['cycles']), ks_builds=count['veff'],
                             exact_hops=counter['hop'], krylov=int(st.get('krylov_iterations', 0)), scf_seconds=t,
                             energy=float(mf.e_tot), energy_error=abs(float(mf.e_tot) - float(cur['energy_hartree'])),
                             grad_history=[float(x['gradient_norm']) for x in mh], stops=[str(x['stop_reason']) for x in mh],
                             history_restarts=int(st.get('history_restarts', 0)))
        e_ref = rows['aux']['energy']
        for arm in names:
            rows[arm]['energy_gap_vs_aux'] = abs(rows[arm]['energy'] - e_ref)
            atomic_json(out / arm / f'result_{step:05d}.json', rows[arm])
        print('STEP', step, *[f"{arm} {rows[arm]['cycles']}/{rows[arm]['ks_builds']}/{rows[arm]['exact_hops']}{'' if rows[arm]['converged'] else '!NC'}" for arm in names],
              'maxgap %.1e' % max(rows[arm]['energy_gap_vs_aux'] for arm in names), flush=True)
    print('CYCLES_COMPLETE', flush=True)


if a.mode == 'ops':
    run_ops()
else:
    run_cycles()
