"""Diagnostic for experiment 39: is the oracle's gain about directions rather than curvature?

For frames 3..END, run AURORA aux-full (baseline, empty history) from the poly4 start and keep: the starting orbitals C0
(captured by the same one-line hook as run.py, with no seed), the converged orbitals C*, and the final secant pairs.
True starting error of a frame: the Thouless vector X* (vir x occ, in the C0 frame) with C*_occ ~ C0_occ + C0_vir X*,
X* = O_vo O_oo^-1, O = C0^T S C*. Every candidate set is transported into the current C0 frame with the same polar
transport as run.py (cross-geometry overlap for previous-frame quantities), then compared with X*:
  captured(V, v) = ||P_V v||^2 / ||v||^2   (fraction of v inside span V; sign-free)
Sets: oracle pairs (this frame's own s), prev pairs (previous frame's s; what transfer_full received), prev error
(X*_{t-1}), prev two errors (X*_{t-1}, X*_{t-2}), and the base arm's own first step s1. The quantity that matters for
the L-BFGS seed is how much of the part of X* that the first step MISSES (X* minus its projection on s1) each set
captures. y-pairs are not used here; only the s-spans.
"""
import argparse, gc, inspect, importlib, json, os, sys, time
from math import comb
from pathlib import Path
import numpy as np
import cupy as cp
import gpu4pyscf  # noqa
from pyscf import gto, dft, lib
sys.path.insert(0, '/scratch/wz2999/software/pyaies_2056af1/scf/aurora/cpugpu')
import pyscf_aurora  # noqa
AUR = importlib.import_module('pyscf_aurora.aurora')
_src = inspect.getsource(AUR.kernel); _old = 'history: list[tuple[np.ndarray, np.ndarray, Any]] = []'
assert _src.count(_old) == 1
CAP = {}


def _xframe_seed_history(mf, mo_coeff, mo_occ):
    CAP['c0'] = cp.asnumpy(cp.asarray(mo_coeff)).copy(); CAP['occ'] = cp.asnumpy(cp.asarray(mo_occ)).copy()
    return []


AUR._xframe_seed_history = _xframe_seed_history
exec(compile(_src.replace(_old, 'history = _xframe_seed_history(mf, mo_coeff, mo_occ)'), AUR.__file__, 'exec'), AUR.__dict__)

p = argparse.ArgumentParser(); p.add_argument('--output', required=True); p.add_argument('--end', type=int, default=60)
p.add_argument('--baseline', required=True); a = p.parse_args()
out = Path(a.output); out.mkdir(parents=True, exist_ok=True); base = Path(a.baseline)
lib.num_threads(3)
z = np.load(base / 'frame_000.npz')['atomic_numbers']
H = {}


def ham(fr):
    if fr not in H:
        with np.load(base / f'frame_{fr:03d}.npz') as f: H[fr] = f['hamiltonian_hartree'].copy()
    return H[fr]


def molecule(r):
    return gto.M(atom=list(zip(z.tolist(), r)), basis='6-31g*', unit='Angstrom', cart=False, charge=0, spin=0, verbose=0)


def run(step):
    gc.collect(); cp.get_default_memory_pool().free_all_blocks()
    cur = np.load(base / f'frame_{step:03d}.npz'); mol = molecule(cur['coordinates_angstrom']); s = mol.intor('int1e_ovlp')
    n = min(5, step); hg = np.sum([(-1)**(j + 1) * comb(n, j) * ham(step - j) for j in range(1, n + 1)], axis=0)
    mfc = dft.RKS(mol); mfc.xc = 'b3lyp'; mfc.grids.level = 3; mfc.max_memory = 6000; mfc.max_cycle = 100
    mfc.conv_tol = 1e-9; mfc.conv_tol_grad = None; mfc.chkfile = None; mfc.verbose = 0
    e, c = mfc.eig(hg, s); dm = mfc.make_rdm1(c, mfc.get_occ(e, c))
    mf = mfc.to_gpu(); mf.grids.level = 3; mf.conv_tol = 1e-9; mf.conv_tol_grad = None; mf.max_cycle = 100
    mf = mf.aurora(); mf.aurora_backend = 'gpu'; mf.aurora_curvature = 'adaptive'; mf.aurora_hessian_fidelity = 'aux-full'
    last = {}
    def cb(env):
        last['h'] = env['history']; last['c'] = env['mo_coeff']
        if env['cycle'] == 1: last['g0'] = cp.asnumpy(cp.asarray(env['g_orb'])).copy(); last['hdiag'] = cp.asnumpy(cp.asarray(env['hdiag'])).copy()
    mf.callback = cb
    mf.kernel(dm0=cp.asarray(dm)); assert mf.converged
    pairs = [cp.asnumpy(cp.asarray(h[0])) for h in last['h']]
    return dict(mol=mol, s=s, c0=CAP['c0'], occ=CAP['occ'], cstar=cp.asnumpy(cp.asarray(last['c'])), pairs=pairs,
                cycles=int(mf.aurora_stats['cycles']), g0=last['g0'], hdiag=last['hdiag'])


def polar(m):
    w, sv, vt = np.linalg.svd(m); return w @ vt, sv.min()


def transport(vec, u, occ):
    o = occ > 0; v = ~o; nv, no = v.sum(), o.sum()
    k = np.zeros((occ.size, occ.size)); k[np.ix_(v, o)] = vec.reshape(nv, no); k[np.ix_(o, v)] = -vec.reshape(nv, no).T
    return (u.T @ k @ u)[np.ix_(v, o)].reshape(-1)


def thouless(c0, cstar, s, occ):
    o = occ > 0; v = ~o; m = c0.T @ s @ cstar[:, o]
    return (m[v] @ np.linalg.inv(m[o])).reshape(-1)


def captured(vectors, x):
    if not vectors: return float('nan')
    q, _ = np.linalg.qr(np.stack(vectors, 1)); pr = q @ (q.T @ x)
    return float(pr @ pr / (x @ x))


def cos(a_, b_):
    return float(abs(a_ @ b_) / np.linalg.norm(a_) / np.linalg.norm(b_))


rows = []; prev = []  # prev[-1], prev[-2]: dicts with x (in own C0 frame), c0, pairs (in own C* frame), cstar, mol
for step in range(3, a.end + 1):
    t0 = time.perf_counter(); r = run(step); occ = r['occ']
    x = thouless(r['c0'], r['cstar'], r['s'], occ)
    u_or, _ = polar(r['cstar'].T @ r['s'] @ r['c0'])          # this frame's C* -> C0 (same geometry)
    oracle = [transport(v, u_or, occ) for v in r['pairs']]
    row = dict(step=step, cycles=r['cycles'], err_norm=float(np.linalg.norm(x)), n_oracle=len(oracle))
    # base first step s1 = oldest stored pair if no pair was dropped (cycles <= history size 4)
    s1 = oracle[0] if r['cycles'] <= 4 and len(oracle) == r['cycles'] else None
    precg = r['g0'] / np.maximum(np.abs(r['hdiag']), 1e-2)
    row.update(cap_oracle=captured(oracle, x), cos_grad=cos(r['g0'], x), cos_precgrad=cos(precg, x))
    if s1 is not None:
        row['cos_s1'] = cos(s1, x)
        miss = x - s1 * (s1 @ x) / (s1 @ s1); row['miss_frac'] = float(miss @ miss / (x @ x))
        row['miss_cap_oracle'] = captured(oracle, miss)
    if prev:
        p1 = prev[-1]; sx = gto.intor_cross('int1e_ovlp', p1['mol'], r['mol'])
        u_prev_c0, msv = polar(p1['c0'].T @ sx @ r['c0']); u_prev_cs, _ = polar(p1['cstar'].T @ sx @ r['c0'])
        prev_pairs = [transport(v, u_prev_cs, occ) for v in p1['pairs']]
        xp = transport(p1['x'], u_prev_c0, occ)
        row.update(cap_prev_pairs=captured(prev_pairs, x), cos_prev_err=cos(xp, x), cap_prev_err=captured([xp], x),
                   err_norm_ratio=float(np.linalg.norm(x) / np.linalg.norm(p1['x'])), prev_min_sv=float(msv))
        if 'miss_frac' in row:
            row['miss_cap_prev_pairs'] = captured(prev_pairs, miss); row['miss_cap_prev_err'] = captured([xp], miss)
        if len(prev) > 1:
            p2 = prev[-2]; sx2 = gto.intor_cross('int1e_ovlp', p2['mol'], r['mol']); u2, _ = polar(p2['c0'].T @ sx2 @ r['c0'])
            xp2 = transport(p2['x'], u2, occ); row['cap_prev2_err'] = captured([xp, xp2], x)
            if 'miss_frac' in row: row['miss_cap_prev2_err'] = captured([xp, xp2], miss)
            # linear extrapolation of the error vector itself
            xl = 2 * xp - xp2; row['cos_lin_err'] = cos(xl, x)
    prev = (prev + [dict(x=x, c0=r['c0'], cstar=r['cstar'], pairs=r['pairs'], mol=r['mol'])])[-2:]
    row['seconds'] = time.perf_counter() - t0; rows.append(row)
    np.savez(out / f'vec_{step:03d}.npz', x=x, c0=r['c0'], cstar=r['cstar'], pairs=np.array(r['pairs']), occ=occ, g0=r['g0'])
    print('ROW', json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}), flush=True)

(out / 'diag_rows.json').write_text(json.dumps(rows))
keys = sorted({k for r_ in rows for k in r_ if k not in ('step',)})
print('SUMMARY over frames >= 5 (mean / median)')
for k in keys:
    v = np.array([r_[k] for r_ in rows if r_['step'] >= 5 and k in r_ and r_[k] is not None], float)
    if v.size: print(f'  {k:22s} n={v.size:3d} mean {np.nanmean(v):.4f} median {np.nanmedian(v):.4f}')
print('DIAG_COMPLETE', flush=True)
