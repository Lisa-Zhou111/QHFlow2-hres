"""Experiment 48 (Track 1, stages 1.0-1.1): where does the cost and the error of H.d1 sit, and how cheap can it get?

Offline, no SCF replay. Development frames 7, 13, ..., 295 (49 frames) of the experiment 45 dataset: at the stored
start orbitals C0, Fock F0 and kry1 direction d1 (the exact point where kry1 needs H.d1) it evaluates
  h_op(x) = 2 [ (F_vv x - x F_oo) + C_v^T v(dm1) C_o ],   dm1 = C_v (2x) C_o^T + h.c.   (gpu4pyscf gen_g_hop_rhf)
  v(dm1)  = J[dm1] - (hyb/2) K[dm1] + f_xc[dm1]                                              (B3LYP: hyb = 0.2)
Stage 1.0, decomposition: norms and curvature (d1 . part) of the orbital-energy term and of the J, K and XC-kernel
responses; their shares of |H d1| and of the error of AURORA's operator, H d1 - A d1; GPU time of each piece.
Stage 1.1, candidates (each: setup time per frame, warm time per product, accuracy):
  exact            gen_g_hop_rhf on the SCF object (reference; setup = operator build incl. XC kernel)
  jk_noxc          exact J and K, no XC kernel
  A1 df_<aux>      J and K by density fitting (def2-universal-jkfit; also def2-svp-jkfit), exact-grid XC kernel;
                   Setup = DF tensor build (charged: the SCF itself is not DF)
  A2 df_noxc       DF J/K, no XC kernel;  df_xc_l<g>: DF J/K + XC kernel on a coarse grid (level g = 0, 1; grid
                   build charged)
  A3 scr<t>        exact method with looser integral screening direct_scf_tol = t (1e-10, 1e-8; default 1e-13)
  A4 aux_<basis>   AURORA's operator A itself with a bigger auxiliary basis (valence-sto-3g = current A, sto-3g,
                   minao, 6-31g, def2-svp); A4 is a separate candidate (it changes every AURORA step, not just d1),
                   also scored on the exact-step direction x*/|x*| and on a random unit direction.
Accuracy, in experiment 46's terms (y = candidate, h = H d1, a = A d1, Delta = h - a): relative error |y-h|/|h|,
error of the correction |y-h|/|Delta|, curvature ratio d1.y / d1.h, and the split y - a = beta Delta + orthogonal
(beta-equivalent and orthogonal error / |h|). Pre-flight on the first frame: exact h_op reproduces the stored H d1,
the J/K/XC split reproduces h_op, the current A (valence-sto-3g) reproduces the stored A d1.
"""

import argparse, gc, importlib, json, math, sys, time, traceback
from pathlib import Path
import numpy as np
import cupy as cp
import gpu4pyscf  # noqa
from gpu4pyscf.scf import soscf as gsoscf
from pyscf import gto, dft, lib
from pyscf.lib import logger
sys.path.insert(0, '/scratch/wz2999/software/pyaies_2056af1/scf/aurora/cpugpu')
import pyscf_aurora  # noqa
AUR = importlib.import_module('pyscf_aurora.aurora'); BK = importlib.import_module('pyscf_aurora.backend')
import wandb
ENTITY = 'jl16678-new-york-university'; PROJECT = 'aspirin-poly4-d-loss'; GROUP = 'offline-hv-approx'

p = argparse.ArgumentParser()
p.add_argument('--output', required=True)
p.add_argument('--data', default='/scratch/wz2999/experiments/hpd_aurora_kry1/data')
p.add_argument('--frames', default='7:296:6')
p.add_argument('--reps', type=int, default=3)
a = p.parse_args()
FRAMES = list(range(*[int(x) for x in a.frames.split(':')]))
assert max(FRAMES) <= 3000  # development frames only
out = Path(a.output); out.mkdir(parents=True, exist_ok=True); data = Path(a.data)
lib.num_threads(3)
DF_AUX = ['def2-universal-jkfit', 'def2-svp-jkfit']
A4_AUX = ['valence-sto-3g', 'sto-3g', 'minao', '6-31g', 'def2-svp']


def sync(): cp.cuda.Stream.null.synchronize()


def timed(fn, reps):
    """(result, first-call seconds, median warm seconds)."""
    sync(); t0 = time.perf_counter(); r = fn(); sync(); first = time.perf_counter() - t0
    ts = []
    for _ in range(reps):
        sync(); t0 = time.perf_counter(); r = fn(); sync(); ts.append(time.perf_counter() - t0)
    return r, first, float(np.median(ts))


def setup_time(fn):
    sync(); t0 = time.perf_counter(); r = fn(); sync(); return r, time.perf_counter() - t0


def nrm(x): return float(cp.linalg.norm(x))


def metrics(y, h, av, v):
    D = h - av; e = y - h; b = float(cp.vdot(y - av, D)) / float(cp.vdot(D, D))
    return dict(relerr=nrm(e) / nrm(h), corr_err=nrm(e) / nrm(D), curv=float(v @ y) / float(v @ h),
                beta=b, orth=nrm(y - av - b * D) / nrm(h))


def rks(mol, grid=3, **kw):
    mf = dft.RKS(mol); mf.xc = 'b3lyp'; mf.grids.level = grid; mf.max_memory = 6000; mf.verbose = 0
    mf.conv_tol = 1e-9; mf.conv_tol_grad = None
    for k, val in kw.items(): setattr(mf, k, val)
    return mf


def frame_eval(fr):
    st = dict(np.load(data / f'frame_{fr:05d}.npz')); assert int(st['frame']) == fr
    mol = gto.M(atom=list(zip(st['atomic_numbers'].tolist(), st['coords_angstrom'])), basis='6-31g*', unit='Angstrom',
                cart=False, charge=0, spin=0, verbose=0)
    C = cp.asarray(st['mo_coeff0']); occ = cp.asarray(st['mo_occ0']); F = cp.asarray(st['fock0'])
    no = int((st['mo_occ0'] > 0).sum()); nv = C.shape[1] - no
    Cv, Co = C[:, no:], C[:, :no]
    v = cp.asarray(st['d1']); h_st = cp.asarray(st['h_d1']); a_st = cp.asarray(st['a_d1'])
    X = v.reshape(nv, no); Fmo = C.T @ F @ C
    t_orb = (2.0 * (Fmo[no:, no:] @ X - X @ Fmo[:no, :no])).ravel()
    dm1 = Cv @ (2.0 * X) @ Co.T; dm1 = dm1 + dm1.T
    proj = lambda vv: (2.0 * (Cv.T @ cp.asarray(vv) @ Co)).ravel()
    row = dict(frame=fr, nvir=nv, nocc=no, cand={})

    mf = rks(mol).to_gpu(); _, row['grid_build_s'] = setup_time(lambda: mf.grids.build())
    # ---- exact reference ----
    (g_, hop, _hd), t_set = setup_time(lambda: gsoscf.gen_g_hop_rhf(mf, C, occ, fock_ao=F))
    h, t1, tw = timed(lambda: cp.asarray(hop(v), dtype=cp.float64).ravel(), a.reps)
    row['check_h_vs_stored'] = nrm(h - h_st) / nrm(h_st)
    row['check_g_vs_stored'] = nrm(cp.asarray(g_).ravel() - cp.asarray(st['g'])) / nrm(cp.asarray(st['g']))
    av = a_st
    row['cand']['exact'] = dict(setup_s=t_set, first_s=t1, prod_s=tw, **metrics(h, h, av, v))
    # ---- stage 1.0: decomposition ----
    vind, t_vset = setup_time(lambda: mf.gen_response(C, occ, singlet=None, hermi=1))
    vtot, _f, t_vind = timed(lambda: vind(dm1), a.reps)
    vj, _f, t_j = timed(lambda: mf.get_j(mol, dm1, hermi=1), a.reps)
    vk, _f, t_k = timed(lambda: mf.get_k(mol, dm1, hermi=1), a.reps)
    hyb = float(mf._numint.hybrid_coeff(mf.xc, spin=mol.spin))
    vxc = cp.asarray(vtot) - (cp.asarray(vj) - 0.5 * hyb * cp.asarray(vk))
    R_J, R_K, R_X = proj(vj), proj(-0.5 * hyb * cp.asarray(vk)), proj(vxc)
    row['check_split'] = nrm(t_orb + R_J + R_K + R_X - h) / nrm(h)
    resp_a = av - t_orb; err = h - av; err_jk = (R_J + R_K) - resp_a
    dot = lambda x: float(v @ x)
    row['decomp'] = dict(
        hyb=hyb, norm_h=nrm(h), share_orb=nrm(t_orb) / nrm(h), share_J=nrm(R_J) / nrm(h), share_K=nrm(R_K) / nrm(h),
        share_XC=nrm(R_X) / nrm(h), curv_h=dot(h), curv_orb=dot(t_orb), curv_J=dot(R_J), curv_K=dot(R_K), curv_XC=dot(R_X),
        curv_a=dot(av), err_rel=nrm(err) / nrm(h), err_share_jk=nrm(err_jk) / nrm(err), err_share_xc=nrm(R_X) / nrm(err),
        err_curv=dot(err), err_curv_jk=dot(err_jk), err_curv_xc=dot(R_X),
        t_setup_response=t_vset, t_vind=t_vind, t_J=t_j, t_K=t_k)
    # exact J/K without XC kernel
    jk = lambda m: m.get_jk(mol, dm1, hermi=1)
    (vj2, vk2), _f, t_jk = timed(lambda: jk(mf), a.reps)
    y = t_orb + proj(cp.asarray(vj2) - 0.5 * hyb * cp.asarray(vk2))
    row['cand']['jk_noxc'] = dict(setup_s=0.0, prod_s=t_jk, **metrics(y, h, av, v))

    def safe(name, fn):
        try: row['cand'][name] = fn()
        except Exception as exc:
            row['cand'][name] = dict(error=f'{type(exc).__name__}: {exc}'[:300]); traceback.print_exc()

    # ---- A1 / A2: density fitting ----
    def df_cand(aux, only_dfj=False, xc_grid=None, noxc=False):
        mfd = rks(mol, grid=3 if xc_grid is None else xc_grid).to_gpu().density_fit(auxbasis=aux, only_dfj=only_dfj)
        _, t_df = setup_time(lambda: mfd.with_df.build())
        t_grid = 0.0
        if xc_grid is None: mfd.grids = mf.grids  # the SCF's own grid: no extra setup
        else: _, t_grid = setup_time(lambda: mfd.grids.build())
        if noxc:
            (vjd, vkd), _f, t_p = timed(lambda: jk(mfd), a.reps)
            yy = t_orb + proj(cp.asarray(vjd) - 0.5 * hyb * cp.asarray(vkd)); t_vs = 0.0
        else:
            vd, t_vs = setup_time(lambda: mfd.gen_response(C, occ, singlet=None, hermi=1))
            vr, _f, t_p = timed(lambda: vd(dm1), a.reps); yy = t_orb + proj(vr)
        try: naux = int(mfd.with_df.auxmol.nao)
        except Exception: naux = None
        return dict(setup_s=t_df + t_grid + t_vs, setup_df_s=t_df, setup_grid_s=t_grid, setup_resp_s=t_vs, prod_s=t_p,
                    naux=naux, **metrics(yy, h, av, v))
    for aux in DF_AUX:
        tag = aux.replace('def2-', '').replace('-jkfit', '')
        safe(f'df_{tag}', lambda: df_cand(aux))
    safe('df_noxc', lambda: df_cand(DF_AUX[0], noxc=True))
    for gl in (0, 1): safe(f'df_xc_l{gl}', lambda: df_cand(DF_AUX[0], xc_grid=gl))

    # ---- A3: looser screening ----
    def scr_cand(tol):
        m3 = rks(mol, direct_scf_tol=tol).to_gpu(); m3.grids = mf.grids
        (_g3, hop3, _h3), t_s = setup_time(lambda: gsoscf.gen_g_hop_rhf(m3, C, occ, fock_ao=F))
        yy, _f, t_p = timed(lambda: cp.asarray(hop3(v), dtype=cp.float64).ravel(), a.reps)
        return dict(setup_s=t_s, prod_s=t_p, **metrics(yy, h, av, v))
    for tol in (1e-10, 1e-8): safe(f'scr{tol:.0e}', lambda: scr_cand(tol))

    # ---- A4: AURORA's operator with a bigger auxiliary basis ----
    xs = cp.asarray(st['xstar']); xs = xs / cp.linalg.norm(xs)
    rng = np.random.default_rng(fr); rv = cp.asarray(rng.standard_normal(v.size)); rv /= cp.linalg.norm(rv)
    hx = cp.asarray(hop(xs), dtype=cp.float64).ravel(); hr = cp.asarray(hop(rv), dtype=cp.float64).ravel()
    def a4_cand(basis):
        mfa = mf.aurora(); mfa.aurora_backend = 'gpu'; mfa.aurora_curvature = 'adaptive'
        mfa.aurora_hessian_fidelity = 'aux-full'; mfa.aurora_open_shell_exchange_mode = 'full'; mfa.aurora_auxbasis = basis
        log = logger.new_logger(mfa, 0)
        def build():
            curv, _mode = AUR._make_curvature(mfa, C, occ, log); curv._ensure_aux(C, occ)
            aux = curv._aux; aux.fidelity_mode = 'full'; return aux
        with BK.use_backend(mfa, force='gpu'):  # AURORA's array namespace is cupy only inside its backend context
            aux, t_s = setup_time(build)
            fb = aux._fock_blocks(F, C); A = lambda u: cp.asarray(aux._base(u, fb)[0], dtype=cp.float64).ravel()
            yy, _f, t_p = timed(lambda: A(v), a.reps)
            m = metrics(yy, h, av, v)
            return dict(setup_s=t_s, prod_s=t_p, naux=int(aux.naux), label=str(aux.aux_label),
                        relerr_xstar=nrm(A(xs) - hx) / nrm(hx), curv_xstar=float(xs @ A(xs)) / float(xs @ hx),
                        relerr_rand=nrm(A(rv) - hr) / nrm(hr), check_vs_stored_a=nrm(yy - a_st) / nrm(a_st), **m)
    for basis in A4_AUX: safe(f'aux_{basis}', lambda: a4_cand(basis))
    row['a_relerr_xstar_current'] = row['cand'].get('aux_valence-sto-3g', {}).get('relerr_xstar')
    return row


run = None
try:
    run = wandb.init(entity=ENTITY, project=PROJECT, id='exp48-offline', name='exp48 offline H.v approximations', group=GROUP,
                     job_type='offline', resume='allow', config=dict(experiment=48, frames=a.frames, df_aux=DF_AUX, a4_aux=A4_AUX),
                     dir=str(out), settings=wandb.Settings(init_timeout=90))
    run.define_metric('frame'); run.define_metric('*', step_metric='frame')
except Exception as exc: print('WANDB_INIT_ERROR', type(exc).__name__, flush=True)

done = {int(f.stem.split('_')[1]) for f in out.glob('frame_*.json')}
first = not done
print('GPU', cp.cuda.runtime.getDeviceProperties(0)['name'].decode(), 'FRAMES', len(FRAMES), 'DONE', len(done), flush=True)
for fr in [f for f in FRAMES if f not in done]:
    gc.collect(); cp.get_default_memory_pool().free_all_blocks()
    row = frame_eval(fr)
    if first:
        print('CHECK', {k: row[k] for k in ('check_h_vs_stored', 'check_g_vs_stored', 'check_split')},
              'A(valence-sto-3g) vs stored', row['cand'].get('aux_valence-sto-3g', {}).get('check_vs_stored_a'), flush=True)
        for name, c in row['cand'].items():
            print('CAND', name, {k: (round(val, 6) if isinstance(val, float) else val) for k, val in c.items()}, flush=True)
        print('DECOMP', {k: round(val, 6) for k, val in row['decomp'].items()}, flush=True)
        assert row['check_h_vs_stored'] < 1e-8 and row['check_split'] < 1e-8, 'exact product / decomposition mismatch'
        assert row['cand']['aux_valence-sto-3g'].get('check_vs_stored_a', 1) < 1e-6, 'current A does not reproduce stored A d1'
        first = False
    tmp = out / f'frame_{fr:05d}.tmp'; tmp.write_text(json.dumps(row)); tmp.replace(out / f'frame_{fr:05d}.json')
    if run is not None:
        flat = {'frame': fr, **{f'decomp/{k}': val for k, val in row['decomp'].items()}}
        for name, c in row['cand'].items():
            flat.update({f'{name}/{k}': val for k, val in c.items() if isinstance(val, (int, float)) and not isinstance(val, bool)})
        try: run.log(flat)
        except Exception as exc: print('WANDB_LOG_ERROR', type(exc).__name__, flush=True)
    ex = row['cand']['exact']
    print('FRAME', fr, 'exact %.3fs' % ex['prod_s'], *[f"{n} {c['prod_s']:.3f}s/{c['relerr']:.1e}" for n, c in row['cand'].items() if 'prod_s' in c and n != 'exact'], flush=True)
if run is not None: run.finish()
print('COMPLETE', flush=True)
