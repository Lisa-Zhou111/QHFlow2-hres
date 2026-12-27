"""Cost budget for a learned correction of AURORA's auxiliary operator: GPU wall time of the pieces of one AURORA SCF.

At the SCF start of several frames (same setup as experiments 38-42: poly4 start, B3LYP/6-31G*, GPU backend,
aurora 'adaptive', aux-full with full auxiliary exchange as run on GPU, no XC), using the same kernel hook:
  t_A      one application of A (aux._base: gap commutator + auxiliary response), fidelity 'full' and 'coulomb'
  t_H      one application of the exact orbital Hessian (gpu4pyscf gen_g_hop_rhf h_op; reference only)
  t_hop    building the exact h_op closure (once per macro in the exact arms; reference only)
  t_KS     one KS build + energy + gradient at new orbitals (AURORA's _evaluate: what one macro spends on the target)
  t_vec    the non-operator work of one PCG iteration (axpys, dots, preconditioner) at this dimension
Each timed with cupy synchronisation; median of N repeats after warm-up. Also one full AURORA SCF (shallow, as run)
per frame for the per-frame total.
"""
import argparse, gc, inspect, importlib, json, sys, time
from math import comb
from pathlib import Path
import numpy as np
import cupy as cp
import gpu4pyscf  # noqa
from gpu4pyscf.scf import soscf as gsoscf
from pyscf import gto, dft, lib
sys.path.insert(0, '/scratch/wz2999/software/pyaies_2056af1/scf/aurora/cpugpu')
import pyscf_aurora  # noqa
AUR = importlib.import_module('pyscf_aurora.aurora')
_src = inspect.getsource(AUR.kernel); _old = 'history: list[tuple[np.ndarray, np.ndarray, Any]] = []'
assert _src.count(_old) == 1
PROBE = {'fn': None}
def _probe(env):
    fn = PROBE['fn']; PROBE['fn'] = None
    if fn is not None: fn(env)
    return []
AUR._probe = _probe
exec(compile(_src.replace(_old, 'history = _probe(locals())'), AUR.__file__, 'exec'), AUR.__dict__)

p = argparse.ArgumentParser(); p.add_argument('--output', required=True); p.add_argument('--baseline', required=True)
p.add_argument('--frames', default='5,25,50,75,100'); a = p.parse_args()
out = Path(a.output); out.mkdir(parents=True, exist_ok=True); base = Path(a.baseline)
lib.num_threads(3)
z = np.load(base / 'frame_000.npz')['atomic_numbers']; HC = {}


def ham(fr):
    if fr not in HC:
        with np.load(base / f'frame_{fr:03d}.npz') as f: HC[fr] = f['hamiltonian_hartree'].copy()
    return HC[fr]


def setup(step):
    gc.collect(); cp.get_default_memory_pool().free_all_blocks()
    cur = np.load(base / f'frame_{step:03d}.npz')
    mol = gto.M(atom=list(zip(z.tolist(), cur['coordinates_angstrom'])), basis='6-31g*', unit='Angstrom', cart=False, charge=0, spin=0, verbose=0)
    s = mol.intor('int1e_ovlp'); n = min(5, step)
    hg = np.sum([(-1)**(j + 1) * comb(n, j) * ham(step - j) for j in range(1, n + 1)], axis=0)
    mfc = dft.RKS(mol); mfc.xc = 'b3lyp'; mfc.grids.level = 3; mfc.max_memory = 6000; mfc.max_cycle = 100
    mfc.conv_tol = 1e-9; mfc.conv_tol_grad = None; mfc.chkfile = None; mfc.verbose = 0
    e, c = mfc.eig(hg, s); dm = mfc.make_rdm1(c, mfc.get_occ(e, c))
    mf = mfc.to_gpu(); mf.grids.level = 3; mf.conv_tol = 1e-9; mf.conv_tol_grad = None; mf.max_cycle = 100
    mf = mf.aurora(); mf.aurora_backend = 'gpu'; mf.aurora_curvature = 'adaptive'
    mf.aurora_hessian_fidelity = 'aux-full'; mf.aurora_open_shell_exchange_mode = 'full'
    return mf, cp.asarray(dm)


def timeit(fn, n, warm=3):
    for _ in range(warm): fn()
    ts = []
    for _ in range(n):
        cp.cuda.Stream.null.synchronize(); t0 = time.perf_counter(); fn(); cp.cuda.Stream.null.synchronize(); ts.append(time.perf_counter() - t0)
    return dict(median=float(np.median(ts)), p10=float(np.percentile(ts, 10)), p90=float(np.percentile(ts, 90)), n=n)


rows = []
for step in [int(f) for f in a.frames.split(',')]:
    for j in range(1, 6): ham(step - j) if step - j >= 0 else None
    res = {'step': step}
    def fn(env):
        C = cp.asarray(env['mo_coeff']); occ = cp.asarray(env['mo_occ']); fock = cp.asarray(env['fock'])
        cur = env['curvature']; cur._ensure_aux(C, occ); aux = cur._aux; fb = aux._fock_blocks(fock, C)
        rng = np.random.default_rng(step); v = cp.asarray(rng.standard_normal(aux.dimension)); d = cp.asarray(aux.diagonal(fock, C, 0.05))
        res['dimension'] = int(aux.dimension); res['naux'] = int(aux.naux)
        aux.fidelity_mode = 'full'; res['t_A_full'] = timeit(lambda: aux._base(v, fb), 200)
        aux.fidelity_mode = 'coulomb'; res['t_A_coulomb'] = timeit(lambda: aux._base(v, fb), 200)
        aux.fidelity_mode = 'full'
        res['t_hop_build'] = timeit(lambda: gsoscf.gen_g_hop_rhf(env['plain_mf'], C, occ, fock_ao=fock), 5, warm=1)
        hop = gsoscf.gen_g_hop_rhf(env['plain_mf'], C, occ, fock_ao=fock)[1]
        res['t_H'] = timeit(lambda: hop(v), 20)
        x = cp.zeros_like(v); r = v.copy(); pv = v.copy(); q = v.copy()
        def vec():
            al = float(r @ (r / d)) / float(pv @ q); x.__iadd__(al * pv); r.__isub__(al * q); z_ = r / d; b = float(r @ z_); pv.__imul__(0.5); pv.__iadd__(z_); return b
        res['t_vec'] = timeit(vec, 200)
        u = AUR._structured_occvir_rotation(1e-3 * v / cp.linalg.norm(v), occ); mo = env['orbital_adapter'].rotate_mo(C, u)
        res['t_KS'] = timeit(lambda: AUR._evaluate(env['mf'], mo, occ, env['h1e'], env['s1e']), 5, warm=1)
    mf, dm0 = setup(step); PROBE['fn'] = fn; mf.max_cycle = 1; mf.kernel(dm0=dm0)
    full_times = []
    for _ in range(3):
        mf, dm0 = setup(step); cp.cuda.Stream.null.synchronize(); t0 = time.perf_counter(); mf.kernel(dm0=dm0); cp.cuda.Stream.null.synchronize()
        full_times.append(time.perf_counter() - t0); res['scf_cycles'] = int(mf.aurora_stats['cycles'])
        res['scf_stats'] = {k: float(mf.aurora_stats.get(k) or 0) for k in ('evaluation_time', 'curvature_prepare_time', 'krylov_iterations', 'veff_builds', 'curvature_operator_calls')}
    res['t_scf_aurora'] = dict(median=float(np.median(full_times)), all=full_times)
    rows.append(res)
    print('BENCH', step, 'dim', res['dimension'], 'naux', res['naux'], '| A_full %.2f ms  A_coul %.2f ms  vec %.3f ms | H %.0f ms  hop_build %.0f ms | KS %.0f ms | AURORA SCF %.2f s (%d cycles, op calls %d)' % (
        1e3 * res['t_A_full']['median'], 1e3 * res['t_A_coulomb']['median'], 1e3 * res['t_vec']['median'], 1e3 * res['t_H']['median'],
        1e3 * res['t_hop_build']['median'], 1e3 * res['t_KS']['median'], res['t_scf_aurora']['median'], res['scf_cycles'], res['scf_stats']['curvature_operator_calls']), flush=True)
(out / 'bench.json').write_text(json.dumps(rows, indent=1))
print('BENCH_COMPLETE', flush=True)
