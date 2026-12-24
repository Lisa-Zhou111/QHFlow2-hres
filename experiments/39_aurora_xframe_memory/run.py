"""Cross-frame transfer of AURORA's L-BFGS curvature memory: oracle upper bound and realistic transfer.

Teacher-forced replay exactly as experiment 38 (same reference trajectory, poly4 start dm0 = aufbau(H_base), PySCF
default thresholds conv_tol=1e-9 / conv_tol_grad=None, max_cycle 100, GPU backend, pyscf_aurora 0.11.4 unmodified on
disk). AURORA normally starts every SCF with an empty secant history (aurora.py, kernel: `history = []`). Here the
kernel is re-compiled at import time with that single line replaced by a hook that may return preloaded (s, y) pairs;
everything else in the kernel is the package's code. A preloaded pair is given as (s, y, None): the package then
recomputes its auxiliary base response at the new orbitals/geometry, and its own Powell damping / positivity test
decides whether the pair enters the L-BFGS model (rejected pairs are counted).

Arms (each fidelity f in {aux-full, aux-coulomb}):
  base_f      AURORA f, empty history (the experiment-38 baselines)
  oracle_f    AURORA f, seeded with THIS frame's own final history, i.e. the secant pairs base_f accumulated on the
              way to this frame's converged solution (same geometry; transported from base_f's final orbitals to the
              starting orbitals). Not realisable; an upper bound for curvature memory.
  transfer_f  AURORA f, seeded with the previous frame's final history of transfer_f itself, transported across the
              geometry change with the cross-geometry AO overlap S(R_{t-1}, R_t). Realisable; its cost is in the
              timer.
Transport: with C_old the orbitals the pairs live on and C_new the starting orbitals, u = C_old^T S_x C_new is made
orthogonal by its polar factor and each tangent vector kappa (vir x occ) is mapped by the package's own
_transport_restricted_vector, kappa' = [u^T K u]_vir,occ (the same adjoint transport AURORA uses between macros).
"""
import argparse, gc, inspect, json, os, site, socket, sys, time
from math import comb
from pathlib import Path
import numpy as np
import cupy as cp
import gpu4pyscf  # noqa: registers GPU backend with PySCF
site.addsitedir('/scratch/wz2999/envs/qhflow-hres-cu124/lib/python3.12/site-packages')
import wandb
from pyscf import gto, dft, lib
AURORA_PATH = '/scratch/wz2999/software/pyaies_2056af1/scf/aurora/cpugpu'
sys.path.insert(0, AURORA_PATH)
import pyscf_aurora  # noqa: E402
import importlib  # noqa: E402
AUR = importlib.import_module("pyscf_aurora.aurora")  # the package also exports a function named aurora

# ---- the one-line hook ------------------------------------------------------------------------------------------
ORIGINAL_KERNEL = AUR.kernel
_src = inspect.getsource(AUR.kernel)
_old = 'history: list[tuple[np.ndarray, np.ndarray, Any]] = []'
assert _src.count(_old) == 1
_patched = _src.replace(_old, 'history = _xframe_seed_history(mf, mo_coeff, mo_occ)')
SEED = {'pending': None, 'info': {}}


def _xframe_seed_history(mf, mo_coeff, mo_occ):
    """Called once per kernel, right after the initial orbitals are built (inside the timed SCF)."""
    seed = SEED['pending']; SEED['pending'] = None; SEED['info'] = {}
    if not seed or not seed['pairs']:
        return []
    t0 = time.perf_counter()
    c_new = cp.asarray(mo_coeff); c_old = cp.asarray(seed['c_old']); s_x = cp.asarray(seed['s_cross'])
    u = c_old.T @ s_x @ c_new
    w, sv, vt = cp.linalg.svd(u)
    u = w @ vt
    occ_new = cp.asnumpy(cp.asarray(mo_occ)); assert np.array_equal(occ_new > 0, seed['occ'] > 0)
    out = []
    for s, y in seed['pairs']:
        out.append((AUR._transport_restricted_vector(cp.asarray(s), u, mo_occ),
                    AUR._transport_restricted_vector(cp.asarray(y), u, mo_occ), None))
    cp.cuda.Stream.null.synchronize()
    SEED['info'] = dict(seed_pairs=len(out), seed_min_singular=float(sv.min()), seed_transport_seconds=time.perf_counter() - t0)
    return out


AUR._xframe_seed_history = _xframe_seed_history
exec(compile(_patched, AUR.__file__, 'exec'), AUR.__dict__)
PATCHED_KERNEL = AUR.kernel
assert PATCHED_KERNEL is not ORIGINAL_KERNEL
# -----------------------------------------------------------------------------------------------------------------

ENTITY = 'jl16678-new-york-university'; PROJECT = 'aspirin-poly4-d-loss'; GROUP = 'replay-300-aurora-xframe'
FID = {'full': 'aux-full', 'coulomb': 'aux-coulomb'}
ARMS = {}
for f, fid in FID.items():
    ARMS[f'base_{f}'] = dict(name=f'poly4 AURORA {fid}', fidelity=fid, seed='none')
    ARMS[f'oracle_{f}'] = dict(name=f'poly4 AURORA {fid} + own-frame history (oracle)', fidelity=fid, seed='oracle', source=f'base_{f}')
    ARMS[f'transfer_{f}'] = dict(name=f'poly4 AURORA {fid} + previous-frame history', fidelity=fid, seed='transfer')
# rotation units: an oracle arm must run after the base arm whose history it uses
UNITS = [('base_full', 'oracle_full'), ('transfer_full',), ('base_coulomb', 'oracle_coulomb'), ('transfer_coulomb',)]
NAMES = [n for u in UNITS for n in u]
ORDER = 4

p = argparse.ArgumentParser()
p.add_argument('--output', required=True); p.add_argument('--end', type=int, required=True); p.add_argument('--baseline', required=True)
p.add_argument('--tag', required=True); p.add_argument('--skip-check', action='store_true')
a = p.parse_args()
for n, spec in ARMS.items(): spec['run_id'] = f"poly4-aurora-xframe-{n.replace('_', '-')}-{a.tag}"
out = Path(a.output); base = Path(a.baseline)
for arm in NAMES: (out / arm).mkdir(parents=True, exist_ok=True)
lib.num_threads(3)
initial = np.load(base / 'frame_000.npz'); z = initial['atomic_numbers']


def molecule(r):
    return gto.M(atom=list(zip(z.tolist(), r)), basis='6-31g*', unit='Angstrom', cart=False, charge=0, spin=0, verbose=0)


def sync():
    cp.cuda.Stream.null.synchronize()


def atomic_json(path, obj):
    tmp = path.with_suffix('.tmp'); tmp.write_text(json.dumps(obj)); tmp.replace(path)


hcache = {}


def hamiltonian(frame):
    if frame not in hcache:
        with np.load(base / f'frame_{frame:03d}.npz') as f:
            assert np.array_equal(f['atomic_numbers'], z)
            hcache[frame] = f['hamiltonian_hartree'].copy()
    return hcache[frame]


def solve(spec, step, current, seed=None, kernel=None):
    """Returns (row, final_memory). final_memory = dict(pairs, c_old, occ, mol) in the final orbitals' frame."""
    gc.collect(); cp.get_default_memory_pool().free_all_blocks(); sync()
    AUR.kernel = kernel or PATCHED_KERNEL
    frame_started = time.perf_counter()
    r = current['coordinates_angstrom']; mol = molecule(r); s = mol.intor('int1e_ovlp')
    n_history = min(ORDER + 1, step)
    wall = time.perf_counter()
    hg = np.sum([(-1)**(j + 1) * comb(n_history, j) * hamiltonian(step - j) for j in range(1, n_history + 1)], axis=0)
    prediction_time = time.perf_counter() - wall

    mf_cpu = dft.RKS(mol); mf_cpu.xc = 'b3lyp'; mf_cpu.grids.level = 3; mf_cpu.max_memory = 6000
    mf_cpu.max_cycle = 100; mf_cpu.conv_tol = 1e-9; mf_cpu.conv_tol_grad = None; mf_cpu.chkfile = None; mf_cpu.verbose = 0
    mf_cpu.diis_space = 8; mf_cpu.diis_start_cycle = 1
    start = time.perf_counter()
    e, c = mf_cpu.eig(hg, s); dm = mf_cpu.make_rdm1(c, mf_cpu.get_occ(e, c))
    settings = {k: getattr(mf_cpu, k) for k in ['conv_tol', 'conv_tol_grad', 'max_cycle', 'diis_space', 'diis_start_cycle', 'damp', 'level_shift', 'direct_scf', 'direct_scf_tol', 'conv_check']}
    mf = mf_cpu.to_gpu()
    for k, v in settings.items(): setattr(mf, k, v)
    mf.grids.level = 3
    count = dict(veff=0)
    veff = mf.get_veff
    def counted_veff(*args, **kwargs):
        count['veff'] += 1
        return veff(*args, **kwargs)
    mf.get_veff = counted_veff
    mf = mf.aurora(); mf.aurora_backend = 'gpu'; mf.aurora_curvature = 'adaptive'; mf.aurora_hessian_fidelity = spec['fidelity']
    last = {}
    def capture(env):  # after every macro: history is already in the new orbitals' frame
        last['history'] = env['history']; last['mo_coeff'] = env['mo_coeff']; last['mo_occ'] = env['mo_occ']
        if env['cycle'] == 1:
            cur = env['curvature']; aux = getattr(cur, '_aux', None)
            last['lbfgs_pairs_macro1'] = None if aux is None else len(aux.lbfgs_pairs)
    mf.callback = capture
    init_time = time.perf_counter() - start
    sync(); wall = time.perf_counter()
    SEED['pending'] = seed; SEED['info'] = {}
    mf.kernel(dm0=cp.asarray(dm))
    assert SEED['pending'] is None
    seed_info = dict(SEED['info'])
    memory = None
    if 'history' in last:  # copied inside the timer: the transfer arm needs it for the next frame
        memory = dict(pairs=[(cp.asnumpy(cp.asarray(h[0])), cp.asnumpy(cp.asarray(h[1]))) for h in last['history']],
                      c_old=cp.asnumpy(cp.asarray(last['mo_coeff'])), occ=cp.asnumpy(cp.asarray(last['mo_occ'])), mol=mol)
    sync(); scf_time = time.perf_counter() - wall
    st = mf.aurora_stats; mh = list(st.get('macro_history', ()))
    hist = [float(x['energy']) for x in mh]; grads = [float(x['gradient_norm']) for x in mh]
    records = [dict(cycle=int(x['cycle']), veff=int(x['veff_builds']), krylov=int(x['krylov_iterations']),
                    wall=float(x['wall_time']), stop=str(x['stop_reason'])) for x in mh]
    keys = ['cycles', 'veff_builds', 'krylov_iterations', 'rejected_steps', 'history_restarts', 'curvature_mode',
            'curvature_prepare_time', 'evaluation_time', 'hessian_fidelity_final', 'scf_wall_time', 'array_backend']
    aurora_info = {k: (v if isinstance(v, (int, float, bool, str, type(None))) else str(v)) for k, v in ((k, st.get(k)) for k in keys)}
    converged = bool(mf.converged); builds = count['veff']
    seed_cols = dict(seed_kind=spec['seed'], seed_pairs=seed_info.get('seed_pairs', 0), seed_min_singular=seed_info.get('seed_min_singular'),
                     seed_transport_seconds=seed_info.get('seed_transport_seconds', 0.), lbfgs_pairs_macro1=last.get('lbfgs_pairs_macro1'),
                     final_pairs=0 if memory is None else len(memory['pairs']))
    if not converged:
        atomic_json(out / spec['arm'] / f'failure_{step:05d}.json', dict(step=step, cycles=len(hist), energies=hist, grad_norms=grads, records=records, **seed_cols))
        print('SCF_NOT_CONVERGED', spec['arm'], step, flush=True)
        return dict(step=step, method=spec['name'], comparison_eligible=step >= 5, converged=False, cycles=len(hist), ks_builds=builds,
                    scf_seconds=scf_time, scf_energy_history=hist, scf_grad_norm_history=grads, method_records=records,
                    hostname=socket.gethostname(), job_id=os.environ.get('SLURM_JOB_ID'), **seed_cols), None
    wall = time.perf_counter(); forces = -cp.asnumpy(mf.nuc_grad_method().kernel()); sync(); force_time = time.perf_counter() - wall
    timed_end = time.perf_counter()

    diagnostic_start = time.perf_counter()
    d_gpu = mf.make_rdm1(); h_gpu = mf.get_fock(dm=d_gpu); sync()
    d = cp.asnumpy(d_gpu); h = cp.asnumpy(h_gpu)
    hr = current['hamiltonian_hartree']; dr = current['density']; fr = current['forces_hartree_per_bohr']; er = float(current['energy_hartree'])
    se, sv = np.linalg.eigh(s); sh = (sv * np.sqrt(se)) @ sv.T
    row = dict(
        step=step, method=spec['name'], kind='aurora', fidelity=spec['fidelity'],
        extrapolation_order=ORDER, effective_order=n_history - 1, comparison_eligible=step >= 5,
        converged=True, cycles=len(hist), ks_builds=builds, prediction_seconds=prediction_time, initialization_seconds=init_time,
        scf_seconds=scf_time, seconds_per_cycle=scf_time / max(len(hist), 1), force_seconds=force_time, training_seconds=0.,
        accounted_step_seconds=prediction_time + init_time + scf_time + force_time, wall_step_seconds=timed_end - frame_started,
        initial_h_rmse_hartree=float(np.sqrt(np.mean((hg - hr)**2))),
        initial_density_error=float(np.linalg.norm(sh @ (dm - dr) @ sh, 'fro') / mol.nelectron),
        energy_error_hartree=abs(float(mf.e_tot) - er), max_force_error_hartree_per_bohr=float(np.max(np.abs(forces - fr))),
        final_density_error=float(np.linalg.norm(sh @ (d - dr) @ sh, 'fro') / mol.nelectron),
        commutator_max=float(np.max(np.abs(h @ d @ s - s @ d @ h))),
        hostname=socket.gethostname(), job_id=os.environ.get('SLURM_JOB_ID'), shared_gpu_processes=1,
        scf_energy_history=hist, scf_grad_norm_history=grads, method_records=records,
        **seed_cols, **{'aurora_' + k: v for k, v in aurora_info.items()})
    row['diagnostic_seconds'] = time.perf_counter() - diagnostic_start
    return row, memory


def make_seed(memory, mol_new, same_geometry):
    """Seed for the hook. Cross-geometry overlap computed here (outside the SCF timer it costs ~ms; for the transfer
    arm it is still added to the row's time by the caller)."""
    if memory is None or not memory['pairs']:
        return None
    s_x = mol_new.intor('int1e_ovlp') if same_geometry else gto.intor_cross('int1e_ovlp', memory['mol'], mol_new)
    return dict(pairs=memory['pairs'], c_old=memory['c_old'], occ=memory['occ'], s_cross=s_x)


def save_memory(arm, memory, step):
    path = out / arm / 'memory.npz'; tmp = out / arm / 'memory.tmp.npz'
    if memory is None or not memory['pairs']:
        np.savez(tmp, step=step, n=0)
    else:
        np.savez(tmp, step=step, n=len(memory['pairs']), s=np.stack([p[0] for p in memory['pairs']]), y=np.stack([p[1] for p in memory['pairs']]),
                 c_old=memory['c_old'], occ=memory['occ'], coords=memory['mol'].atom_coords(unit='Angstrom'))
    tmp.replace(path)


def load_memory(arm, step):
    path = out / arm / 'memory.npz'
    if not path.exists():
        return None
    with np.load(path) as f:
        if int(f['step']) != step:
            print('MEMORY_STEP_MISMATCH', arm, int(f['step']), step, '-> transfer restarts empty', flush=True)
            return None
        if int(f['n']) == 0:
            return None
        return dict(pairs=list(zip(list(f['s']), list(f['y']))), c_old=f['c_old'].copy(), occ=f['occ'].copy(), mol=molecule(f['coords']))


def run_frame(step, current, transfer_memory, order_shift):
    """Solve all arms on one frame. Returns rows and the new transfer memories."""
    mol_new = molecule(current['coordinates_angstrom'])
    units = UNITS[order_shift % len(UNITS):] + UNITS[:order_shift % len(UNITS)]
    rows, own, new_transfer = {}, {}, {}
    position = 0
    for unit in units:
        for arm in unit:
            spec = dict(ARMS[arm], arm=arm)
            extra = 0.
            if spec['seed'] == 'oracle':
                seed = make_seed(own[spec['source']], mol_new, same_geometry=True)
            elif spec['seed'] == 'transfer':
                t0 = time.perf_counter(); seed = make_seed(transfer_memory.get(arm), mol_new, same_geometry=False); extra = time.perf_counter() - t0
            else:
                seed = None
            row, memory = solve(spec, step, current, seed)
            if spec['seed'] == 'transfer':
                row['scf_seconds'] += extra; row['seed_overlap_seconds'] = extra
                if row.get('converged'):
                    row['accounted_step_seconds'] += extra
                new_transfer[arm] = memory
            own[arm] = memory
            row['solve_position'] = position; position += 1
            rows[arm] = row
    return rows, new_transfer


done = [max([int(f.stem.split('_')[1]) for f in (out / arm).glob('result_*.json')] or [0]) for arm in NAMES]
last = min(done)
print('RESUME_AFTER_FRAME', last, flush=True)
assert last < a.end <= 10000

gpu_name = cp.cuda.runtime.getDeviceProperties(0)['name'].decode()
config = dict(baseline=str(base), frames=a.end, dt_fs=1.0, comparison_start=5, scf_backend='gpu4pyscf', gpu_name=gpu_name,
              gpu4pyscf_version=gpu4pyscf.__version__, hostname=socket.gethostname(), conv_tol=1e-9, conv_tol_grad=None, max_cycle=100,
              extrapolation_order=ORDER, start='poly4 H_base', process_job_id=os.environ.get('SLURM_JOB_ID'), restart_after_frame=last,
              aurora_package='pyscf_aurora 0.11.4, github.com/baopengbp/pyaies scf/aurora/cpugpu commit 2056af1',
              aurora_history_size=4, hook='kernel recompiled with history = _xframe_seed_history(...) in place of history = []',
              shared_gpu_processes=1, design='same job and GPU; per-frame tuples; rotation over units (oracle after its base)',
              scope='Teacher-forced chronological replay on existing DFT trajectory; no network-driven MD geometry')
atomic_json(out / f"config_{os.environ.get('SLURM_JOB_ID', 'local')}.json", config)

started = time.perf_counter(); solve(dict(ARMS['base_full'], arm='base_full'), 1, dict(np.load(base / 'frame_001.npz')))
print('WARMUP_DISCARDED seconds', round(time.perf_counter() - started, 2), flush=True)

if not a.skip_check:
    # 1. The hook with no seed is the package's kernel: identical macro energies on frame 5.
    cur = dict(np.load(base / 'frame_005.npz'))
    for jj in range(1, 6): hamiltonian(5 - jj)
    for f in FID:
        r0, _ = solve(dict(ARMS[f'base_{f}'], arm=f'base_{f}'), 5, cur, kernel=ORIGINAL_KERNEL)
        r1, _ = solve(dict(ARMS[f'base_{f}'], arm=f'base_{f}'), 5, cur)
        dev = max(abs(x - y) for x, y in zip(r0['scf_energy_history'], r1['scf_energy_history'])) if r0['cycles'] == r1['cycles'] else float('inf')
        ok = r0['converged'] and r1['converged'] and dev < 1e-9
        print('CHECK hook-identity', f, 'cycles', r0['cycles'], r1['cycles'], 'max dE %.1e' % dev, 'OK' if ok else 'FAIL', flush=True)
        assert ok, 'hook changes the unseeded kernel; stop'
    # 2. Frames 4..6 in sequence: every arm converges to the base energy, seeds are injected and accepted.
    tm = {}
    for fr in (4, 5, 6):
        cur = dict(np.load(base / f'frame_{fr:03d}.npz'))
        for jj in range(1, min(5, fr) + 1): hamiltonian(fr - jj)
        rows, tm = run_frame(fr, cur, tm, fr)
        for arm in NAMES:
            row = rows[arm]; ref = rows['base_' + arm.split('_')[1]]
            gap = abs(row['scf_energy_history'][-1] - ref['scf_energy_history'][-1]) if row['converged'] else float('inf')
            need_seed = ARMS[arm]['seed'] == 'oracle' or (ARMS[arm]['seed'] == 'transfer' and fr > 4)
            ok = row['converged'] and gap < 1e-8 and row.get('aurora_array_backend') == 'cupy' and (not need_seed or (row['seed_pairs'] > 0 and (row['lbfgs_pairs_macro1'] or 0) > 0))
            print('CHECK', fr, arm, 'cycles', row['cycles'], 'KS', row['ks_builds'], 'scf_s %.2f' % row['scf_seconds'], 'seed', row['seed_pairs'],
                  'accepted@macro1', row['lbfgs_pairs_macro1'], 'min_sv', row['seed_min_singular'], 'final_pairs', row['final_pairs'],
                  'E gap %.1e' % gap, 'OK' if ok else 'FAIL', flush=True)
            assert ok, 'smoke check failed; stop'
hcache.clear()

transfer_memory = {arm: load_memory(arm, last) for arm in NAMES if ARMS[arm]['seed'] == 'transfer'} if last > 0 else {}
runs = {}
for arm in NAMES:
    spec = ARMS[arm]
    run = wandb.init(entity=ENTITY, project=PROJECT, id=spec['run_id'], name=f"{spec['name']} [{a.tag}]", group=GROUP, job_type='full', resume='allow',
                     dir=str(out / arm), config=dict(config, arm=arm, fidelity=spec['fidelity'], seed=spec['seed'], job_tag=a.tag),
                     reinit='create_new', settings=wandb.Settings(init_timeout=60))
    run.define_metric('frame'); run.define_metric('*', step_metric='frame'); runs[arm] = run


def log(run, row):
    vals = {'frame': row['step']}; vals.update({k: v for k, v in row.items() if isinstance(v, (int, float, bool)) and k != 'step'})
    run.log(vals, step=row['step'])


for step in range(last + 1, a.end + 1):
    current = dict(np.load(base / f'frame_{step:03d}.npz'))
    for j in range(1, min(5, step) + 1): hamiltonian(step - j)
    rows, transfer_memory = run_frame(step, current, transfer_memory, step)
    for arm, memory in transfer_memory.items(): save_memory(arm, memory, step)
    for arm in NAMES:
        atomic_json(out / arm / f'result_{step:05d}.json', rows[arm])
        try: log(runs[arm], rows[arm])
        except Exception as exc: print('WANDB_LOG_ERROR', type(exc).__name__, flush=True)
    for frame in [f for f in hcache if f < step - 4]: del hcache[frame]
    print('STEP', step, *[f"{arm} {rows[arm]['cycles']}/{rows[arm]['ks_builds']}/{rows[arm]['seed_pairs']}" for arm in NAMES], flush=True)

for run in runs.values(): run.finish()
print('SEGMENT_COMPLETE', a.end, flush=True)
