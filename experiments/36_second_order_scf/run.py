"""Second-order SCF baseline (gpu4pyscf Newton / CIAH trust-region SOSCF) on the poly4 start: one job, one GPU.

Stage A addition. Teacher-forced replay as experiment 31 (same reference trajectory, SCF settings, diagnostics,
timers and rotating arm order; PySCF default thresholds conv_tol=1e-9, conv_tol_grad=None, max_cycle 100). Every arm
starts from the identical poly4 guess H_base(t) (its density dm0 = aufbau of H_base, as in all experiments):
  default    gpu4pyscf CDIIS, diis_start_cycle=1, space 8 (paired control)
  newton_dm  mf.newton().kernel(dm0=dm0): one Roothaan step from dm0, then Newton macro iterations
  newton_mo  mf.newton().kernel(mo_coeff, mo_occ of H_base): Newton macro iterations straight from the guess orbitals
Newton uses gpu4pyscf's defaults (max_cycle_inner, ah_* settings) and the same |dE| < conv_tol, |g| < conv_tol**0.5
stopping test. A Newton macro iteration costs one KS build plus several orbital-Hessian products, each a response
build (Coulomb/exchange + XC kernel on the grid) of similar cost, so besides cycles (macro iterations for Newton) every
arm records the number of KS builds (get_veff calls) and response builds actually made during the SCF, and wall time.
"""
import argparse, gc, json, os, site, socket, sys, time
from math import comb
from pathlib import Path
import numpy as np
import cupy as cp
import gpu4pyscf  # noqa: registers GPU backend with PySCF
site.addsitedir('/scratch/wz2999/envs/qhflow-hres-cu124/lib/python3.12/site-packages')
import wandb
from pyscf import gto, dft, lib
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'src'))
from online_hres.scf_probe import CycleProbe

ENTITY = 'jl16678-new-york-university'; PROJECT = 'aspirin-poly4-d-loss'; GROUP = 'replay-300-second-order'
ARMS = {
    'default': dict(name='poly4 CDIIS default', kind='stock'),
    'newton_dm': dict(name='poly4 Newton SOSCF from guess density', kind='newton_dm'),
    'newton_mo': dict(name='poly4 Newton SOSCF from guess orbitals', kind='newton_mo'),
}
ORDER = 4

p = argparse.ArgumentParser()
p.add_argument('--output', required=True); p.add_argument('--end', type=int, required=True); p.add_argument('--baseline', required=True)
p.add_argument('--arms', required=True, help='comma-separated arms of this job (first must be default)')
p.add_argument('--tag', required=True, help='suffix of W&B run ids for this job')
a = p.parse_args()
NAMES = a.arms.split(','); assert NAMES[0] == 'default' and all(x in ARMS for x in NAMES), NAMES
for spec_name, spec in ARMS.items(): spec['run_id'] = f"poly4-second-order-{spec_name.lower().replace('_', '-')}-{a.tag}"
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


history = {}


def hamiltonian(frame):
    if frame not in history:
        with np.load(base / f'frame_{frame:03d}.npz') as f:
            assert np.array_equal(f['atomic_numbers'], z)
            history[frame] = f['hamiltonian_hartree'].copy()
    return history[frame]


def solve(spec, step, current):
    gc.collect(); cp.get_default_memory_pool().free_all_blocks(); sync()
    frame_started = time.perf_counter()
    r = current['coordinates_angstrom']; mol = molecule(r); s = mol.intor('int1e_ovlp')
    n_history = min(ORDER + 1, step)
    wall = time.perf_counter()
    hg = np.sum([(-1)**(j + 1) * comb(n_history, j) * hamiltonian(step - j) for j in range(1, n_history + 1)], axis=0)
    prediction_time = time.perf_counter() - wall
    assert np.isfinite(hg).all() and hg.shape == s.shape

    mf_cpu = dft.RKS(mol); mf_cpu.xc = 'b3lyp'; mf_cpu.grids.level = 3; mf_cpu.max_memory = 6000
    mf_cpu.max_cycle = 100; mf_cpu.conv_tol = 1e-9; mf_cpu.conv_tol_grad = None; mf_cpu.chkfile = None; mf_cpu.verbose = 0
    mf_cpu.diis_space = 8; mf_cpu.diis_start_cycle = 1
    start = time.perf_counter()
    e, c = mf_cpu.eig(hg, s); dm = mf_cpu.make_rdm1(c, mf_cpu.get_occ(e, c))
    settings = {k: getattr(mf_cpu, k) for k in ['conv_tol', 'conv_tol_grad', 'max_cycle', 'diis_space', 'diis_start_cycle', 'damp', 'level_shift', 'direct_scf', 'direct_scf_tol', 'conv_check']}
    mf = mf_cpu.to_gpu()
    for k, v in settings.items(): setattr(mf, k, v)
    mf.grids.level = 3
    count = dict(veff=0, response=0)
    veff = mf.get_veff
    def counted_veff(*args, **kwargs):
        count['veff'] += 1
        return veff(*args, **kwargs)
    mf.get_veff = counted_veff  # set before newton(), whose object copies mf's attributes
    records = []
    if spec['kind'] != 'stock':
        mf = mf.newton()
        response = mf.gen_response
        def counted_response(*args, **kwargs):
            vind = response(*args, **kwargs)
            def counted_vind(dm1):
                count['response'] += 1
                return vind(dm1)
            return counted_vind
        mf.gen_response = counted_response
        macro = {}
        def newton_callback(env):  # called once per macro iteration, and once more after the loop
            macro[int(env['imacro'])] = (float(env['e_tot']), float(env['norm_gorb']), int(env['kfcount']), int(env['jkcount']))
        mf.callback = newton_callback
    else:
        probe = CycleProbe(); mf.callback = probe
    init_time = time.perf_counter() - start
    sync(); wall = time.perf_counter()
    if spec['kind'] == 'stock':
        mf.kernel(dm0=cp.asarray(dm))
        hist, grads = probe.energies, probe.grad_norms
    else:
        if spec['kind'] == 'newton_dm':
            mf.kernel(dm0=cp.asarray(dm))
        else:
            mo_occ = mf_cpu.get_occ(e, c)
            mf.kernel(mo_coeff=cp.asarray(c), mo_occ=cp.asarray(mo_occ))
        hist = [macro[k][0] for k in sorted(macro)]; grads = [macro[k][1] for k in sorted(macro)]
        records = [dict(imacro=k, kfcount=macro[k][2], jkcount=macro[k][3]) for k in sorted(macro)]
    converged = bool(mf.converged)
    builds = count['veff']; responses = count['response']
    sync(); scf_time = time.perf_counter() - wall
    if not converged:
        atomic_json(out / spec['arm'] / f'failure_{step:05d}.json', dict(step=step, cycles=len(hist), energies=hist, grad_norms=grads, records=records))
        print('SCF_NOT_CONVERGED', spec['arm'], step, flush=True)
        return dict(step=step, method=spec['name'], comparison_eligible=step >= 5, converged=False, cycles=len(hist), ks_builds=builds, response_builds=responses,
                    scf_seconds=scf_time, scf_energy_history=hist, scf_grad_norm_history=grads, depth_records=records,
                    hostname=socket.gethostname(), job_id=os.environ.get('SLURM_JOB_ID'))
    wall = time.perf_counter(); forces = -cp.asnumpy(mf.nuc_grad_method().kernel()); sync(); force_time = time.perf_counter() - wall
    timed_end = time.perf_counter()

    diagnostic_start = time.perf_counter()
    d_gpu = mf.make_rdm1(); h_gpu = mf.get_fock(dm=d_gpu); sync()
    d = cp.asnumpy(d_gpu); h = cp.asnumpy(h_gpu)
    hr = current['hamiltonian_hartree']; dr = current['density']; fr = current['forces_hartree_per_bohr']; er = float(current['energy_hartree'])
    se, sv = np.linalg.eigh(s); sh = (sv * np.sqrt(se)) @ sv.T
    row = dict(
        step=step, method=spec['name'], kind=spec['kind'],
        extrapolation_order=ORDER, effective_order=n_history - 1, comparison_eligible=step >= 5,
        converged=True, cycles=len(hist), ks_builds=builds, response_builds=responses,
        builds_total=builds + responses, prediction_seconds=prediction_time, initialization_seconds=init_time,
        scf_seconds=scf_time, seconds_per_cycle=scf_time / len(hist), force_seconds=force_time, training_seconds=0.,
        accounted_step_seconds=prediction_time + init_time + scf_time + force_time, wall_step_seconds=timed_end - frame_started,
        initial_h_rmse_hartree=float(np.sqrt(np.mean((hg - hr)**2))),
        initial_density_error=float(np.linalg.norm(sh @ (dm - dr) @ sh, 'fro') / mol.nelectron),
        energy_error_hartree=abs(float(mf.e_tot) - er), max_force_error_hartree_per_bohr=float(np.max(np.abs(forces - fr))),
        final_density_error=float(np.linalg.norm(sh @ (d - dr) @ sh, 'fro') / mol.nelectron),
        commutator_max=float(np.max(np.abs(h @ d @ s - s @ d @ h))),
        hostname=socket.gethostname(), job_id=os.environ.get('SLURM_JOB_ID'), shared_gpu_processes=1,
        scf_energy_history=hist, scf_grad_norm_history=grads, newton_records=records)
    row['diagnostic_seconds'] = time.perf_counter() - diagnostic_start
    return row


done = [max([int(f.stem.split('_')[1]) for f in (out / arm).glob('result_*.json')] or [0]) for arm in NAMES]
last = min(done)
print('RESUME_AFTER_FRAME', last, flush=True)
assert last < a.end <= 10000

gpu_name = cp.cuda.runtime.getDeviceProperties(0)['name'].decode()
config = dict(baseline=str(base), frames=a.end, dt_fs=1.0, comparison_start=5, scf_backend='gpu4pyscf', gpu_name=gpu_name,
              gpu4pyscf_version=gpu4pyscf.__version__, hostname=socket.gethostname(), conv_tol=1e-9, conv_tol_grad=None, max_cycle=100,
              extrapolation_order=ORDER, start='poly4 H_base', process_job_id=os.environ.get('SLURM_JOB_ID'), restart_after_frame=last,
              shared_gpu_processes=1, design='same job and GPU; per-frame tuples; first-solved arm rotates each frame',
              scope='Teacher-forced chronological replay on existing DFT trajectory; no network-driven MD geometry')
atomic_json(out / f"config_{os.environ.get('SLURM_JOB_ID', 'local')}.json", config)

started = time.perf_counter(); solve(dict(ARMS['default'], arm='default'), 1, dict(np.load(base / 'frame_001.npz')))
print('WARMUP_DISCARDED seconds', round(time.perf_counter() - started, 2), flush=True)

# Smoke check on frame 5: both Newton arms converge to the stock CDIIS energy (within 1e-8 Ha).
cur = dict(np.load(base / 'frame_005.npz'))
for jj in range(1, 6): hamiltonian(5 - jj)
stock = solve(dict(ARMS['default'], arm='default'), 5, cur)
for name in ('newton_dm', 'newton_mo'):
    row = solve(dict(ARMS[name], arm=name), 5, cur)
    gap = abs(row['scf_energy_history'][-1] - stock['scf_energy_history'][-1]) if row['converged'] else float('inf')
    print('NEWTON_CHECK', name, 'converged', row['converged'], 'macro', row['cycles'], 'KS', row['ks_builds'], 'resp', row.get('response_builds'),
          '| stock cycles', stock['cycles'], 'KS', stock['ks_builds'], '| E gap %.2e' % gap, flush=True)
    assert row['converged'] and gap < 1e-8, 'Newton smoke check failed; stop'
history.clear()

runs = {}
for arm in NAMES:
    spec = ARMS[arm]
    run = wandb.init(entity=ENTITY, project=PROJECT, id=spec['run_id'], name=f"{spec['name']} [{a.tag}]", group=GROUP, job_type='full', resume='allow',
                     dir=str(out / arm), config=dict(config, arm=arm, kind=spec['kind'], job_tag=a.tag),
                     reinit='create_new', settings=wandb.Settings(init_timeout=60))
    run.define_metric('frame'); run.define_metric('*', step_metric='frame'); runs[arm] = run


def log(run, row):
    vals = {'frame': row['step']}; vals.update({k: v for k, v in row.items() if isinstance(v, (int, float, bool)) and k != 'step'})
    run.log(vals, step=row['step'])


for step in range(last + 1, a.end + 1):
    current = dict(np.load(base / f'frame_{step:03d}.npz'))
    for j in range(1, min(5, step) + 1): hamiltonian(step - j)  # loaded before any timer starts
    shift = step % len(NAMES); sequence = NAMES[shift:] + NAMES[:shift]
    rows = {}
    for position, arm in enumerate(sequence):
        rows[arm] = solve(dict(ARMS[arm], arm=arm), step, current); rows[arm]['solve_position'] = position
    for arm in NAMES:
        atomic_json(out / arm / f'result_{step:05d}.json', rows[arm])
        try: log(runs[arm], rows[arm])
        except Exception as exc: print('WANDB_LOG_ERROR', type(exc).__name__, flush=True)
    for frame in [f for f in history if f < step - 4]: del history[frame]
    print('STEP', step, *[f"{arm} {rows[arm]['cycles']}/{rows[arm]['ks_builds']}+{rows[arm].get('response_builds', 0)}" for arm in NAMES], flush=True)

for run in runs.values(): run.finish()
print('SEGMENT_COMPLETE', a.end, flush=True)
