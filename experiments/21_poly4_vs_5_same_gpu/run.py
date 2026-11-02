"""Fair poly-H order 4 vs 5: one job, one GPU, both orders solved per frame in alternating sequence.

Teacher-forced replay as in experiment 20, with the same SCF settings. Differences made for timing fairness:
- Both orders run in the same process on the same GPU, frame by frame, so node load drift hits both.
- The order that runs first alternates each frame, so neither gets a systematic warm-cache advantage.
- History Hamiltonians are held in memory, so the extra file read for order 5 is not timed.
- CPU-side garbage and the GPU memory pool are cleared before each solve, outside the timers.
- One SCF is run and discarded at startup to absorb first-use costs.
Results are written only once both orders finish a frame, so every saved frame is a complete pair.
"""
import argparse, gc, json, os, socket, subprocess, sys, time
from math import comb
from pathlib import Path
import numpy as np
import cupy as cp
import gpu4pyscf  # noqa: registers GPU backend with PySCF
import wandb
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / '11_md10ps_cpu'))
from hres_io import atomic_json
from pyscf import gto, dft, lib

ENTITY = 'jl16678-new-york-university'; PROJECT = 'aspirin-extrapolation-order'
GROUP = 'fair-same-gpu-order4-vs-5'
ORDERS = (4, 5)
START = 6  # first frame where order 5 has its full history of 6 frames

p = argparse.ArgumentParser()
p.add_argument('--output', required=True)
p.add_argument('--end', type=int, required=True)
p.add_argument('--baseline', required=True)
a = p.parse_args()

out = Path(a.output); base = Path(a.baseline)
for order in ORDERS: (out / f'order_{order}').mkdir(parents=True, exist_ok=True)
lib.num_threads(3)
initial = np.load(base / 'frame_000.npz'); z = initial['atomic_numbers']


def molecule(r):
    return gto.M(atom=list(zip(z.tolist(), r)), basis='6-31g*', unit='Angstrom', cart=False, charge=0, spin=0, verbose=0)


def sync():
    cp.cuda.Stream.null.synchronize()


def gpu_uuid():
    try:
        return subprocess.run(['nvidia-smi', '--query-gpu=uuid', '--format=csv,noheader'], capture_output=True, text=True, timeout=30).stdout.strip()
    except Exception as exc:
        return f'unavailable: {type(exc).__name__}'


history = {}


def hamiltonian(frame):
    if frame not in history:
        with np.load(base / f'frame_{frame:03d}.npz') as f:
            assert np.array_equal(f['atomic_numbers'], z)
            history[frame] = f['hamiltonian_hartree'].copy()
    return history[frame]


def solve(order, step, current):
    gc.collect(); cp.get_default_memory_pool().free_all_blocks(); sync()
    frame_started = time.perf_counter()
    r = current['coordinates_angstrom']; mol = molecule(r); s = mol.intor('int1e_ovlp')
    n_history = order + 1
    assert step >= n_history
    terms = [(-1)**(j + 1) * comb(n_history, j) * hamiltonian(step - j) for j in range(1, n_history + 1)]

    wall = time.perf_counter()
    hg = np.sum(terms, axis=0)
    extrapolation_seconds = time.perf_counter() - wall
    assert np.isfinite(hg).all() and np.allclose(hg, hg.T, atol=1e-12, rtol=0) and hg.shape == s.shape

    mf_cpu = dft.RKS(mol); mf_cpu.xc = 'b3lyp'; mf_cpu.grids.level = 3; mf_cpu.max_memory = 6000
    mf_cpu.max_cycle = 100; mf_cpu.conv_tol = 1e-9; mf_cpu.conv_tol_grad = None; mf_cpu.chkfile = None; mf_cpu.verbose = 0
    start = time.perf_counter()
    e, c = mf_cpu.eig(hg, s); dm = mf_cpu.make_rdm1(c, mf_cpu.get_occ(e, c))
    cpu_settings = {k: getattr(mf_cpu, k) for k in ['conv_tol', 'conv_tol_grad', 'max_cycle', 'diis_space', 'diis_start_cycle', 'damp', 'level_shift', 'direct_scf', 'direct_scf_tol', 'conv_check']}
    mf = mf_cpu.to_gpu()
    for k, v in cpu_settings.items(): setattr(mf, k, v)
    mf.grids.level = 3
    init_time = time.perf_counter() - start

    hist = []; mf.callback = lambda env: hist.append(float(env['e_tot']))
    sync(); wall = time.perf_counter()
    energy = mf.kernel(dm0=cp.asarray(dm))
    sync(); scf_time = time.perf_counter() - wall
    if not mf.converged:
        raise RuntimeError(f'SCF failed: order {order} frame {step}')

    wall = time.perf_counter()
    forces = -cp.asnumpy(mf.nuc_grad_method().kernel())
    sync(); force_time = time.perf_counter() - wall
    timed_end = time.perf_counter()

    # Everything below is diagnostics and is outside the timed step.
    d_gpu = mf.make_rdm1(); h_gpu = mf.get_fock(dm=d_gpu); sync()
    d = cp.asnumpy(d_gpu); h = cp.asnumpy(h_gpu)
    hr = current['hamiltonian_hartree']; dr = current['density']
    se, sv = np.linalg.eigh(s); sh = (sv * np.sqrt(se)) @ sv.T
    eref, cref = mf_cpu.eig(hr, s); ng = mol.nelectron // 2
    overlap = cref[:, :ng].T @ s @ c[:, :ng]; sing = np.linalg.svd(overlap, compute_uv=False)
    return dict(
        step=step, extrapolation_order=order, converged=True, cycles=len(hist),
        extrapolation_seconds=extrapolation_seconds, initialization_seconds=init_time, scf_seconds=scf_time,
        seconds_per_cycle=scf_time / len(hist), force_seconds=force_time,
        guess_plus_scf_seconds=extrapolation_seconds + init_time + scf_time,
        accounted_step_seconds=extrapolation_seconds + init_time + scf_time + force_time,
        wall_step_seconds=timed_end - frame_started,
        initial_h_rmse_hartree=float(np.sqrt(np.mean((hg - hr)**2))),
        initial_density_error=float(np.linalg.norm(sh @ (dm - dr) @ sh, 'fro') / mol.nelectron),
        virtual_electron_leakage=float(2 * np.sum(1 - np.clip(sing**2, 0, 1))),
        energy_error_hartree=abs(float(energy) - float(current['energy_hartree'])),
        max_force_error_hartree_per_bohr=float(np.max(np.abs(forces - current['forces_hartree_per_bohr']))),
        final_density_error=float(np.linalg.norm(sh @ (d - dr) @ sh, 'fro') / mol.nelectron),
        commutator_max=float(np.max(np.abs(h @ d @ s - s @ d @ h))),
        hostname=socket.gethostname(), job_id=os.environ.get('SLURM_JOB_ID'),
    )


def log(run, row):
    vals = {'frame': row['step']}
    vals.update({k: v for k, v in row.items() if isinstance(v, (int, float, bool)) and k != 'step'})
    run.log(vals, step=row['step'])


done = [max([int(f.stem.split('_')[1]) for f in (out / f'order_{o}').glob('result_*.json')], default=START - 1) for o in ORDERS]
last = min(done)
gpu_name = cp.cuda.runtime.getDeviceProperties(0)['name']
if isinstance(gpu_name, bytes): gpu_name = gpu_name.decode()
config = dict(method='polynomial_H_extrapolation', baseline=str(base), start_frame=START, end_frame=a.end, dt_fs=1.0, device='gpu',
              gpu_name=gpu_name, gpu_uuid=gpu_uuid(), hostname=socket.gethostname(), pyscf_threads=lib.num_threads(),
              conv_tol=1e-9, conv_tol_grad=None, process_job_id=os.environ.get('SLURM_JOB_ID'), restart_after_frame=last,
              design='same job and GPU; per-frame pairs; first-solved order alternates each frame',
              scope='Teacher-forced chronological replay on existing DFT trajectory; no network-driven MD geometry')
atomic_json(out / f"config_{os.environ.get('SLURM_JOB_ID', 'local')}.json", config)
print('CONFIG', json.dumps(config), flush=True)

runs = {}
for order in ORDERS:
    runs[order] = wandb.init(entity=ENTITY, project=PROJECT, id=f'fair-same-gpu-order{order}', name=f'order-{order}-same-gpu',
                             group=GROUP, job_type='full', resume='allow', dir=str(out / f'order_{order}'),
                             config=dict(config, extrapolation_order=order), reinit='create_new',
                             settings=wandb.Settings(init_timeout=60))
    runs[order].define_metric('frame'); runs[order].define_metric('*', step_metric='frame')

warm = np.load(base / f'frame_{START:03d}.npz')
started = time.perf_counter(); solve(ORDERS[0], START, warm)
print('WARMUP_DISCARDED seconds', round(time.perf_counter() - started, 2), flush=True)

for step in range(last + 1, a.end + 1):
    current = np.load(base / f'frame_{step:03d}.npz')
    sequence = ORDERS if step % 2 == 0 else ORDERS[::-1]
    rows = {}
    for position, order in enumerate(sequence):
        rows[order] = solve(order, step, current)
        rows[order]['first_in_pair'] = position == 0
    for order in ORDERS:
        atomic_json(out / f'order_{order}/result_{step:05d}.json', rows[order])
        try: log(runs[order], rows[order])
        except Exception as exc: print('WANDB_LOG_ERROR', type(exc).__name__, flush=True)
    for frame in [f for f in history if f < step - max(ORDERS)]: del history[frame]
    print('STEP', step, *[f"o{o} cycles {rows[o]['cycles']} scf {rows[o]['scf_seconds']:.2f}" for o in ORDERS], flush=True)

for run in runs.values(): run.finish()
print('SEGMENT_COMPLETE', a.end, flush=True)
