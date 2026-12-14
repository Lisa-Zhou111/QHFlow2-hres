"""Learned DIIS (Stage C) on the poly4 start: one job, one GPU.

Teacher-forced replay as experiments 31/35 (same reference trajectory, SCF settings, diagnostics, timers, rotating arm
order; PySCF default thresholds conv_tol=1e-9, conv_tol_grad=None, max_cycle 100). Every arm starts from the identical
poly4 guess H_base(t). Arms:
  default         stock gpu4pyscf CDIIS (diis_start_cycle 1, space 8, orthonormal-basis error): all earlier experiments
  classical_best  fixed-depth CDIIS, 8 stored, AO-basis error (experiment 35), diis_start_cycle 0 (start0)
  learned_k1      classical_best + online learned coefficient correction (online_hres.learned_diis); trained after every
                  frame on a tight target (the frame's SCF continued to conv_tol 1e-11, conv_tol_grad 1e-7)
  learned_k10     the same, trained (and target tightened) only on every 10th frame
  learned_loose   the same, trained after every frame on the default-threshold KS matrix (no tightening)
Test-then-train: a frame is solved with the model as it was before that frame; training uses only that frame's own
results. Reported cycles, energies and forces always come from the default-threshold solution; the tightening
continuation and the training are timed separately and included in total_step_seconds.
Checks before the replay (frames 5-7, stop on failure): an untrained learned arm reproduces classical_best; the training
path gives q_model = 1 untrained, oracle <= CDIIS, and a falling loss; the continuation reaches |g| < 1e-7 and agrees with
a fresh tight solve from the guess.
"""
import argparse, gc, json, os, site, socket, sys, time
from math import comb
from pathlib import Path
import numpy as np
import cupy as cp
import gpu4pyscf  # noqa: registers GPU backend with PySCF
from gpu4pyscf.scf.diis import CDIIS as StockCDIIS
site.addsitedir('/scratch/wz2999/envs/qhflow-hres-cu124/lib/python3.12/site-packages')
import torch
import wandb
from pyscf import gto, dft, lib
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'src'))
from online_hres.scf_probe import CycleProbe
from online_hres.adaptive_cdiis import paper_diis
from online_hres.learned_diis import Learner

ENTITY = 'jl16678-new-york-university'; PROJECT = 'aspirin-poly4-d-loss'; GROUP = 'replay-300-learned-diis'
ARMS = {
    'default': dict(name='poly4 CDIIS default', kind='stock', start=1),
    'classical_best': dict(name='poly4 CDIIS AO-error start0', kind='A', start=0),
    'learned_k1': dict(name='poly4 learned DIIS, tight target every frame', kind='L', start=0, every=1, target='tight'),
    'learned_k10': dict(name='poly4 learned DIIS, tight target every 10th frame', kind='L', start=0, every=10, target='tight'),
    'learned_loose': dict(name='poly4 learned DIIS, default-threshold target', kind='L', start=0, every=1, target='loose'),
}
ORDER = 4; TIGHT = (1e-11, 1e-7)

p = argparse.ArgumentParser()
p.add_argument('--output', required=True); p.add_argument('--end', type=int, required=True); p.add_argument('--baseline', required=True)
p.add_argument('--arms', default=','.join(ARMS)); p.add_argument('--tag', default='v1')
a = p.parse_args()
NAMES = a.arms.split(','); assert all(x in ARMS for x in NAMES), NAMES
for name, spec in ARMS.items(): spec['run_id'] = f"poly4-learned-diis-{name.replace('_', '-')}-{a.tag}"
out = Path(a.output); base = Path(a.baseline)
for arm in NAMES: (out / arm).mkdir(parents=True, exist_ok=True)
lib.num_threads(3); torch.set_num_threads(3)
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


def poly4_guess(step):
    n_history = min(ORDER + 1, step)
    return np.sum([(-1)**(j + 1) * comb(n_history, j) * hamiltonian(step - j) for j in range(1, n_history + 1)], axis=0), n_history


def build_mf(mol, start_cycle):
    mf_cpu = dft.RKS(mol); mf_cpu.xc = 'b3lyp'; mf_cpu.grids.level = 3; mf_cpu.max_memory = 6000
    mf_cpu.max_cycle = 100; mf_cpu.conv_tol = 1e-9; mf_cpu.conv_tol_grad = None; mf_cpu.chkfile = None; mf_cpu.verbose = 0
    mf_cpu.diis_space = 8; mf_cpu.diis_start_cycle = start_cycle
    settings = {k: getattr(mf_cpu, k) for k in ['conv_tol', 'conv_tol_grad', 'max_cycle', 'diis_space', 'diis_start_cycle', 'damp', 'level_shift', 'direct_scf', 'direct_scf_tol', 'conv_check']}
    mf = mf_cpu.to_gpu()
    for k, v in settings.items(): setattr(mf, k, v)
    mf.grids.level = 3
    return mf_cpu, mf


def tight_continue(mf, dm0):
    """Continue an SCF to the tight thresholds from dm0 (stock CDIIS). Returns (KS matrix or None, info)."""
    mf.DIIS = StockCDIIS; mf.diis_start_cycle = 1; mf.conv_tol, mf.conv_tol_grad = TIGHT; mf.callback = None
    mf.kernel(dm0=cp.asarray(dm0))
    d = mf.make_rdm1(); f = mf.get_fock(dm=d)
    g = float(cp.linalg.norm(mf.get_grad(mf.mo_coeff, mf.mo_occ, f)))
    info = dict(target_converged=bool(mf.converged), target_cycles=int(mf.cycles), target_final_grad=g)
    return (f if mf.converged else None), info


learners = {}


def solve(spec, step, current, train=True, learner=None):
    gc.collect(); cp.get_default_memory_pool().free_all_blocks(); sync()
    frame_started = time.perf_counter()
    r = current['coordinates_angstrom']; mol = molecule(r); s = mol.intor('int1e_ovlp')
    wall = time.perf_counter(); hg, n_history = poly4_guess(step); prediction_time = time.perf_counter() - wall
    assert np.isfinite(hg).all() and hg.shape == s.shape
    start = time.perf_counter()
    mf_cpu, mf = build_mf(mol, spec['start'])
    e, c = mf_cpu.eig(hg, s); dm = mf_cpu.make_rdm1(c, mf_cpu.get_occ(e, c))
    if spec['kind'] == 'A':
        mf.DIIS = paper_diis('FD', None, 8, 'ao')
    elif spec['kind'] == 'L':
        learner = learner or learners[spec['arm']]
        mf.DIIS = learner.diis_class()
    init_time = time.perf_counter() - start
    probe = CycleProbe(); mf.callback = probe
    sync(); wall = time.perf_counter()
    mf.kernel(dm0=cp.asarray(dm)); converged = bool(mf.converged)
    sync(); scf_time = time.perf_counter() - wall
    hist, grads = probe.energies, probe.grad_norms
    records = list(getattr(probe.diis, 'records', []) or []) if spec['kind'] in ('A', 'L') else []
    builds = len(hist) + 1
    if not converged:
        atomic_json(out / spec['arm'] / f'failure_{step:05d}.json', dict(step=step, cycles=len(hist), energies=hist, grad_norms=grads, records=records))
        print('SCF_NOT_CONVERGED', spec['arm'], step, flush=True)
        return dict(step=step, method=spec['name'], comparison_eligible=step >= 5, converged=False, cycles=len(hist), ks_builds=builds,
                    scf_seconds=scf_time, scf_energy_history=hist, scf_grad_norm_history=grads, diis_records=records,
                    total_step_seconds=time.perf_counter() - frame_started, hostname=socket.gethostname(), job_id=os.environ.get('SLURM_JOB_ID'))
    wall = time.perf_counter(); forces = -cp.asnumpy(mf.nuc_grad_method().kernel()); sync(); force_time = time.perf_counter() - wall
    timed_end = time.perf_counter()

    diagnostic_start = time.perf_counter()
    d_gpu = mf.make_rdm1(); h_gpu = mf.get_fock(dm=d_gpu); sync()
    d = cp.asnumpy(d_gpu); h = cp.asnumpy(h_gpu)
    hr = current['hamiltonian_hartree']; dr = current['density']; fr = current['forces_hartree_per_bohr']; er = float(current['energy_hartree'])
    se, sv = np.linalg.eigh(s); sh = (sv * np.sqrt(se)) @ sv.T
    row = dict(
        step=step, method=spec['name'], kind=spec['kind'], diis_start_cycle=spec['start'],
        extrapolation_order=ORDER, effective_order=n_history - 1, comparison_eligible=step >= 5,
        converged=True, cycles=len(hist), ks_builds=builds, prediction_seconds=prediction_time, initialization_seconds=init_time,
        scf_seconds=scf_time, seconds_per_cycle=scf_time / len(hist), force_seconds=force_time,
        accounted_step_seconds=prediction_time + init_time + scf_time + force_time, wall_step_seconds=timed_end - frame_started,
        initial_h_rmse_hartree=float(np.sqrt(np.mean((hg - hr)**2))),
        initial_density_error=float(np.linalg.norm(sh @ (dm - dr) @ sh, 'fro') / mol.nelectron),
        energy_error_hartree=abs(float(mf.e_tot) - er), max_force_error_hartree_per_bohr=float(np.max(np.abs(forces - fr))),
        final_density_error=float(np.linalg.norm(sh @ (d - dr) @ sh, 'fro') / mol.nelectron),
        commutator_max=float(np.max(np.abs(h @ d @ s - s @ d @ h))),
        hostname=socket.gethostname(), job_id=os.environ.get('SLURM_JOB_ID'), shared_gpu_processes=1,
        scf_energy_history=hist, scf_grad_norm_history=grads, diis_records=records)
    row['diagnostic_seconds'] = time.perf_counter() - diagnostic_start
    row.update(trained=False, target_seconds=0., training_seconds=0.)

    if spec['kind'] == 'L':
        inst = probe.diis
        row.update(fallbacks=int(inst.fallbacks), learned_steps=int(sum(1 for x in records if x.get('learned'))))
        if train and step % spec['every'] == 0 and inst.train_records:
            corth = inst.Corth
            sync(); t0 = time.perf_counter()
            if spec['target'] == 'tight':
                f_star, info = tight_continue(mf, d_gpu)
            else:
                f_star, info = h_gpu, dict(target_converged=True, target_cycles=0, target_final_grad=grads[-1])
            sync(); row['target_seconds'] = time.perf_counter() - t0; row.update(info)
            if f_star is not None:
                t0 = time.perf_counter()
                stats = learner.add_frame(inst.train_records, corth.T @ cp.asarray(f_star) @ corth)
                tr = learner.train()
                row['training_seconds'] = time.perf_counter() - t0
                gain = [(1 - x['q_model']) / (1 - x['q_oracle']) for x in stats if 1 - x['q_oracle'] > 1e-6]
                row.update(trained=True, train_samples=len(stats), **tr,
                           test_q_model_mean=float(np.mean([x['q_model'] for x in stats])) if stats else None,
                           test_q_oracle_mean=float(np.mean([x['q_oracle'] for x in stats])) if stats else None,
                           test_recovered_share=float(np.mean(gain)) if gain else None,
                           test_stats=stats)
            else:
                print('TARGET_NOT_CONVERGED', spec['arm'], step, flush=True)
    row['total_step_seconds'] = row['wall_step_seconds'] + row['target_seconds'] + row['training_seconds']
    return row


def save_learner(arm):
    tmp = out / arm / 'learner.pt.tmp'; torch.save(learners[arm].state(), tmp); tmp.replace(out / arm / 'learner.pt')


done = [max([int(f.stem.split('_')[1]) for f in (out / arm).glob('result_*.json')] or [0]) for arm in NAMES]
last = min(done)
assert all(d == last for d in done), f'arms on different frames {done}'
print('RESUME_AFTER_FRAME', last, flush=True)
assert last < a.end <= 10000
for arm in NAMES:
    if ARMS[arm]['kind'] == 'L':
        learners[arm] = Learner()
        if last > 0:
            learners[arm].load(torch.load(out / arm / 'learner.pt', weights_only=False))

gpu_name = cp.cuda.runtime.getDeviceProperties(0)['name'].decode()
config = dict(baseline=str(base), frames=a.end, dt_fs=1.0, comparison_start=5, scf_backend='gpu4pyscf', gpu_name=gpu_name,
              gpu4pyscf_version=gpu4pyscf.__version__, hostname=socket.gethostname(), conv_tol=1e-9, conv_tol_grad=None, max_cycle=100,
              extrapolation_order=ORDER, start='poly4 H_base', process_job_id=os.environ.get('SLURM_JOB_ID'), restart_after_frame=last,
              target_tight=list(TIGHT), model='CoefficientModel MLP 147-128-128-8 SiLU, last layer zero init', optimizer='Adam lr 3e-4 (halved after a reverted update), 20 steps per training frame, buffer 30 frames, clip 10; per-slot scaled correction, newest slot balances (v2)',
              shared_gpu_processes=1, design='same job and GPU; per-frame tuples; first-solved arm rotates each frame; test-then-train',
              scope='Teacher-forced chronological replay on existing DFT trajectory; no network-driven MD geometry')
atomic_json(out / f"config_{os.environ.get('SLURM_JOB_ID', 'local')}.json", config)

started = time.perf_counter(); solve(dict(ARMS['default'], arm='default'), 1, dict(np.load(base / 'frame_001.npz')), train=False)
print('WARMUP_DISCARDED seconds', round(time.perf_counter() - started, 2), flush=True)

# Checks on frames 5-7, with a throwaway learner per frame (the arms' learners are untouched).
decreased = []
for frame in (5, 6, 7):
    cur = dict(np.load(base / f'frame_{frame:03d}.npz'))
    for j in range(1, 6): hamiltonian(frame - j)
    probe_learner = Learner()
    ref = solve(dict(ARMS['classical_best'], arm='classical_best'), frame, cur)
    mine = solve(dict(ARMS['learned_k1'], arm='learned_k1'), frame, cur, train=True, learner=probe_learner)
    gap = max(abs(u - v) for u, v in zip(ref['scf_energy_history'], mine['scf_energy_history'])) if ref['cycles'] == mine['cycles'] else float('inf')
    ok1 = ref['cycles'] == mine['cycles'] and gap <= 1e-9
    ok2 = mine['trained'] and abs(mine['test_q_model_mean'] - 1) < 1e-9 and mine['test_q_oracle_mean'] <= 1 + 1e-9 and mine['loss_after'] <= mine['loss_before']
    decreased.append(mine['loss_after'] < mine['loss_before'])
    ok3 = mine.get('target_converged', False) and mine['target_final_grad'] < 1e-7
    print('CHECK', frame, 'identity cycles', ref['cycles'], mine['cycles'], 'E gap %.2e' % gap, 'OK' if ok1 else 'FAIL', '| training q_model %.6f q_oracle %.3f loss %.4f -> %.4f reverted %s' % (
        mine['test_q_model_mean'], mine['test_q_oracle_mean'], mine['loss_before'], mine['loss_after'], mine['reverted']), 'OK' if ok2 else 'FAIL',
        '| continuation cycles', mine.get('target_cycles'), '|g| %.1e' % mine.get('target_final_grad', float('nan')), 'OK' if ok3 else 'FAIL', flush=True)
    assert ok1 and ok2 and ok3, 'pre-flight check failed; stop'
print('CHECK training lowered the loss on', sum(decreased), 'of 3 frames', 'OK' if any(decreased) else 'FAIL', flush=True)
assert any(decreased), 'training never lowered the loss; stop'
# Continuation vs a fresh tight solve from the guess (frame 5).
cur = dict(np.load(base / 'frame_005.npz')); mol = molecule(cur['coordinates_angstrom']); s = mol.intor('int1e_ovlp'); hg, _ = poly4_guess(5)
fa = []
for continue_from_default in (True, False):
    mf_cpu, mf = build_mf(mol, 0); e, c = mf_cpu.eig(hg, s); dm = mf_cpu.make_rdm1(c, mf_cpu.get_occ(e, c))
    if continue_from_default:
        mf.DIIS = paper_diis('FD', None, 8, 'ao'); mf.kernel(dm0=cp.asarray(dm)); dm = mf.make_rdm1()
    f, info = tight_continue(mf, dm); assert f is not None, info; fa.append(cp.asnumpy(f))
rms = float(np.sqrt(np.mean((fa[0] - fa[1])**2)))
print('CHECK continuation vs fresh tight solve: KS-matrix RMS difference %.2e' % rms, 'OK' if rms < 1e-8 else 'FAIL', flush=True)
assert rms < 1e-8, 'continuation disagrees with a fresh tight solve; stop'
history.clear()

runs = {}
for arm in NAMES:
    spec = ARMS[arm]
    run = wandb.init(entity=ENTITY, project=PROJECT, id=spec['run_id'], name=f"{spec['name']} [{a.tag}]", group=GROUP, job_type='full', resume='allow',
                     dir=str(out / arm), config=dict(config, arm=arm, kind=spec['kind'], diis_start_cycle=spec['start'], train_every=spec.get('every'),
                                                      target=spec.get('target'), job_tag=a.tag),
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
        if arm in learners: save_learner(arm)
        atomic_json(out / arm / f'result_{step:05d}.json', rows[arm])
        try: log(runs[arm], rows[arm])
        except Exception as exc: print('WANDB_LOG_ERROR', type(exc).__name__, flush=True)
    for frame in [f for f in history if f < step - 4]: del history[frame]
    print('STEP', step, *[f"{arm} {rows[arm]['cycles']}" + (f"(fb{rows[arm].get('fallbacks', 0)})" if arm in learners else '') for arm in NAMES], flush=True)

for run in runs.values(): run.finish()
print('SEGMENT_COMPLETE', a.end, flush=True)
