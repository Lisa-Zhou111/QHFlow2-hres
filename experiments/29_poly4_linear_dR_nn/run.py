"""poly4 + online linear dR correction + NN on the leftover: one arm, one job, one GPU.

Experiment 29 = experiment 27 (base-input NN, batch 1) with the experiment-28 linear correction as the new starting point:
  H_start(t) = H_base(t) + L(t),  L = upper-triangle map x(t) @ W,  x(t) = [dR(t)/1e-3 Angstrom, 1],  dR = R(t) - R_base(t)
  H_guess(t) = H_start(t) + NN(R_base(t), R(t), H_base(t))
- Linear part exactly as experiment 28 arm linear_dR_forget: ridge alpha 10, forgetting factor 0.998, label
  y(t) = upper triangle of (H_own(t) - H_base(t)) with H_own the Fock of this arm's converged density, fitted and applied on
  full-order frames only (frame >= 5); frame 5 itself has W = 0. Update A = lam*A + x x^T, B = lam*B + x y^T after each frame.
- NN: same model, checkpoint, inputs (R_base, R, H_base), Adam lr 1e-3, 5 updates, clip 10, batch 1 as experiment 27.
  Its D loss is taken on H_start + NN, with L the prediction-time (pre-update) linear term held fixed, so the NN learns only
  what the linear correction leaves.
- training_seconds = NN training + linear least-squares update. Building H_own is diagnostics (untimed), as in experiment 28.
- Control: experiment 28 linear_dR_forget (same linear part, no NN), same L40S partition and SCF settings.

The description below is inherited from experiment 27.

poly4 H_D loss with poly4-extrapolated NN inputs, batch 1: one arm, one job, one GPU.

NN inputs are (R_base(t), R(t), H_base(t)) in the model's (R_ref, R_current, H_ref) slots, where R_base and H_base apply
the same poly4 coefficients to past reference geometries and Hamiltonians (to first order H_base = H(R_base)).
Training uses the current frame only (BATCH_SIZE=1), 5 updates, as the original poly4 H_D loss arm of experiment 22.
Frame 1 has one history frame, so its inputs equal the old (R(0), R(1), H(0)) and its guess must match experiment 22.

Built from experiments/25_poly4_d_loss_batch6; the batch machinery is kept but BATCH_SIZE=1 makes every batch the current frame.

Identical to the poly4 H_D loss arm of experiments/22_poly4_d_loss except for the training batch:
- every batch contains the current frame plus up to 5 past frames, and the loss is the mean over the batch;
- recent: the 5 frames before the current one; random (unused here): frames drawn uniformly without replacement from all
  past frames, redrawn at every gradient step from a generator keyed on (seed, frame, update);
- frames 1-5 have too little history and use batches of 1-5;
- past labels are this arm's own stored converged densities, so batching adds no SCF, only training cost.
The description below is inherited from experiment 22.


Test-then-train teacher-forced replay. Each frame: build guess from past frames, run SCF and forces, then
(NN arms) train on that frame's own converged density. Protocol is arm D of experiments/13_ablation
(same checkpoint, NN inputs, Adam lr 1e-3, 5 updates per frame, clip 10, D loss) with these changes:
- PySCF default thresholds (conv_tol=1e-9, conv_tol_grad=None), so the strict agreement flag is diagnostic only.
- SCF runs through gpu4pyscf and the NN runs in CUDA float64, on the same GPU.
- Timing design follows experiment 21: same process, rotating arm order, history held in memory, GPU pools
  cleared outside timers, one discarded warm-up.
Frames with too little history use the highest available order; the comparison window starts at frame 5.
A frame is committed only once all arms finish it, so every saved frame is a complete triple.
"""
import argparse, gc, shutil, hashlib, json, os, site, socket, subprocess, sys, time
from math import comb
from pathlib import Path
import numpy as np
import cupy as cp
import gpu4pyscf  # noqa: registers GPU backend with PySCF
# CUDA torch comes from this env; it is appended, so numpy/scipy/pyscf still resolve to the GPU env.
site.addsitedir('/scratch/wz2999/envs/qhflow-hres-cu124/lib/python3.12/site-packages')
import torch
import wandb
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / '11_md10ps_cpu'))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'src'))
from hres_io import atomic_json
from density_loss import density_loss
from online_hres.ao_layout import AOLayout
from online_hres.temporal_model import TemporalResidualModel
from pyscf import gto, dft, lib

ENTITY = 'jl16678-new-york-university'; PROJECT = 'aspirin-poly4-d-loss'; GROUP = 'replay-300-linear-dR-nn'
CKPT = Path('/scratch/wz2999/experiments/hres_rotation_training/18665352/best.pt')
ARMS = {
    'linear_nn': dict(name='poly4 + linear dR + NN', run_id='poly4-linear-dr-nn', order=4, nn=True, batch='recent', forget=0.998),
}
NAMES = list(ARMS)
LR = 1e-3; UPDATES = 5; CLIP = 10.; SEED = 2026; BATCH_SIZE = 1
ALPHA = 10.0; DR_SCALE = 1e-3  # linear part, as experiment 28

p = argparse.ArgumentParser()
p.add_argument('--output', required=True)
p.add_argument('--end', type=int, required=True)
p.add_argument('--baseline', required=True)
a = p.parse_args()
# >1 means this process shared its GPU with other runs, so its timings include contention.
SHARED_GPU_PROCESSES = int(os.environ.get('SHARED_GPU_PROCESSES', '1'))

out = Path(a.output); base = Path(a.baseline)
for arm in NAMES: (out / arm).mkdir(parents=True, exist_ok=True)
lib.num_threads(3); torch.set_num_threads(3); torch.set_num_interop_threads(1)
assert torch.cuda.is_available()
device = torch.device('cuda')
sha = hashlib.sha256(CKPT.read_bytes()).hexdigest()
initial = np.load(base / 'frame_000.npz'); z = initial['atomic_numbers']


def molecule(r):
    return gto.M(atom=list(zip(z.tolist(), r)), basis='6-31g*', unit='Angstrom', cart=False, charge=0, spin=0, verbose=0)


def sync():
    cp.cuda.Stream.null.synchronize(); torch.cuda.synchronize()


def gpu_uuid():
    try:
        return subprocess.run(['nvidia-smi', '--query-gpu=uuid', '--format=csv,noheader'], capture_output=True, text=True, timeout=30).stdout.strip()
    except Exception as exc:
        return f'unavailable: {type(exc).__name__}'


def tensors(rp, r, hp, dev):
    return [torch.tensor(x, dtype=torch.float64, device=dev) for x in (rp, r, hp)]


def build_model():
    torch.manual_seed(SEED)
    model = TemporalResidualModel(AOLayout.from_pyscf(molecule(initial['coordinates_angstrom'])), hidden_size=8, bottle_hidden_size=4,
                                  num_gnn_layers=1, num_ham_gnn_layers=1, zero_init=False).double().eval()
    model.load_state_dict(torch.load(CKPT, map_location='cpu', weights_only=True)['model_state_dict'])
    return model


# Same check experiment 10 required before trusting the model on CUDA.
first = np.load(base / 'frame_001.npz'); probe = build_model()
with torch.no_grad():
    on_cpu = probe(*tensors(initial['coordinates_angstrom'], first['coordinates_angstrom'], initial['hamiltonian_hartree'], 'cpu')).numpy()
    on_gpu = probe.cuda()(*tensors(initial['coordinates_angstrom'], first['coordinates_angstrom'], initial['hamiltonian_hartree'], device)).cpu().numpy()
agreement = float(np.max(np.abs(on_cpu - on_gpu)))
print('CPU_GPU_PREDICTION_MAX_DIFF', agreement, flush=True)
assert agreement < 1e-7, f'CPU/GPU prediction disagreement {agreement}'
del probe, on_cpu, on_gpu

models = {}; optimizers = {}; rng = {}
for arm in NAMES:
    if ARMS[arm]['nn']:
        models[arm] = build_model().to(device)
        optimizers[arm] = torch.optim.Adam(models[arm].parameters(), lr=LR)
        rng[arm] = (torch.get_rng_state(), torch.cuda.get_rng_state())

checkpoint = out / 'latest.pt'
last = 0
if checkpoint.exists():
    state = torch.load(checkpoint, map_location='cpu', weights_only=True)
    last = state['trained_through_frame']
    for arm in models:
        models[arm].load_state_dict(state['arms'][arm]['model']); optimizers[arm].load_state_dict(state['arms'][arm]['optimizer'])
        rng[arm] = (state['arms'][arm]['rng_cpu'], state['arms'][arm]['rng_cuda'])
    for arm in NAMES: atomic_json(out / arm / f'result_{last:05d}.json', state['rows'][arm])
else:
    assert not list(out.glob('*/result_*.json')), 'results exist without a checkpoint'
assert last <= a.end <= 10000

history = {}
nao = molecule(initial['coordinates_angstrom']).nao; iu = np.triu_indices(nao); nfeat = 3 * len(z) + 1
linear = {arm: dict(A=np.zeros((nfeat, nfeat)), B=np.zeros((nfeat, len(iu[0]))), W=None, updates=0) for arm in NAMES}


def linear_update(arm, x, y):
    s = linear[arm]; lam = ARMS[arm]['forget']
    s['A'] = lam * s['A'] + np.outer(x, x); s['B'] = lam * s['B'] + np.outer(x, y)
    s['W'] = np.linalg.solve(s['A'] + ALPHA * np.eye(nfeat), s['B']); s['updates'] += 1


def to_matrix(v):
    m = np.zeros((nao, nao)); m[iu] = v; return m + np.triu(m, 1).T


# Resume: rebuild the linear fit from this arm's saved labels, frames 5..last, in order.
for arm in NAMES:
    for frame in range(5, last + 1):
        with np.load(out / arm / f'linear_label_{frame:05d}.npz') as f: linear_update(arm, f['x'], f['y'])
print('LINEAR_READY', {arm: linear[arm]['updates'] for arm in NAMES}, flush=True)
# Per-arm training samples on CPU, keyed by frame.
buffers = {arm: {} for arm in NAMES}


def make_sample(rp, r, hp, hbase, s, d_own):
    se, sv = np.linalg.eigh(s); sqrt_s = (sv * np.sqrt(se)) @ sv.T
    return dict(rp=rp, r=r, hp=hp, hbase=hbase, inv_sqrt_s=(sv / np.sqrt(se)) @ sv.T, target=sqrt_s @ d_own @ sqrt_s)


def sample_to_device(sample):
    return {k: torch.tensor(v, dtype=torch.float64, device=device) for k, v in sample.items()}


def batch_frames(arm, step, update):
    """Current frame first, then past frames chosen by the arm's method. Stateless, so a requeue draws the same batches."""
    past = sorted(f for f in buffers[arm] if f < step)
    need = min(BATCH_SIZE - 1, len(past))
    if need == 0: return [step]
    if ARMS[arm]['batch'] == 'recent': return [step] + past[-need:][::-1]
    chosen = np.random.default_rng([SEED, NAMES.index(arm), step, update]).choice(past, size=need, replace=False)
    return [step] + sorted(int(f) for f in chosen)


geometry = {}


def coordinates(frame):
    if frame not in geometry:
        with np.load(base / f'frame_{frame:03d}.npz') as f:
            geometry[frame] = f['coordinates_angstrom'].copy()
    return geometry[frame]


def hamiltonian(frame):
    if frame not in history:
        with np.load(base / f'frame_{frame:03d}.npz') as f:
            assert np.array_equal(f['atomic_numbers'], z)
            history[frame] = f['hamiltonian_hartree'].copy()
    return history[frame]


def solve(arm, step, current, previous, train=True):
    spec = ARMS[arm]; model = models.get(arm)
    gc.collect(); cp.get_default_memory_pool().free_all_blocks(); torch.cuda.empty_cache(); sync()
    frame_started = time.perf_counter()
    r = current['coordinates_angstrom']; rp = previous['coordinates_angstrom']; hp = hamiltonian(step - 1)
    mol = molecule(r); s = mol.intor('int1e_ovlp')
    n_history = min(spec['order'] + 1, step)
    terms = [(-1)**(j + 1) * comb(n_history, j) * hamiltonian(step - j) for j in range(1, n_history + 1)]

    wall = time.perf_counter()
    hbase = np.sum(terms, axis=0)
    # Same coefficients on the geometries: the geometry H_base belongs to, to first order.
    rbase = np.sum([(-1)**(j + 1) * comb(n_history, j) * coordinates(step - j) for j in range(1, n_history + 1)], axis=0)
    x = np.append((r - rbase).ravel() / DR_SCALE, 1.0); full_order = n_history == spec['order'] + 1
    lin = to_matrix(x @ linear[arm]['W']) if full_order and linear[arm]['W'] is not None else np.zeros_like(hbase)
    hstart = hbase + lin  # new starting point; the NN corrects this
    extrapolation_seconds = time.perf_counter() - wall  # poly4 + linear term
    rp, hp = rbase, hbase  # NN inputs (R_ref, H_ref) = poly4-extrapolated geometry and Hamiltonian
    assert np.isfinite(hbase).all() and np.allclose(hbase, hbase.T, atol=1e-12, rtol=0) and hbase.shape == s.shape

    nn_seconds = 0.; delta = None; inputs = None
    if model is not None:
        torch.set_rng_state(rng[arm][0]); torch.cuda.set_rng_state(rng[arm][1])
        sync(); wall = time.perf_counter()
        inputs = tensors(rp, r, hp, device)
        with torch.no_grad(): delta = model(*inputs).cpu().numpy()
        sync(); nn_seconds = time.perf_counter() - wall
        assert np.isfinite(delta).all()
    hg = hstart + delta if delta is not None else hstart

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
        atomic_json(out / arm / 'failure.json', dict(step=step, cycles=len(hist)))
        raise RuntimeError(f'SCF failed: {arm} frame {step}; do not train on invalid labels')

    wall = time.perf_counter()
    forces = -cp.asnumpy(mf.nuc_grad_method().kernel())
    sync(); force_time = time.perf_counter() - wall

    # Training is part of the accounted cost and uses only this frame's own converged density.
    training = {}; training_time = 0.
    ng = mol.nelectron // 2
    if model is not None and train:
        opt = optimizers[arm]
        sync(); wall = time.perf_counter()
        d_own = cp.asnumpy(mf.make_rdm1())
        current_sample = make_sample(rp, r, hp, hstart, s, d_own)  # loss on H_start + NN: the NN learns the leftover
        on_device = {step: sample_to_device(current_sample)}
        losses = []; norms = []; used = []; current_before = None
        for update in range(UPDATES):
            opt.zero_grad(set_to_none=True)
            frames = batch_frames(arm, step, update); used.append(frames)
            batch_loss = 0.
            for f in frames:
                if f not in on_device: on_device[f] = sample_to_device(buffers[arm][f])
                b = on_device[f]
                frame_loss = density_loss(b['hbase'] + model(b['rp'], b['r'], b['hp']), b['inv_sqrt_s'], b['target'], ng)
                value = float(frame_loss.detach()); assert np.isfinite(value)
                if update == 0 and f == step: current_before = value
                batch_loss += value / len(frames)
                (frame_loss / len(frames)).backward()
            losses.append(batch_loss)
            grads = [q.grad for q in model.parameters() if q.grad is not None]
            assert grads and all(bool(torch.isfinite(g).all()) for g in grads)
            norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP)); assert np.isfinite(norm)
            norms.append(norm); opt.step()
        b = on_device[step]
        with torch.no_grad(): after = float(density_loss(b['hbase'] + model(b['rp'], b['r'], b['hp']), b['inv_sqrt_s'], b['target'], ng))
        sync(); training_time = time.perf_counter() - wall
        del on_device
        # loss_before/loss_after are current-frame values, comparable with batch size 1; training_losses are batch means.
        training = dict(training_losses=losses, loss_before=current_before, loss_after=after, loss_ratio=after / max(current_before, 1e-30),
                        batch_frames=used, batch_size_used=len(used[0]), batch_method=spec['batch'],
                        gradient_norm_max=max(norms), gradient_norm_mean=float(np.mean(norms)),
                        gradient_clip_fraction=float(np.mean(np.array(norms) > CLIP)), gradients_finite=True)
        rng[arm] = (torch.get_rng_state(), torch.cuda.get_rng_state())
    timed_end = time.perf_counter()
    if model is not None and train:
        # Outside the timers. The label is written before the checkpoint commits, so a resume can always rebuild the buffer.
        buffers[arm][step] = current_sample
        if spec['batch'] == 'recent':
            for f in [f for f in buffers[arm] if f < step - (BATCH_SIZE - 1) + 1]: del buffers[arm][f]
        tmp_label = out / arm / 'label.tmp'
        with tmp_label.open('wb') as handle: np.save(handle, d_own)
        tmp_label.replace(out / arm / f'label_{step:05d}.npy')

    # Everything below is diagnostics and is outside the timed step.
    diagnostic_start = time.perf_counter()
    d_gpu = mf.make_rdm1(); h_gpu = mf.get_fock(dm=d_gpu); sync()
    d = cp.asnumpy(d_gpu); h = cp.asnumpy(h_gpu)
    hr = current['hamiltonian_hartree']; dr = current['density']; fr = current['forces_hartree_per_bohr']; er = float(current['energy_hartree'])
    se, sv = np.linalg.eigh(s); sh = (sv * np.sqrt(se)) @ sv.T
    eref, cref = mf_cpu.eig(hr, s)
    overlap = cref[:, :ng].T @ s @ c[:, :ng]; sing = np.linalg.svd(overlap, compute_uv=False)
    mo = cref.T @ hg @ cref; oo = np.linalg.eigvalsh(mo[:ng, :ng]); vv = np.linalg.eigvalsh(mo[ng:, ng:]); order = np.argsort(np.r_[oo, vv])[:ng]
    diagnostic_seconds = time.perf_counter() - diagnostic_start
    # Linear least-squares update (timed, counted as training), after the NN has trained against the pre-update term.
    linear_seconds = 0.; linear_info = {}
    if train and full_order:
        y = (h - hbase)[iu]
        wall = time.perf_counter(); linear_update(arm, x, y); linear_seconds = time.perf_counter() - wall
        linear_info = dict(linear_updates=linear[arm]['updates'], linear_label_rms_hartree=float(np.sqrt(np.mean(y**2))))
        tmp = out / arm / 'linear_label.tmp.npz'; np.savez(tmp, x=x, y=y); tmp.replace(out / arm / f'linear_label_{step:05d}.npz')
    nn_training_seconds = training_time; training_time += linear_seconds; timed_end += linear_seconds
    diagnostic_start = time.perf_counter() - diagnostic_seconds
    prediction_time = extrapolation_seconds + nn_seconds
    row = dict(
        step=step, method=spec['name'], extrapolation_order=spec['order'], effective_order=n_history - 1, reduced_order_fallback=n_history < spec['order'] + 1,
        comparison_eligible=step >= 5, converged=True, cycles=len(hist),
        extrapolation_seconds=extrapolation_seconds, nn_prediction_seconds=nn_seconds, prediction_seconds=prediction_time, initialization_seconds=init_time,
        scf_seconds=scf_time, seconds_per_cycle=scf_time / len(hist), force_seconds=force_time, training_seconds=training_time,
        guess_plus_scf_seconds=prediction_time + init_time + scf_time,
        accounted_step_seconds=prediction_time + init_time + scf_time + force_time + training_time,
        wall_step_seconds=timed_end - frame_started,
        baseline_h_rmse_hartree=float(np.sqrt(np.mean((hbase - hr)**2))),
        nn_residual_rmse_hartree=float(np.sqrt(np.mean(delta**2))) if delta is not None else 0.,
        linear_correction_rmse_hartree=float(np.sqrt(np.mean(lin**2))), start_h_rmse_hartree=float(np.sqrt(np.mean((hstart - hr)**2))),
        dR_rms_angstrom=float(np.sqrt(np.mean((r - rbase)**2))), nn_training_seconds=nn_training_seconds, linear_update_seconds=linear_seconds,
        initial_h_rmse_hartree=float(np.sqrt(np.mean((hg - hr)**2))),
        initial_density_error=float(np.linalg.norm(sh @ (dm - dr) @ sh, 'fro') / mol.nelectron),
        virtual_electron_leakage=float(2 * np.sum(1 - np.clip(sing**2, 0, 1))),
        occupied_subspace_mismatch_count=int(np.sum(sing**2 < .5)),
        block_diagonal_wrong_occupied_count=int(np.sum(order >= ng)),
        predicted_gap_hartree=float(e[ng] - e[ng - 1]), reference_gap_hartree=float(eref[ng] - eref[ng - 1]),
        energy_error_hartree=abs(float(energy) - er),
        max_force_error_hartree_per_bohr=float(np.max(np.abs(forces - fr))),
        final_density_error=float(np.linalg.norm(sh @ (d - dr) @ sh, 'fro') / mol.nelectron),
        commutator_max=float(np.max(np.abs(h @ d @ s - s @ d @ h))),
        hostname=socket.gethostname(), job_id=os.environ.get('SLURM_JOB_ID'), scf_energy_history=hist, **training, **linear_info)
    # Strict-reference agreement flag from the old thresholds: a diagnostic under default tolerances, not a stop condition.
    row['consistent'] = bool(row['energy_error_hartree'] < 1e-8 and row['max_force_error_hartree_per_bohr'] < 1e-6 and row['final_density_error'] < 1e-7 and row['commutator_max'] < 1e-6)
    if delta is not None and train:
        np.savez_compressed(out / arm / f'prediction_{step:03d}.npz', residual=delta, baseline_h=hbase, linear_correction=lin, trained_through_frame=step - 1)
    row['diagnostic_seconds'] = time.perf_counter() - diagnostic_start
    return row


def log(run, row):
    vals = {'frame': row['step']}
    vals.update({k: v for k, v in row.items() if isinstance(v, (int, float, bool)) and k != 'step'})
    run.log(vals, step=row['step'])


gpu_name = torch.cuda.get_device_name(0)
config = dict(baseline=str(base), frames=a.end, dt_fs=1.0, comparison_start=5, device='gpu', scf_backend='gpu4pyscf', nn_device='cuda', nn_dtype='float64',
              gpu_name=gpu_name, gpu_uuid=gpu_uuid(), hostname=socket.gethostname(), pyscf_threads=lib.num_threads(), torch_threads=torch.get_num_threads(),
              torch_version=torch.__version__, cupy_version=cp.__version__, conv_tol=1e-9, conv_tol_grad=None, conv_tol_grad_effective=1e-9**0.5,
              process_job_id=os.environ.get('SLURM_JOB_ID'), restart_after_frame=last, shared_gpu_processes=SHARED_GPU_PROCESSES, cpu_gpu_prediction_max_diff=agreement,
              design='single arm in one job and GPU',
              scope='Teacher-forced chronological replay on existing DFT trajectory; no network-driven MD geometry')
atomic_json(out / f"config_{os.environ.get('SLURM_JOB_ID', 'local')}.json", config)
print('CONFIG', json.dumps(config), flush=True)

runs = {}
for arm in NAMES:
    spec = ARMS[arm]
    arm_config = dict(config, arm=arm, extrapolation_order=spec['order'], history_frames=spec['order'] + 1,
                      baseline_kind='linear_H' if spec['order'] == 1 else f"polynomial_H_order_{spec['order']}", method='online_nn' if spec['nn'] else 'polynomial_H_extrapolation',
                      objective='D-MSE-orthogonal-normalized' if spec['nn'] else 'none')
    if spec['nn']:
        arm_config.update(initial_checkpoint=str(CKPT), checkpoint_sha256=sha, updates_per_frame=UPDATES, learning_rate=LR, gradient_clip_norm=CLIP,
                          batch_size=BATCH_SIZE, batch_method=spec['batch'], replay_buffer=True, seed=SEED,
                          training_scope='current frame plus past frames; own stored converged densities; no future labels',
                          batch_resampled_each_update=spec['batch'] == 'random',
                          loss='orthogonal density MSE divided by constant 4*nocc/nao**2', nn_inputs='poly4-extrapolated R (R_base), current R, poly4-extrapolated H (H_base)',
                          starting_point='H_base + online linear dR correction (ridge alpha 10, forget 0.998, full-order frames)', ridge_alpha=ALPHA, dR_scale_angstrom=DR_SCALE, forgetting_factor=spec['forget'],
                          nn_target='leftover after H_base + linear term (D loss on H_start + NN)')
    run = wandb.init(entity=ENTITY, project=PROJECT, id=spec['run_id'], name=spec['name'], group=GROUP, job_type='full', resume='allow',
                     dir=str(out / arm), config=arm_config, reinit='create_new', settings=wandb.Settings(init_timeout=60))
    run.define_metric('frame'); run.define_metric('*', step_metric='frame')
    runs[arm] = run
    for past in range(1, last + 1):
        if past >= run.step:
            log(run, json.loads((out / arm / f'result_{past:05d}.json').read_text()))

# A resume rebuilds each buffer from the stored labels and the reference trajectory.
for arm in NAMES:
    for frame in range(max(1, last - (BATCH_SIZE - 2)) if ARMS[arm]['batch'] == 'recent' else 1, last + 1):
        now = np.load(base / f'frame_{frame:03d}.npz'); before = np.load(base / f'frame_{frame - 1:03d}.npz')
        n_history = min(ARMS[arm]['order'] + 1, frame)
        hb = np.sum([(-1)**(j + 1) * comb(n_history, j) * hamiltonian(frame - j) for j in range(1, n_history + 1)], axis=0)
        buffers[arm][frame] = make_sample(before['coordinates_angstrom'], now['coordinates_angstrom'], hamiltonian(frame - 1), hb,
                                          molecule(now['coordinates_angstrom']).intor('int1e_ovlp'), np.load(out / arm / f'label_{frame:05d}.npy'))
    print('BUFFER_READY', arm, sorted(buffers[arm])[-4:], flush=True)

# Discarded warm-up: absorbs first-use costs for SCF and for each model. No training, nothing saved.
warm_current = dict(first); warm_previous = dict(initial)
started = time.perf_counter(); solve(NAMES[0], 1, warm_current, warm_previous, train=False)
for arm in models:
    saved = (torch.get_rng_state(), torch.cuda.get_rng_state())
    with torch.no_grad(): models[arm](*tensors(initial['coordinates_angstrom'], first['coordinates_angstrom'], initial['hamiltonian_hartree'], device))
    torch.set_rng_state(saved[0]); torch.cuda.set_rng_state(saved[1])
print('WARMUP_DISCARDED seconds', round(time.perf_counter() - started, 2), flush=True)

for step in range(last + 1, a.end + 1):
    current = dict(np.load(base / f'frame_{step:03d}.npz')); previous = dict(np.load(base / f'frame_{step - 1:03d}.npz'))
    assert np.array_equal(current['atomic_numbers'], z)
    for j in range(1, min(5, step) + 1): hamiltonian(step - j); coordinates(step - j)  # loaded before any timer starts
    shift = step % len(NAMES); sequence = NAMES[shift:] + NAMES[:shift]
    rows = {}
    for position, arm in enumerate(sequence):
        rows[arm] = solve(arm, step, current, previous)
        rows[arm]['solve_position'] = position; rows[arm]['shared_gpu_processes'] = SHARED_GPU_PROCESSES
    # One atomic file owns all arms, so a requeue cannot leave them on different frames.
    tmp = out / 'latest.tmp'
    torch.save(dict(trained_through_frame=step, rows=rows,
                    arms={arm: dict(model=models[arm].state_dict(), optimizer=optimizers[arm].state_dict(), rng_cpu=rng[arm][0], rng_cuda=rng[arm][1]) for arm in models}), tmp)
    tmp.replace(checkpoint)
    if step % 1000 == 0: shutil.copy2(checkpoint, out / f'checkpoint_{step:05d}.pt')  # starting points for solo timing windows
    for arm in NAMES:
        atomic_json(out / arm / f'result_{step:05d}.json', rows[arm])
        try: log(runs[arm], rows[arm])
        except Exception as exc: print('WANDB_LOG_ERROR', type(exc).__name__, flush=True)
    for frame in [f for f in history if f < step - 4]: del history[frame]
    for frame in [f for f in geometry if f < step - 4]: del geometry[frame]
    print('STEP', step, *[f"{arm} cycles {rows[arm]['cycles']} scf {rows[arm]['scf_seconds']:.2f} train {rows[arm]['training_seconds']:.2f}" for arm in NAMES], flush=True)

assert hashlib.sha256(CKPT.read_bytes()).hexdigest() == sha
for run in runs.values(): run.finish()
print('SEGMENT_COMPLETE', a.end, flush=True)
