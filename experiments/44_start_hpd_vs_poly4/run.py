"""Start-point comparison: poly4 of H (our default since experiment 22) vs Mandy's H_pd starts, under CDIIS and AURORA.

Teacher-forced replay exactly as experiment 38 (same reference trajectory, B3LYP/6-31G*, PySCF default thresholds
conv_tol=1e-9, conv_tol_grad=None, max_cycle 100, GPU, rotating arm order, timers, diagnostics). Only the start differs:
  poly4H      H_base = 5H(t-1) - 10H(t-2) + 10H(t-3) - 5H(t-4) + H(t-5), dm0 = aufbau(H_base)        (our default)
  hpd_poly4   H_pd with coefficients poly4: purified poly4 density D~, extrapolated Loewdin-basis KS matrix projected
              to have no D~ occupied-virtual block; dm0 = aufbau(H_pd) = D~
  hpd_fit5    H_pd with Mandy's FIT5 coefficients (fitted once on 60 QH9 trajectories)
  hpd_online  H_pd with coefficients fitted every frame on the trajectory's own last 7 frames (her current best)
hpd_start.py is Mandy's file unchanged (srdft hres-rmd-diis 87b7f7c, src/dh_elec/hpd_start.py -> src/online_hres/),
called on the reference past frames' H, D and S (newest first) and the new geometry's overlap; its time is charged as
prediction time. Solvers: cdiis = stock gpu4pyscf CDIIS (diis_start_cycle 1, space 8; every earlier start experiment);
aurora = pyscf_aurora aux-full as in experiments 38-43 (GPU backend, adaptive curvature, shallow inner solve).
Comparison frames start at 7 (hpd_online needs 7 past frames; before that it falls back to a polynomial).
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
from online_hres.adaptive_cdiis import paper_diis
AURORA_PATH = '/scratch/wz2999/software/pyaies_2056af1/scf/aurora/cpugpu'
sys.path.insert(0, AURORA_PATH)
import pyscf_aurora  # noqa: E402  (adds .aurora() to PySCF/GPU4PySCF SCF classes)

from online_hres.hpd_start import hpd_start
ENTITY = 'jl16678-new-york-university'; PROJECT = 'aspirin-poly4-d-loss'; GROUP = 'replay-300-hpd-start'
STARTS = ['poly4H', 'hpd_poly4', 'hpd_fit5', 'hpd_online']
ARMS = {}
for _st in STARTS:
    ARMS[f'{_st}_cdiis'] = dict(name=f'{_st} + CDIIS default', kind='stock', start=1, init=_st)
    ARMS[f'{_st}_aurora'] = dict(name=f'{_st} + AURORA aux-full', kind='aurora', start=1, fidelity='aux-full', init=_st)
COMPARE_FROM = 7
ORDER = 4

p = argparse.ArgumentParser()
p.add_argument('--output', required=True); p.add_argument('--end', type=int, required=True); p.add_argument('--baseline', required=True)
p.add_argument('--arms', default=None, help='comma-separated arms of this job (first must be poly4H_cdiis)')
p.add_argument('--tag', required=True, help='suffix of W&B run ids for this job')
p.add_argument('--skip-check', action='store_true', help='diagnostic jobs: no smoke check; non-converged frames are recorded')
a = p.parse_args()
NAMES = (a.arms or ','.join(ARMS)).split(','); assert NAMES[0] == 'poly4H_cdiis' and all(x in ARMS for x in NAMES), NAMES
for spec_name, spec in ARMS.items(): spec['run_id'] = f"start-cmp-{spec_name.lower().replace('_', '-')}-{a.tag}"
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


PAST = {}


def past_frame(frame):
    if frame not in PAST:
        with np.load(base / f'frame_{frame:03d}.npz') as f:
            assert np.array_equal(f['atomic_numbers'], z)
            PAST[frame] = (f['hamiltonian_hartree'].copy(), f['density'].copy(), f['overlap'].copy())
    return PAST[frame]


def hamiltonian(frame):
    if frame not in history:
        history[frame] = past_frame(frame)[0]
    return history[frame]


def solve(spec, step, current):
    gc.collect(); cp.get_default_memory_pool().free_all_blocks(); sync()
    frame_started = time.perf_counter()
    r = current['coordinates_angstrom']; mol = molecule(r); s = mol.intor('int1e_ovlp')
    n_history = min(ORDER + 1, step); start_info = {}
    wall = time.perf_counter()
    if spec['init'] == 'poly4H':
        hg = np.sum([(-1)**(j + 1) * comb(n_history, j) * hamiltonian(step - j) for j in range(1, n_history + 1)], axis=0)
    else:
        nread = min(7 if spec['init'] == 'hpd_online' else 5, step)
        past = [past_frame(step - j) for j in range(1, nread + 1)]
        hg, info = hpd_start(s, [x[0] for x in past], [x[1] for x in past], [x[2] for x in past], coeffs=spec['init'].split('_')[1])
        start_info = dict(start_source=info['source'], start_fallback=bool(info['fallback']), start_coeffs=[float(c) for c in info['coeffs']], start_gap=info['gap'])
    prediction_time = time.perf_counter() - wall
    assert np.isfinite(hg).all() and hg.shape == s.shape

    mf_cpu = dft.RKS(mol); mf_cpu.xc = 'b3lyp'; mf_cpu.grids.level = 3; mf_cpu.max_memory = 6000
    mf_cpu.max_cycle = 100; mf_cpu.conv_tol = 1e-9; mf_cpu.conv_tol_grad = None; mf_cpu.chkfile = None; mf_cpu.verbose = 0
    mf_cpu.diis_space = 8; mf_cpu.diis_start_cycle = spec['start']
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
    records = []; aurora_info = {}
    if spec['kind'] == 'cdiis_ao':
        mf.DIIS = paper_diis('FD', None, 8, 'ao')
    if spec['kind'] == 'aurora':
        mf = mf.aurora()
        mf.aurora_backend = 'gpu'
        mf.aurora_curvature = 'adaptive'
        if spec['fidelity'] is None:
            mf.aurora_gpu_auto_curvature = 'gap'
        else:
            mf.aurora_hessian_fidelity = spec['fidelity']
    elif spec['kind'] == 'newton':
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
    elif spec['kind'] in ('stock', 'cdiis_ao'):
        probe = CycleProbe(); mf.callback = probe
    init_time = time.perf_counter() - start
    sync(); wall = time.perf_counter()
    if spec['kind'] in ('stock', 'cdiis_ao'):
        mf.kernel(dm0=cp.asarray(dm))
        hist, grads = probe.energies, probe.grad_norms
    elif spec['kind'] == 'aurora':
        mf.kernel(dm0=cp.asarray(dm))
        st = mf.aurora_stats
        mh = list(st.get('macro_history', ()))
        hist = [float(x['energy']) for x in mh]; grads = [float(x['gradient_norm']) for x in mh]
        records = [dict(cycle=int(x['cycle']), veff=int(x['veff_builds']), krylov=int(x['krylov_iterations']),
                        wall=float(x['wall_time']), stop=str(x['stop_reason'])) for x in mh]
        keys = ['cycles', 'veff_builds', 'krylov_iterations', 'curvature_operator_calls', 'rejected_steps', 'history_restarts',
                'curvature_mode', 'curvature_auxbasis', 'curvature_prepare_time', 'evaluation_time', 'hessian_fidelity_final',
                'backend_jk_calls', 'scf_wall_time', 'array_backend', 'curvature_integral_backend', 'curvature_gpu_integral_fallback_reason']
        aurora_info = {k: (v if isinstance(v, (int, float, bool, str, type(None))) else str(v)) for k, v in ((k, st.get(k)) for k in keys)}
    else:
        mf.kernel(dm0=cp.asarray(dm))
        hist = [macro[k][0] for k in sorted(macro)]; grads = [macro[k][1] for k in sorted(macro)]
        records = [dict(imacro=k, kfcount=macro[k][2], jkcount=macro[k][3]) for k in sorted(macro)]
    converged = bool(mf.converged)
    builds = count['veff']; responses = count['response']
    sync(); scf_time = time.perf_counter() - wall
    if not converged:
        atomic_json(out / spec['arm'] / f'failure_{step:05d}.json', dict(step=step, cycles=len(hist), energies=hist, grad_norms=grads, records=records))
        print('SCF_NOT_CONVERGED', spec['arm'], step, flush=True)
        return dict(step=step, method=spec['name'], comparison_eligible=step >= COMPARE_FROM, converged=False, cycles=len(hist), ks_builds=builds, response_builds=responses,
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
        extrapolation_order=ORDER, effective_order=n_history - 1, comparison_eligible=step >= COMPARE_FROM,
        converged=True, cycles=len(hist), ks_builds=builds, response_builds=responses,
        builds_total=builds + responses, prediction_seconds=prediction_time, initialization_seconds=init_time,
        scf_seconds=scf_time, seconds_per_cycle=scf_time / max(len(hist), 1), force_seconds=force_time, training_seconds=0.,
        accounted_step_seconds=prediction_time + init_time + scf_time + force_time, wall_step_seconds=timed_end - frame_started,
        initial_h_rmse_hartree=float(np.sqrt(np.mean((hg - hr)**2))),
        initial_density_error=float(np.linalg.norm(sh @ (dm - dr) @ sh, 'fro') / mol.nelectron),
        energy_error_hartree=abs(float(mf.e_tot) - er), max_force_error_hartree_per_bohr=float(np.max(np.abs(forces - fr))),
        final_density_error=float(np.linalg.norm(sh @ (d - dr) @ sh, 'fro') / mol.nelectron),
        commutator_max=float(np.max(np.abs(h @ d @ s - s @ d @ h))),
        hostname=socket.gethostname(), job_id=os.environ.get('SLURM_JOB_ID'), shared_gpu_processes=1,
        scf_energy_history=hist, scf_grad_norm_history=grads, method_records=records, start=spec['init'], **start_info, **{'aurora_' + k: v for k, v in aurora_info.items()})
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
              aurora_package='pyscf_aurora 0.11.4, github.com/baopengbp/pyaies scf/aurora/cpugpu commit 2056af1',
              shared_gpu_processes=1, design='same job and GPU; per-frame tuples; first-solved arm rotates each frame',
              scope='Teacher-forced chronological replay on existing DFT trajectory; no network-driven MD geometry')
atomic_json(out / f"config_{os.environ.get('SLURM_JOB_ID', 'local')}.json", config)

started = time.perf_counter(); solve(dict(ARMS['poly4H_cdiis'], arm='poly4H_cdiis'), 1, dict(np.load(base / 'frame_001.npz')))
print('WARMUP_DISCARDED seconds', round(time.perf_counter() - started, 2), flush=True)

# Smoke check on frames 7 and 8: every arm converges to the poly4H_cdiis energy (within 1e-8 Ha); H_pd arms use their
# named coefficients without fallback; AURORA arms run on the GPU backend.
for fr in (() if a.skip_check else (7, 8)):
    cur = dict(np.load(base / f'frame_{fr:03d}.npz'))
    for jj in range(1, 8): past_frame(fr - jj)
    stock = solve(dict(ARMS['poly4H_cdiis'], arm='poly4H_cdiis'), fr, cur)
    for name in [n for n in NAMES if n != 'poly4H_cdiis']:
        row = solve(dict(ARMS[name], arm=name), fr, cur)
        gap = abs(row['scf_energy_history'][-1] - stock['scf_energy_history'][-1]) if row['converged'] else float('inf')
        ok = row['converged'] and gap < 1e-8
        if ARMS[name]['init'] != 'poly4H':
            ok = ok and row.get('start_fallback') is False and row.get('start_source') == ARMS[name]['init'].split('_')[1]
        if ARMS[name]['kind'] == 'aurora':
            ok = ok and row.get('aurora_array_backend') == 'cupy'
        print('CHECK', fr, name, 'converged', row['converged'], 'cycles', row['cycles'], 'KS', row['ks_builds'], 'scf_s %.2f' % row['scf_seconds'],
              'pred_s %.3f' % row.get('prediction_seconds', float('nan')), 'dm0 err %.2e' % row.get('initial_density_error', float('nan')),
              'source', row.get('start_source'), 'coeffs', [round(c, 3) for c in row.get('start_coeffs', [])],
              '| ref cycles', stock['cycles'], 'E gap %.2e' % gap, 'OK' if ok else 'FAIL', flush=True)
        assert ok, 'smoke check failed; stop'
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
    for j in range(1, min(7, step) + 1): hamiltonian(step - j)  # H, D, S of 7 past frames loaded before any timer starts
    shift = step % len(NAMES); sequence = NAMES[shift:] + NAMES[:shift]
    rows = {}
    for position, arm in enumerate(sequence):
        rows[arm] = solve(dict(ARMS[arm], arm=arm), step, current); rows[arm]['solve_position'] = position
    for arm in NAMES:
        atomic_json(out / arm / f'result_{step:05d}.json', rows[arm])
        try: log(runs[arm], rows[arm])
        except Exception as exc: print('WANDB_LOG_ERROR', type(exc).__name__, flush=True)
    for frame in [f for f in history if f < step - 6]: del history[frame]
    for frame in [f for f in PAST if f < step - 6]: del PAST[frame]
    print('STEP', step, *[f"{arm} {rows[arm]['cycles']}/{rows[arm]['ks_builds']}+{rows[arm].get('response_builds', 0)}" for arm in NAMES], flush=True)

for run in runs.values(): run.finish()
print('SEGMENT_COMPLETE', a.end, flush=True)
