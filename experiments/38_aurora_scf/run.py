"""AURORA-SCF (Bao and Shi, arXiv:2608.07354) vs CDIIS and Newton on the poly4 start: one job, one GPU.

Teacher-forced replay as experiments 31/36 (same reference trajectory, SCF settings, diagnostics, timers, rotating arm
order; PySCF default thresholds conv_tol=1e-9, conv_tol_grad=None, max_cycle 100). Every arm starts from the identical
poly4 guess density dm0 = aufbau(H_base) and is given it the same way (kernel(dm0=dm0): build F[dm0], diagonalise,
then the method's own iterations), so all arms spend the same two KS builds before their first own step.
  default         gpu4pyscf CDIIS, diis_start_cycle 1, space 8 (all earlier experiments)
  classical_best  fixed-depth CDIIS with the AO-basis error, 8 stored, diis_start_cycle 0 (experiment 37: 7.679)
  newton_dm       gpu4pyscf mf.newton() (CIAH trust-region SOSCF), default settings (experiment 36)
  aurora_paper    AURORA, aurora_hessian_fidelity 'aux-full': full Coulomb+exchange response of an independent
                  valence-STO-3G auxiliary basis + transported damped L-BFGS (the paper's benchmark setting)
  aurora_coulomb  AURORA 'aux-coulomb' (auxiliary Coulomb response + diagonal exchange/XC; the package's automatic
                  choice for medium DFT, best on its benzene/B3LYP/6-31G* example)
  aurora_gap      AURORA's GPU default ('adaptive' with aurora_gpu_auto_curvature 'gap': current Fock-gap diagonal +
                  L-BFGS, no auxiliary integrals)
AURORA: pyscf_aurora 0.11.4 from github.com/baopengbp/pyaies (scf/aurora/cpugpu, commit 2056af1), unmodified,
imported from /scratch/wz2999/software/pyaies_2056af1; GPU backend; its stopping test is |dE| < conv_tol and
|g| < conv_tol**0.5 with PySCF's get_grad, the same as gpu4pyscf's. Cost accounting: KS builds = get_veff calls of
the target (B3LYP/6-31G*) object during the SCF (AURORA's auxiliary curvature never calls it), Newton response builds
counted separately, and wall time (AURORA's auxiliary setup and Krylov work are inside it).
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

ENTITY = 'jl16678-new-york-university'; PROJECT = 'aspirin-poly4-d-loss'; GROUP = 'replay-300-aurora'
ARMS = {
    'default': dict(name='poly4 CDIIS default', kind='stock', start=1),
    'classical_best': dict(name='poly4 CDIIS AO-error start0', kind='cdiis_ao', start=0),
    'newton_dm': dict(name='poly4 Newton SOSCF', kind='newton', start=1),
    'aurora_paper': dict(name='poly4 AURORA aux-full (paper)', kind='aurora', start=1, fidelity='aux-full'),
    'aurora_coulomb': dict(name='poly4 AURORA aux-coulomb', kind='aurora', start=1, fidelity='aux-coulomb'),
    'aurora_gap': dict(name='poly4 AURORA GPU default (gap)', kind='aurora', start=1, fidelity=None),
}
ORDER = 4

p = argparse.ArgumentParser()
p.add_argument('--output', required=True); p.add_argument('--end', type=int, required=True); p.add_argument('--baseline', required=True)
p.add_argument('--arms', default=None, help='comma-separated arms of this job (first must be default)')
p.add_argument('--tag', required=True, help='suffix of W&B run ids for this job')
p.add_argument('--skip-check', action='store_true', help='diagnostic jobs: no smoke check; non-converged frames are recorded')
a = p.parse_args()
NAMES = (a.arms or ','.join(ARMS)).split(','); assert NAMES[0] == 'default' and all(x in ARMS for x in NAMES), NAMES
for spec_name, spec in ARMS.items(): spec['run_id'] = f"poly4-aurora-cmp-{spec_name.lower().replace('_', '-')}-{a.tag}"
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
        scf_seconds=scf_time, seconds_per_cycle=scf_time / max(len(hist), 1), force_seconds=force_time, training_seconds=0.,
        accounted_step_seconds=prediction_time + init_time + scf_time + force_time, wall_step_seconds=timed_end - frame_started,
        initial_h_rmse_hartree=float(np.sqrt(np.mean((hg - hr)**2))),
        initial_density_error=float(np.linalg.norm(sh @ (dm - dr) @ sh, 'fro') / mol.nelectron),
        energy_error_hartree=abs(float(mf.e_tot) - er), max_force_error_hartree_per_bohr=float(np.max(np.abs(forces - fr))),
        final_density_error=float(np.linalg.norm(sh @ (d - dr) @ sh, 'fro') / mol.nelectron),
        commutator_max=float(np.max(np.abs(h @ d @ s - s @ d @ h))),
        hostname=socket.gethostname(), job_id=os.environ.get('SLURM_JOB_ID'), shared_gpu_processes=1,
        scf_energy_history=hist, scf_grad_norm_history=grads, method_records=records, **{'aurora_' + k: v for k, v in aurora_info.items()})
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

started = time.perf_counter(); solve(dict(ARMS['default'], arm='default'), 1, dict(np.load(base / 'frame_001.npz')))
print('WARMUP_DISCARDED seconds', round(time.perf_counter() - started, 2), flush=True)

# Smoke check on frames 5 and 6: every non-default arm converges to the stock CDIIS energy (within 1e-8 Ha), and an
# AURORA arm uses the GPU backend and the requested curvature.
for fr in (() if a.skip_check else (5, 6)):
    cur = dict(np.load(base / f'frame_{fr:03d}.npz'))
    for jj in range(1, 6): hamiltonian(fr - jj)
    stock = solve(dict(ARMS['default'], arm='default'), fr, cur)
    for name in [n for n in NAMES if n != 'default']:
        row = solve(dict(ARMS[name], arm=name), fr, cur)
        gap = abs(row['scf_energy_history'][-1] - stock['scf_energy_history'][-1]) if row['converged'] else float('inf')
        ok = row['converged'] and gap < 1e-8
        if ARMS[name]['kind'] == 'aurora':
            ok = ok and row.get('aurora_array_backend') == 'cupy'
            print('   aurora fallback reason:', row.get('aurora_curvature_gpu_integral_fallback_reason'), '| prepare %.2f s, evaluation %.2f s' % (
                row.get('aurora_curvature_prepare_time') or 0, row.get('aurora_evaluation_time') or 0), flush=True)
        print('CHECK', fr, name, 'converged', row['converged'], 'cycles', row['cycles'], 'KS', row['ks_builds'], 'resp', row.get('response_builds'),
              'scf_s %.2f' % row['scf_seconds'], '| stock cycles', stock['cycles'], 'KS', stock['ks_builds'], 'scf_s %.2f' % stock['scf_seconds'],
              '| E gap %.2e' % gap, '| aurora', {k: row.get('aurora_' + k) for k in ('curvature_mode', 'hessian_fidelity_final', 'curvature_auxbasis', 'array_backend', 'curvature_integral_backend')} if ARMS[name]['kind'] == 'aurora' else '',
              'OK' if ok else 'FAIL', flush=True)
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
