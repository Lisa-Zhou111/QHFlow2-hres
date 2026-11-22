"""Pre-flight checks for MotionResidualModel before any replay: checkpoint keys, dR identity, rotation covariance
(native PySCF AO rotation fitted from basis values, as experiments/05_rotation_training/rotation.py), translation
invariance, and that the motion inputs change the output. CPU, float64. Exits non-zero on any failure."""
import json, site, sys
from math import comb
from pathlib import Path
import numpy as np
site.addsitedir('/scratch/wz2999/envs/qhflow-hres-cu124/lib/python3.12/site-packages')
import torch
from scipy.linalg import block_diag
from scipy.spatial.transform import Rotation
from pyscf import gto
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'src'))
from online_hres.ao_layout import AOLayout
from online_hres.motion_model import MotionResidualModel, backward_differences

torch.set_num_threads(3); torch.manual_seed(2026)
B = Path('/scratch/wz2999/experiments/hres_md10ps_h200/baseline')
CKPT = '/scratch/wz2999/experiments/hres_rotation_training/18665352/best.pt'
frames = {f: np.load(B / f'frame_{f:03d}.npz') for f in range(0, 11)}
z = frames[0]['atomic_numbers']
mol_of = lambda c: gto.M(atom=list(zip(z.tolist(), c)), basis='6-31g*', unit='Angstrom', cart=False, verbose=0)
t = 10
R = [frames[t - j]['coordinates_angstrom'] for j in range(6)]
r = R[0]; d = backward_differences(R)
hbase = sum((-1)**(j + 1) * comb(5, j) * frames[t - j]['hamiltonian_hartree'] for j in range(1, 6))
rbase = sum((-1)**(j + 1) * comb(5, j) * R[j] for j in range(1, 6))
report = {}

report['order5_minus_dR_max'] = float(np.max(np.abs(d[4] - (r - rbase))))
report['order_rms_angstrom'] = [float(np.sqrt(np.mean(x**2))) for x in d]

mol = mol_of(r); layout = AOLayout.from_pyscf(mol)
model = MotionResidualModel(layout, hidden_size=8, bottle_hidden_size=4, num_gnn_layers=1, num_ham_gnn_layers=1, zero_init=False, motion_zero_init=False).double().eval()  # random motion weights: tests the motion path
res = model.load_state_dict(torch.load(CKPT, map_location='cpu', weights_only=True)['model_state_dict'], strict=False)
report['missing_keys'] = sorted({k.split('.')[0] for k in res.missing_keys}); report['unexpected_keys'] = list(res.unexpected_keys)

def pred(rr, dd, hh):
    with torch.no_grad():
        return model(*[torch.tensor(np.asarray(x), dtype=torch.float64) for x in (rr, dd, hh)]).numpy()

base = pred(r, d, hbase); scale = float(np.max(np.abs(base)))
report['output_max_hartree'] = scale
report['motion_zeroed_change_rel'] = float(np.max(np.abs(pred(r, np.zeros_like(d), hbase) - base)) / scale)
report['dR_only_zeroed_change_rel'] = float(np.max(np.abs(pred(r, np.concatenate([d[:4], 0 * d[4:]]), hbase) - base)) / scale)
shift = np.array([0.7, -1.3, 2.1]); drift = np.random.default_rng(1).normal(size=(5, 1, 3)) * 1e-2
report['translation_rel'] = float(np.max(np.abs(pred(r + shift, d + drift, hbase) - base)) / scale)

rng = np.random.default_rng(912); cases = []
for rotvec in [[.37, -.52, .81], [1.1, .4, -.3], [-.8, .9, 1.3]]:
    q = Rotation.from_rotvec(rotvec).as_matrix(); rotated = mol_of(r @ q.T)
    blocks = []; fit = 0.; loc = mol.ao_loc_nr()
    for atom in range(mol.natm):
        pts = mol.atom_coord(atom) + rng.normal(size=(120, 3)) * .8
        old = mol.eval_gto('GTOval_sph', pts); new = rotated.eval_gto('GTOval_sph', pts @ q.T)
        for sh in range(mol.nbas):
            if mol.bas_atom(sh) != atom: continue
            sl = slice(loc[sh], loc[sh + 1]); tt = np.linalg.lstsq(old[:, sl], new[:, sl], rcond=None)[0]
            fit = max(fit, float(np.max(np.abs(old[:, sl] @ tt - new[:, sl])))); blocks.append(tt)
    T = block_diag(*blocks)
    ovl = float(np.max(np.abs(rotated.intor('int1e_ovlp') - T.T @ mol.intor('int1e_ovlp') @ T)))
    p = pred(r @ q.T, d @ q.T, T.T @ hbase @ T); e = T.T @ base @ T
    err = float(np.max(np.abs(p - e)))
    cases.append(dict(rotvec=rotvec, ao_fit_error=fit, overlap_error=ovl, max_covariance_error_hartree=err, relative=err / scale,
                      passed=bool(fit < 1e-10 and ovl < 1e-10 and err < 1e-7 + 1e-4 * scale)))
report['rotation'] = cases
checks = dict(order5_is_dR=report['order5_minus_dR_max'] < 1e-12,
              only_motion_layers_missing=report['missing_keys'] == ['gram_index', 'motion_node', 'motion_pair', 'motion_scalar', 'motion_scales'] and not report['unexpected_keys'],
              motion_used=report['motion_zeroed_change_rel'] > 1e-3 and report['dR_only_zeroed_change_rel'] > 1e-4,
              translation_invariant=report['translation_rel'] < 1e-8,
              rotation_covariant=all(c['passed'] for c in cases))
start = MotionResidualModel(layout, hidden_size=8, bottle_hidden_size=4, num_gnn_layers=1, num_ham_gnn_layers=1, zero_init=False).double().eval()
start.load_state_dict(torch.load(CKPT, map_location='cpu', weights_only=True)['model_state_dict'], strict=False)
with torch.no_grad():
    s1 = start(*[torch.tensor(x, dtype=torch.float64) for x in (r, d, hbase)]).numpy(); s0 = start(*[torch.tensor(x, dtype=torch.float64) for x in (r, 0 * d, hbase)]).numpy()
report['zero_start_output_rms_hartree'] = float(np.sqrt(np.mean(s1**2))); report['zero_start_motion_effect'] = float(np.max(np.abs(s1 - s0)))
checks['zero_start_ignores_motion'] = report['zero_start_motion_effect'] < 1e-15  # rounding only
report['checks'] = checks; report['passed'] = all(checks.values())
print(json.dumps(report, indent=1), flush=True)
assert report['passed'], 'MODEL_CHECK_FAILED'
print('MODEL_CHECK_PASSED', flush=True)
