"""Check SO(3) covariance against AO rotations determined from PySCF values."""
import argparse, json, os, sys, time
from pathlib import Path
import numpy as np
import torch
from scipy.linalg import block_diag
from scipy.spatial.transform import Rotation
from pyscf import gto, lib
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'src'))
from online_hres.ao_layout import AOLayout
from online_hres.temporal_model import TemporalResidualModel
p=argparse.ArgumentParser(); p.add_argument('--output',required=True); p.add_argument('--checkpoint'); a=p.parse_args()
out=Path(a.output); out.mkdir(parents=True,exist_ok=True)
lib.num_threads(4); torch.set_num_threads(4); torch.manual_seed(2026)
ref=np.load('/scratch/wz2999/experiments/hres_aspirin_scf/18620530/reference.npz')
z=ref['atomic_numbers']; r=ref['coordinates_angstrom']; h=ref['hamiltonian_hartree']
def molecule(coords):
    return gto.M(atom=list(zip(z.tolist(),coords)),basis='6-31g*',unit='Angstrom',cart=False,verbose=0)
mol=molecule(r); layout=AOLayout.from_pyscf(mol)
model=TemporalResidualModel(layout,hidden_size=8,bottle_hidden_size=4,num_gnn_layers=1,num_ham_gnn_layers=1,zero_init=False).double().eval()
if a.checkpoint:
    checkpoint=torch.load(a.checkpoint,map_location='cpu',weights_only=True)
    model.load_state_dict(checkpoint['model_state_dict'])
def predict(x,y,hmat):
    with torch.no_grad():
        return model(*[torch.tensor(v,dtype=torch.float64) for v in [x,y,hmat]]).detach().numpy()
current=r.copy(); current[13,0]+=.001
base=predict(r,current,h)
rng=np.random.default_rng(912); cases=[]
for rotvec in [[.37,-.52,.81],[1.1,.4,-.3],[-.8,.9,1.3]]:
    q=Rotation.from_rotvec(rotvec).as_matrix(); rotated=molecule(r@q.T)
    blocks=[]; fit_error=0.
    loc=mol.ao_loc_nr()
    # Determine native AO transformation without assuming e3nn/PySCF conventions.
    for atom in range(mol.natm):
        points=mol.atom_coord(atom)+rng.normal(size=(120,3))*.8
        old=mol.eval_gto('GTOval_sph',points)
        new=rotated.eval_gto('GTOval_sph',points@q.T)
        for shell in range(mol.nbas):
            if mol.bas_atom(shell)!=atom: continue
            sl=slice(loc[shell],loc[shell+1])
            t=np.linalg.lstsq(old[:,sl],new[:,sl],rcond=None)[0]
            fit_error=max(fit_error,float(np.max(np.abs(old[:,sl]@t-new[:,sl]))))
            blocks.append(t)
    t=block_diag(*blocks)
    overlap_error=float(np.max(np.abs(rotated.intor('int1e_ovlp')-t.T@mol.intor('int1e_ovlp')@t)))
    pred=predict(r@q.T,current@q.T,t.T@h@t); expected=t.T@base@t
    err=float(np.max(np.abs(pred-expected))); scale=float(np.max(np.abs(expected)))
    cases.append(dict(rotvec=rotvec,ao_fit_error=fit_error,ao_orthogonality_error=float(np.max(np.abs(t.T@t-np.eye(layout.nao)))),overlap_error=overlap_error,max_covariance_error_hartree=err,relative_max_error=err/max(scale,1e-30),passed=bool(fit_error<1e-10 and overlap_error<1e-10 and err<1e-7+1e-4*scale)))
report=dict(checkpoint=a.checkpoint,scope='Nonzero residual (random initialization or supplied checkpoint); native PySCF AO rotation independently fitted from basis values',cases=cases,passed=all(c['passed'] for c in cases))
(out/'rotation.json').write_text(json.dumps(report,indent=2)+'\n'); print(json.dumps(report,indent=2),flush=True)
assert report['passed'], 'Rotation covariance failed; stop before training'
print('ROTATION_PASSED',flush=True)
