import argparse
import json
import sys
from pathlib import Path
import numpy as np
from pyscf import gto
sys.path.insert(0,str(Path(__file__).resolve().parents[2] / 'src'))
from online_hres.ao_layout import AOLayout

p=argparse.ArgumentParser()
p.add_argument('--output',required=True)
a=p.parse_args()
out=Path(a.output)
out.mkdir(parents=True,exist_ok=True)
ref=Path('/scratch/wz2999/experiments/hres_aspirin_scf/18620530/reference.npz')
d=np.load(ref,allow_pickle=False)
mol=gto.M(atom=list(zip(d['atomic_numbers'].astype(int).tolist(),d['coordinates_angstrom'])),basis='6-31g*',unit='Angstrom',cart=False,verbose=0)
layout=AOLayout.from_pyscf(mol)
checks={}
for name in ['hamiltonian_hartree','overlap','density_matrix']:
    m=d[name]
    diag,off,dm,om=layout.pack(m)
    checks[name+'_exact_roundtrip']=bool(np.array_equal(layout.unpack(diag,off),m))
    checks[name+'_valid_entry_count']=bool(dm.sum()+om.sum()==layout.nao**2)
    # Ignored padding must never enter the reconstructed physical matrix.
    diag[~dm]=12345.
    off[~om]=-23456.
    checks[name+'_padding_ignored']=bool(np.array_equal(layout.unpack(diag,off),m))
# Asymmetric entries expose row/column transpositions that symmetric H could hide.
m=np.arange(layout.nao**2,dtype=float).reshape(layout.nao,layout.nao)
diag,off,_,_=layout.pack(m)
checks['asymmetric_matrix_roundtrip']=bool(np.array_equal(layout.unpack(diag,off),m))
for size in [197,222]:
    try:
        layout.pack(np.zeros((size,size)))
        checks[f'reject_wrong_nao_{size}']=False
    except ValueError:
        checks[f'reject_wrong_nao_{size}']=True
checks['expected_198_aos']=layout.nao==198
checks['expected_420_directed_pairs']=layout.edges.shape==(2,420)
# Congruent AO permutations must preserve the generalized eigenspectrum.
def eigenvalues(h,s):
    lower=np.linalg.cholesky(s)
    x=np.linalg.solve(lower,h)
    x=np.linalg.solve(lower,x.T).T
    return np.linalg.eigvalsh((x+x.T)/2)
h,s=d['hamiltonian_hartree'],d['overlap']
spectrum_error=float(np.max(np.abs(eigenvalues(h,s)-eigenvalues(layout.to_model_order(h),layout.to_model_order(s)))))
checks['generalized_spectrum_preserved']=spectrum_error<1e-10
report={'basis':'6-31G* spherical','reference':str(ref),'nao':layout.nao,'per_atom_counts':layout.counts,'diagonal_shape':list(diag.shape),'off_diagonal_shape':list(off.shape),'edge_order':'row atom, column atom; explicit i-major ordering','max_spectrum_error_hartree':spectrum_error,'checks':checks,'scope':'AO packing and permutation only; no model forward/backward or rotational equivariance test yet'}
(out/'report.json').write_text(json.dumps(report,indent=2)+'\n')
(out/'ao_labels.txt').write_text('\n'.join(mol.ao_labels())+'\n')
print(json.dumps(report,indent=2),flush=True)
assert all(checks.values()),'AO layout validation failed'
print('AO INTERFACE VALIDATION PASSED',flush=True)
