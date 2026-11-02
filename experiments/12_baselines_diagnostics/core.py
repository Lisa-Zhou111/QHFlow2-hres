"""Current-geometry SCF initial guesses and gauge-aware diagnostics; CPU only."""
import hashlib,json,time,os
from pathlib import Path
import numpy as np
from scipy.linalg import eigh
from pyscf import gto,dft,lib
ROOT=Path('/scratch/wz2999/experiments/hres_md10ps_h200')
METHODS=['online','frozen','previous_density','previous_hamiltonian','sad','linear_hamiltonian']

def atomic_json(path,data):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+f'.{os.getpid()}.tmp');tmp.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n');tmp.replace(path)

def frame(step):
    with np.load(ROOT/'baseline'/f'frame_{step:03d}.npz') as f:return dict(f)

def molecule(f):
    return gto.M(atom=list(zip(f['atomic_numbers'].tolist(),f['coordinates_angstrom'])),basis='6-31g*',unit='Angstrom',cart=False,spin=0,charge=0,verbose=0)

def meanfield(mol):
    mf=dft.RKS(mol);mf.xc='b3lyp';mf.grids.level=3;mf.conv_tol=1e-10;mf.conv_tol_grad=1e-7;mf.max_cycle=100;mf.max_memory=6000;mf.chkfile=None
    return mf

def signature(mol):
    return dict(z=mol.atom_charges().tolist(),cart=bool(mol.cart),ao_labels=mol.ao_labels(),ao_loc=mol.ao_loc_nr().tolist(),basis=mol._basis,charge=mol.charge,spin=mol.spin)

def prepare(step):
    f=frame(step);prev=frame(step-1);mol=molecule(f);s=mol.intor('int1e_ovlp');sig=signature(mol)
    sources=[prev]+([frame(step-2)] if step>=2 else [])
    for old in sources:
        om=molecule(old)
        assert signature(om)==sig,'Atom/AO/basis mismatch; do not extrapolate'
        assert np.max(np.abs(om.intor('int1e_ovlp')-old['overlap']))<1e-10,'Stored source overlap mismatch'
        assert old['hamiltonian_hartree'].shape==s.shape
    assert np.max(np.abs(s-f['overlap']))<1e-10,'Current overlap mismatch'
    se,sv=eigh(s);assert se.min()>0
    sh=(sv*np.sqrt(se))@sv.T;si=(sv/np.sqrt(se))@sv.T
    er,cr=eigh(f['hamiltonian_hartree'],s);nocc=mol.nelectron//2
    assert mol.nelectron%2==0 and np.isfinite(cr).all()
    return dict(step=step,f=f,prev=prev,mol=mol,s=s,sh=sh,si=si,er=er,cr=cr,nocc=nocc,
                ao_signature_sha256=hashlib.sha256(json.dumps(sig,sort_keys=True).encode()).hexdigest(),overlap_min=float(se.min()),overlap_condition=float(se.max()/se.min()))

def density_from_h(h,s,nocc):
    assert np.max(np.abs(h-h.T))<1e-8,'Asymmetric H'
    e,c=eigh(h,s);occ=c[:,:nocc];return 2*occ@occ.T,e,c

def guess(ctx,method):
    step=ctx['step'];hp=ctx['prev']['hamiltonian_hartree'];h=None;meta={}
    if method=='sad':
        # PySCF occupancy-averaged atomic HF densities; explicitly not MINAO/SAP.
        dm=meanfield(ctx['mol']).get_init_guess(key='atom')
        meta['guess_api']="RKS.get_init_guess(key='atom')"
    elif method=='previous_density':dm=ctx['prev']['density'].copy()
    else:
        if method=='previous_hamiltonian':h=hp.copy()
        elif method=='linear_hamiltonian':
            if step<2:
                h=hp.copy();meta['fallback']='previous_hamiltonian at step 1: second history frame unavailable'
            else:h=2*hp-frame(step-2)['hamiltonian_hartree']
        elif method in ['online','frozen']:
            arm=0 if method=='online' else 1
            with np.load(ROOT/'arms'/str(arm)/f'prediction_{step:03d}.npz') as pred:
                assert int(pred['trained_through_frame'])==(step-1 if arm==0 else 0),'Prediction/label chronology mismatch'
                h=hp+pred['residual'];meta['trained_through_frame']=int(pred['trained_through_frame'])
        else:raise ValueError(method)
        dm,e,c=density_from_h(h,ctx['s'],ctx['nocc'])
        meta['orbital_orthogonality_max']=float(np.max(np.abs(c.T@ctx['s']@c-np.eye(len(c)))))
        meta['generalized_eigen_residual_max']=float(np.max(np.abs(h@c-(ctx['s']@c)*e)))
        meta['guess_gap_hartree']=float(e[ctx['nocc']]-e[ctx['nocc']-1])
        # Compare exactly with the original PySCF conversion, independently of scipy.
        mf=meanfield(ctx['mol']);ep,cp=mf.eig(h,ctx['s']);dp=mf.make_rdm1(cp,mf.get_occ(ep,cp))
        meta['pyscf_conversion_max_difference']=float(np.max(np.abs(dp-dm)))
        assert meta['pyscf_conversion_max_difference']<1e-7,'Density conversion differs from original PySCF path'
    assert np.isfinite(dm).all()
    return dm,h,meta

def cheap_metrics(ctx,dm,h):
    s,sh,si=ctx['s'],ctx['sh'],ctx['si'];ne=ctx['mol'].nelectron;dr=ctx['f']['density'];hr=ctx['f']['hamiltonian_hartree'];n=ctx['nocc']
    p=sh@dm@sh;occupations=eigh(p,eigvals_only=True)
    row=dict(initial_density_error=float(np.linalg.norm(sh@(dm-dr)@sh)/ne),electron_count=float(np.trace(dm@s)),electron_count_error=float(abs(np.trace(dm@s)-ne)),density_symmetry_max=float(abs(dm-dm.T).max()),density_idempotency_error=float(np.linalg.norm(p@p-2*p)/ne),occupation_min=float(occupations.min()),occupation_max=float(occupations.max()),initial_h_rmse_hartree=None,h_orthogonal_rmse_hartree=None,h_ov_error_norm=None,h_gap_weighted_ov_norm=None)
    if h is not None:
        dh=h-hr;mo=ctx['cr'].T@dh@ctx['cr'];gap=ctx['er'][None,n:]-ctx['er'][:n,None]
        row.update(initial_h_rmse_hartree=float(np.sqrt(np.mean(dh**2))),h_orthogonal_rmse_hartree=float(np.sqrt(np.mean((si@dh@si)**2))),h_ov_error_norm=float(np.linalg.norm(mo[:n,n:])),h_gap_weighted_ov_norm=float(np.linalg.norm(mo[:n,n:]/np.maximum(gap,1e-8))),minimum_reference_gap_hartree=float(gap.min()),h_oo_error_norm=float(np.linalg.norm(mo[:n,:n])),h_vv_error_norm=float(np.linalg.norm(mo[n:,n:])),predicted_h_commutator_norm=float(np.linalg.norm(h@dm@s-s@dm@h)))
    return row

def diagnostics(ctx,dm,h):
    start=time.perf_counter();row=cheap_metrics(ctx,dm,h)
    # Fresh undamped F[D0], no DIIS/history. Never substitute the guessed H here.
    probe=meanfield(ctx['mol']);f0=probe.get_hcore()+probe.get_veff(dm=dm)
    residual=f0@dm@ctx['s']-ctx['s']@dm@f0
    row.update(initial_scf_residual_norm=float(np.linalg.norm(residual)),initial_scf_residual_orthogonal_per_electron=float(np.linalg.norm(ctx['si']@residual@ctx['si'])/ctx['mol'].nelectron),initial_fock_rmse_hartree=float(np.sqrt(np.mean((f0-ctx['f']['hamiltonian_hartree'])**2))),diagnostic_seconds=time.perf_counter()-start)
    return row

def oracle_check(ctx):
    d,e,c=density_from_h(ctx['f']['hamiltonian_hartree'],ctx['s'],ctx['nocc']);row=cheap_metrics(ctx,d,ctx['f']['hamiltonian_hartree'])
    assert row['initial_density_error']<1e-7,'Converged-H to D round-trip failed'
    assert row['electron_count_error']<1e-8 and row['density_idempotency_error']<1e-8
    return row

def run_scf(ctx,dm,forces=False):
    # Separate instance from diagnostic Fock build: do not warm/cache solver with oracle data.
    mf=meanfield(ctx['mol']);hist=[];mf.callback=lambda env:hist.append(float(env['e_tot']))
    wall=time.perf_counter();energy=mf.kernel(dm0=dm);elapsed=time.perf_counter()-wall
    row=dict(converged=bool(mf.converged),cycles=len(hist),scf_seconds=elapsed,scf_energy_history=hist,consistent=False,force_checked=False)
    if mf.converged:
        d=mf.make_rdm1();h=mf.get_fock(dm=d);s=ctx['s'];ref=ctx['f']
        row.update(energy_error_hartree=abs(float(energy)-float(ref['energy_hartree'])),final_density_error=float(np.linalg.norm(ctx['sh']@(d-ref['density'])@ctx['sh'])/ctx['mol'].nelectron),commutator_max=float(np.max(np.abs(h@d@s-s@d@h))))
        row['consistent']=bool(row['energy_error_hartree']<1e-8 and row['final_density_error']<1e-7 and row['commutator_max']<1e-6)
        if forces:
            wall=time.perf_counter();f=-mf.nuc_grad_method().kernel();row['force_seconds']=time.perf_counter()-wall
            row['max_force_error_hartree_per_bohr']=float(np.max(np.abs(f-ref['forces_hartree_per_bohr'])));row['force_checked']=True;row['consistent']=row['consistent'] and row['max_force_error_hartree_per_bohr']<1e-6
    return row
