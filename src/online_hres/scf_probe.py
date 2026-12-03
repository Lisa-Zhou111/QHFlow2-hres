"""Instrumentation for gpu4pyscf SCF: per-cycle convergence records and DIIS coefficients.

RecordingCDIIS reproduces gpu4pyscf.lib.diis.DIIS.extrapolate exactly (same B-matrix solve, same summation order), so
plain CDIIS and RecordingCDIIS give bit-identical SCF runs; it only additionally records, per extrapolation:
  nd            vectors in the subspace
  coefficients  DIIS coefficients c_i (sum 1), in storage-slot order
  err_sq        diagonal of the B matrix, |e_i|^2, same order
  newest        storage slot of the newest vector
Subclasses change the coefficients by overriding choose(nd, c), which receives the CDIIS solution; whatever a
subclass puts in self._extra is added to that extrapolation's record.
Use: mf.DIIS = RecordingCDIIS (gpu4pyscf's _kernel then builds it and sets Corth/space/rollback itself).

OracleCDIIS (Stage B): replaces the CDIIS coefficients by the ones that bring the extrapolated Fock closest to a known
converged Fock F*: minimise |sum_i c_i F_i - F*|_F in the Corth (orthonormal) basis subject to sum_i c_i = 1.
It sees the answer, so it bounds what any coefficient predictor can do inside the same DIIS subspace.
Use: mf.DIIS = oracle_diis(f_ref, ...) with f_ref the converged AO Fock of the same geometry.
Pure Fock-distance coefficients can stall near convergence (no pull towards self-consistency: |g| stuck ~6e-5 on
frame 1), so the oracle can hand over to CDIIS: after max_oracle extrapolations, or (adaptive) the first time its
residual fails to drop below adaptive_ratio x its previous residual. CDIIS then chooses for the rest of the SCF.
objective='ov' (full-oracle variant): minimise instead only the occupied-virtual block of sum_i c_i F_i in the
converged orbitals, |C_occ*^T (sum c F) C_vir*|_F. That block alone decides the next density (zero <=> the next
density is the converged one), so this oracle targets convergence rather than Fock closeness.
"""
import numpy as np
import cupy as cp
from gpu4pyscf.scf.diis import CDIIS
from gpu4pyscf.lib.cupy_helper import unpack_tril


def cdiis_coefficients(h, nd):
    """Copy of the coefficient solve in gpu4pyscf.lib.diis.DIIS.extrapolate."""
    h = h[:nd + 1, :nd + 1]
    g = np.zeros(nd + 1, h.dtype)
    g[0] = 1
    w, v = np.linalg.eigh(h)
    if any(abs(w) < 1e-14):
        idx = abs(w) > 1e-14
        return (v[:, idx] / w[idx]).dot(v[:, idx].T.conj().dot(g))
    return np.linalg.solve(h, g)


class RecordingCDIIS(CDIIS):
    def __init__(self, mf=None, filename=None):
        CDIIS.__init__(self, mf, filename)
        self.records = []
        self._extra = None

    def choose(self, nd, c):
        return c

    def extrapolate(self, nd=None):
        if nd is None:
            nd = self.get_num_vec()
        if nd == 0:
            raise RuntimeError('No vector found in DIIS object.')
        self._extra = None
        c = self.choose(nd, cdiis_coefficients(self._H, nd))
        record = dict(nd=int(nd), newest=int((self._head - 1) % self.space),
                      coefficients=[float(x) for x in np.real(c[1:])],
                      err_sq=[float(np.real(self._H[i + 1, i + 1])) for i in range(nd)])
        if self._extra: record.update(self._extra)
        self.records.append(record)
        xnew = 0.
        for i, ci in enumerate(c[1:]):
            xnew += self.get_vec(i) * ci
        return xnew


def constrained_min(g):
    """argmin_c c^T g c subject to sum(c) = 1, for a symmetric PSD g. Solved in the same bordered form as CDIIS, after
    scaling g to unit largest diagonal so the eigenvalue cut-off is relative (g spans ~1e-6 to ~1e-18 over an SCF)."""
    nd = len(g); scale = float(np.max(np.diag(g)))
    h = np.zeros((nd + 1, nd + 1)); h[0, 1:] = h[1:, 0] = 1; h[1:, 1:] = g / scale
    return cdiis_coefficients(h, nd)


class OracleCDIIS(RecordingCDIIS):
    f_ref = None  # converged AO Fock (cupy, nao x nao); set by oracle_diis()
    max_oracle = None      # oracle for at most this many extrapolations (None: no limit)
    adaptive_ratio = None  # hand over when oracle residual > ratio * previous oracle residual (None: never)
    objective = 'fock'     # 'fock': full Fock distance in Corth; 'ov': occupied-virtual block in the converged orbitals
    c_occ = c_vir = None   # converged orbitals (cupy), for objective 'ov'

    def choose(self, nd, c):
        n_used = getattr(self, '_n_oracle', 0); handed = getattr(self, '_handed_over', False)
        if self.objective == 'ov':  # C_occ^T F* C_vir = 0, so F_i alone gives the residual
            a = [self.c_occ.T @ unpack_tril(self.get_vec(i)) @ self.c_vir for i in range(nd)]
        else:
            corth = self.Corth
            a = [corth.T @ (unpack_tril(self.get_vec(i)) - self.f_ref) @ corth for i in range(nd)]
        g = np.array([[float(cp.vdot(a[i], a[j]).real) for j in range(nd)] for i in range(nd)])
        g = (g + g.T) / 2
        oracle = constrained_min(g)
        res = lambda x: float(np.sqrt(max(x[1:] @ g @ x[1:], 0.)))
        r_cdiis, r_oracle = res(np.real(c)), res(oracle)
        assert np.isclose(oracle[1:].sum(), 1., atol=1e-8) and r_oracle <= r_cdiis * (1 + 1e-6) + 1e-12, (r_oracle, r_cdiis)
        prev = getattr(self, '_prev_oracle_residual', None); self._prev_oracle_residual = r_oracle
        if not handed and self.max_oracle is not None and n_used >= self.max_oracle: handed = True
        if not handed and self.adaptive_ratio is not None and prev is not None and r_oracle > self.adaptive_ratio * prev: handed = True
        self._handed_over = handed
        if not handed: self._n_oracle = n_used + 1
        self._extra = dict(used='cdiis' if handed else 'oracle', cdiis_coefficients=[float(x) for x in np.real(c[1:])], cdiis_residual=r_cdiis,
                           oracle_residual=r_oracle, newest_residual=float(np.sqrt(g[(self._head - 1) % self.space,
                                                                                    (self._head - 1) % self.space])))
        return c if handed else oracle


def oracle_diis(f_ref, max_oracle=None, adaptive_ratio=None, objective='fock', s=None, nocc=None):
    """A CDIIS class bound to one frame's converged Fock, for mf.DIIS (gpu4pyscf instantiates it itself).
    objective 'ov' also needs the AO overlap s and the number of doubly occupied orbitals nocc."""
    attrs = {'f_ref': cp.asarray(f_ref), 'max_oracle': max_oracle, 'adaptive_ratio': adaptive_ratio, 'objective': objective}
    if objective == 'ov':
        import scipy.linalg
        _, c = scipy.linalg.eigh(np.asarray(f_ref), np.asarray(s))
        attrs.update(c_occ=cp.asarray(c[:, :nocc]), c_vir=cp.asarray(c[:, nocc:]))
    else:
        assert objective == 'fock', objective
    return type('BoundOracleCDIIS', (OracleCDIIS,), attrs)


class CycleProbe:
    """SCF callback: per cycle E, |g|, |dD|, and the DIIS object of that run (for its records)."""
    def __init__(self):
        self.energies, self.grad_norms, self.ddm_norms, self.diis = [], [], [], None

    def __call__(self, env):
        self.energies.append(float(env['e_tot']))
        self.grad_norms.append(float(env['norm_gorb']))
        self.ddm_norms.append(float(env['norm_ddm']))
        self.diis = env.get('mf_diis')

    def diis_records(self):
        return list(getattr(self.diis, 'records', []) or [])
