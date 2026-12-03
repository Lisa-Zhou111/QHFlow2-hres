"""Restarted (R-CDIIS) and adaptive-depth (AD-CDIIS) commutator DIIS of Chupin, Dupuy, Legendre and Sere,
"Convergence analysis of adaptive DIIS algorithms with application to electronic ground state calculations"
(ESAIM: M2AN 55 (2021) 2785; reference code https://plmlab.math.cnrs.fr/mchupin/restarted-and-adaptive-cdiis, diis.py).

Depth rules (paper Algorithms 2-4, as in the reference code):
  FD  fixed depth: keep the last `max_store` iterates.
  R   restart: s = r_new - r_oldest; if tau*|s| > |(I - P)s|, P the projector on span{r_i - r_oldest} of the stored
      iterates, discard all but the newest iterate (the next step is then a plain Roothaan step); depth otherwise grows.
  AD  adaptive depth: after adding r_new, drop the oldest stored iterates while |r_new| < delta*|r_oldest| (contiguous
      from the oldest, the reference code's default slidehole=False); depth otherwise grows.
Coefficients: the unconstrained least-squares forms of the paper (differences to the oldest residual for R, successive
differences for FD and AD), solved by a reduced QR factorisation (the reference code's 'economic' QR mode), then
mapped to coefficients c with sum(c) = 1. Residual r = F D S - S D F in the AO basis (reference code `commutator`),
or optionally the same commutator in the orthonormal Corth basis gpu4pyscf's CDIIS uses (used to validate FD against
stock gpu4pyscf CDIIS).

Two ways of using the coefficients (paper section 3.1):
  version A  (PySCF/gpu4pyscf CDIIS): extrapolate the KS matrices, F~ = sum c_i F(D_i); one KS build per cycle.
             -> `paper_diis(...)`, a drop-in for mf.DIIS inside gpu4pyscf's own SCF kernel and convergence test.
  version P  (the paper's experiments): extrapolate the densities, D~ = sum c_i D_i, build F(D~), diagonalise;
             two KS builds per cycle once extrapolating. -> `scf_version_p(...)`, its own loop, with exactly
             gpu4pyscf's convergence test (|dE| < conv_tol and |g| < conv_tol_grad, same E and |g| definitions).
Deviations from the reference code, deliberate: the R-mode QR is recomputed after a restart (the reference code sets a
misspelled flag `restart` instead of `Restart`, so in its 'full' QR mode the factorisation is not reset); the
convergence test is PySCF's (the reference code tests |r| < tol, and its while condition takes the norm of the last
row of r, `r[-1]`); a step that only reuses the newest density does not rebuild its KS matrix (the reference code
rebuilds it, which changes no number, only the build count).
"""
import cupy as cp
import numpy as np
from cupyx.scipy.linalg import solve_triangular
from gpu4pyscf.scf.diis import CDIIS


class DepthController:
    """Stored (residual, payload) pairs with the paper's depth rule. push() returns (coefficients, payloads)."""

    def __init__(self, mode, param=None, max_store=8):
        assert mode in ('FD', 'R', 'AD'), mode
        self.mode, self.param, self.max_store = mode, param, max_store
        self.r, self.x = [], []
        self.records = []

    def push(self, r, x):
        rec = dict(restart=False, dropped=0, rnorm=float(cp.linalg.norm(r)))
        if not self.r:
            self.r, self.x = [r], [x]
            return self._finish(rec, np.ones(1))
        if self.mode == 'R':
            m = len(self.r) - 1
            s = r - self.r[0]
            if m > 0:
                q, _ = cp.linalg.qr(cp.stack([ri - self.r[0] for ri in self.r[1:]], axis=1), mode='reduced')
                perp = float(cp.linalg.norm(s - q @ (q.T @ s)))
                rec['projection_ratio'] = perp / max(float(cp.linalg.norm(s)), 1e-300)
                if self.param * float(cp.linalg.norm(s)) > perp:
                    rec['restart'] = True
                    self.r, self.x = [r], [x]
                    return self._finish(rec, np.ones(1))
            self.r.append(r); self.x.append(x)
        elif self.mode == 'AD':
            self.r.append(r); self.x.append(x)
            k, nr = 0, rec['rnorm']
            while k < len(self.r) - 1 and nr < self.param * float(cp.linalg.norm(self.r[k])):
                k += 1
            rec['dropped'] = k
            self.r, self.x = self.r[k:], self.x[k:]
        else:  # FD
            self.r.append(r); self.x.append(x)
            if len(self.r) > self.max_store:
                rec['dropped'] = len(self.r) - self.max_store
                self.r, self.x = self.r[-self.max_store:], self.x[-self.max_store:]
        m = len(self.r) - 1
        if m == 0:
            return self._finish(rec, np.ones(1))
        if self.mode == 'R':  # min |r_0 + sum_i g_i (r_i - r_0)|; c_0 = 1 - sum g, c_i = g_i
            q, rr = cp.linalg.qr(cp.stack([ri - self.r[0] for ri in self.r[1:]], axis=1), mode='reduced')
            g = cp.asnumpy(solve_triangular(rr, -(q.T @ self.r[0]), lower=False))
            c = np.concatenate([[1. - g.sum()], g])
        else:  # min |r_m + sum_i g_i (r_i - r_{i-1})|; c_0 = -g_1, c_i = g_i - g_{i+1}, c_m = 1 - sum
            q, rr = cp.linalg.qr(cp.stack([self.r[i] - self.r[i - 1] for i in range(1, m + 1)], axis=1), mode='reduced')
            g = cp.asnumpy(solve_triangular(rr, -(q.T @ self.r[-1]), lower=False))
            c = np.empty(m + 1); c[0] = -g[0]; c[1:m] = g[:-1] - g[1:]; c[m] = 1. - c[:m].sum()
        return self._finish(rec, c)

    def _finish(self, rec, c):
        rec.update(mk=len(self.r) - 1, coefficients=[float(v) for v in c])
        self.records.append(rec)
        return c, self.x


def commutator_residual(f, d, s, corth=None):
    """F D S - S D F, flattened; in the Corth basis if given (gpu4pyscf CDIIS's error, up to sign and packing)."""
    e = f @ d @ s
    e = e - e.T
    if corth is not None:
        e = corth.T @ e @ corth
    return e.ravel()


class PaperCDIIS(CDIIS):
    """Version A: drop-in for gpu4pyscf CDIIS. gpu4pyscf calls update(s, d, f) once per cycle >= diis_start_cycle with
    the KS matrix f of the current density d and uses the returned matrix in its place."""
    mode, param, max_store, basis = 'FD', None, 8, 'ao'

    def __init__(self, mf=None, filename=None):
        CDIIS.__init__(self, mf, filename)
        self.controller = DepthController(self.mode, self.param, self.max_store)

    @property
    def records(self):
        return self.controller.records

    def update(self, s, d, f, *args, **kwargs):
        r = commutator_residual(f, d, s, self.Corth if self.basis == 'orth' else None)
        c, fs = self.controller.push(r, f)
        if len(fs) == 1:
            return f
        return sum(ci * fi for ci, fi in zip(c, fs))


def paper_diis(mode, param=None, max_store=8, basis='ao'):
    return type(f'PaperCDIIS_{mode}', (PaperCDIIS,), dict(mode=mode, param=param, max_store=max_store, basis=basis))


def scf_version_p(mf, dm0, mode, param=None, max_store=8, callback=None):
    """Version P SCF on a gpu4pyscf RKS object, from the density dm0. Same stopping test as gpu4pyscf's _kernel.
    Leaves mf with mo_coeff, mo_occ, mo_energy, e_tot, converged set (for the nuclear gradient).
    Returns dict(converged, cycles, ks_builds, energies, grad_norms, records)."""
    mol = mf.mol
    conv_tol = mf.conv_tol
    conv_tol_grad = mf.conv_tol_grad if mf.conv_tol_grad is not None else conv_tol**.5
    h1e = cp.asarray(mf.get_hcore()); s1e = cp.asarray(mf.get_ovlp())
    ctrl = DepthController(mode, param, max_store)
    dm = cp.asarray(dm0)
    vhf = mf.get_veff(mol, dm); builds = 1
    e_tot = mf.energy_tot(dm, h1e, vhf)
    fock = h1e + vhf
    energies, grads = [], []
    converged = False
    for cycle in range(mf.max_cycle):
        last_e = e_tot
        mo_energy, mo_coeff = mf.eig(fock, s1e)          # fock is F(D~) (or F(D_k) when not extrapolating)
        mo_occ = mf.get_occ(mo_energy, mo_coeff)
        dm = cp.asarray(mf.make_rdm1(mo_coeff, mo_occ))
        vhf = mf.get_veff(mol, dm); builds += 1
        f_new = h1e + vhf
        e_tot = mf.energy_tot(dm, h1e, vhf)
        g = float(cp.linalg.norm(mf.get_grad(mo_coeff, mo_occ, f_new)))
        energies.append(float(e_tot)); grads.append(g)
        if callable(callback):
            callback(dict(cycle=cycle, e_tot=e_tot, norm_gorb=g))
        if abs(e_tot - last_e) < conv_tol and g < conv_tol_grad:
            converged = True
            break
        c, ds = ctrl.push(commutator_residual(f_new, dm, s1e), dm)
        if len(ds) == 1:
            fock = f_new
        else:
            dmt = sum(ci * di for ci, di in zip(c, ds))
            fock = h1e + mf.get_veff(mol, dmt); builds += 1
    mf.mo_energy, mf.mo_coeff, mf.mo_occ, mf.e_tot, mf.converged = mo_energy, mo_coeff, mo_occ, e_tot, converged
    return dict(converged=converged, cycles=len(energies), ks_builds=builds, energies=energies, grad_norms=grads,
                records=ctrl.records)
