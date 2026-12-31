"""Second-order and quasi-Newton SCF solvers for closed-shell Kohn-Sham on gpu4pyscf (experiment 47).

All solvers work on orbital rotations C -> C exp(K), K_vo = x, K_ov = -x^T (x is nvir x nocc, vir-major), in the
units of PySCF/gpu4pyscf: g = 2 F_vo and h_op from gen_g_hop_rhf. With these, dE = 2 g.x + x.h.x + O(x^3)
(checked by finite differences in experiment 47's pre-flight). Every solver:
  * starts from given orbitals C0 (same start as every other arm), one KS build per energy/gradient evaluation;
  * stops when |E_k - E_{k-1}| < conv_tol and |g_k| < conv_tol_grad (= sqrt(conv_tol)), the test PySCF's kernel uses;
  * counts its KS builds (through the caller's counted get_veff) and orbital-Hessian products (h_op calls).
Solvers:
  gdm        geometric direct minimisation (Van Voorhis & Head-Gordon 2002): L-BFGS on rotations, initial Hessian the
             orbital-gap diagonal, history parallel-transported into each new orbital frame, backtracking on energy rise
  arh        augmented Roothaan-Hall (Host et al. 2008): model Hessian = RH part 2(F_vv x - x F_oo) + a symmetric
             multi-secant response correction built from stored previous (D_i, F_i) (AO, frame-free), trust region
  newton_cg  truncated Newton: exact h_op (gpu4pyscf gen_g_hop_rhf), PCG to an Eisenstat-Walker forcing tolerance
             or k products, negative-curvature stop, backtracking on energy rise
newton_cg_inner / ah_inner: exact-H inner solvers with AURORA's operator A as preconditioner (make_precond), used
             inside AURORA's own step control by experiment 47's solve hook (priority-2 arms)
BlendDIIS:   ADIIS or EDIIS blended with CDIIS (Garza & Scuseria 2012): err > 0.1 -> ADIIS/EDIIS, err < 1e-4 -> CDIIS,
             in between c = 10 err c_A + (1 - 10 err) c_C; drop-in mf.DIIS for the gpu4pyscf kernel.
"""
import math
from dataclasses import dataclass
import numpy as np
import cupy as cp
import scipy.linalg
from pyscf.scf import diis as cpu_diis
from gpu4pyscf.lib import diis as lib_diis
from gpu4pyscf.scf import soscf as gsoscf


@dataclass
class Point:
    C: object; dm: object; F: object; fmo: object; g: object; e: float; vhf: object = None


class Problem:
    def __init__(self, mf, occ, conv_tol=1e-9, conv_tol_grad=None, max_cycle=100):
        self.mf = mf; self.mol = mf.mol
        self.h1e = cp.asarray(mf.get_hcore()); self.s = cp.asarray(mf.get_ovlp())
        self.occ = np.asarray(occ); self.occ_cp = cp.asarray(self.occ); self.no = int((self.occ > 0).sum())
        self.conv_tol = conv_tol; self.conv_tol_grad = conv_tol_grad or math.sqrt(conv_tol); self.max_cycle = max_cycle
        self.n_eval = 0; self.n_hop = 0; self.n_hop_setup = 0; self.n_reject = 0

    def evaluate(self, C):
        Co = C[:, :self.no]; dm = 2.0 * Co @ Co.T
        vhf = self.mf.get_veff(self.mol, dm); self.n_eval += 1
        e = float(self.mf.energy_tot(dm, self.h1e, vhf))
        F = self.h1e + cp.asarray(vhf); fmo = C.T @ F @ C
        return Point(C=C, dm=dm, F=F, fmo=fmo, g=2.0 * fmo[self.no:, :self.no], e=e, vhf=vhf)

    def rotate(self, C, x):
        no = self.no; nmo = C.shape[1]
        K = np.zeros((nmo, nmo)); xh = cp.asnumpy(x)
        K[no:, :no] = xh; K[:no, no:] = -xh.T
        U = scipy.linalg.expm(K)
        return C @ cp.asarray(U), U

    def transport(self, X, U):
        """vo matrix X from the old frame into the new one (C_new = C_old U): X' = Pv X Po^T, polar-orthogonalised."""
        no = self.no
        def polar(P):
            u, _s, vt = np.linalg.svd(P); return u @ vt
        Pv = cp.asarray(polar(U[no:, no:].T)); Po = cp.asarray(polar(U[:no, :no].T))
        return Pv @ X @ Po.T

    def converged(self, e_prev, pt):
        return abs(pt.e - e_prev) < self.conv_tol and float(cp.linalg.norm(pt.g)) < self.conv_tol_grad

    def h_diag(self, pt, floor=0.05):
        d = cp.diag(pt.fmo); no = self.no
        return cp.maximum(2.0 * (d[no:, None] - d[None, :no]), floor)


def _dot(a, b): return float(cp.vdot(a, b))


def backtrack(prob, pt, p, max_backtrack=4, c1=1e-4):
    """Energy-decrease acceptance with quadratic-interpolation backtracking; each trial is one KS build."""
    slope = 2.0 * _dot(pt.g, p); t = 1.0
    for k in range(max_backtrack + 1):
        C1, U = prob.rotate(pt.C, t * p); new = prob.evaluate(C1)
        dE = new.e - pt.e
        if dE <= c1 * t * slope + 1e-10 or k == max_backtrack:
            return new, U, t, k
        prob.n_reject += 1
        tn = -slope * t * t / (2.0 * (dE - slope * t)) if dE - slope * t > 0 else 0.5 * t
        t = min(max(tn, 0.1 * t), 0.5 * t)


def _cap(p, max_step):
    m = float(cp.abs(p).max())
    return p * (max_step / m) if m > max_step else p


def _record(log, it, pt, **kw):
    log.append(dict(cycle=it, e=pt.e, gnorm=float(cp.linalg.norm(pt.g)), **kw))


def exact_hop(prob, pt):
    """Exact orbital-Hessian product at point pt (gpu4pyscf gen_g_hop_rhf), counted in prob.n_hop."""
    _g, hop, hdiag = gsoscf.gen_g_hop_rhf(prob.mf, pt.C, prob.occ_cp, fock_ao=pt.F); prob.n_hop_setup += 1
    def H(v):
        prob.n_hop += 1; return cp.asarray(hop(v.ravel()), dtype=cp.float64).reshape(pt.g.shape)
    return H, cp.asarray(hdiag)


def kry1_pair(prob, pt, floor=0.05):
    """kry1 for the diagonal-B0 solvers: d1 = D^-1 g / |D^-1 g| (D = orbital-gap diagonal), one exact H d1."""
    H, _hd = exact_hop(prob, pt)
    d1 = pt.g / prob.h_diag(pt, floor); d1 = d1 / cp.linalg.norm(d1)
    return d1, H(d1)


def gdm(prob, C0, memory=8, max_step=0.2, floor=0.05, kry1=False):
    pt = prob.evaluate(C0); hist = []; log = []; conv = False
    if kry1:
        d1, hd1 = kry1_pair(prob, pt, floor); hist = [(d1, hd1, 1.0 / _dot(d1, hd1))]
    for it in range(1, prob.max_cycle + 1):
        h0 = prob.h_diag(pt, floor); g = pt.g
        q = g.copy(); alphas = []
        for s, y, rho in reversed(hist):
            a = rho * _dot(s, q); alphas.append(a); q -= a * y
        r = q / h0
        for (s, y, rho), a in zip(hist, reversed(alphas)):
            b = rho * _dot(y, r); r += (a - b) * s
        p = -r
        if _dot(g, p) >= 0:
            p = -g / h0; hist = []
        p = _cap(p, max_step)
        new, U, t, nb = backtrack(prob, pt, p)
        s_new = prob.transport(t * p, U); y_new = new.g - prob.transport(g, U)
        hist = [(prob.transport(s, U), prob.transport(y, U), rho) for s, y, rho in hist]
        sy = _dot(s_new, y_new)
        if sy > 1e-12 * float(cp.linalg.norm(s_new) * cp.linalg.norm(y_new)):
            hist.append((s_new, y_new, 1.0 / sy))
        hist = hist[-memory:]
        conv = prob.converged(pt.e, new); pt = new
        _record(log, it, pt, step=float(cp.linalg.norm(t * p)), backtracks=nb, mem=len(hist))
        if conv: break
    return pt, conv, log


def _pcg(op, b, d, tol, maxiter):
    """Preconditioned CG for op x = b; stops on negative curvature (returns flag)."""
    x = cp.zeros_like(b); r = b.copy(); z = r / d; p = z.copy(); rz = _dot(r, z); bn = float(cp.linalg.norm(b)); n = 0
    for n in range(1, maxiter + 1):
        q = op(p); pq = _dot(p, q)
        if pq <= 1e-14 * float(cp.linalg.norm(p) * cp.linalg.norm(q)):
            return x, 'negcurv', n
        al = rz / pq; x += al * p; r -= al * q
        if float(cp.linalg.norm(r)) <= tol * bn: return x, 'tol', n
        z = r / d; rz2 = _dot(r, z); p = z + (rz2 / rz) * p; rz = rz2
    return x, 'maxiter', n


def arh(prob, C0, memory=8, radius0=0.3, radius_max=1.0, floor=0.05, lindep=1e-10, fixed_tr=False, kry1=False,
        reject_tol=None, radius_min=None, extra_life=3):
    """fixed_tr=True: the trust-region fix after the first pilot (radius collapsed to ~5e-4 after rejections that were
    energy noise): reject only on an energy rise > 1e-8 (AURORA's tolerance), no ratio test when |pred| < 1e-9,
    radius floor 0.02. kry1=True: one exact pair (d1, H d1) added to the response subspace for `extra_life` steps."""
    if fixed_tr:
        reject_tol = 1e-8 if reject_tol is None else reject_tol; radius_min = 0.02 if radius_min is None else radius_min
    else:
        reject_tol = 1e-10 if reject_tol is None else reject_tol; radius_min = 0.0 if radius_min is None else radius_min
    pt = prob.evaluate(C0); store = []; log = []; conv = False; radius = radius0; it = 0
    S = prob.s; no = prob.no; extra = []
    if kry1:
        d1, hd1 = kry1_pair(prob, pt, floor)
        rh = 2.0 * (pt.fmo[no:, no:] @ d1 - d1 @ pt.fmo[:no, :no])
        extra = [(d1, hd1 - rh, 0)]  # response part only: ARH's subspace columns are G(dD) responses
    while it < prob.max_cycle:
        Cv = pt.C[:, no:]; Co = pt.C[:, :no]; Fvv = pt.fmo[no:, no:]; Foo = pt.fmo[:no, :no]
        shape = pt.g.shape
        if store or extra:
            Xm = cp.stack([(0.5 * Cv.T @ S @ (D - pt.dm) @ S @ Co).ravel() for D, F in store] + [x.ravel() for x, r, _a in extra], 1)
            Rm = cp.stack([(2.0 * Cv.T @ (F - pt.F) @ Co).ravel() for D, F in store] + [r.ravel() for x, r, _a in extra], 1)
            T = cp.asnumpy(Xm.T @ Xm); w, V = np.linalg.eigh(T); keep = w > lindep * max(w.max(), 1e-300)
            Tinv = cp.asarray((V[:, keep] / w[keep]) @ V[:, keep].T)
            M = cp.asnumpy(Xm.T @ Rm); Ms = cp.asarray(0.5 * (M + M.T))
        def model(x):
            X = x.reshape(shape); y = (2.0 * (Fvv @ X - X @ Foo)).ravel()
            if store or extra:
                c = Tinv @ (Xm.T @ x)
                y = y + Rm @ c + Xm @ (Tinv @ (Rm.T @ x)) - Xm @ (Tinv @ (Ms @ c))
            return y
        hd = prob.h_diag(pt, floor).ravel(); g = pt.g.ravel(); gn = float(cp.linalg.norm(g))
        def solve(mu):
            return _pcg(lambda v: model(v) + mu * v, -g, hd + mu, tol=min(0.1, gn) , maxiter=200)
        mu = 0.0; x, flag, _n = solve(mu)
        if flag == 'negcurv' or float(cp.linalg.norm(x)) > radius:
            lo, hi = 0.0, 0.1
            while True:
                x, flag, _n = solve(hi)
                if flag != 'negcurv' and float(cp.linalg.norm(x)) <= radius: break
                lo, hi = hi, hi * 4.0
            for _ in range(10):
                mid = 0.5 * (lo + hi); xm, fm, _n = solve(mid)
                if fm != 'negcurv' and float(cp.linalg.norm(xm)) <= radius: hi, x = mid, xm
                else: lo = mid
            mu = hi
        pred = 2.0 * _dot(g, x) + _dot(x, model(x))
        C1, U = prob.rotate(pt.C, x.reshape(shape)); new = prob.evaluate(C1)
        actual = new.e - pt.e; xn = float(cp.linalg.norm(x))
        store.append((new.dm, new.F)) if actual > reject_tol else None
        if actual > reject_tol and abs(pred) > 1e-10:  # reject: shrink the trust region, keep the point as information
            prob.n_reject += 1; radius = max(0.5 * min(radius, xn), radius_min); store = store[-memory:]
            if prob.n_reject > 20: break
            continue
        it += 1
        tiny = fixed_tr and abs(pred) < 1e-9
        rho = actual / pred if abs(pred) > 1e-12 and not tiny else 1.0
        if rho < 0.25: radius = max(0.5 * min(radius, xn), radius_min)
        elif rho > 0.75 and xn > 0.8 * radius: radius = min(2.0 * radius, radius_max)
        store.append((pt.dm, pt.F)); store = store[-memory:]
        if extra:
            extra = [(prob.transport(xe, U), prob.transport(re, U), age + 1) for xe, re, age in extra if age + 1 < extra_life]
        conv = prob.converged(pt.e, new); pt = new
        _record(log, it, pt, step=xn, mu=mu, rho=rho, radius=radius, sub=len(store))
        if conv: break
    return pt, conv, log


def newton_cg(prob, C0, kmax=4, eta_max=0.5, max_step=0.2, floor=0.05):
    pt = prob.evaluate(C0); log = []; conv = False
    for it in range(1, prob.max_cycle + 1):
        g_chk, hop, hdiag = gsoscf.gen_g_hop_rhf(prob.mf, pt.C, prob.occ_cp, fock_ao=pt.F); prob.n_hop_setup += 1
        def H(v):
            prob.n_hop += 1; return cp.asarray(hop(v), dtype=cp.float64).ravel()
        g = pt.g.ravel(); gn = float(cp.linalg.norm(g)); eta = min(eta_max, math.sqrt(gn))
        x, flag, n = _pcg(H, -g, cp.maximum(cp.asarray(hdiag).ravel(), floor), tol=eta, maxiter=kmax)
        if n == 1 and flag == 'negcurv' or _dot(g, x) >= 0:
            x = -g / cp.maximum(cp.asarray(hdiag).ravel(), floor)
        p = _cap(x.reshape(pt.g.shape), max_step)
        new, U, t, nb = backtrack(prob, pt, p)
        conv = prob.converged(pt.e, new); pt = new
        _record(log, it, pt, step=float(cp.linalg.norm(t * p)), cg=n, cg_stop=flag, backtracks=nb,
                gcheck=float(cp.linalg.norm(cp.asarray(g_chk).ravel() - g)))
        if conv: break
    return pt, conv, log


def make_precond(A, d, kind='A', tol=1e-3, maxiter=30, shift=0.0):
    """Preconditioner M^-1 r. kind='A': approximate (A + shift)^-1 r by an inner diagonal-preconditioned CG on AURORA's
    auxiliary operator A (cheap, ~1.6 ms per A application); falls back to the diagonal if A + shift shows negative
    curvature on that vector. kind='diag': (d + shift)^-1 r."""
    def apply(r, shift=shift):
        dd = cp.maximum(d + shift, 1e-3)
        if kind == 'diag':
            return r / dd
        z, flag, _n = _pcg(lambda v: A(v) + shift * v, r, dd, tol=tol, maxiter=maxiter)
        return r / dd if flag == 'negcurv' else z
    return apply


def newton_cg_inner(g, H, M, kmax, eta=1e-2):
    """Truncated flexible PCG for H x = -g (exact H, preconditioner M), at most kmax exact products. Returns
    (x, info, pairs) with pairs the (p_i, H p_i) conjugate directions (exact curvature pairs)."""
    x = cp.zeros_like(g); r = -g; z = M(r); p = z.copy(); rz = _dot(r, z); gn = float(cp.linalg.norm(g))
    pairs = []; stop = 'maxiter'; n = 0
    for n in range(1, kmax + 1):
        q = H(p); pq = _dot(p, q); pairs.append((p.copy(), q))
        if pq <= 1e-14 * float(cp.linalg.norm(p) * cp.linalg.norm(q)):
            stop = 'negcurv'
            if n == 1: x = p * (_dot(r, p) / max(abs(pq), 1e-12)) if pq > 0 else z
            break
        al = rz / pq; x = x + al * p; r_old = r; r = r - al * q
        if float(cp.linalg.norm(r)) <= eta * gn: stop = 'tol'; break
        if n == kmax: break
        z_new = M(r); beta = _dot(z_new, r - r_old) / rz  # flexible (Polak-Ribiere) beta: M is an inexact inner solve
        rz = _dot(r, z_new); p = z_new + beta * p
    return x, dict(iterations=n, stop=stop, relres=float(cp.linalg.norm(r)) / max(gn, 1e-300)), pairs


def ah_inner(g, H, M, kmax):
    """Augmented-Hessian step: lowest eigenpair of [[0, g^T], [g, H]] by Davidson with preconditioner (M - lambda)^-1
    (M built by make_precond; called with shift=-lambda), at most kmax exact products. Step x = V a / a0."""
    gn = float(cp.linalg.norm(g)); V = []; HV = []
    t = M(-g, 0.0); lam = 0.0; x = cp.zeros_like(g); stop = 'maxiter'; n = 0; res = gn
    for n in range(1, kmax + 1):
        for v in V: t = t - _dot(v, t) * v
        for v in V: t = t - _dot(v, t) * v
        tn = float(cp.linalg.norm(t))
        if tn < 1e-10: stop = 'subspace'; n -= 1; break
        t = t / tn; V.append(t); HV.append(H(t))
        m = len(V); Mt = np.zeros((m + 1, m + 1))
        Vg = np.array([_dot(v, g) for v in V]); VHV = np.array([[_dot(V[i], HV[j]) for j in range(m)] for i in range(m)])
        Mt[0, 1:] = Mt[1:, 0] = Vg; Mt[1:, 1:] = 0.5 * (VHV + VHV.T)
        w, U = np.linalg.eigh(Mt); lam = float(w[0]); a = U[:, 0]
        if abs(a[0]) < 1e-8: stop = 'a0~0'; break
        a = a[1:] / a[0]
        x = sum(float(ai) * v for ai, v in zip(a, V)); Hx = sum(float(ai) * hv for ai, hv in zip(a, HV))
        r = Hx + g - lam * x; res = float(cp.linalg.norm(r)) / max(gn, 1e-300)
        if res < 1e-2: stop = 'tol'; break
        if n == kmax: break
        t = M(-r, -lam)
    return x, dict(iterations=n, stop=stop, relres=res, lam=lam), list(zip(V, HV))


class BlendDIIS(lib_diis.DIIS):
    """ADIIS or EDIIS blended with CDIIS (Garza & Scuseria, JCP 137, 054110 (2012)); gpu4pyscf mf.DIIS drop-in.
    Needs `vhf_cache` (dict with key 'v': the last get_veff result, carrying ecoul/exc) for EDIIS energies."""
    kind = 'adiis'; vhf_cache = None

    def __init__(self, mf=None, filename=None):
        lib_diis.DIIS.__init__(self, mf, filename)
        self.mf = mf; self.space = 8; self.rollback = False; self.Corth = None
        self.ds = []; self.fs = []; self.errs = []; self.es = []; self.trace = []

    def update(self, s, d, f, *args, **kwargs):
        X = cp.asarray(self.Corth); fds = f @ d @ s
        err = X.T @ (fds - fds.T) @ X
        e_i = None
        if self.kind == 'ediis':
            e_i = float(self.mf.energy_elec(d, self.mf.get_hcore(), self.vhf_cache['v'])[0])
        self.ds.append(cp.asarray(d).copy()); self.fs.append(cp.asarray(f).copy()); self.errs.append(err.ravel()); self.es.append(e_i)
        if len(self.ds) > self.space:
            self.ds.pop(0); self.fs.pop(0); self.errs.pop(0); self.es.pop(0)
        n = len(self.ds)
        E = cp.stack(self.errs); B = cp.asnumpy(E @ E.T)
        A = np.zeros((n + 1, n + 1)); A[:n, :n] = B; A[n, :n] = A[:n, n] = -1.0
        rhs = np.zeros(n + 1); rhs[n] = -1.0
        try: cC = np.linalg.solve(A, rhs)[:n]
        except np.linalg.LinAlgError: cC = np.linalg.lstsq(A, rhs, rcond=None)[0][:n]
        emax = float(cp.abs(err).max())
        if emax < 1e-4 or n == 1:
            c = cC; w = 0.0
        else:
            dsn = np.stack([cp.asnumpy(x) for x in self.ds]); fsn = np.stack([cp.asnumpy(x) for x in self.fs])
            if self.kind == 'ediis':
                _fun, cA = cpu_diis.ediis_minimize(np.asarray(self.es), dsn, fsn)
            else:
                _fun, cA = cpu_diis.adiis_minimize(dsn, fsn, n - 1)
            w = 1.0 if emax > 0.1 else 10.0 * emax
            c = w * cA + (1.0 - w) * cC
        self.trace.append(dict(n=n, emax=emax, w_A=w))
        return sum(float(ci) * fi for ci, fi in zip(c, self.fs))


def make_blend_diis(kind, vhf_cache):
    return type(f'Blend{kind.upper()}', (BlendDIIS,), dict(kind=kind, vhf_cache=vhf_cache))
