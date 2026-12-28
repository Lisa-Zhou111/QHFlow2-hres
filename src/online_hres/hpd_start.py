"""H_pd: a starting Hamiltonian for the next MD frame, from converged past frames only, without a Fock build.
Standalone: one file, numpy only, nothing else of this repository. It can be copied as it is.

2026-12-24 (Mandy): the pd bases of scripts/preprocess/build_dhelec_free_bases.py as one function for an online run,
written for Lisa's aspirin replay (branch from_scratch_hres), where every past frame is converged. It returns the same
matrices as that builder (tests/dh_elec/test_hpd_start.py). Findings log, 2026-12-24.

S is the overlap at the new geometry; H_j, D_j, S_j are the past frames, newest first, and c_j their coefficients:
    D~   = purify(sum_j c_j D_j ; S)                 the predicted density (McWeeny)
    h    = sum_j c_j S_j^-1/2 H_j S_j^-1/2           H extrapolated, each frame in its own Löwdin basis
    p    = S^1/2 (D~ / 2) S^1/2,   q = 1 - p
    H_pd = S^1/2 (p h p + q h q) S^1/2
H_pd has no block between D~'s occupied and virtual spaces, so diagonalising it gives D~ back (checked on every call).

Use in Lisa's run.py (the network runs, experiments 22-34), in place of `hbase = np.sum(terms, axis=0)`. Two places need
it: solve() and, from experiment 23 on, the loop that rebuilds the training buffer after a resume.

    past = [np.load(base / f'frame_{step - j:03d}.npz') for j in range(1, min(5, step) + 1)]     # newest first
    hbase, info = hpd_start(s, [f['hamiltonian_hartree'] for f in past], [f['density'] for f in past],
                            [f['overlap'] for f in past], coeffs='poly4')

coeffs='online' reads seven past frames, so the run has to keep seven (it keeps five now).

Measured without a network: 13 frames of rMD17 aspirin, 1 fs apart, B3LYP/6-31G*, conv_tol 1e-9 (density fitting, grid
level 1). SCF cycles from poly4 of H 7.77, from 'poly4' 6.69, from 'online' 6.08, from the converged solution itself 4.
One call takes 60-75 ms at nao 198 on one thread.

Network inputs. The network has to see the geometries the base was built from.
  - 'poly4', 'fit5': the coefficients are constants, and the five backward differences of experiment 30 are enough.
  - 'online': the coefficients change every frame, so the network also needs R_base = sum_j c_j R_j with
    c = info['coeffs'] (experiment 27's input, there with poly4's constants).
"""
from math import comb

import numpy as np

# Fitted once on 60 QH9 training trajectories, 1.209 fs apart (= qh9_fock.FITTED_COEFFS["fit5"]). Newest first, sum 1.
FIT5 = (3.9807614418660147, -6.77659360377497, 6.187222511531982, -3.014113552553421, 0.6227232029303936)
FRAMES_NEEDED = {"poly4": 5, "fit5": 5, "online": 7}


def polynomial(n):
    """Coefficients, newest first, of the polynomial through n frames taken one step ahead. n = 5: 5, -10, 10, -5, 1."""
    return np.array([(-1) ** j * comb(n, j + 1) for j in range(n)], dtype=float)


def online_coefficients(D_past, S_past, n_frames=5, n_problems=2, ridge=1e-8):
    """Coefficients (newest first, sum 1) fitted on this trajectory's own past: the least-squares best ones for its
    n_problems newest frames, each predicted from the n_frames frames before it. Reads n_frames + n_problems frames.

    Minimises sum_t |S_t^1/2 (sum_j c_j D_{t-1-j} - D_t) S_t^1/2|_F^2 + ridge * tr(G) / n_frames * |c|^2 with
    sum_j c_j = 1, where G_ij = sum_t tr(S_t A_i S_t A_j) and A_j = D_{t-1-j} - D_t.
    """
    if len(D_past) < n_frames + n_problems or len(S_past) < n_problems:
        raise ValueError(f"{n_frames} coefficients from {n_problems} solved frames need {n_frames + n_problems} past "
                         f"frames, got {len(D_past)}")
    G = np.zeros((n_frames, n_frames))
    for t in range(n_problems):
        X = [S_past[t] @ (D_past[t + 1 + j] - D_past[t]) for j in range(n_frames)]
        G += np.array([[np.sum(x * y.T) for y in X] for x in X])
    x = np.linalg.solve(G + ridge * np.trace(G) / n_frames * np.eye(n_frames), np.ones(n_frames))
    return x / x.sum()


def hpd_start(S, H_past, D_past, S_past, coeffs="poly4"):
    """The start for the frame whose overlap is S. Returns (H_pd, info).

    H_past, D_past, S_past: Kohn-Sham matrices (Hartree), total densities (PySCF's make_rdm1, tr(D S) = electrons)
        and overlaps of the converged past frames, NEWEST FIRST. Closed shell. Any AO order, the same one everywhere.
    coeffs: 'poly4'   5, -10, 10, -5, 1                       five past frames
            'fit5'    FIT5                                    five past frames
            'online'  online_coefficients(D_past, S_past)     seven past frames
            or the coefficients themselves, newest first, sum 1.
        A name with too few past frames falls back to the polynomial through the frames there are (at most five), as
        Lisa's run does at its start.
    info: coeffs (those used), source ('poly4', 'fit5', 'online', 'given', or 'poly0'..'poly4' for a fallback),
        fallback (bool), density (D~, the dm0 of a run without a network), n_occ, gap (H_pd's HOMO-LUMO gap, Hartree).
    Raises ValueError when the past frames are not what is described above, or when H_pd would not give D~ back.
    """
    S = np.asarray(S, dtype=float)
    H_past, D_past, S_past = [[np.asarray(m, dtype=float) for m in x] for x in (H_past, D_past, S_past)]
    n_past = len(D_past)
    if n_past == 0 or len(H_past) != n_past or len(S_past) != n_past:
        raise ValueError(f"need equally many past H, D and S, at least one: {len(H_past)}, {n_past}, {len(S_past)}")
    if any(m.shape != S.shape for x in (H_past, D_past, S_past) for m in x):
        raise ValueError(f"every past matrix must have the new overlap's shape {S.shape}")

    named, fallback = isinstance(coeffs, str), False
    if named and coeffs not in FRAMES_NEEDED:
        raise ValueError(f"coeffs {coeffs!r}: use one of {sorted(FRAMES_NEEDED)} or a sequence")
    if named:
        source, n_read = coeffs, FRAMES_NEEDED[coeffs]
        if n_past < n_read:
            n_read, fallback = min(n_past, 5), True
            source = f"poly{n_read - 1}"
    else:
        source, n_read = "given", len(coeffs)
        if n_read > n_past or abs(sum(coeffs) - 1) > 1e-8:
            raise ValueError(f"{n_read} coefficients with sum {sum(coeffs)}: need sum 1 and at most {n_past} of them")
    n_occ = int(round(np.sum(D_past[0] * S_past[0]) / 2))
    for k in range(n_read):
        _check_past_frame(k, H_past[k], D_past[k], S_past[k], n_occ)
    if source == "online":
        c = online_coefficients(D_past, S_past)
    elif source == "fit5":
        c = np.array(FIT5)
    else:
        c = polynomial(n_read) if named else np.array(coeffs, dtype=float)

    D = _purify(_combine(c, D_past), S)
    sh, _ = _roots(S)
    h = _combine(c, [si @ H @ si for H, si in ((H_past[j], _roots(S_past[j])[1]) for j in range(len(c)))])
    p = sh @ (0.5 * D) @ sh
    p = 0.5 * (p + p.T)
    q = np.eye(len(p)) - p
    Ho = p @ h @ p + q @ h @ q
    H_pd = sh @ Ho @ sh

    e, u = np.linalg.eigh(0.5 * (Ho + Ho.T))
    if not np.sum((u[:, :n_occ] @ u[:, :n_occ].T - p) ** 2) < 1e-10 * n_occ:   # a changed electron count fails too
        raise ValueError("diagonalising H_pd does not give the purified density back: an occupied level lies above a "
                         "virtual one, or purification changed the electron count")
    return 0.5 * (H_pd + H_pd.T), dict(coeffs=c, source=source, fallback=fallback, density=D, n_occ=n_occ,
                                       gap=float(e[n_occ] - e[n_occ - 1]))


def _combine(c, matrices):
    out = np.zeros_like(matrices[0])
    for a, m in zip(c, matrices):
        out += a * m
    return out


def _roots(S):
    w, v = np.linalg.eigh(S)
    return (v * np.sqrt(w)) @ v.T, (v / np.sqrt(w)) @ v.T


def _purify(D, S, n_iter=20, tol=1e-10):
    """McWeeny purification of a closed-shell density (occupations 2): P = D / 2, P <- 3 PSP - 2 PSPSP; returns 2 P."""
    P = 0.5 * D
    for _ in range(n_iter):
        PS = P @ S
        P_new = 3.0 * (PS @ P) - 2.0 * (PS @ PS @ P)
        done = np.abs(P_new - P).max() < tol
        P = P_new
        if done:
            return 2.0 * P
    raise ValueError(f"the extrapolated density does not purify in {n_iter} steps: are the past frames consecutive, "
                     "evenly spaced and newest first?")


def _check_past_frame(k, H, D, S, n_occ):
    """Mix-ups that would otherwise pass silently. A wrong H does not even show in the density error: D~ ignores H."""
    X = D @ S
    if not (abs(np.trace(X) - 2 * n_occ) < 1e-6 and np.abs(0.5 * X @ D - D).max() < 1e-6):
        raise ValueError(f"past frame {k}: D is not a closed-shell density of {2 * n_occ} electrons in its overlap S "
                         "(D / 2 passed for D, or D and S from different frames?)")
    HDS = H @ X
    if not np.abs(HDS - HDS.T).max() < 1e-2:
        raise ValueError(f"past frame {k}: H and D do not commute (H and D from different frames, or not converged?)")
