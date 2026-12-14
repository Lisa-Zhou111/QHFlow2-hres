"""Learned DIIS (Stage C): a small network adds a correction to the CDIIS coefficients, trained online.

Base solver: fixed-depth CDIIS with the paper's AO-basis commutator residual (online_hres.adaptive_cdiis.DepthController,
mode FD, 8 stored iterates), i.e. experiment 35's best classical setting, which extrapolates KS matrices (one KS build
per cycle). At every extrapolation with m >= 1 stored differences:
    c = c_CDIIS + dc(x),   sum(dc) = 0,
where x are rotation-invariant features of the stored subspace and dc comes from CoefficientModel (last layer
zero-initialised, so an untrained model is exactly the base CDIIS). Scaling (v2, after the v1 pre-flight showed the
training loss rising from 0 to 0.32 in 20 Adam steps): slot i's correction is 0.1 * out_i * |r_new| / |r_i|, so the old,
large-error iterates (|r| up to ~1e4 x the newest) can only be nudged; the newest slot takes -sum of the others, so
sum(c) = 1 without shifting the old slots. Training reverts a 20-step update that raises the buffer loss and halves
the learning rate.

Features x (8 slots, right-aligned: slot 7 is the newest iterate; unused slots masked):
  slog(<r_i, r_j> / |r_new|^2)                residual Gram matrix (AO commutator F D S - S D F)
  slog(<A_i, A_j> / |r_new|^2), A_i = C^T (F_i - F_new) C   KS-matrix-difference Gram matrix in the Corth basis
  c_CDIIS, slot mask, log10|r_new|, cycle/10, m/8
with slog(x) = sign(x) log10(1 + |x|).

Training target (oracle objective, experiment 32): for a target KS matrix F* of the frame,
  G*_ij = <C^T (F_i - F*) C, C^T (F_j - F*) C>;   loss = log(c^T G* c / c_CDIIS^T G* c_CDIIS).
The loss is 0 for the untrained model; the oracle coefficients (argmin c^T G* c, sum c = 1) give its minimum.
F* is either the frame's KS matrix after continuing its converged SCF to tight thresholds (target 'tight') or the KS
matrix of the default-threshold solution itself (target 'loose').

Test-time safety: if a learned step makes |r| grow by more than 1.5x, the next step uses c_CDIIS; after 2 such fallbacks,
or from extrapolation 12 on, the frame continues with plain CDIIS. Every fallback is recorded.
"""
import copy
from collections import deque
import numpy as np
import cupy as cp
import torch
from torch import nn
from online_hres.adaptive_cdiis import DepthController, commutator_residual, PaperCDIIS
from online_hres.scf_probe import constrained_min

SLOTS = 8
N_FEATURES = 2 * SLOTS * SLOTS + 2 * SLOTS + 3


def slog(x):
    return np.sign(x) * np.log10(1. + np.abs(x))


def subspace_features(rs, fos, c_cdiis, cycle):
    """rs: stored residuals (cupy, flattened), fos: stored KS matrices in the Corth basis (cupy), oldest first."""
    n = len(rs)
    R = cp.stack(rs); gr = R @ R.T; nr = float(gr[-1, -1])
    A = cp.stack([(fo - fos[-1]).ravel() for fo in fos]); gk = A @ A.T
    gr = cp.asnumpy(gr) / nr; gk = cp.asnumpy(gk) / nr
    pr = np.zeros((SLOTS, SLOTS)); pk = np.zeros((SLOTS, SLOTS)); pc = np.zeros(SLOTS); mask = np.zeros(SLOTS); sc = np.zeros(SLOTS)
    o = SLOTS - n
    pr[o:, o:] = slog(gr); pk[o:, o:] = slog(gk); pc[o:] = c_cdiis; mask[o:] = 1.
    sc[o:] = 1. / np.sqrt(np.maximum(np.diag(gr), 1e-300))  # |r_new| / |r_i|
    x = np.concatenate([pr.ravel(), pk.ravel(), pc, mask, [0.5 * np.log10(nr), cycle / 10., n / SLOTS]])
    return x, pc, mask, sc


class CoefficientModel(nn.Module):
    def __init__(self, hidden=128):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(N_FEATURES, hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU(),
                                 nn.Linear(hidden, SLOTS))
        nn.init.zeros_(self.net[-1].weight); nn.init.zeros_(self.net[-1].bias)

    def forward(self, x, c_cdiis, mask, sc):
        d = 0.1 * self.net(x) * mask * sc
        d = torch.cat([d[..., :-1], -d[..., :-1].sum(-1, keepdim=True)], dim=-1)  # newest slot keeps sum(c) = 1
        return c_cdiis + d


class LearnedCDIIS(PaperCDIIS):
    """Drop-in mf.DIIS for gpu4pyscf's SCF kernel (use learner.diis_class()). Stores, per extrapolation, light records
    (JSON) and heavy training records (features, references to the stored Corth-basis KS matrices, c_CDIIS)."""
    mode, param, max_store, basis = 'FD', None, 8, 'ao'
    learner = None
    fallback_ratio, max_fallbacks, last_learned_extrapolation = 1.5, 2, 11

    def __init__(self, mf=None, filename=None):
        PaperCDIIS.__init__(self, mf, filename)
        self.train_records = []
        self.calls = 0; self.fallbacks = 0; self.prev_rnorm = None; self.prev_learned = False

    def update(self, s, d, f, *args, **kwargs):
        r = commutator_residual(f, d, s)
        fo = self.Corth.T @ f @ self.Corth
        c_cd, xs = self.controller.push(r, (f, fo))
        rec = self.controller.records[-1]
        cycle = self.calls; self.calls += 1
        rnorm = rec['rnorm']
        if self.prev_learned and self.prev_rnorm is not None and rnorm > self.fallback_ratio * self.prev_rnorm:
            self.fallbacks += 1; fallback = True
        else:
            fallback = False
        self.prev_rnorm = rnorm
        rec.update(fallback=fallback, learned=False)
        if len(xs) == 1:
            self.prev_learned = False
            return f
        fos = [x[1] for x in xs]
        x, pc, mask, sc = subspace_features(self.controller.r, fos, c_cd, cycle)
        use_model = (not fallback) and self.fallbacks < self.max_fallbacks and cycle <= self.last_learned_extrapolation
        if use_model:
            with torch.no_grad():
                c_pad = self.learner.model(torch.tensor(x)[None], torch.tensor(pc)[None], torch.tensor(mask)[None], torch.tensor(sc)[None])[0].numpy()
            c = c_pad[SLOTS - len(xs):]
        else:
            c = c_cd
        rec.update(learned=bool(use_model), coefficients_used=[float(v) for v in c])
        self.train_records.append(dict(x=x, pc=pc, mask=mask, sc=sc, fos=fos, cycle=cycle,
                                       checksum=float(sum(float(cp.sum(fo)) for fo in fos))))
        self.prev_learned = use_model
        return sum(ci * xi[0] for ci, xi in zip(c, xs))


class Learner:
    """Online model, optimiser and replay buffer of one arm."""

    def __init__(self, seed=2026, lr=3e-4, steps=20, buffer_frames=30):
        torch.manual_seed(seed)
        self.model = CoefficientModel().double()
        self.opt = torch.optim.Adam(self.model.parameters(), lr=lr)
        self.steps = steps
        self.buffer = deque(maxlen=buffer_frames)

    def diis_class(self):
        return type('BoundLearnedCDIIS', (LearnedCDIIS,), dict(learner=self))

    def add_frame(self, train_records, fo_star):
        """Turn a frame's extrapolations into training samples for the target fo_star (Corth basis, cupy).
        Returns per-frame stats: recovered share of the oracle improvement at test time, oracle/CDIIS ratio."""
        xs, pcs, masks, scs, gns, stats = [], [], [], [], [], []
        for t in train_records:
            assert abs(float(sum(float(cp.sum(fo)) for fo in t['fos'])) - t['checksum']) <= 1e-9 * max(1., abs(t['checksum'])), \
                'stored KS matrix changed after recording'
            A = cp.stack([(fo - fo_star).ravel() for fo in t['fos']]); g = cp.asnumpy(A @ A.T); g = (g + g.T) / 2
            n = len(t['fos']); o = SLOTS - n
            gp = np.zeros((SLOTS, SLOTS)); gp[o:, o:] = g
            q_cd = float(t['pc'] @ gp @ t['pc'])
            if not q_cd > 0:
                continue
            gn = gp / q_cd
            c_or = constrained_min(g)[1:]
            q_or = float(c_or @ g @ c_or) / q_cd
            assert q_or <= 1. + 1e-8, q_or
            with torch.no_grad():
                c_m = self.model(torch.tensor(t['x'])[None], torch.tensor(t['pc'])[None], torch.tensor(t['mask'])[None], torch.tensor(t['sc'])[None])[0].numpy()
            q_m = float(c_m @ gn @ c_m)
            stats.append(dict(cycle=t['cycle'], q_model=q_m, q_oracle=q_or))
            xs.append(t['x']); pcs.append(t['pc']); masks.append(t['mask']); scs.append(t['sc']); gns.append(gn)
        if xs:
            self.buffer.append(tuple(torch.tensor(np.array(v)) for v in (xs, pcs, masks, scs, gns)))
        return stats

    def train(self):
        if not self.buffer:
            return dict(loss_before=None, loss_after=None)
        x, pc, mask, sc, gn = (torch.cat([b[i] for b in self.buffer]) for i in range(5))
        def loss_fn():
            c = self.model(x, pc, mask, sc)
            q = torch.einsum('bi,bij,bj->b', c, gn, c)
            return torch.log(q.clamp_min(1e-12)).mean()
        with torch.no_grad(): before = float(loss_fn())
        saved = copy.deepcopy((self.model.state_dict(), self.opt.state_dict()))
        for _ in range(self.steps):
            self.opt.zero_grad(); loss = loss_fn(); loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 10.); self.opt.step()
        with torch.no_grad(): after = float(loss_fn())
        reverted = after > before
        if reverted:  # keep the previous weights; take smaller steps from now on
            self.model.load_state_dict(saved[0]); self.opt.load_state_dict(saved[1])
            for g in self.opt.param_groups: g['lr'] = max(g['lr'] * 0.5, 1e-6)
            after = before
        return dict(loss_before=before, loss_after=after, reverted=bool(reverted), lr=float(self.opt.param_groups[0]['lr']),
                    buffer_samples=int(x.shape[0]))

    def state(self):
        return dict(model=self.model.state_dict(), opt=self.opt.state_dict(), buffer=list(self.buffer))

    def load(self, st):
        self.model.load_state_dict(st['model']); self.opt.load_state_dict(st['opt'])
        self.buffer.clear(); self.buffer.extend(st['buffer'])
