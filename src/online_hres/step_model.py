"""Residual model whose history input is the last 5 consecutive steps of the atoms (Mandy's D-052 history channel).

Inputs: current geometry R(t), the 5 consecutive steps, newest first,
    steps[0] = R(t)   - R(t-1)
    steps[1] = R(t-1) - R(t-2)
    ...
    steps[4] = R(t-4) - R(t-5)
and a reference Hamiltonian (H_base). Steps with too little history are passed as zeros.
Together with R(t) the steps give R(t-1)..R(t-5) up to a translation, i.e. all conformations poly4 uses.

Injection follows hres-rmd src/dh_elec/model_b.py (history_frames=k, history_scale_ang=0.02), on our backbone:
  - each step has its mean over the atoms removed (translation) and is divided by ONE shared scale, 0.02 Angstrom;
  - each step is one l = 1 vector per atom in e3nn's (y, z, x) order;
  - history_tp: o3.FullyConnectedTensorProduct('5x1e', '5x0e' element one-hot over (H, C, N, O, F), node irreps),
    i.e. a learned per-element linear map of the 5 vectors into the l = 1 node channels; zero-initialised, so at the
    first frame the model equals the checkpoint without a history path.
  - no R_base, no pair/edge motion features, no quadratic terms (unlike MotionResidualModel).
The current-geometry encoder, Hamiltonian block encoders and readout are TemporalResidualModel's, loaded from the
same checkpoint; the second-geometry path is not used.
"""
import numpy as np
import torch
from torch import nn
from e3nn import o3
from models.QHFlow_so2_v5_1 import QHFlow_escn_v5_1
from online_hres.temporal_model import TemporalResidualModel

STEPS = 5
ELEMENTS = (1, 6, 7, 8, 9)
STEP_SCALE_ANG = 0.02


class StepResidualModel(TemporalResidualModel):
    def __init__(self, layout, hidden_size=64, bottle_hidden_size=32, num_gnn_layers=4, num_ham_gnn_layers=2,
                 zero_init=True, step_scale=STEP_SCALE_ANG, history_zero_init=True):
        super().__init__(layout, hidden_size=hidden_size, bottle_hidden_size=bottle_hidden_size,
                         num_gnn_layers=num_gnn_layers, num_ham_gnn_layers=num_ham_gnn_layers, zero_init=zero_init)
        self.step_scale = float(step_scale)
        irreps = o3.Irreps(' + '.join(f'{bottle_hidden_size}x{l}e' for l in range(5)))
        self.history_tp = o3.FullyConnectedTensorProduct(f'{STEPS}x1e', f'{len(ELEMENTS)}x0e', irreps)
        if history_zero_init:
            nn.init.zeros_(self.history_tp.weight)
        index = torch.tensor([ELEMENTS.index(int(z)) for z in layout.atomic_numbers], dtype=torch.long)
        self.register_buffer('element_onehot', nn.functional.one_hot(index, len(ELEMENTS)).double(), persistent=False)

    def history_features(self, steps):
        v = steps - steps.mean(dim=1, keepdim=True)          # remove translation per step
        v = (v / self.step_scale)[..., [1, 2, 0]]            # e3nn (y, z, x)
        v = v.transpose(0, 1).reshape(steps.shape[1], -1)    # [atoms, 5*3] = '5x1e'
        return self.history_tp(v, self.element_onehot.to(v.dtype))

    def forward(self, r_current, steps, h_ref):
        n = len(self.layout.counts)
        if r_current.shape != (n, 3) or steps.shape != (STEPS, n, 3) or h_ref.shape != (self.layout.nao, self.layout.nao):
            raise ValueError('Input dimensions do not match the bound 6-31G* molecule')
        if not all(bool(torch.isfinite(x).all()) for x in [r_current, steps, h_ref]):
            raise ValueError('Non-finite model input')
        if not torch.allclose(h_ref, h_ref.T, atol=1e-8, rtol=1e-6):
            raise ValueError('Reference Hamiltonian must be symmetric')
        cur, cur_f = self._geometry(r_current)
        diag, off = self._blocks(h_ref)
        source_edges = torch.tensor(self.layout.edges, device=h_ref.device)
        pair_order = self._edge_map(source_edges, cur.full_edge_index, n)
        ref_node = self.ref_node_encoder(diag)
        ref_pair = self.ref_pair_encoder(off[pair_order])

        node = cur_f['fii'] + ref_node + self.history_features(steps)
        pair = cur_f['fij'] + ref_pair
        cur.node_attr_R_init = cur.node_attr_R_init + self.ref_scalar(ref_node[:, :self.ref_scalar.in_features])

        # Readout identical to TemporalResidualModel.forward.
        blocks = QHFlow_escn_v5_1._vector_to_expand_matrix(self.core, cur, node, pair, True)
        diagonal = blocks['hamiltonian_diagonal_blocks']
        offdiag = blocks['hamiltonian_non_diagonal_blocks']
        edge_order = self._edge_map(cur.full_edge_index, source_edges, n)
        offdiag = offdiag[edge_order]
        lookup = {(int(i), int(j)): e for e, (i, j) in enumerate(self.layout.edges.T)}
        rows = []
        for i, ni in enumerate(self.layout.counts):
            rows.append(torch.cat([diagonal[i, :ni, :ni] if j == i else offdiag[lookup[i, j], :ni, :nj]
                                   for j, nj in enumerate(self.layout.counts)], dim=1))
        delta = torch.cat(rows, dim=0)
        delta = delta.index_select(0, self.inverse_permutation).index_select(1, self.inverse_permutation)
        return self.output_scale * (delta + delta.T) / 2


def consecutive_steps(coords):
    """coords: [R(t), R(t-1), ..., R(t-m)], m <= 5. Returns [5, atoms, 3] steps newest first; missing steps are 0."""
    out = np.zeros((STEPS,) + np.shape(coords[0]))
    c = [np.asarray(x, dtype=np.float64) for x in coords]
    for j in range(len(c) - 1):
        out[j] = c[j] - c[j + 1]
    return out
