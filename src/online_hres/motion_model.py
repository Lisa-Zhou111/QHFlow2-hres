"""Residual model whose history input is the motion of the atoms, not a second geometry.

Inputs: current geometry R(t), backward differences of the geometry history, and a reference Hamiltonian.
  diffs[k-1] = k-th backward difference of R at t, k = 1..5:
    1: R(t) - R(t-1)                    (velocity-like)
    2: R(t) - 2R(t-1) + R(t-2)          (acceleration-like)
    ...
    5: R(t) - 5R(t-1) + 10R(t-2) - 10R(t-3) + 5R(t-4) - R(t-5) = R(t) - R_base(t) = dR (poly4 geometry miss)
  Orders with too little history are passed as zeros. Same information as the 6 raw geometries R(t)..R(t-5).

Built on TemporalResidualModel: the current-geometry encoder, Hamiltonian block encoders and readout are reused
unchanged (and load from the same checkpoint); the second-geometry path is not used. New layers:
  - each difference order has its overall translation removed (H in an AO basis does not change under translation)
    and is divided by a fixed typical size so every order is around 1;
  - node motion: per atom, the 5 scaled vectors plus a constant 1 go through a full tensor product with themselves,
    giving linear and quadratic terms in l = 0, 1, 2, added to the node features;
  - pair motion: the same for the relative motion of the two atoms of every edge, added to the pair features;
  - scalar motion: the 15 per-atom dot products between orders, added to the scalar node attributes.
  These three layers start at zero weight (motion_zero_init=True), so they add nothing until training moves them.
Vectors enter e3nn layers in the (y, z, x) order the backbone and AO readout use.
"""
import torch
from torch import nn
from e3nn import o3
from models.QHFlow_so2_v5_1 import QHFlow_escn_v5_1
from online_hres.temporal_model import TemporalResidualModel

ORDERS = 5
# Typical RMS size (Angstrom) of each backward-difference order on this trajectory, translation removed.
# Measured on frames 5-3000 (1.16e-2, 4.40e-3, 2.49e-3, 1.59e-3, 1.17e-3) and rounded; geometry only, no labels.
MOTION_SCALES = (1.2e-2, 4.5e-3, 2.5e-3, 1.6e-3, 1.2e-3)


class MotionResidualModel(TemporalResidualModel):
    def __init__(self, layout, hidden_size=64, bottle_hidden_size=32, num_gnn_layers=4, num_ham_gnn_layers=2,
                 zero_init=True, motion_scales=MOTION_SCALES, motion_zero_init=True):
        super().__init__(layout, hidden_size=hidden_size, bottle_hidden_size=bottle_hidden_size,
                         num_gnn_layers=num_gnn_layers, num_ham_gnn_layers=num_ham_gnn_layers, zero_init=zero_init)
        assert len(motion_scales) == ORDERS
        self.register_buffer('motion_scales', torch.tensor(motion_scales, dtype=torch.float64))
        irreps = o3.Irreps(' + '.join(f'{bottle_hidden_size}x{l}e' for l in range(5)))
        motion_in = o3.Irreps(f'{ORDERS}x1e + 1x0e')
        self.motion_node = o3.FullyConnectedTensorProduct(motion_in, motion_in, irreps)
        self.motion_pair = o3.FullyConnectedTensorProduct(motion_in, motion_in, irreps)
        self.motion_scalar = nn.Linear(ORDERS * (ORDERS + 1) // 2, hidden_size, bias=False)
        self.register_buffer('gram_index', torch.triu_indices(ORDERS, ORDERS))
        if motion_zero_init:
            # New layers start silent, so at the first frame the model equals the checkpoint without a history path;
            # their gradients are nonzero from the first update.
            for layer in (self.motion_node, self.motion_pair, self.motion_scalar):
                nn.init.zeros_(layer.weight)

    def _scaled(self, diffs):
        d = diffs - diffs.mean(dim=1, keepdim=True)          # remove overall translation per order
        d = d / self.motion_scales.view(-1, 1, 1)
        return d[..., [1, 2, 0]]                             # e3nn (y, z, x) convention

    @staticmethod
    def _with_constant(v):
        # v: [items, ORDERS, 3] -> e3nn layout of '5x1e + 1x0e'
        return torch.cat([v.reshape(len(v), -1), v.new_ones(len(v), 1)], dim=1)

    def forward(self, r_current, diffs, h_ref):
        n = len(self.layout.counts)
        if r_current.shape != (n, 3) or diffs.shape != (ORDERS, n, 3) or h_ref.shape != (self.layout.nao, self.layout.nao):
            raise ValueError('Input dimensions do not match the bound 6-31G* molecule')
        if not all(bool(torch.isfinite(x).all()) for x in [r_current, diffs, h_ref]):
            raise ValueError('Non-finite model input')
        if not torch.allclose(h_ref, h_ref.T, atol=1e-8, rtol=1e-6):
            raise ValueError('Reference Hamiltonian must be symmetric')
        cur, cur_f = self._geometry(r_current)
        diag, off = self._blocks(h_ref)
        source_edges = torch.tensor(self.layout.edges, device=h_ref.device)
        pair_order = self._edge_map(source_edges, cur.full_edge_index, n)
        ref_node = self.ref_node_encoder(diag)
        ref_pair = self.ref_pair_encoder(off[pair_order])

        v = self._scaled(diffs).transpose(0, 1)              # [atoms, ORDERS, 3]
        node_in = self._with_constant(v)
        dst, src = cur.full_edge_index
        pair_in = self._with_constant(v[dst] - v[src])       # relative motion of the two atoms of each edge
        gram = torch.einsum('nki,nli->nkl', v, v)[:, self.gram_index[0], self.gram_index[1]]

        node = cur_f['fii'] + ref_node + self.motion_node(node_in, node_in)
        pair = cur_f['fij'] + ref_pair + self.motion_pair(pair_in, pair_in)
        cur.node_attr_R_init = cur.node_attr_R_init + self.ref_scalar(ref_node[:, :self.ref_scalar.in_features]) + self.motion_scalar(gram)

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


def backward_differences(coords):
    """coords: list [R(t), R(t-1), ..., R(t-m)] with m <= 5 (numpy or torch). Returns [5, atoms, 3]; missing orders are 0."""
    import numpy as np
    m = len(coords) - 1
    out = np.zeros((ORDERS,) + np.shape(coords[0]))
    level = [np.asarray(c, dtype=np.float64) for c in coords]
    for k in range(1, m + 1):
        level = [level[j] - level[j + 1] for j in range(len(level) - 1)]
        out[k - 1] = level[0]
    return out
