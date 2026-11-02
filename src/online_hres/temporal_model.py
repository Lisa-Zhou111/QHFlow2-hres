"""Deterministic two-geometry residual prototype using QHFlow2 modules.

One neutral CHO molecule per call. No pretrained weights, flow interpolation,
ODE integration, SCF invocation, or current-frame Hamiltonian target in inputs.
Both geometries share the original SO(2) backbone. Reference matrix blocks enter
node/pair features before matrix readout; this is a prototype, not a validated
replacement for the original model or a claim of acceleration.
"""
import torch
from torch import nn
from torch_geometric.data import Data, Batch
from e3nn import o3
from models.QHFlow_so2_v5_1 import QHFlow_escn_v5_1
from models.layers_v2 import ParamContraction
from fairchem.core.models.uma.common.so3 import SO3_Grid

class GeometryEncoder(QHFlow_escn_v5_1):
    @staticmethod
    def _calculate_transpose_indices(data, edges):
        n=data.num_nodes
        return TemporalResidualModel._edge_map(edges,edges.flip(0),n)

    @staticmethod
    def _to_e3nn(x):
        # SO(3) backbone: [atom/edge, spherical component, channel].
        # e3nn: concatenate l blocks, each with [channel, component] ordering.
        return torch.cat([x[:,l*l:(l+1)*(l+1),:].transpose(1,2).flatten(1)
                          for l in range(int(x.shape[1]**0.5))],dim=1)

    def _process_through_main_layers(self, data):
        h=data.node_feats_H.reshape(-1,1,self.hidden_size)
        original_vec=data.edge_distance_vec
        # Match the parent readout's spherical harmonics and AO y,z,x convention.
        data.edge_distance_vec=original_vec[:,[1,2,0]]
        try:
            middle=self.node_attr_backbone(data,[None,h,None,None])
        finally:
            data.edge_distance_vec=original_vec
        node=self._to_e3nn(middle['node_embedding'])
        pair=self._to_e3nn(middle['xy_embedding'])
        pair=pair[TemporalResidualModel._edge_map(data.edge_index,data.full_edge_index,data.num_nodes)]
        data.node_attr_R=node
        data.node_attr_R_init=middle['node_embedding'][:,0,:]
        fii=fij=None
        for i,(node_layer,pair_layer) in enumerate(zip(self.e3_gnn_node_layer,self.e3_gnn_node_pair_layer)):
            ni=node_layer(data,node,fii)
            nj=pair_layer(data,node,fij)
            fii=ni if i==0 else fii+ni
            fij=nj if i==0 else fij+nj
        return self.output_ii(fii),self.output_ij(self.pre_output_ij(fij,pair)),None,None

    def _vector_to_expand_matrix(self, data, fii, fij, keep_blocks):
        # Reuse the parent geometry pipeline but defer matrix readout until fusion.
        return {'fii': fii, 'fij': fij}

class TemporalResidualModel(nn.Module):
    def __init__(self, layout, hidden_size=64, bottle_hidden_size=32,
                 num_gnn_layers=4, num_ham_gnn_layers=2, zero_init=True):
        super().__init__()
        self.layout = layout
        # Both bases use a 14-AO maximum block; actual valid AO counts are supplied
        # by the verified 6-31G* layout, never by default def2-SVP hydrogen masks.
        self.core = GeometryEncoder(hidden_size=hidden_size,
            bottle_hidden_size=bottle_hidden_size, num_gnn_layers=num_gnn_layers,
            num_ham_gnn_layers=num_ham_gnn_layers, basis='def2-svp',
            use_block_H=False, use_block_S=False, max_num_neighbors=max(32,len(layout.counts)),
            dataset_type='md17')
        # A finer quadrature grid reduces orientation errors in grid nonlinearities.
        grid=self.core.node_attr_backbone.SO3_grid
        for key in list(grid.keys()):
            grid[key]=SO3_Grid(self.core.order,self.core.order,resolution=32,rescale=True)
        self.core.basis = '6-31g*'
        self.core.orbital_mask = {z: torch.arange(n) for z,n in zip(layout.atomic_numbers,layout.counts)}
        irreps=o3.Irreps(' + '.join(f'{bottle_hidden_size}x{l}e' for l in range(5)))
        self.ref_node_encoder=ParamContraction(self.core.output_irrep,self.core.output_irrep,irreps,use_bias=False)
        self.ref_pair_encoder=ParamContraction(self.core.output_irrep,self.core.output_irrep,irreps,use_bias=False)
        self.previous_node=o3.Linear(irreps,irreps)
        self.previous_pair=o3.Linear(irreps,irreps)
        self.previous_scalar=nn.Linear(hidden_size,hidden_size,bias=False)
        self.ref_scalar=nn.Linear(bottle_hidden_size,hidden_size,bias=False)
        self.register_buffer('permutation',torch.tensor(layout.permutation,dtype=torch.long))
        self.register_buffer('inverse_permutation',torch.argsort(self.permutation))
        self.register_buffer('atomic_numbers',torch.tensor(layout.atomic_numbers,dtype=torch.long).view(-1,1))
        self.output_scale=1e-3 # Hartree; dimensional scaling, not a learned precision claim.
        if zero_init:
            self.zero_output_head()

    def zero_output_head(self):
        for name in ['fc_ii','fc_ij','fc_ii_bias','fc_ij_bias']:
            last=getattr(self.core,name)['hamiltonian'][-1]
            nn.init.zeros_(last.weight)
            nn.init.zeros_(last.bias)

    def _blocks(self,h):
        h=h.index_select(0,self.permutation).index_select(1,self.permutation)
        offsets=self.layout.offsets
        def block(i,j):
            b=h[offsets[i]:offsets[i+1],offsets[j]:offsets[j+1]]
            return torch.nn.functional.pad(b,(0,14-b.shape[1],0,14-b.shape[0]))
        diag=torch.stack([block(i,i) for i in range(len(self.layout.counts))])
        off=torch.stack([block(i,j) for i,j in self.layout.edges.T])
        return diag,off

    def _geometry(self,r):
        data=Batch.from_data_list([Data(pos=r,atoms=self.atomic_numbers,num_nodes=len(r),t=r.new_zeros(1))])
        # Fixed t and zero flow matrix: deterministic feature encoder, no sampling.
        features=self.core(data,r.new_zeros((1,14,14)),keep_blocks=True)
        return data,features

    @staticmethod
    def _edge_map(source_edges,target_edges,n):
        # Parent network uses (row/dst, column/src). Match by identities explicitly.
        keys=source_edges[0]*n+source_edges[1]
        order=torch.argsort(keys)
        target_keys=target_edges[0]*n+target_edges[1]
        locations=torch.searchsorted(keys[order],target_keys)
        if torch.any(locations>=len(keys)) or not torch.equal(keys[order][locations],target_keys):
            raise ValueError('Complete directed edge mapping failed')
        return order[locations]

    def forward(self,r_ref,r_current,h_ref):
        n=len(self.layout.counts)
        if r_ref.shape!=(n,3) or r_current.shape!=(n,3) or h_ref.shape!=(self.layout.nao,self.layout.nao):
            raise ValueError('Input dimensions do not match the bound 6-31G* molecule')
        if not all(bool(torch.isfinite(x).all()) for x in [r_ref,r_current,h_ref]):
            raise ValueError('Non-finite model input')
        if not torch.allclose(h_ref,h_ref.T,atol=1e-8,rtol=1e-6):
            raise ValueError('Reference Hamiltonian must be symmetric')
        old,old_f=self._geometry(r_ref)
        cur,cur_f=self._geometry(r_current)
        diag,off=self._blocks(h_ref)
        source_edges=torch.tensor(self.layout.edges,device=h_ref.device)
        pair_order=self._edge_map(source_edges,cur.full_edge_index,n)
        old_order=self._edge_map(old.full_edge_index,cur.full_edge_index,n)
        ref_node=self.ref_node_encoder(diag)
        ref_pair=self.ref_pair_encoder(off[pair_order])
        node=cur_f['fii']+self.previous_node(old_f['fii'])+ref_node
        pair=cur_f['fij']+self.previous_pair(old_f['fij'][old_order])+ref_pair
        cur.node_attr_R_init=cur.node_attr_R_init+self.previous_scalar(old.node_attr_R_init)+self.ref_scalar(ref_node[:,:self.ref_scalar.in_features])
        blocks=QHFlow_escn_v5_1._vector_to_expand_matrix(self.core,cur,node,pair,True)
        diagonal=blocks['hamiltonian_diagonal_blocks']
        offdiag=blocks['hamiltonian_non_diagonal_blocks']
        edge_order=self._edge_map(cur.full_edge_index,source_edges,n)
        offdiag=offdiag[edge_order]
        lookup={(int(i),int(j)):e for e,(i,j) in enumerate(self.layout.edges.T)}
        rows=[]
        for i,ni in enumerate(self.layout.counts):
            rows.append(torch.cat([diagonal[i,:ni,:ni] if j==i else offdiag[lookup[i,j],:ni,:nj] for j,nj in enumerate(self.layout.counts)],dim=1))
        delta=torch.cat(rows,dim=0)
        delta=delta.index_select(0,self.inverse_permutation).index_select(1,self.inverse_permutation)
        return self.output_scale*(delta+delta.T)/2
