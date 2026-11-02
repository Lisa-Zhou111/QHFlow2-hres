"""Explicit CHO / spherical 6-31G* layout. No training or SCF side effects.

Block order is (row atom, column atom); downstream graph edge order must be
mapped explicitly. QHFlow component order follows its existing convention:
p=[py,pz,px], d unchanged. Rotation covariance is a separate integration test.
"""
from dataclasses import dataclass
import numpy as np

@dataclass(frozen=True)
class AOLayout:
    atomic_numbers: tuple
    counts: tuple
    permutation: tuple

    @classmethod
    def from_pyscf(cls, mol):
        basis = str(mol.basis).lower().replace(' ', '')
        if basis not in ('6-31g*', '6-31g(d)') or mol.cart:
            raise ValueError('Requires spherical 6-31G* (cart=False)')
        numbers = tuple(int(z) for z in mol.atom_charges())
        expected = {1: [0, 0], 6: [0, 0, 0, 1, 1, 2], 8: [0, 0, 0, 1, 1, 2]}
        counts, perm = [], []
        for atom, z in enumerate(numbers):
            if z not in expected:
                raise ValueError('Only H/C/O are verified for this initial implementation')
            shells = [s for s in range(mol.nbas) if mol.bas_atom(s) == atom]
            angular = [mol.bas_angular(s) for s in shells for _ in range(mol.bas_nctr(s))]
            if angular != expected[z]:
                raise ValueError(f'Unexpected shell order for atom {atom}: {angular}')
            n = sum(2*l+1 for l in angular)
            counts.append(n)
            offset = int(mol.aoslice_by_atom()[atom, 2])
            local = 0
            for l in angular:
                order = [1, 2, 0] if l == 1 else list(range(2*l+1))
                perm.extend(offset + local + m for m in order)
                local += 2*l+1
        if sum(counts) != mol.nao_nr() or sorted(perm) != list(range(mol.nao_nr())):
            raise ValueError('AO indexing mismatch')
        return cls(numbers, tuple(counts), tuple(perm))

    @property
    def nao(self):
        return sum(self.counts)

    @property
    def offsets(self):
        return np.cumsum((0,) + self.counts)

    @property
    def edges(self):
        return np.array([(i,j) for i in range(len(self.counts)) for j in range(len(self.counts)) if i != j], dtype=np.int64).T

    def validate_matrix(self, matrix):
        matrix = np.asarray(matrix)
        if matrix.shape != (self.nao, self.nao) or not np.isfinite(matrix).all():
            raise ValueError(f'Expected finite ({self.nao}, {self.nao}) matrix')
        return matrix

    def to_model_order(self, matrix):
        matrix = self.validate_matrix(matrix)
        return matrix[np.ix_(self.permutation, self.permutation)]

    def to_pyscf_order(self, matrix):
        matrix = self.validate_matrix(matrix)
        inverse = np.argsort(self.permutation)
        return matrix[np.ix_(inverse, inverse)]

    def pack(self, native_matrix):
        matrix = self.to_model_order(native_matrix)
        n = len(self.counts)
        diagonal = np.zeros((n,14,14), dtype=matrix.dtype)
        off = np.zeros((n*(n-1),14,14), dtype=matrix.dtype)
        diag_mask = np.zeros(diagonal.shape, dtype=bool)
        off_mask = np.zeros(off.shape, dtype=bool)
        offsets = self.offsets
        for i, count in enumerate(self.counts):
            diagonal[i,:count,:count] = matrix[offsets[i]:offsets[i+1],offsets[i]:offsets[i+1]]
            diag_mask[i,:count,:count] = True
        for e,(i,j) in enumerate(self.edges.T):
            ni,nj = self.counts[i],self.counts[j]
            off[e,:ni,:nj] = matrix[offsets[i]:offsets[i+1],offsets[j]:offsets[j+1]]
            off_mask[e,:ni,:nj] = True
        return diagonal,off,diag_mask,off_mask

    def unpack(self, diagonal, off):
        n = len(self.counts)
        if diagonal.shape != (n,14,14) or off.shape != (n*(n-1),14,14):
            raise ValueError('Unexpected block dimensions')
        matrix = np.zeros((self.nao,self.nao),dtype=np.result_type(diagonal,off))
        offsets = self.offsets
        for i,count in enumerate(self.counts):
            matrix[offsets[i]:offsets[i+1],offsets[i]:offsets[i+1]] = diagonal[i,:count,:count]
        for e,(i,j) in enumerate(self.edges.T):
            ni,nj = self.counts[i],self.counts[j]
            matrix[offsets[i]:offsets[i+1],offsets[j]:offsets[j+1]] = off[e,:ni,:nj]
        return self.to_pyscf_order(matrix)
