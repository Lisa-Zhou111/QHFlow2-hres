# Step 3: audit QHFlow2 and validate the aspirin AO interface

## Completed
- Read model input, backbone, pair output, masks, and orbital-convention code.
- Added src/online_hres/ao_layout.py for H/C/O spherical 6-31G* only.
- Validated against the converged B3LYP aspirin reference, job 18620530.
- Validation job 18643843: completed, exit 0, 8 seconds; all 15 checks passed.
- H/S/D pack-unpack is exact, including an asymmetric index test; padding is ignored.
- Congruent AO reordering changes the generalized eigenvalues by at most 5.58e-14 Hartree.
- This does NOT validate neural-network forward/backward or rotational equivariance.

## Matrix sizes
Aspirin C9H8O4: 13 heavy atoms x 14 + 8 hydrogens x 2 = 198 AOs.
Default def2-SVP masks would yield 222 and are inappropriate.
Per-atom diagonal blocks: [21,14,14], with only [2,2] valid for H.
Directed off-diagonal blocks: [420,14,14], with element-specific valid masks.
Adapter edges are (row atom, column atom). The original model uses named dst/src indices: explicitly map pairs, never assume identical edge enumeration.

## Source-code audit
- src/models/QHFlow_so2_v5_1.py: class QHFlow_escn_v5_1.
  Constructor currently accepts def2-svp/def2-tzvp only.
  _process_input_matrices uses ParamContraction defined for a fixed 14-dimensional orbital block.
  Passing a full 198x198 H is NOT a verified full-matrix conditioning path; contraction slices are block-sized.
  forward builds geometry only from data.pos; no R_ref input.
  _vector_to_expand_matrix produces diagonal/pair blocks and symmetrizes them.
- src/models/utils.py:get_orbital_mask uses 5 AOs for H under def2-SVP.
- src/models/modules/escn_backbone_v4.py:forward indexes matrix features using molecular batch IDs; atom/pair conditioning must be wired deliberately rather than feeding per-atom arrays into that path unchanged.
- src/models/QHFlow_so2_v5_1_no_t.py is a useful starting point for a deterministic model, but its basis assumptions still need adaptation.
- Existing srt environment has PySCF/ASE but lacks PyTorch/e3nn/PyG/FairChem. A separate neural environment is required; do not mutate the shared read-only overlay.

## Next implementation contract (not implemented yet)
Input: Z, R_ref, R_current, converged H_ref; never H_current.
Output: delta_H in the same native PySCF AO order; H_guess = H_ref + delta_H once.
Reference diagonal blocks should condition nodes; reference off-diagonal blocks should condition matching directed pairs.
Represent two-frame geometry through equivariant displacement or shared two-geometry encoders; scalar distances alone must not discard orientation changes.
Reuse QHFlow2 SO(2) message passing and matrix expansion without random flow interpolation/ODE sampling.
Use only valid entries for the loss. Confirm all H_ref blocks reach the model and are not silently cropped.
Start with a fresh zero-output residual head so initial H_guess copies H_ref.
Tests before online MD: basis/mask mapping; 198x198 finite symmetric forward output; complete input conditioning; rigid rotation/translation consistency; finite gradients; one supervised update using SCF-generated residual.
Then test a short MD loop with converged forces, SCF failure fallback, timing including training, and prior-density warm-start baseline.

## Rerun
```bash
mkdir -p /scratch/wz2999/experiments/hres_ao_interface
sbatch experiments/03_ao_interface/run.sbatch
```
Results: /scratch/wz2999/experiments/hres_ao_interface/18643843/report.json
