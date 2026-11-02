
frame_started = time.perf_counter()
prev = np.load(base / f'frame_{step - 1:03d}.npz')
current = {'coordinates_angstrom': next_positions, 'atomic_numbers': z}
rp = prev['coordinates_angstrom']
r = current['coordinates_angstrom']
hp = prev['hamiltonian_hartree']
dp = prev['density']
mol = molecule(r)
s = mol.intor('int1e_ovlp')
hbase = hp.copy()
if linear and step >= 2:
    with np.load(base / f'frame_{step - 2:03d}.npz') as older:
        assert np.array_equal(older['atomic_numbers'], z)
        hbase = 2 * hp - older['hamiltonian_hartree']
assert np.array_equal(current['atomic_numbers'], z) and hbase.shape == s.shape
inputs = [torch.tensor(x, dtype=torch.float64, device='cpu') for x in [rp, r, hp]]
prediction_time = prediction_cpu = 0.0
delta = None
if model is not None:
    if step == last + 1:
        rng_cpu = torch.get_rng_state()
        with torch.no_grad():
            model(*inputs)
        torch.set_rng_state(rng_cpu)
    wall = time.perf_counter()
    cpu = time.process_time()
    with torch.no_grad():
        delta = model(*inputs).detach().cpu().numpy()
    prediction_time = time.perf_counter() - wall
    prediction_cpu = time.process_time() - cpu
    assert np.isfinite(delta).all()
    np.savez_compressed(out / f'prediction_{step:03d}.npz', residual=delta, trained_through_frame=step - 1 if method == 'online' else 0, baseline_h=hbase)
m = mol.copy()
m.verbose = 0
mf = dft.RKS(m)
mf.xc = 'b3lyp'
mf.grids.level = 3
mf.max_memory = 6000
mf.max_cycle = 100
mf.conv_tol = 1e-11
mf.conv_tol_grad = 1e-08
mf.chkfile = None
start = time.perf_counter()
if method == 'previous_density':
    dm = dp.copy()
    hg = None
else:
    hg = hbase + (delta if delta is not None else 0.0)
    e, c = mf.eig(hg, s)
    dm = mf.make_rdm1(c, mf.get_occ(e, c))
init_time = time.perf_counter() - start
hist = []
mf.callback = lambda env: hist.append(float(env['e_tot']))
wall = time.perf_counter()
energy = mf.kernel(dm0=dm)
scf_time = time.perf_counter() - wall
row = dict(step=step, method=a.arm, phase=a.phase, linear_fallback=bool(linear and step == 1), converged=bool(mf.converged), cycles=len(hist), prediction_seconds=prediction_time, prediction_cpu_seconds=prediction_cpu, initialization_seconds=init_time, scf_seconds=scf_time, training_seconds=0.0, force_seconds=0.0)
if not mf.converged:
    row['consistent'] = False
    atomic_json(out / 'failure.json', row)
    raise RuntimeError('SCF failed; do not train on invalid labels')
d = mf.make_rdm1()
h = mf.get_fock(dm=d)
comm = float(np.max(np.abs(h @ d @ s - s @ d @ h)))
wall = time.perf_counter()
forces = -mf.nuc_grad_method().kernel()
row['force_seconds'] = time.perf_counter() - wall
hr = h.copy()
dr = d.copy()
er = float(energy)
fr = forces.copy()
se, sv = np.linalg.eigh(s)
sh = sv * np.sqrt(se) @ sv.T
row.update(initial_h_rmse_hartree=float(np.sqrt(np.mean((hg - hr) ** 2))) if hg is not None else None, initial_density_error=float(np.linalg.norm(sh @ (dm - dr) @ sh, 'fro') / mol.nelectron), energy_error_hartree=abs(float(energy) - er), max_force_error_hartree_per_bohr=float(np.max(np.abs(forces - fr))), final_density_error=float(np.linalg.norm(sh @ (d - dr) @ sh, 'fro') / mol.nelectron), commutator_max=comm)
row['scf_solution_valid'] = bool(row['energy_error_hartree'] < 1e-08 and row['max_force_error_hartree_per_bohr'] < 1e-06 and (row['final_density_error'] < 1e-07) and (comm < 1e-06))
if not row['scf_solution_valid']:
    atomic_json(out / 'failure.json', row)
    raise RuntimeError('Electronic solution differs; stop before training')
diagnostic_start = time.perf_counter()
eref, cref = mf.eig(hr, s)
ng = mol.nelectron // 2
eg, cg = mf.eig(hg, s)
overlap = cref[:, :ng].T @ s @ cg[:, :ng]
sing = np.linalg.svd(overlap, compute_uv=False)
row['virtual_electron_leakage'] = float(2 * np.sum(1 - np.clip(sing ** 2, 0, 1)))
row['occupied_subspace_mismatch_count'] = int(np.sum(sing ** 2 < 0.5))
row['predicted_gap_hartree'] = float(eg[ng] - eg[ng - 1])
row['reference_gap_hartree'] = float(eref[ng] - eref[ng - 1])
mo = cref.T @ hg @ cref
oo = np.linalg.eigvalsh(mo[:ng, :ng])
vv = np.linalg.eigvalsh(mo[ng:, ng:])
order = np.argsort(np.r_[oo, vv])[:ng]
row['block_diagonal_wrong_occupied_count'] = int(np.sum(order >= ng))
row['diagnostic_seconds'] = time.perf_counter() - diagnostic_start
if method == 'online':
    wall = time.perf_counter()
    target = torch.tensor(h - hbase, dtype=torch.float64)
    scale = max(float(target.square().mean().sqrt()), 1e-08)
    st = torch.tensor(sv / np.sqrt(se) @ sv.T, dtype=torch.float64)
    ht = torch.tensor(hbase, dtype=torch.float64)
    pt = torch.tensor(sh @ d @ sh, dtype=torch.float64)

    def objective(pred):
        return density_loss(ht + pred, st, pt, ng) if dloss else ((pred - target) / scale).square().mean()
    losses = []
    grad_norms = []
    for update in range(5):
        opt.zero_grad(set_to_none=True)
        pred = model(*inputs)
        loss = objective(pred)
        losses.append(float(loss.detach()))
        assert np.isfinite(losses[-1])
        loss.backward()
        grads = [p.grad for p in model.parameters() if p.grad is not None]
        assert grads and all((bool(torch.isfinite(g).all()) for g in grads))
        norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0))
        assert np.isfinite(norm)
        grad_norms.append(norm)
        opt.step()
    with torch.no_grad():
        post_loss = float(objective(model(*inputs)))
    row.update(training_seconds=time.perf_counter() - wall, training_losses=losses, loss_before=losses[0], loss_after=post_loss, loss_ratio=post_loss / max(losses[0], 1e-30), gradient_norm_max=max(grad_norms), gradient_norm_mean=float(np.mean(grad_norms)), gradient_clip_fraction=float(np.mean(np.array(grad_norms) > 10)), gradients_finite=True)
row['guess_plus_scf_seconds'] = prediction_time + init_time + scf_time
row['accounted_step_seconds'] = row['guess_plus_scf_seconds'] + row['force_seconds'] + row['training_seconds']
row['total_with_diagnostics_seconds'] = row['accounted_step_seconds'] + row['diagnostic_seconds']
row['hostname'] = socket.gethostname()
row['job_id'] = os.environ.get('SLURM_JOB_ID')
row['frame_compute_seconds'] = time.perf_counter() - frame_started
row['scf_energy_history'] = hist