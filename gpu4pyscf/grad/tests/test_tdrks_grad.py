# Copyright 2021-2025 The PySCF Developers. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import pyscf
import numpy as np
import unittest
import pytest
from pyscf import scf, dft, tdscf
import gpu4pyscf
from gpu4pyscf import scf as gpu_scf
from gpu4pyscf.lib.multi_gpu import num_devices
from gpu4pyscf.grad.tests.test_tdrhf_grad import diagonalize, diagonalize_tda, atom_ecp

atom = """
O       0.0000000000     0.0000000000     0.0000000000
H       0.0000000000    -0.7570000000     0.5870000000
H       0.0000000000     0.7570000000     0.5870000000
"""

bas0 = "cc-pvdz"


def cal_analytic_gradient(mol, td, tdgrad, nocc, nvir, tda, singlet=True):
    a, b = td.get_ab()

    if tda:
        atmlst = range(mol.natm)
        e_diag, xy_diag = diagonalize_tda(a)
        x = xy_diag[:, 0].reshape(nocc, nvir) * np.sqrt(0.5)
        de_td = tdgrad.grad_elec((x, 0), singlet)
        gradient_ana = de_td + tdgrad.grad_nuc(atmlst=atmlst)
    else:
        atmlst = range(mol.natm)
        e_diag, xy_diag = diagonalize(a, b)
        nsize = xy_diag.shape[0] // 2
        norm_1 = np.linalg.norm(xy_diag[:nsize, 0])
        norm_2 = np.linalg.norm(xy_diag[nsize:, 0])
        x = xy_diag[:nsize, 0] * np.sqrt(0.5 / (norm_1**2 - norm_2**2))
        y = xy_diag[nsize:, 0] * np.sqrt(0.5 / (norm_1**2 - norm_2**2))
        x = x.reshape(nocc, nvir)
        y = y.reshape(nocc, nvir)

        de_td = tdgrad.grad_elec((x, y), singlet)
        gradient_ana = de_td + tdgrad.grad_nuc(atmlst=atmlst)

    return gradient_ana


def setUpModule():
    global mol
    mol = pyscf.M(
        atom=atom, basis=bas0, max_memory=32000, output="/dev/null", verbose=1)


def tearDownModule():
    global mol
    mol.stdout.close()
    del mol


def benchmark_with_cpu(mol, xc, nstates=3, lindep=1.0e-12, tda=False):
    mf = dft.RKS(mol, xc=xc).to_gpu().run()
    if tda:
        td = mf.TDA()
    else:
        td = mf.TDDFT()

    mo_coeff = mf.mo_coeff
    mo_occ = mf.mo_occ
    nao, nmo = mo_coeff.shape
    nocc = int((mo_occ>0).sum())
    nvir = nmo - nocc

    tdgrad_gpu = gpu4pyscf.grad.tdrks.Gradients(td)
    gpu_gradient = cal_analytic_gradient(mol, td, tdgrad_gpu, nocc, nvir, tda)

    tdgrad_cpu = tdgrad_gpu.to_cpu()
    cpu_gradient = cal_analytic_gradient(mol, td, tdgrad_cpu, nocc, nvir, tda)

    return cpu_gradient, gpu_gradient


def benchmark_with_finite_diff(
        mol_input, xc, delta=0.1, nstates=3, lindep=1.0e-12, tda=False, tol=1e-5,
        coords_indices=None):

    mol = mol_input.copy()
    mf = dft.RKS(mol, xc=xc).to_gpu()
    mf.grids.level = 9
    mf.grids.prune = None
    mf.run()
    mo_coeff = mf.mo_coeff
    mo_occ = mf.mo_occ
    nao, nmo = mo_coeff.shape
    nocc = int((mo_occ > 0).sum())
    nvir = nmo - nocc
    if tda:
        td = gpu4pyscf.tdscf.rks.TDA(mf)
    else:
        td = gpu4pyscf.tdscf.rks.TDDFT(mf)
    assert td.device == "gpu"
    tdgrad = gpu4pyscf.grad.tdrks.Gradients(td)
    gradient_ana = cal_analytic_gradient(mol, td, tdgrad, nocc, nvir, tda)

    coords = mol.atom_coords(unit="Ang") * 1.0
    if coords_indices is None:
        coords_indices = [[0, 2], [2, 1]]
    for i, j in coords_indices:
        coords_new = coords * 1.0
        coords_new[i, j] += delta
        mol.set_geom_(coords_new, unit="Ang")
        mol.build()
        mf_add = dft.RKS(mol, xc=xc).to_gpu()
        mf_add.grids.level = 9
        mf_add.grids.prune = None
        mf_add.run()
        if tda:
            td_add = gpu4pyscf.tdscf.rks.TDA(mf_add)
            a, b = td_add.get_ab()
            e1 = diagonalize_tda(a)[0]
        else:
            td_add = gpu4pyscf.tdscf.rks.TDDFT(mf_add)
            a, b = td_add.get_ab()
            e1 = diagonalize(a, b)[0]
        e_add = e1[0] + mf_add.e_tot

        coords_new = coords * 1.0
        coords_new[i, j] -= delta
        mol.set_geom_(coords_new, unit="Ang")
        mol.build()
        mf_minus = dft.RKS(mol, xc=xc).to_gpu()
        mf_minus.grids.level = 9
        mf_minus.grids.prune = None
        mf_minus.run()
        if tda:
            td_minus = gpu4pyscf.tdscf.rks.TDA(mf_minus)
            a, b = td_minus.get_ab()
            e1 = diagonalize_tda(a)[0]
        else:
            td_minus = gpu4pyscf.tdscf.rks.TDDFT(mf_minus)
            a, b = td_minus.get_ab()
            e1 = diagonalize(a, b)[0]

        e_minus = e1[0] + mf_minus.e_tot

        grad_fdiff = (e_add - e_minus)/(delta*2.0)*0.52917721092
        assert abs(gradient_ana[i, j] - grad_fdiff) < tol
    return gradient_ana


def _check_grad(mol, xc, tol=1e-5, lindep=1.0e-12, disp=None, tda=False, method="cpu"):
    if method == "cpu":
        gradi_cpu, grad_gpu = benchmark_with_cpu(
            mol, xc, nstates=5, lindep=lindep, tda=tda)
        norm_diff = np.linalg.norm(gradi_cpu - grad_gpu)
        assert norm_diff < tol
    elif method == "numerical":
        grad_gpu = benchmark_with_finite_diff(
            mol, xc, delta=0.005, nstates=5, lindep=lindep, tda=tda, tol=tol)
    return grad_gpu


def _wb97mv_td(mol, tda=True, singlet=True, state=1, grids=None):
    """The total energy of an excited state of wB97M-V; without grids also its
    gradient and the grids (points and weights), with grids on those, kept as
    they are. With exclude_nlc = True (the default) the excitation energies
    have no VV10 kernel; the ground-state energy has the VV10 energy."""
    mf = dft.RKS(mol, xc="wb97m-v").to_gpu()
    mf.grids.atom_grid = (99, 590)
    mf.nlcgrids.atom_grid = (50, 194)
    if grids is not None:
        for g, (coords, weights) in zip((mf.grids, mf.nlcgrids), grids):
            g.coords = coords.copy()
            g.weights = weights.copy()
    mf.conv_tol = 1e-12
    mf.kernel()
    td = mf.TDA() if tda else mf.TDDFT()
    td.singlet = singlet
    td.nstates = 3
    # The differences at h = 1e-3 need the energies to ~1e-10 Eh: TDDFT
    # converged to 1e-7 left one 2e-9 off (H2O+)
    td.conv_tol = 1e-9
    td.kernel()
    e = mf.e_tot + td.e[state - 1]
    if grids is not None:
        return e
    grids = [(g.coords, g.weights) for g in (mf.grids, mf.nlcgrids)]
    return e, td.nuc_grad_method().kernel(state=state), grids


def _check_vv10_grad(mol, tda=True, singlet=True, coords=((0, 2), (1, 1)), h=1e-3, tol=1e-6):
    """The analytic excited-state gradient of wB97M-V against central finite
    differences of the total energy (h in Bohr) on the grids of the reference
    geometry. The excited-state gradients have no grid response: they are the
    derivatives of the energy on fixed grids. Against differences on grids
    that move with the atoms they are off by that response, which can be
    large: 6e-4 Eh/Bohr for O in the first excited state of H2O+ (UKS, B3LYP,
    (99,590) grids)."""
    e, g, grids = _wb97mv_td(mol, tda, singlet)
    x0 = mol.atom_coords()
    for ia, ix in coords:
        e_pm = []
        for s in (1, -1):
            x = x0.copy()
            x[ia, ix] += s * h
            pmol = mol.set_geom_(x, unit="Bohr", inplace=False)
            e_pm.append(_wb97mv_td(pmol, tda, singlet, grids=grids))
        assert abs(g[ia, ix] - (e_pm[0] - e_pm[1]) / (2 * h)) < tol
    return g


def _water_td(xc, coords=None, tda=True, singlet=True, charge=0, nlcgrids=(26, 110),
              grid_response=False, state=1):
    """Water (charge 1: its cation, UKS), 6-31G, on small grids, which move with
    the atoms: the total energy of an excited state, and without coords also its
    gradient (with grid_response) and the coordinates of the atoms"""
    pmol = pyscf.M(atom=atom, basis="631g", charge=charge, spin=charge, verbose=0)
    if coords is not None:
        pmol = pmol.set_geom_(coords, unit="Bohr", inplace=False)
    mf = dft.KS(pmol, xc=xc).to_gpu()
    mf.grids.atom_grid = (50, 194)
    mf.nlcgrids.atom_grid = nlcgrids
    mf.small_rho_cutoff = 0  # the same points at each geometry
    mf.conv_tol = 1e-12
    mf.kernel()
    td = mf.TDA() if tda else mf.TDDFT()
    td.singlet = singlet
    td.nstates = 3
    td.conv_tol = 1e-9
    td.kernel()
    e = mf.e_tot + td.e[state - 1]
    if coords is not None:
        return e
    tdg = td.nuc_grad_method()
    tdg.grid_response = grid_response
    return e, tdg.kernel(state=state), pmol.atom_coords()


def _check_grid_response(xc, tda=True, singlet=True, charge=0, h=1e-3, tol=1e-6, **kwargs):
    """The gradient with the grid response against central differences on grids
    that move with the atoms (O z, where the response is largest), and the
    translational invariance it restores. Returns the grid response."""
    e, g, x0 = _water_td(xc, None, tda, singlet, charge, grid_response=True, **kwargs)
    e_pm = []
    for s in (1, -1):
        x = x0.copy()
        x[0, 2] += s * h
        e_pm.append(_water_td(xc, x, tda, singlet, charge, **kwargs))
    assert abs(g[0, 2] - (e_pm[0] - e_pm[1]) / (2 * h)) < tol
    assert abs(g.sum(axis=0)).max() < 1e-9
    g0 = _water_td(xc, None, tda, singlet, charge, grid_response=False, **kwargs)[1]
    return g - g0


class KnownValues(unittest.TestCase):
    @unittest.skipIf(num_devices > 1, '')
    def test_grad_b3lyp_tda_singlet_ecp_cpu(self):
        mol_ecp = pyscf.M(atom=atom_ecp, basis="def2-svp", ecp={"I": "def2-svp"},
                          output="/dev/null", verbose=1)
        _check_grad(mol_ecp, xc="b3lyp", tol=1e-9, tda=True, method="cpu")
        mol_ecp.stdout.close()

    @unittest.skipIf(num_devices > 1, '')
    def test_grad_svwn_tda_singlet_cpu(self):
        grad_gpu = _check_grad(mol, xc="svwn", tol=5e-10, tda=True, method="cpu")
        ref = np.array([[-1.6539940690236e-15, -8.3356410695342e-15, 1.3308690852288e-01],
                        [ 2.7016494843422e-16,  8.1408510145431e-02, -6.6548059405875e-02],
                        [ 1.2468877845584e-16, -8.1408510145422e-02, -6.6548059405872e-02]])
        assert abs(grad_gpu - ref).max() < 1e-5

    # def test_grad_svwn_tda_singlet_numerical(self):
    #     _check_grad(mol, xc="svwn", tol=1e-4, tda=True, method="numerical")

    # def test_grad_svwn_tddft_singlet_cpu(self):
    #     _check_grad(mol, xc="svwn", tol=5e-10, tda=False, method="cpu")

    # def test_grad_svwn_tddft_singlet_numerical(self):
    #     _check_grad(mol, xc="svwn", tol=1e-4, tda=False, method="numerical")

    @unittest.skipIf(num_devices > 1, '')
    def test_grad_b3lyp_tda_singlet_cpu(self):
        grad_gpu = _check_grad(mol, xc="b3lyp", tol=1e-9, tda=True, method="cpu")
        ref =  np.array([[-5.1102017791844e-16,  1.6869738570478e-14, 1.1759402451268e-01],
                         [ 6.5663118468910e-17,  7.4263977957198e-02, -5.8799691736934e-02],
                         [-2.7234194947580e-17, -7.4263977957215e-02, -5.8799691736946e-02]]),
        assert abs(grad_gpu - ref).max() < 1e-5

    # def test_grad_b3lyp_tda_singlet_numerical(self):
    #     _check_grad(mol, xc="b3lyp", tol=1e-4, tda=True, method="numerical")

    # def test_grad_b3lyp_tddft_singlet_cpu(self):
    #     _check_grad(mol, xc="b3lyp", tol=5e-10, tda=False, method="cpu")

    # def test_grad_b3lyp_tddft_singlet_numerical(self):
    #     _check_grad(mol, xc="b3lyp", tol=1e-4, tda=False, method="numerical")

    # def test_grad_camb3lyp_tda_singlet_cpu(self):
    #     _check_grad(mol, xc="camb3lyp", tol=5e-10, tda=True, method="cpu")

    # def test_grad_camb3lyp_tda_singlet_numerical(self):
    #     _check_grad(mol, xc="camb3lyp", tol=1e-4, tda=True, method="numerical")

    def test_grad_camb3lyp_tddft_singlet_cpu(self):
        grad_gpu = _check_grad(mol, xc="camb3lyp", tol=1e-8, lindep=1.0e-6, tda=False, method="cpu")
        ref = np.array([[ 3.6892619558170e-16,  7.6438811199729e-15, 1.1381767216928e-01],
                        [ 2.9908464209817e-16,  7.2934178436015e-02, -5.6911794009279e-02],
                        [-2.9109356350014e-16, -7.2934178436021e-02, -5.6911794009284e-02]]),
        assert abs(grad_gpu - ref).max() < 1e-5

    @pytest.mark.slow
    def test_grad_camb3lyp_tddft_singlet_numerical(self):
        _check_grad(mol, xc="camb3lyp", tol=1e-4, lindep=1.0e-6, tda=False, method="numerical")

    # def test_grad_tpss_tda_singlet_cpu(self):
    #     _check_grad(mol, xc="tpss", tol=5e-10, tda=True, method="cpu")

    # def test_grad_tpss_tda_singlet_numerical(self):
    #     _check_grad(mol, xc="tpss", tol=1e-4, tda=True, method="numerical")

    @unittest.skipIf(num_devices > 1, '')
    def test_grad_tpss_tddft_singlet_cpu(self):
        grad_gpu = _check_grad(mol, xc="tpss", tol=1e-8, lindep=1.0e-6, tda=False, method="cpu")
        ref = np.array([[ 9.0982715347518e-16, -8.2522481347782e-15, 1.2438623581337e-01],
                        [-3.0852354366371e-16,  7.9273249578928e-02, -6.2192146000900e-02],
                        [ 2.8321252679217e-17, -7.9273249578919e-02, -6.2192146000896e-02]])
        assert abs(grad_gpu - ref).max() < 1e-5

    def test_grad_b3lyp_tda_ris_zvector_solver(self):
        mf = dft.RKS(mol).to_gpu()
        mf.xc = "b3lyp"
        mf.run()

        td = mf.TDA()
        td.kernel()

        g = td.nuc_grad_method()
        g.ris_zvector_solver=True
        g.kernel()

        ref = np.array([
            [-0.0000000000,  0.0000000000,  0.1218578574],
            [ 0.0000000000,  0.0767961659, -0.0609316136],
            [ 0.0000000000, -0.0767961659, -0.0609316136],
        ])

        g1 = td.nuc_grad_method()
        g1.ris_zvector_solver=False
        g1.kernel()

        assert np.abs(g1.de - g.de).max() < 1e-2
        assert np.abs(g.de - ref).max() < 2e-6

    # def test_grad_tpss_tddft_singlet_numerical(self):
    #     _check_grad(mol, xc="tpss", tol=1e-4, lindep=1.0e-6, tda=False, method="numerical")

    # The gradients of VV10 functionals: the VV10 potential of the ground-state
    # Fock matrix (in the energy-weighted terms, the Z-vector equations and the
    # derivatives of the potential), without which they were off by ~5e-4 Eh/Bohr
    @pytest.mark.slow
    def test_grad_wb97mv_tda_singlet_numerical(self):
        _check_vv10_grad(mol, tda=True, singlet=True)

    @pytest.mark.slow
    def test_grad_wb97mv_tda_triplet_numerical(self):
        _check_vv10_grad(mol, tda=True, singlet=False)

    @pytest.mark.slow
    def test_grad_wb97mv_tddft_singlet_numerical(self):
        _check_vv10_grad(mol, tda=False, singlet=True)

    # The grid response (grid_response = True): the gradients of the energy on
    # grids that move with the atoms, as pyscf.grad.tdrks. Without it they are
    # those of fixed grids; here O z is 2.9e-5 (B3LYP) off, the cation's state
    # in test_tduks_grad 1.3e-3. The references: the CPU's (PySCF with
    # grid_response, default grids).
    def test_grid_response_tda_singlet(self):
        dg = _check_grid_response("b3lyp")
        assert abs(dg[0, 2] - -2.8758036645e-05) < 1e-8

    def test_grid_response_tda_triplet(self):
        dg = _check_grid_response("pbe", singlet=False)
        assert abs(dg[0, 2] - -3.0949033369e-05) < 1e-8

    def test_grid_response_tddft(self):
        dg = _check_grid_response("b3lyp", tda=False)
        assert abs(dg[0, 2] - -2.8703849688e-05) < 1e-8

    def test_grid_response_vv10(self):
        # wB97M-V (meta-GGA and VV10) on a coarse VV10 grid: the VV10 terms of
        # the grid response are 1e-5 to 1e-4 there
        dg = _check_grid_response("wb97m-v", nlcgrids=(14, 50))
        assert abs(dg[0, 2] - -9.7635430826e-05) < 1e-7

    def test_cphf_nlcgrids_level(self):
        # The VV10 part of the Z-vector's response on coarser grids (the
        # excitation energies leave VV10 out): the gradient within 1e-6 of that
        # on mf.nlcgrids, and not the same
        pmol = pyscf.M(atom=atom, basis="631g", verbose=0)
        mf = dft.RKS(pmol, xc="wb97m-v").to_gpu()
        mf.grids.atom_grid = (50, 194)
        mf.nlcgrids.atom_grid = (50, 194)
        mf.kernel()
        td = mf.TDA().run(nstates=2, conv_tol=1e-8)
        tdg = td.nuc_grad_method()
        ref = tdg.kernel(state=1)
        tdg.cphf_nlcgrids_level = 1
        test = tdg.kernel(state=1)
        d = float(abs(test - ref).max())
        assert 1e-12 < d < 1e-6

    def test_vv10_f_t_one(self):
        # The f_t kernel of one trial density (each pair once) against that of
        # several, and its S against the f_t kernel on two copies of the points,
        # the first without trial density and without the derivatives of kappa
        # and omega (its sums then have the derivatives at the other point
        # alone), for trial densities of random sizes
        import cupy as cp
        from gpu4pyscf.grad import tdrks
        from gpu4pyscf.hessian.rks import get_nlc_response_ground_state, libgdft
        if not hasattr(libgdft, "VXC_vv10nlc_hess_eval_f_t_one"):
            self.skipTest("a compiled library without the kernel")
        mf = dft.RKS(mol, xc="wb97m-v").to_gpu()
        mf.grids.atom_grid = (50, 194)
        mf.nlcgrids.atom_grid = (14, 50)
        mf.kernel()
        gs = get_nlc_response_ground_state(mf, mf.mol, cp.asarray(mf.mo_coeff), cp.asarray(mf.mo_occ))
        n = gs.rho_i.size
        rng = cp.random.default_rng(7)
        rho_t = gs.rho_i * rng.standard_normal(n)
        gamma_t = (gs.nabla_rho_i**2).sum(axis=0) * rng.standard_normal(n)
        f_rho_t, f_gamma_t, S = tdrks._vv10_f_t_one(gs, rho_t, gamma_t)
        for x, ref in zip((f_rho_t, f_gamma_t), tdrks._vv10_f_t(gs, rho_t, gamma_t)):
            assert float(abs(ref).max()) > 1e-4
            assert float(abs(x - ref[0]).max() / abs(ref).max()) < 1e-12
        ref = tdrks._vv10_f_t_source_two_copies(gs, rho_t, gamma_t)
        assert float(abs(ref).max()) > 1e-4
        assert float(abs(S - ref).max() / abs(ref).max()) < 1e-12

    def test_vv10_pair_motion(self):
        # The motion of the points in the pair sums E, U, W contracted in the
        # kernel (each pair once) against the kernel of the Hessians, for
        # coefficients of random sizes
        import cupy as cp
        from gpu4pyscf.grad import tdrks
        from gpu4pyscf.hessian.rks import get_nlc_response_ground_state, libgdft
        if not hasattr(libgdft, "VXC_vv10nlc_hess_eval_pair_motion"):
            self.skipTest("a compiled library without the kernel")
        mf = dft.RKS(mol, xc="wb97m-v").to_gpu()
        mf.grids.atom_grid = (50, 194)
        mf.nlcgrids.atom_grid = (14, 50)
        mf.kernel()
        gs = get_nlc_response_ground_state(mf, mf.mol, cp.asarray(mf.mo_coeff), cp.asarray(mf.mo_occ))
        n = gs.rho_i.size
        own = mf.nlcgrids.atm_idx[gs.rho_nonzero_mask]
        rng = cp.random.default_rng(11)
        al = .5 + rng.standard_normal(n)
        dk = gs.dkappa_drho_i * gs.rho_i * rng.standard_normal(n)
        dw = gs.domega_drho_i * gs.rho_i * rng.standard_normal(n)
        de = tdrks._vv10_pair_motion(gs, own, mol.natm, al, dk, dw)
        rw = gs.grids_weights * gs.rho_i
        ref = tdrks._vv10_pair_motion_hessian_kernel(gs, own, (rw * al, rw * dk, rw * dw), mol.natm)
        assert float(abs(ref).max()) > 1e-4
        assert float(abs(de - ref).max() / abs(ref).max()) < 1e-12

    def test_grad_vv10_kernel_not_implemented(self):
        mf = dft.RKS(mol, xc="wb97m-v").to_gpu()
        mf.grids.atom_grid = (50, 194)
        mf.nlcgrids.atom_grid = (26, 110)
        mf.kernel()
        td = mf.TDA()
        td.exclude_nlc = False
        td.kernel()
        with pytest.raises(NotImplementedError):
            td.nuc_grad_method().kernel(state=1)


if __name__ == "__main__":
    print("Full Tests for TD-RKS Gradient")
    unittest.main()
