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
from gpu4pyscf.grad.tests.test_tduhf_grad import diagonalize, diagonalize_tda
from gpu4pyscf.grad.tests.test_tdrhf_grad import atom_ecp
from gpu4pyscf.grad.tests.test_tdrks_grad import _check_grid_response

atom = """
O       0.0000000000     0.0000000000     0.0000000000
H       0.0000000000    -0.7570000000     0.5870000000
H       0.0000000000     0.7570000000     0.5870000000
"""

bas0 = "cc-pvdz"


def cal_analytic_gradient(mol, td, tdgrad, nocc_a, nvir_a, nocc_b, nvir_b, tda):
    a, b = td.get_ab()

    if tda:
        atmlst = range(mol.natm)
        e_diag, xy_diag = diagonalize_tda(a)
        nsize = nocc_a * nvir_a
        norm1 = np.linalg.norm(xy_diag[:nsize, 0])
        norm2 = np.linalg.norm(xy_diag[nsize:, 0])
        x_aa = xy_diag[:nsize, 0].reshape(nocc_a, nvir_a) * np.sqrt(
            1 / (norm1**2 + norm2**2))
        x_bb = xy_diag[nsize:, 0].reshape(nocc_b, nvir_b) * np.sqrt(
            1 / (norm1**2 + norm2**2))
        de_td = tdgrad.grad_elec(((x_aa, x_bb), (0, 0)))
        gradient_ana = de_td + tdgrad.grad_nuc(atmlst=atmlst)
    else:
        atmlst = range(mol.natm)
        e_diag, xy_diag = diagonalize(a, b)
        nsize1 = nocc_a * nvir_a
        nsize2 = nocc_b * nvir_b
        norm_1 = np.linalg.norm(xy_diag[:nsize1, 0])
        norm_2 = np.linalg.norm(xy_diag[nsize1 : nsize1 + nsize2, 0])
        norm_3 = np.linalg.norm(xy_diag[nsize1 + nsize2 : nsize1 + nsize2 + nsize1, 0])
        norm_4 = np.linalg.norm(xy_diag[nsize1 + nsize2 + nsize1 :, 0])
        norm_factor = np.sqrt(1 / (norm_1**2 + norm_2**2 - norm_3**2 - norm_4**2))
        x_aa = xy_diag[:nsize1, 0] * norm_factor
        x_bb = xy_diag[nsize1 : nsize1 + nsize2, 0] * norm_factor
        y_aa = xy_diag[nsize1 + nsize2 : nsize1 + nsize2 + nsize1, 0] * norm_factor
        y_bb = xy_diag[nsize1 + nsize2 + nsize1 :, 0] * norm_factor
        x_aa = x_aa.reshape(nocc_a, nvir_a)
        x_bb = x_bb.reshape(nocc_b, nvir_b)
        y_aa = y_aa.reshape(nocc_a, nvir_a)
        y_bb = y_bb.reshape(nocc_b, nvir_b)
        x = (x_aa, x_bb)
        y = (y_aa, y_bb)

        de_td = tdgrad.grad_elec((x, y))
        gradient_ana = de_td + tdgrad.grad_nuc(atmlst=atmlst)

    return gradient_ana


def setUpModule():
    global mol
    mol = pyscf.M(
        atom=atom,
        basis=bas0,
        max_memory=32000,
        charge=1,
        spin=1,
        output="/dev/null",
        verbose=1,
    )


def tearDownModule():
    global mol
    mol.stdout.close()
    del mol


def benchmark_with_cpu(mol, xc, nstates=3, lindep=1.0e-12, tda=False):
    mf = dft.UKS(mol, xc=xc).to_gpu().run()
    if tda:
        td = mf.TDA()
    else:
        td = mf.TDDFT()
    mo_occ = mf.mo_occ
    occidxa = np.where(mo_occ[0]>0)[0]
    occidxb = np.where(mo_occ[1]>0)[0]
    viridxa = np.where(mo_occ[0]==0)[0]
    viridxb = np.where(mo_occ[1]==0)[0]
    nocca = len(occidxa)
    noccb = len(occidxb)
    nvira = len(viridxa)
    nvirb = len(viridxb)

    tdgrad_gpu = gpu4pyscf.grad.tduks.Gradients(td)
    gpu_gradient = cal_analytic_gradient(mol, td, tdgrad_gpu, nocca, nvira, noccb, nvirb, tda)

    tdgrad_cpu = tdgrad_gpu.to_cpu()
    cpu_gradient = cal_analytic_gradient(mol, td, tdgrad_cpu, nocca, nvira, noccb, nvirb, tda)

    return cpu_gradient, gpu_gradient


def benchmark_with_finite_diff(
        mol_input, xc, delta=0.1, nstates=3, lindep=1.0e-12, tda=False, tol=1e-5,
        coords_indices=None):

    mol = mol_input.copy()
    mf = dft.UKS(mol, xc=xc).to_gpu()
    mf.grids.level = 9
    mf.grids.prune = None
    mf.run()
    mo_occ = mf.mo_occ
    occidxa = np.where(mo_occ[0] > 0)[0]
    occidxb = np.where(mo_occ[1] > 0)[0]
    viridxa = np.where(mo_occ[0] == 0)[0]
    viridxb = np.where(mo_occ[1] == 0)[0]
    nocca = len(occidxa)
    noccb = len(occidxb)
    nvira = len(viridxa)
    nvirb = len(viridxb)

    if tda:
        td = gpu4pyscf.tdscf.uks.TDA(mf)
    else:
        td = gpu4pyscf.tdscf.uks.TDDFT(mf)
    assert td.device == "gpu"
    tdgrad = gpu4pyscf.grad.tduks.Gradients(td)

    gradient_ana = cal_analytic_gradient(mol, td, tdgrad, nocca, nvira, noccb, nvirb, tda)

    coords = mol.atom_coords(unit="Ang") * 1.0
    if coords_indices is None:
        coords_indices = [[0, 2], [2, 1]]
    for i, j in coords_indices:
        coords_new = coords * 1.0
        coords_new[i, j] += delta
        mol.set_geom_(coords_new, unit="Ang")
        mol.build()
        mf_add = dft.UKS(mol, xc=xc).to_gpu()
        mf_add.grids.level = 9
        mf_add.grids.prune = None
        mf_add.run()
        if tda:
            td_add = gpu4pyscf.tdscf.uks.TDA(mf_add)
            a, b = td_add.get_ab()
            e1 = diagonalize_tda(a)[0]
        else:
            td_add = gpu4pyscf.tdscf.uks.TDDFT(mf_add)
            a, b = td_add.get_ab()
            e1 = diagonalize(a, b)[0]
        e_add = e1[0] + mf_add.e_tot

        coords_new = coords * 1.0
        coords_new[i, j] -= delta
        mol.set_geom_(coords_new, unit="Ang")
        mol.build()
        mf_minus = dft.UKS(mol, xc=xc).to_gpu()
        mf_minus.grids.level = 9
        mf_minus.grids.prune = None
        mf_minus.run()
        if tda:
            td_minus = gpu4pyscf.tdscf.uks.TDA(mf_minus)
            a, b = td_minus.get_ab()
            e1 = diagonalize_tda(a)[0]
        else:
            td_minus = gpu4pyscf.tdscf.uks.TDDFT(mf_minus)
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
    mf = dft.UKS(mol, xc="wb97m-v").to_gpu()
    mf.grids.atom_grid = (99, 590)
    mf.nlcgrids.atom_grid = (50, 194)
    if grids is not None:
        for g, (coords, weights) in zip((mf.grids, mf.nlcgrids), grids):
            g.coords = coords.copy()
            g.weights = weights.copy()
    mf.conv_tol = 1e-12
    mf.kernel()
    td = mf.TDA() if tda else mf.TDDFT()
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


class KnownValues(unittest.TestCase):
    @unittest.skipIf(num_devices > 1, '')
    def test_grad_b3lyp_tda_spinconserving_ecp_cpu(self):
        mol_ecp = pyscf.M(atom=atom_ecp, basis="def2-svp", ecp={"I": "def2-svp"},
                          charge=1, spin=1, output="/dev/null", verbose=1)
        _check_grad(mol_ecp, xc="b3lyp", tol=1e-8, tda=True, method="cpu")
        mol_ecp.stdout.close()

    @unittest.skipIf(num_devices > 1, '')
    def test_grad_svwn_tda_spinconserving_cpu(self):
        grad_gpu = _check_grad(mol, xc="svwn", tol=3e-9, tda=True, method="cpu")
        ref = np.array([[-2.0794644047642e-15,  4.5819012821773e-15, -1.9469159367525e-02],
                        [ 1.4221709874715e-15,  8.7651533026291e-02, 9.7281692163176e-03],
                        [ 2.3835180549259e-16, -8.7651533026297e-02, 9.7281692163202e-03]])
        assert abs(grad_gpu - ref).max() < 1e-5

    # def test_grad_svwn_tda_spinconserving_numerical(self):
    #     _check_grad(mol, xc="svwn", tol=1e-4, tda=True, method="numerical")

    # def test_grad_svwn_tddft_spinconserving_cpu(self):
    #     _check_grad(mol, xc="svwn", tol=5e-10, lindep=1.0e-6, tda=False, method="cpu")

    # def test_grad_svwn_tddft_spinconserving_numerical(self):
    #     _check_grad(mol, xc="svwn", tol=1e-4, lindep=1.0e-6, tda=False, method="numerical")

    # def test_grad_camb3lyp_tda_spinconserving_cpu(self):
    #     _check_grad(mol, xc="camb3lyp", tol=5e-10, tda=True, method="cpu")

    # def test_grad_camb3lyp_tda_spinconserving_numerical(self):
    #     _check_grad(mol, xc="camb3lyp", tol=1e-4, tda=True, method="numerical")

    @unittest.skipIf(num_devices > 1, '')
    def test_grad_camb3lyp_tddft_spinconserving_cpu(self):
        grad_gpu = _check_grad(mol, xc="camb3lyp", tol=1e-8, lindep=1.0e-6, tda=False, method="cpu")
        ref = np.array([[ 1.2806734534785e-15,  7.1845049781507e-16, -3.2202363698306e-02],
                        [ 3.5389179533110e-16,  8.1587356526278e-02, 1.6158866805799e-02],
                        [-1.2390408489041e-15, -8.1587356526278e-02, 1.6158866805799e-02]]),
        assert abs(grad_gpu - ref).max() < 1e-5

    @pytest.mark.slow
    def test_grad_camb3lyp_tddft_spinconserving_numerical(self):
        _check_grad(mol, xc="camb3lyp", tol=1e-4, lindep=1.0e-6, tda=False, method="numerical")

    # def test_grad_tpss_tda_spinconserving_cpu(self):
    #     _check_grad(mol, xc="tpss", tol=5e-10, tda=True, method="cpu")

    # def test_grad_tpss_tda_spinconserving_numerical(self):
    #     _check_grad(mol, xc="tpss", tol=1e-4, tda=True, method="numerical")

    def test_grad_tpss_tddft_spinconserving_cpu(self):
        grad_gpu = _check_grad(mol, xc="tpss", tol=1e-8, lindep=1.0e-6, tda=False, method="cpu")
        ref = np.array([[-4.2722779824142e-17, -3.0776023531359e-16, -3.0481025320633e-02],
                        [-7.9268161204927e-17,  8.4960579376783e-02, 1.5081140720682e-02],
                        [-9.2707685336625e-16, -8.4960579376777e-02, 1.5081140720683e-02]])
        assert abs(grad_gpu - ref).max() < 1e-5

    # def test_grad_tpss_tddft_spinconserving_numerical(self):
    #     _check_grad(mol, xc="tpss", tol=1e-4, lindep=1.0e-6, tda=False, method="numerical")

    # The gradients of VV10 functionals: the VV10 potential of the ground-state
    # Fock matrix, and excitation energies without the VV10 kernel
    # (exclude_nlc = True), as for RKS
    @pytest.mark.slow
    def test_grad_wb97mv_tda_spinconserving_numerical(self):
        _check_vv10_grad(mol, tda=True)

    @pytest.mark.slow
    def test_grad_wb97mv_tddft_spinconserving_numerical(self):
        _check_vv10_grad(mol, tda=False)

    # The grid response (grid_response = True), as in test_tdrks_grad. The first
    # excited state of H2O+ (the beta 3a1 -> 1b1 excitation into the hole) has
    # a large one: O z is 1.3e-3 off without it. The references: the CPU's.
    def test_grid_response_tda(self):
        dg = _check_grid_response("b3lyp", charge=1)
        assert abs(dg[0, 2] - -1.3118546244e-03) < 1e-8

    def test_grid_response_tddft_mgga(self):
        dg = _check_grid_response("tpss", tda=False, charge=1)
        assert abs(dg[0, 2] - 3.3118013520e-04) < 1e-7

    def test_grid_response_vv10(self):
        dg = _check_grid_response("wb97m-v", charge=1, nlcgrids=(14, 50))
        assert abs(dg[0, 2] - -1.8387214174e-03) < 1e-7

    def test_cphf_nlcgrids_level(self):
        # As in test_tdrks_grad: the VV10 part of the Z-vector's response on
        # coarser grids, for the cation
        pmol = pyscf.M(atom=atom, basis="631g", charge=1, spin=1, verbose=0)
        mf = dft.UKS(pmol, xc="wb97m-v").to_gpu()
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

    def test_vv10_kernel_follows_exclude_nlc(self):
        # The UKS response had the VV10 kernel whatever exclude_nlc said
        mf = dft.UKS(mol, xc="wb97m-v").to_gpu()
        mf.grids.atom_grid = (50, 194)
        mf.nlcgrids.atom_grid = (26, 110)
        mf.kernel()
        e = mf.TDA().run(nstates=3, conv_tol=1e-7).e
        mf.nlc = False
        e_ref = mf.TDA().run(nstates=3, conv_tol=1e-7).e
        assert abs(e - e_ref).max() < 1e-7


if __name__ == "__main__":
    print("Full Tests for TD-UKS Gradient")
    unittest.main()
