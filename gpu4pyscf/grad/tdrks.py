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


from functools import reduce
import cupy as cp
import numpy as np
from pyscf import lib, gto
from gpu4pyscf.lib import logger
from gpu4pyscf.lib.cupy_helper import contract, add_sparse, tag_array
from gpu4pyscf.df import int3c2e
from gpu4pyscf.df.df_jk import (
    _tag_factorize_dm, _DFHF, _make_factorized_dm, _aggregate_dm_factor_l)
from gpu4pyscf.dft import numint
from pyscf.dft.numint import NumInt as numint_cpu
from gpu4pyscf.scf import cphf
from gpu4pyscf.grad import rhf as rhf_grad
from gpu4pyscf.grad import rks as rks_grad
from gpu4pyscf.grad import tdrhf
from gpu4pyscf.tdscf.rhf import TDA
import os


def grad_elec(td_grad, x_y, singlet=True, atmlst=None, verbose=logger.INFO,
              with_solvent=False):
    """
    Electronic part of TDA, TDDFT nuclear gradients

    Args:
        td_grad : grad.tdrhf.Gradients or grad.tdrks.Gradients object.

        x_y : a two-element list of cp arrays
            TDDFT X and Y amplitudes. If Y is set to 0, this function computes
            TDA energy gradients.

    Kwargs:
        with_solvent :
            Include the response of solvent in the gradients of the electronic
            energy.
    """
    if singlet is None:
        singlet = True
    log = logger.new_logger(td_grad, verbose)
    time0 = logger.init_timer(td_grad)

    mol = td_grad.mol
    mf = td_grad.base._scf
    mo_coeff = cp.asarray(mf.mo_coeff)
    mo_energy = cp.asarray(mf.mo_energy)
    mo_occ = cp.asarray(mf.mo_occ)
    nao, nmo = mo_coeff.shape
    orbo = mo_coeff[:, mo_occ > 0]
    orbv = mo_coeff[:, mo_occ ==0]
    nocc = orbo.shape[1]
    nvir = orbv.shape[1]
    x, y = x_y
    x = cp.asarray(x)
    is_tda = isinstance(td_grad.base, TDA)
    if is_tda:
        xpy = xmy = x.reshape(nocc, nvir).T
    else:
        y = cp.asarray(y)
        xpy = (x + y).reshape(nocc, nvir).T
        xmy = (x - y).reshape(nocc, nvir).T
    dvv = contract("ai,bi->ab", xpy, xpy) + contract("ai,bi->ab", xmy, xmy)  # 2 T_{ab}
    doo = -contract("ai,aj->ij", xpy, xpy) - contract("ai,aj->ij", xmy, xmy)  # 2 T_{ij}
    dmxpy = _make_factorized_dm(orbv.dot(xpy), orbo, symmetrize=0)  # (X+Y) in ao basis
    dmxmy = _make_factorized_dm(orbv.dot(xmy), orbo, symmetrize=0)  # (X-Y) in ao basis
    dmzoo = reduce(cp.dot, (orbo, doo, orbo.T))  # T_{ij}*2 in ao basis
    dmzoo += reduce(cp.dot, (orbv, dvv, orbv.T))  # T_{ij}*2 + T_{ab}*2 in ao basis
    if with_solvent:
        td_grad._dmxpy = dmxpy
    t_debug_1 = log.timer_silent(*time0)[2]
    ni = mf._numint
    ni.libxc.test_deriv_order(mf.xc, 3, raise_error=True)
    omega, alpha, hyb = ni.rsh_and_hybrid_coeff(mf.xc, mol.spin)
    with_nlc = _check_nlc(td_grad)
    f1vo, f1oo, vxc1, k1ao = _contract_xc_kernel(td_grad, mf.xc, dmxpy, dmzoo, True, True, singlet)
    nlc_kept = []
    # the VV10 responses (f_t and S) at the points of the two _vv10_terms below,
    # which the grid response takes (those of rho_P are half their sums)
    nlc_f_t = [] if td_grad.grid_response else None
    if with_nlc:
        # The VV10 response of the difference density (of the total density
        # 2 dmzoo, as f1oo) and the derivatives of the ground-state VV10
        # potential (as vxc1), see _vv10_terms
        f1oo_nlc, vxc1_nlc = _vv10_terms(td_grad, dmzoo[None] * 2, True, nlc_kept, nlc_f_t)
        f1oo += f1oo_nlc[0]
        vxc1[1:] += vxc1_nlc[1:]
        f1oo_nlc = vxc1_nlc = None
    t_debug_2 = log.timer_silent(*time0)[2]
    with_k = ni.libxc.is_hybrid_xc(mf.xc)
    if with_k:
        if not isinstance(mf, _DFHF):
            dm = cp.stack([dmzoo, dmxpy, dmxmy])
            vj, vk = mf.get_jk(mol, dm, hermi=0)
            vk *= hyb
            vj = [vj[0], vj[1]*2]
            vk = [vk[0], vk[1]+vk[1].T, vk[2]-vk[2].T]
            if omega != 0:
                vk1 = mf.get_k(mol, dm, hermi=0, omega=omega)
                vk1 *= alpha - hyb
                vk[0] += vk1[0]
                vk[1] += vk1[1]+vk1[1].T
                vk[2] += vk1[2]-vk1[2].T
        else:
            dmzoo = _tag_factorize_dm(dmzoo, hermi=1)
            vj0, vk0 = mf.get_jk(mol, dmzoo, hermi=1)
            vk0 *= hyb
            if omega != 0:
                vk0 += mf.get_k(mol, dmzoo, hermi=1, omega=omega) * (alpha - hyb)
            if is_tda:
                vj, vk = mf.get_jk(mol, dmxpy, hermi=0)
                vk *= hyb
                vj = [vj0, vj*2]
                vk = [vk0, vk+vk.T, vk-vk.T]
                if omega != 0:
                    vk1 = mf.get_k(mol, dmxpy, hermi=0, omega=omega)
                    vk1 *= alpha - hyb
                    vk[1] += vk1+vk1.T
                    vk[2] += vk1-vk1.T
            else:
                dm = _aggregate_dm_factor_l([dmxpy, dmxmy])
                vj, vk = mf.get_jk(mol, dm, hermi=0)
                vk *= hyb
                vj = [vj0, vj[0]*2]
                vk = [vk0, vk[0]+vk[0].T, vk[1]-vk[1].T]
                if omega != 0:
                    vk1 = mf.get_k(mol, dm, hermi=0, omega=omega)
                    vk1 *= alpha - hyb
                    vk[1] += vk1[0]+vk1[0].T
                    vk[2] += vk1[1]-vk1[1].T
        dm = vj0 = vk0 = vk1 = None
        dmzoo = dmzoo.view(cp.ndarray)

        veff0doo = vj[0] * 2 - vk[0] + f1oo[0] + k1ao[0] * 2
        if with_solvent:
            veff0doo += td_grad.solvent_response(dmzoo)
        wvo = reduce(cp.dot, (orbv.T, veff0doo, orbo)) * 2
        if singlet:
            veff = vj[1] * 2 - vk[1] + f1vo[0] * 2
        else:
            veff = f1vo[0] - vk[1]
        if with_solvent:
            veff += td_grad.solvent_response(dmxpy + dmxpy.T)
        veff0mop = reduce(cp.dot, (mo_coeff.T, veff, mo_coeff))
        wvo -= contract("ki,ai->ak", veff0mop[:nocc, :nocc], xpy) * 2
        wvo += contract("ac,ai->ci", veff0mop[nocc:, nocc:], xpy) * 2
        veff = -vk[2]
        veff0mom = reduce(cp.dot, (mo_coeff.T, veff, mo_coeff))
        wvo -= contract("ki,ai->ak", veff0mom[:nocc, :nocc], xmy) * 2
        wvo += contract("ac,ai->ci", veff0mom[nocc:, nocc:], xmy) * 2
    else:
        vj = mf.get_j(mol, cp.stack([dmzoo, dmxpy+dmxpy.T]), hermi=1)

        veff0doo = vj[0] * 2 + f1oo[0] + k1ao[0] * 2
        wvo = reduce(cp.dot, (orbv.T, veff0doo, orbo)) * 2
        if singlet:
            veff = vj[1] * 2 + f1vo[0] * 2
        else:
            veff = f1vo[0]
        veff0mop = reduce(cp.dot, (mo_coeff.T, veff, mo_coeff))
        wvo -= contract("ki,ai->ak", veff0mop[:nocc, :nocc], xpy) * 2
        wvo += contract("ac,ai->ci", veff0mop[nocc:, nocc:], xpy) * 2
        veff0mom = cp.zeros((nmo, nmo))
    t_debug_3 = log.timer_silent(*time0)[2]

    if td_grad.ris_zvector_solver:
        log.note('Use ris-approximated Z-vector solver')
        from gpu4pyscf.dft import rks
        from gpu4pyscf.tdscf.ris import get_auxmol
        from gpu4pyscf.grad import tdrks_ris
        from gpu4pyscf.tdscf.ris import RisBase
        tdris = RisBase(mf)
        theta = tdris.theta
        J_fit = tdris.J_fit
        K_fit = tdris.K_fit
        auxmol_J = get_auxmol(mol=mol, theta=theta, fitting_basis=J_fit)
        if K_fit == J_fit and (omega == 0 or omega is None):
            auxmol_K = auxmol_J
        else:
            auxmol_K = get_auxmol(mol=mol, theta=theta, fitting_basis=K_fit)
        mf_J = rks.RKS(mol).density_fit()
        mf_J.with_df.auxmol = auxmol_J
        mf_K = rks.RKS(mol).density_fit()
        mf_K.with_df.auxmol = auxmol_K
        vresp = tdrks_ris.gen_response_ris(mf, mf_J, mf_K, mo_coeff, mo_occ, singlet=None, hermi=1)
        assert getattr(mf, 'with_solvent', None) is None, 'with_solvent is not supported for ris-approximated Z-vector solver'
    else:
        log.note('Use standard Z-vector solver')
        # The orbital response of the ground state has the VV10 kernel whether
        # or not the excitation energies have it (exclude_nlc); on coarser grids
        # with cphf_nlcgrids_level (_zvector_response_scf)
        with lib.temporary_env(td_grad.base, exclude_nlc=False,
                               _scf=_zvector_response_scf(td_grad, mf)):
            vresp = td_grad.base.gen_response(singlet=None, hermi=1)

    def fvind(x):
        x = orbv.dot(x.reshape(nvir,nocc)) * 2 # *2 for double occupency
        dm = _make_factorized_dm(x, orbo, symmetrize=1)
        v1ao = vresp(dm)
        return reduce(cp.dot, (orbv.T, v1ao, orbo)).ravel()

    z1 = cphf.solve(
        fvind,
        mo_energy,
        mo_occ,
        wvo,
        max_cycle=td_grad.cphf_max_cycle,
        tol=td_grad.cphf_conv_tol)[0]
    time1 = log.timer('Z-vector using CPHF solver', *time0)
    t_debug_4 = log.timer_silent(*time0)[2]

    z1 = z1.reshape(nvir, nocc)
    z1aoS = _make_factorized_dm(orbv.dot(z1), orbo, symmetrize=1)
    veff = vresp(z1aoS)

    im0 = cp.zeros((nmo, nmo))
    im0[:nocc, :nocc] = reduce(cp.dot, (orbo.T, veff0doo + veff, orbo))
    im0[:nocc, :nocc] += contract("ak,ai->ki", veff0mop[nocc:, :nocc], xpy)
    im0[:nocc, :nocc] += contract("ak,ai->ki", veff0mom[nocc:, :nocc], xmy)
    im0[nocc:, nocc:] =  contract("ci,ai->ac", veff0mop[nocc:, :nocc], xpy)
    im0[nocc:, nocc:] += contract("ci,ai->ac", veff0mom[nocc:, :nocc], xmy)
    im0[nocc:, :nocc] =  contract("ki,ai->ak", veff0mop[:nocc, :nocc], xpy) * 2
    im0[nocc:, :nocc] += contract("ki,ai->ak", veff0mom[:nocc, :nocc], xmy) * 2

    zeta = (mo_energy[:,cp.newaxis] + mo_energy)*0.5
    zeta[nocc:, :nocc] = mo_energy[:nocc]
    zeta[:nocc, nocc:] = mo_energy[nocc:]
    dm1 = cp.zeros((nmo, nmo))
    dm1[:nocc, :nocc] = doo
    dm1[nocc:, nocc:] = dvv
    dm1[nocc:, :nocc] = z1
    dm1[:nocc, :nocc] += cp.eye(nocc) * 2  # for ground state
    im0 = reduce(cp.dot, (mo_coeff, im0 + zeta * dm1, mo_coeff.T))
    t_debug_5 = log.timer_silent(*time0)[2]

    # Initialize hcore_deriv with the underlying SCF object because some
    # extensions (e.g. QM/MM, solvent) modifies the SCF object only.
    mf_grad = td_grad.base._scf.nuc_grad_method()

    dmz1doo = z1aoS*.5 + dmzoo
    if with_solvent:
        td_grad._dmz1doo = dmz1doo
    oo0 = _make_factorized_dm(orbo*2, orbo, symmetrize=0) # *2 for double occupancy

    h1 = cp.asarray(mf_grad.get_hcore(mol))  # without 1/r like terms
    s1 = cp.asarray(mf_grad.get_ovlp(mol))
    dm_correlated = dmz1doo + oo0
    dh_ground_and_td = rhf_grad.contract_h1e_dm(mol, h1, dm_correlated, hermi=1)
    ds = rhf_grad.contract_h1e_dm(mol, s1, im0, hermi=0)

    dh1e_ground_and_td = int3c2e.get_dh1e(mol, dm_correlated)  # 1/r like terms
    if len(mol._ecpbas) > 0:
        ecp_atoms = np.unique(mol._ecpbas[:, gto.ATOM_OF])
        dh1e_ground_and_td[ecp_atoms] += rhf_grad.get_dh1e_ecp(mol, dm_correlated)  # 1/r like terms

    if mol._pseudo:
        raise NotImplementedError("Pseudopotential gradient not supported for molecular system yet")
    t_debug_6 = log.timer_silent(*time0)[2]

    k_factor = None
    if not is_tda:
        j_factor = [1., 4.,  0.]
        if not singlet:
            j_factor[1] = 0
        if with_k:
            k_factor = np.array([1., 4., -4.])
        dms = [[_tag_factorize_dm(oo0+dmz1doo*2., hermi=1), oo0],
               [dmxpy, dmxpy + dmxpy.T],
               [dmxmy, dmxmy - dmxmy.T]]
    else:
        j_factor = [1., 8.]
        if not singlet:
            j_factor[1] = 0
        if with_k:
            k_factor = np.array([1., 8.])
        dmxpy_T = tag_array(dmxpy.T, factor_l=dmxpy.factor_r,
                            factor_r=dmxpy.factor_l)
        dms = [[_tag_factorize_dm(oo0+dmz1doo*2., hermi=1), oo0],
               [dmxpy, dmxpy_T]]

    if with_k:
        ejk = td_grad.jk_energies_per_atom(
            dms, j_factor, k_factor*hyb, sum_results=True)
    else:
        ejk = td_grad.jk_energies_per_atom(
            dms, j_factor, None, sum_results=True)

    if with_k and omega != 0:
        j_factor = None
        beta = alpha - hyb
        ejk += td_grad.jk_energies_per_atom(
            dms, j_factor, k_factor*beta, omega=omega, sum_results=True)
    t_debug_7 = log.timer_silent(*time0)[2]
    time1 = log.timer('2e AO integral derivatives', *time1)

    fxcz1 = _contract_xc_kernel(td_grad, mf.xc, z1aoS*.5, None, False, False, True)[0]
    if with_nlc:
        # the VV10 response of the orbital response (of the total density
        # z1aoS, as fxcz1)
        fxcz1 += _vv10_terms(td_grad, z1aoS.view(cp.ndarray)[None], False, nlc_kept,
                             nlc_f_t)[0][0]
    de_grid = None
    if td_grad.grid_response:
        t_grid = log.init_timer()
        de_grid = _grid_response(td_grad, oo0, dmz1doo, dmxpy, singlet)
        if with_nlc:
            # rho_P = rho[2 dmzoo + z1aoS] / 2
            f_t = [(x[0] + y[0]) * .5 for x, y in zip(*nlc_f_t)]
            de_grid += _vv10_grid_response(td_grad, dmz1doo, nlc_kept, f_t)
        log.timer('grid response', *t_grid)
    nlc_kept = nlc_f_t = None
    t_debug_8 = log.timer_silent(*time0)[2]
    veff1_0 = vxc1[1:]
    veff1_1 = (f1oo[1:] + fxcz1[1:] + k1ao[1:] * 2) * 2  # *2 for dmz1doo+dmz1oo.T
    if singlet:
        veff1_2 = f1vo[1:] * 2
    else:
        veff1_2 = f1vo[1:]

    de = dh_ground_and_td + cp.asnumpy(dh1e_ground_and_td) - ds + ejk
    dveff1_0 = rhf_grad.contract_h1e_dm(mol, veff1_0, dm_correlated, hermi=0)
    dveff1_1 = rhf_grad.contract_h1e_dm(mol, veff1_1, oo0, hermi=1) * .25
    dveff1_2 = rhf_grad.contract_h1e_dm(mol, veff1_2, dmxpy, hermi=0) * 2
    de += dveff1_0 + dveff1_1 + dveff1_2
    if de_grid is not None:
        de += de_grid
    if atmlst is not None:
        de = de[atmlst]
    t_debug_9 = log.timer_silent(*time0)[2]
    if log.verbose >= logger.DEBUG:
        time_list = [0, t_debug_1, t_debug_2, t_debug_3, t_debug_4, t_debug_5, t_debug_6, t_debug_7, t_debug_8, t_debug_9]
        time_list = [time_list[i+1] - time_list[i] for i in range(len(time_list) - 1)]
        for i, t in enumerate(time_list):
            logger.note(td_grad, f"Time for step {i}: {t*1e-3:.5f}s")
    return de


# dmvo, dmoo in AO-representation
# Note spin-trace is applied for fxc, kxc
def _contract_xc_kernel(td_grad, xc_code, dmvo, dmoo=None,
            with_vxc=True, with_kxc=True, singlet=True, with_nac=False, dmvo_2=None):
    mol = td_grad.mol
    mf = td_grad.base._scf
    grids = mf.grids

    ni = mf._numint
    xctype = ni._xc_type(xc_code)

    mo_coeff = mf.mo_coeff
    mo_occ = mf.mo_occ
    nao, nmo = mo_coeff.shape
    shls_slice = (0, mol.nbas)
    ao_loc = mol.ao_loc_nr()

    opt = getattr(ni, "gdftopt", None)
    if opt is None:
        ni.build(mol, grids.coords)
        opt = ni.gdftopt
    _sorted_mol = opt._sorted_mol
    mo_coeff = opt.sort_orbitals(mo_coeff, axis=[0])

    # dmvo ~ reduce(cp.dot, (orbv, Xai, orbo.T))
    dmvo = (dmvo + dmvo.T) * 0.5  # because K_{ia,jb} == K_{ia,bj}
    dmvo = opt.sort_orbitals(dmvo, axis=[0, 1])

    f1vo = cp.zeros((4, nao, nao))  # 0th-order, d/dx, d/dy, d/dz
    deriv = 2
    if dmoo is not None:
        f1oo = cp.zeros((4, nao, nao))
        dmoo = opt.sort_orbitals(dmoo, axis=[0, 1])
    else:
        f1oo = None
    if with_vxc:
        v1ao = cp.zeros((4, nao, nao))
    else:
        v1ao = None
    if with_kxc:
        k1ao = cp.zeros((4, nao, nao))
        deriv = 3
        if with_nac:
            assert dmvo_2 is not None
            dmvo_2 = (dmvo_2 + dmvo_2.T) * 0.5  # because K_{ia,jb} == K_{ia,bj}
            dmvo_2 = opt.sort_orbitals(dmvo_2, axis=[0, 1])
    else:
        k1ao = None

    if xctype == "HF":
        return f1vo, f1oo, v1ao, k1ao
    elif xctype == "LDA":
        fmat_, ao_deriv = _lda_eval_mat_, 1
    elif xctype == "GGA":
        fmat_, ao_deriv = _gga_eval_mat_, 2
    elif xctype == "MGGA":
        fmat_, ao_deriv = _mgga_eval_mat_, 2
        if not getattr(td_grad, 'grid_response', False):
            logger.warn(td_grad, "TDRKS-MGGA Gradients may be inaccurate due to grids response "
                        "(grid_response = True adds it)")
    else:
        raise NotImplementedError(f"td-rks for functional {xc_code}")

    if (not td_grad.base.exclude_nlc) and mf.do_nlc():
        raise NotImplementedError("TDDFT gradient with NLC contribution is not supported yet. "
                                  "Please set exclude_nlc field of tdscf object to True, "
                                  "which will turn off NLC contribution in the whole TDDFT calculation.")

    if singlet:
        for ao, mask, weight, coords in ni.block_loop(_sorted_mol, grids, nao, ao_deriv):
            if xctype == "LDA":
                ao0 = ao[0]
            else:
                ao0 = ao
            mo_coeff_mask = mo_coeff[mask, :]
            rho = ni.eval_rho2(_sorted_mol, ao0, mo_coeff_mask, mo_occ, mask, xctype, with_lapl=False)
            vxc, fxc, kxc = ni.eval_xc_eff(xc_code, rho, deriv, xctype=xctype, spin=0)[1:]
            dmvo_mask = dmvo[mask[:, None], mask]
            rho1 = (
                ni.eval_rho(_sorted_mol, ao0, dmvo_mask, mask, xctype, hermi=1, with_lapl=False) * 2
            )  # *2 for alpha + beta
            if xctype == "LDA":
                rho1 = rho1[cp.newaxis].copy()
            tmp = contract("yg,xyg->xg", rho1, fxc)
            wv = contract("xg,g->xg", tmp, weight)
            tmp = None
            fmat_(_sorted_mol, f1vo, ao, wv, mask, shls_slice, ao_loc)

            if dmoo is not None:
                dmoo_mask = dmoo[mask[:, None], mask]
                rho2 = ni.eval_rho(_sorted_mol, ao0, dmoo_mask, mask, xctype, hermi=1, with_lapl=False) * 2
                if xctype == "LDA":
                    rho2 = rho2[cp.newaxis].copy()
                tmp = contract("yg,xyg->xg", rho2, fxc)
                wv = contract("xg,g->xg", tmp, weight)
                tmp = None
                fmat_(_sorted_mol, f1oo, ao, wv, mask, shls_slice, ao_loc)
            if with_vxc:
                fmat_(_sorted_mol, v1ao, ao, vxc * weight, mask, shls_slice, ao_loc)
            if with_kxc:
                if with_nac:
                    dmvo_2_mask = dmvo_2[mask[:, None], mask]
                    rho_dmvo_2 = (
                        ni.eval_rho(_sorted_mol, ao0, dmvo_2_mask, mask, xctype, hermi=1, with_lapl=False) * 2
                    )  # *2 for alpha + beta
                    if xctype == "LDA":
                        rho_dmvo_2 = rho_dmvo_2[cp.newaxis].copy()
                    tmp = contract("yg,xyzg->xzg", rho1, kxc)
                    tmp = contract("zg,xzg->xg", rho_dmvo_2, tmp)
                    wv = contract("xg,g->xg", tmp, weight)
                    tmp = None
                    fmat_(_sorted_mol, k1ao, ao, wv, mask, shls_slice, ao_loc)
                else:
                    tmp = contract("yg,xyzg->xzg", rho1, kxc)
                    tmp = contract("zg,xzg->xg", rho1, tmp)
                    wv = contract("xg,g->xg", tmp, weight)
                    tmp = None
                    fmat_(_sorted_mol, k1ao, ao, wv, mask, shls_slice, ao_loc)
    else:
        for ao, mask, weight, coords in ni.block_loop(_sorted_mol, grids, nao, ao_deriv):
            if xctype == "LDA":
                ao0 = ao[0]
            else:
                ao0 = ao
            mo_coeff_mask = mo_coeff[mask, :]
            rho = ni.eval_rho2(_sorted_mol, ao0, mo_coeff_mask, mo_occ, mask, xctype, with_lapl=False)
            rho *= 0.5
            rho = cp.repeat(rho[cp.newaxis], 2, axis=0)
            vxc, fxc, kxc = ni.eval_xc_eff(xc_code, rho, deriv, xctype=xctype, spin=1)[1:]
            # fxc_t couples triplet excitation amplitudes
            # 1/2 int (tia - tIA) fxc (tjb - tJB) = tia fxc_t tjb
            fxc_t = fxc[:, :, 0] - fxc[:, :, 1]
            fxc_t = fxc_t[0] - fxc_t[1]
            dmvo_mask = dmvo[mask[:, None], mask]
            rho1 = ni.eval_rho(_sorted_mol, ao0, dmvo_mask, mask, xctype, hermi=1, with_lapl=False)
            if xctype == "LDA":
                rho1 = rho1[cp.newaxis].copy()
            tmp = contract("yg,xyg->xg", rho1, fxc_t)
            wv = contract("xg,g->xg", tmp, weight)
            tmp = None
            fmat_(_sorted_mol, f1vo, ao, wv, mask, shls_slice, ao_loc)

            if dmoo is not None:
                # fxc_s == 2 * fxc of spin restricted xc kernel
                # provides f1oo to couple the interaction between first order MO
                # and density response of tddft amplitudes, which is described by dmoo
                fxc_s = fxc[0, :, 0] + fxc[0, :, 1]
                dmoo_mask = dmoo[mask[:, None], mask]
                rho2 = ni.eval_rho(_sorted_mol, ao0, dmoo_mask, mask, xctype, hermi=1, with_lapl=False)
                if xctype == "LDA":
                    rho2 = rho2[cp.newaxis].copy()
                tmp = contract("yg,xyg->xg", rho2, fxc_s)
                wv = contract("xg,g->xg", tmp, weight)
                tmp = None
                fmat_(_sorted_mol, f1oo, ao, wv, mask, shls_slice, ao_loc)
            if with_vxc:
                vxc = vxc[0]
                fmat_(_sorted_mol, v1ao, ao, vxc * weight, mask, shls_slice, ao_loc)
            if with_kxc:
                # kxc in terms of the triplet coupling
                # 1/2 int (tia - tIA) kxc (tjb - tJB) = tia kxc_t tjb
                kxc = kxc[0, :, 0] - kxc[0, :, 1]
                kxc = kxc[:, :, 0] - kxc[:, :, 1]
                tmp = contract("yg,xyzg->xzg", rho1, kxc)
                tmp = contract("zg,xzg->xg", rho1, tmp)
                wv = contract("xg,g->xg", tmp, weight)
                tmp = None
                fmat_(_sorted_mol, k1ao, ao, wv, mask, shls_slice, ao_loc)

    f1vo[1:] *= -1
    f1vo = opt.unsort_orbitals(f1vo, axis=[1, 2])
    if f1oo is not None:
        f1oo[1:] *= -1
        f1oo = opt.unsort_orbitals(f1oo, axis=[1, 2])
    if v1ao is not None:
        v1ao[1:] *= -1
        v1ao = opt.unsort_orbitals(v1ao, axis=[1, 2])
    if k1ao is not None:
        k1ao[1:] *= -1
        k1ao = opt.unsort_orbitals(k1ao, axis=[1, 2])

    return f1vo, f1oo, v1ao, k1ao


def _check_nlc(td_grad):
    '''Whether the gradients take the VV10 terms of _vv10_terms. Raises where the
    excitation energies have the VV10 kernel (exclude_nlc = False): the terms of
    that kernel (its derivatives) are not implemented.'''
    if not td_grad.base._scf.do_nlc():
        return False
    if not td_grad.base.exclude_nlc:
        raise NotImplementedError(
            'TDDFT gradients with the VV10 kernel in the excitation energies '
            '(exclude_nlc = False) are not implemented. With exclude_nlc = True '
            '(the default), the gradients include the VV10 terms of the '
            'ground-state Fock matrix.')
    return True


def _raise_if_nlc(td_obj, what):
    '''For the TDDFT derivatives that leave out the VV10 terms of _vv10_terms (the
    VV10 potential of the ground-state Fock matrix, which enters the orbital
    response and the derivative of that Fock matrix): raise for a VV10 functional,
    whose results would lack these terms.'''
    mf = td_obj.base._scf
    if hasattr(mf, 'do_nlc') and mf.do_nlc():
        raise NotImplementedError(
            f'{what} of VV10 functionals ({mf.xc}) are not implemented: the terms of '
            'the VV10 potential of the ground state are missing (the TDA/TDDFT '
            'gradients of grad.tdrks and grad.tduks have them). Without VV10 '
            '(mf.nlc = False) the functional is a different one.')


def _zvector_response_scf(td_grad, mf):
    '''The SCF object of the Z-vector's response (its Krylov cycles and the
    response of the solution): mf, or with td_grad.cphf_nlcgrids_level a copy of
    it whose VV10 grids are those of that level (scf.two_level.coarse_grids of
    mf.nlcgrids), as the Hessians' CPHF takes them (hessian.rks._nlc_response_scf)
    and as pyscf's mf.second_nlcgrids does. The rest of the response, and the
    VV10 terms of the gradient on fixed grids (_vv10_terms), stay on mf's grids.
    Made anew for each gradient, so that a scanner's next geometry has its own.'''
    level = getattr(td_grad, 'cphf_nlcgrids_level', None)
    if level is None or not (hasattr(mf, 'do_nlc') and mf.do_nlc()):
        return mf
    from gpu4pyscf.scf import two_level
    grids = two_level.coarse_grids(mf.nlcgrids, td_grad.mol, level)
    if two_level._same_grids(grids, mf.nlcgrids):
        return mf
    mf_nlc = mf.copy()
    mf_nlc.nlcgrids = grids
    return mf_nlc


def _vv10_f_t(gs, rho_t, gamma_t):
    '''f_rho_t, f_gamma_t [ntrial,ngrids] of the trial densities rho_t, gamma_t
    [ntrial,ngrids] on the points of gs (hessian.rks.get_nlc_response_ground_state):
    the response of the VV10 potential (VXC_vv10nlc_hess_eval_f_t)'''
    import ctypes
    from gpu4pyscf.hessian.rks import libgdft
    rho_t = cp.ascontiguousarray(rho_t.reshape(-1, gs.rho_i.size))
    gamma_t = cp.ascontiguousarray(gamma_t.reshape(-1, gs.rho_i.size))
    ntrial, ngrids = rho_t.shape
    f_rho_t = cp.empty((ntrial, ngrids), order='C')
    f_gamma_t = cp.empty((ntrial, ngrids), order='C')
    stream = cp.cuda.get_current_stream()
    args = (gs.grids_coords, gs.grids_weights, gs.rho_i, gs.omega_i, gs.kappa_i,
            gs.U_i, gs.W_i, gs.A_i, gs.B_i, gs.C_i,
            gs.domega_drho_i, gs.domega_dgamma_i, gs.dkappa_drho_i,
            gs.d2omega_drho2_i, gs.d2omega_dgamma2_i, gs.d2omega_drho_dgamma_i,
            gs.d2kappa_drho2_i, rho_t, gamma_t)
    err = libgdft.VXC_vv10nlc_hess_eval_f_t(
        ctypes.cast(stream.ptr, ctypes.c_void_p),
        ctypes.cast(f_rho_t.data.ptr, ctypes.c_void_p),
        ctypes.cast(f_gamma_t.data.ptr, ctypes.c_void_p),
        *[ctypes.cast(x.data.ptr, ctypes.c_void_p) for x in args],
        ctypes.c_int(ngrids), ctypes.c_int(ntrial))
    if err != 0:
        raise RuntimeError('VXC_vv10nlc_hess_eval_f_t failed')
    return f_rho_t, f_gamma_t

def _vv10_f_t_one(gs, rho_t, gamma_t, with_s=True):
    '''f_rho_t, f_gamma_t [ngrids] of one trial density rho_t, gamma_t [ngrids] on
    the points of gs, as _vv10_f_t but each pair once (VXC_vv10nlc_hess_eval_f_t_one),
    and (with_s) S = rho X0 [ngrids]: the change of rho E (E the pair sums) with the
    trial density at the other point of each pair alone, a part of f_rho_t, which
    the grid response takes (_vv10_grid_response). As pyscf's _VV10HessData.f_t_one.
    hessian.rks.nr_rks_fnlc_mo takes it (with_s=False) for one trial density. A
    compiled library without that kernel: _vv10_f_t and _vv10_f_t_source_two_copies.'''
    import ctypes
    from gpu4pyscf.hessian.rks import libgdft
    if not hasattr(libgdft, 'VXC_vv10nlc_hess_eval_f_t_one'):
        # a compiled library without the kernel
        f_rho_t, f_gamma_t = [x[0] for x in _vv10_f_t(gs, rho_t, gamma_t)]
        if not with_s:
            return f_rho_t, f_gamma_t
        return f_rho_t, f_gamma_t, _vv10_f_t_source_two_copies(gs, rho_t, gamma_t)
    ngrids = gs.rho_i.size
    rho_t = cp.ascontiguousarray(rho_t.reshape(ngrids))
    gamma_t = cp.ascontiguousarray(gamma_t.reshape(ngrids))
    w_rho = gs.grids_weights * gs.rho_i
    a = cp.ascontiguousarray(gs.grids_weights * rho_t)
    b = cp.ascontiguousarray(w_rho * (gs.domega_drho_i * rho_t + gs.domega_dgamma_i * gamma_t))
    c = cp.ascontiguousarray(w_rho * gs.dkappa_drho_i * rho_t)
    w_rho = None
    out = [cp.empty(ngrids) for i in range(3 if with_s else 2)]
    X = cp.empty((3, ngrids))
    stream = cp.cuda.get_current_stream()
    args = (X, gs.grids_coords, gs.omega_i, gs.kappa_i, a, b, c, gs.rho_i,
            gs.U_i, gs.W_i, gs.A_i, gs.B_i, gs.C_i,
            gs.domega_drho_i, gs.domega_dgamma_i, gs.dkappa_drho_i,
            gs.d2omega_drho2_i, gs.d2omega_dgamma2_i, gs.d2omega_drho_dgamma_i,
            gs.d2kappa_drho2_i, rho_t, gamma_t)
    args = [cp.ascontiguousarray(x) for x in args]
    ptrs = [ctypes.cast(x.data.ptr, ctypes.c_void_p) for x in out]
    if not with_s:
        ptrs.append(ctypes.c_void_p(None))  # S = NULL: the kernel leaves it out
    err = libgdft.VXC_vv10nlc_hess_eval_f_t_one(
        ctypes.cast(stream.ptr, ctypes.c_void_p),
        *ptrs, *[ctypes.cast(x.data.ptr, ctypes.c_void_p) for x in args],
        ctypes.c_int(ngrids))
    if err != 0:
        raise RuntimeError('VXC_vv10nlc_hess_eval_f_t_one failed')
    return out

def _vv10_terms(td_grad, dms, with_vxc=False, kept=None, f_t_kept=None):
    '''The VV10 terms of the gradients of excitation energies whose kernel leaves
    VV10 out (exclude_nlc). The orbital energies still come from the ground-state
    Fock matrix with the VV10 potential, so the orbital response (the Z-vector,
    its right-hand side, the energy-weighted density) and the derivative of that
    Fock matrix, contracted with the relaxed density, have VV10 terms; the VV10
    kernel's own derivative does not enter. On mf.nlcgrids, in the form of
    _contract_xc_kernel's f1oo and v1ao:

    Returns (f, v1ao): f[k,0] the VV10 response matrix of the total density
    change dms[k] (symmetric) and f[k,1:] its AO derivatives, with the minus sign
    of the nuclear derivatives (the response potential as
    hessian.rks.nr_rks_fnlc_mo); with_vxc, v1ao[1:] the AO derivatives of the
    ground-state VV10 potential, otherwise None.

    kept: a list that keeps the ground-state part of the VV10 response between
    calls (hessian.rks.get_nlc_response_ground_state). f_t_kept: (one density) a
    list to which the responses at the points of the mask, (f_rho_t, f_gamma_t,
    S) [1,ngrids] (_vv10_f_t_one), are appended.
    '''
    from gpu4pyscf.dft import xc_deriv
    from gpu4pyscf.hessian.rks import get_nlc_response_ground_state
    mol = td_grad.mol
    mf = td_grad.base._scf
    ni = mf._numint
    mo_coeff = cp.asarray(mf.mo_coeff)
    mo_occ = cp.asarray(mf.mo_occ)
    gs = get_nlc_response_ground_state(mf, mol, mo_coeff, mo_occ, kept)
    grids = gs.grids
    opt = gs.opt
    _sorted_mol = opt._sorted_mol
    nao = _sorted_mol.nao
    ngrids_full = grids.coords.shape[0]
    on = cp.nonzero(gs.rho_nonzero_mask)[0]
    dms = opt.sort_orbitals(cp.asarray(dms).reshape(-1, nao, nao), axis=[1, 2])
    nset = len(dms)

    # rho and nabla rho of the dms (and of the ground state) on all points
    rho_t = cp.empty((nset, 4, ngrids_full))
    if with_vxc:
        mo_sorted = opt.sort_orbitals(mo_coeff, axis=[mo_coeff.ndim-2])
        rho0 = cp.empty((4, ngrids_full))
    g1 = 0
    for ao, idx, weight, _ in ni.block_loop(_sorted_mol, grids, deriv=1):
        g0, g1 = g1, g1 + weight.size
        for k in range(nset):
            rho_t[k, :, g0:g1] = numint.eval_rho(
                _sorted_mol, ao, dms[k][idx[:, None], idx], xctype='GGA', hermi=1)
        if with_vxc:
            if mo_sorted.ndim == 2:
                rho0[:, g0:g1] = numint.eval_rho2(
                    _sorted_mol, ao, mo_sorted[idx, :], mo_occ, None, 'GGA')
            else:
                rho0[:, g0:g1] = numint.eval_rho2(
                    _sorted_mol, ao, mo_sorted[0, idx, :], mo_occ[0], None, 'GGA')
                rho0[:, g0:g1] += numint.eval_rho2(
                    _sorted_mol, ao, mo_sorted[1, idx, :], mo_occ[1], None, 'GGA')
    assert g1 == ngrids_full
    dms = None

    # the response potentials on the points of the mask (as nr_rks_fnlc_mo)
    rho_t = rho_t[:, :, on]
    nabla_rho_t = rho_t[:, 1:4]
    # The factor of 2 before the gamma_j^t term in equation (22)
    gamma_t = 2 * contract('dg,tdg->tg', gs.nabla_rho_i, nabla_rho_t)
    if nset == 1:
        # one density (the calls of grad_elec): each pair once, with S
        f_rho_t, f_gamma_t, S = [x[None] for x in _vv10_f_t_one(gs, rho_t[0, 0], gamma_t[0])]
        if f_t_kept is not None:
            f_t_kept.append((f_rho_t, f_gamma_t, S))
        S = None
    else:
        assert f_t_kept is None
        f_rho_t, f_gamma_t = _vv10_f_t(gs, rho_t[:, 0], gamma_t)
    rho_t = gamma_t = None
    wv = cp.zeros((nset, 4, ngrids_full))
    wv[:, 0][:, on] = f_rho_t * gs.grids_weights
    wv[:, 1:4][:, :, on] = 2 * (contract('dg,tg->tdg', gs.nabla_rho_i, f_gamma_t)
                                + nabla_rho_t * gs.f_gamma_i) * gs.grids_weights
    f_rho_t = f_gamma_t = nabla_rho_t = None

    v1ao = None
    if with_vxc:
        if numint.libxc.is_nlc(mf.xc):
            xc_code = mf.xc
        else:
            xc_code = mf.nlc
        nlc_pars = ni.nlc_coeff(xc_code)[0][0]
        vxc = numint._vv10nlc(rho0, grids.coords, grids.weights, nlc_pars, memo=ni)[1]
        vv_vxc = xc_deriv.transform_vxc(rho0, vxc, 'GGA', spin=0)
        rho0 = vxc = None
        v1ao = cp.zeros((4, nao, nao))

    # their matrices and the AO derivatives of these
    f = cp.zeros((nset, 4, nao, nao))
    shls_slice = (0, mol.nbas)
    ao_loc = mol.ao_loc_nr()
    g1 = 0
    for ao, idx, weight, _ in ni.block_loop(_sorted_mol, grids, deriv=2):
        g0, g1 = g1, g1 + weight.size
        for k in range(nset):
            _gga_eval_mat_(_sorted_mol, f[k], ao, wv[k, :, g0:g1].copy(), idx,
                           shls_slice, ao_loc)
        if with_vxc:
            _gga_eval_mat_(_sorted_mol, v1ao, ao, vv_vxc[:, g0:g1] * weight, idx,
                           shls_slice, ao_loc)
    assert g1 == ngrids_full
    # - sign because nabla_X = -nabla_x
    f[:, 1:] *= -1
    f = opt.unsort_orbitals(f, axis=[2, 3])
    if with_vxc:
        v1ao[1:] *= -1
        v1ao = opt.unsort_orbitals(v1ao, axis=[1, 2])
    return f, v1ao


# The grid response (td_grad.grid_response), as in pyscf.grad.tdrks. The XC
# terms of the gradients above are the derivatives, on fixed grids, of a sum
# over the points sum_g w_g G(r_g): with the relaxed difference density rho_P
# (total, of dmz1doo) and the transition density of X+Y,
#
#   RKS singlet: G = e_xc[rho0] + v_xc rho_P + rho_T f_xc rho_T, rho_T = 2 rho[dmxpy]
#   RKS triplet: G = e_xc[rho0] + v_xc rho_P + rho_T f_t rho_T, rho_T = rho[dmxpy]
#   UKS:         G = e_xc[rho0] + sum_s v_s rho_P,s + sum_st rho_T,s f_st rho_T,t
#
# (products over the components of the densities that the functional takes:
# rho, nabla rho, tau; f_t the triplet kernel of _contract_xc_kernel; rho_P,s =
# rho[dmz1doo_s] / 2 for UKS), and the VV10 terms those of the ground-state VV10
# energy and of int v_nlc[rho0] rho_P (exclude_nlc). The points of an atom's grid
# move with it and the Becke weights depend on all atom positions, which adds
# sum_g dw_g/dR_A G(r_g) and, for the points of atom A, sum_g w_g nabla G(r_g).

_D2 = ((4, 5, 6), (5, 7, 8), (6, 8, 9))  # the AO second derivatives d_d d_x

def _dense(dm):
    dm = cp.asarray(dm)
    if type(dm) is not cp.ndarray:  # tag_array
        dm = dm.view(cp.ndarray)
    return dm

def _rho_motion(ao, dm, xctype):
    '''rho [ncomp,ng] of the symmetric dm on the points of ao ([ncomp_ao,nao,ng],
    to second derivatives for GGA and MGGA, first for LDA), and its derivatives
    with respect to the position of the points, drho [3,ncomp,ng]'''
    def dot(a, b):
        return (a * b).sum(axis=0)
    c0 = dm.dot(ao[0])
    if xctype == 'LDA':
        rho = dot(ao[0], c0)[None]
        drho = cp.stack([dot(ao[1+d], c0) for d in range(3)])[:, None] * 2
        return rho, drho
    ncomp = 5 if xctype == 'MGGA' else 4
    ng = ao.shape[2]
    c = [c0] + [dm.dot(ao[1+x]) for x in range(3)]
    rho = cp.empty((ncomp, ng))
    drho = cp.empty((3, ncomp, ng))
    rho[0] = dot(ao[0], c0)
    for x in range(3):
        rho[1+x] = dot(ao[1+x], c0) * 2
    drho[:, 0] = rho[1:4]
    for d in range(3):
        for x in range(3):
            drho[d, 1+x] = (dot(ao[_D2[d][x]], c0) + dot(ao[1+d], c[1+x])) * 2
    if xctype == 'MGGA':
        rho[4] = (dot(ao[1], c[1]) + dot(ao[2], c[2]) + dot(ao[3], c[3])) * .5
        for d in range(3):
            drho[d, 4] = (dot(ao[_D2[d][0]], c[1]) + dot(ao[_D2[d][1]], c[2])
                          + dot(ao[_D2[d][2]], c[3]))
    return rho, drho

def _add_point_motion_(de, own, wdG):
    '''de[A] += the sum of wdG [3,ng] over the points of atom A (own: the atoms of
    the points, -1 for padding)'''
    sel = own >= 0
    own = own[sel]
    for x in range(3):
        de[:, x] += cp.bincount(own, weights=wdG[x, sel], minlength=de.shape[0])
    return de

def _weight_motion(mol, grids, G):
    '''sum_g dw_g/dR_A G_g [natm,3] over the points of grids, in batches'''
    from gpu4pyscf.hessian.rks import get_dweight_dA
    from gpu4pyscf.lib.cupy_helper import get_avail_mem
    natm = mol.natm
    ngrids = G.size
    # get_dweight_dA takes about 6 natm doubles per point
    blksize = int(get_avail_mem() * .1 / (6 * natm * 8))
    blksize = max(256, blksize // 256 * 256)
    de = cp.zeros((natm, 3))
    for g0 in range(0, ngrids, blksize):
        g1 = min(g0 + blksize, ngrids)
        dw = get_dweight_dA(mol, grids, (g0, g1))
        de += contract('Adg,g->Ad', dw, G[g0:g1])
        dw = None
    return de

def _grid_response(td_grad, dm0, dmP, dmT, singlet=True):
    '''The grid response of the semilocal XC terms of the gradients, [natm,3] on
    the host (see the comment above). dm0, dmP, dmT: for RKS (singlet True or
    False) the density matrix of the ground state, the relaxed difference density
    matrix (both total) and the transition density matrix of X+Y (dmxpy); for UKS
    (singlet None) those of each spin, (alpha, beta), dmP[s] = dmz1doo_s / 2.'''
    mol = td_grad.mol
    mf = td_grad.base._scf
    grids = mf.grids
    ni = mf._numint
    xc_code = mf.xc
    xctype = ni._xc_type(xc_code)
    natm = mol.natm
    if xctype not in ('LDA', 'GGA', 'MGGA'):
        return np.zeros((natm, 3))
    opt = getattr(ni, 'gdftopt', None)
    if opt is None:
        ni.build(mol, grids.coords)
        opt = ni.gdftopt
    _sorted_mol = opt._sorted_mol
    nao = _sorted_mol.nao
    if grids.atm_idx is None or grids.quadrature_weights is None:
        raise RuntimeError('grid_response needs the atoms and quadrature weights of the '
                           'grid points (grids.build())')
    ao_deriv = 1 if xctype == 'LDA' else 2
    ncomp = {'LDA': 1, 'GGA': 4, 'MGGA': 5}[xctype]

    def prepare(dm):
        dm = _dense(dm)
        return opt.sort_orbitals((dm + dm.T) * .5, axis=[0, 1])
    restricted = singlet is not None
    if restricted:
        dms = [prepare(dm) for dm in (dm0, dmP, dmT)]
    else:
        dms = [prepare(dm) for dm in (dm0[0], dm0[1], dmP[0], dmP[1], dmT[0], dmT[1])]

    ngrids = grids.weights.size
    G = cp.empty(ngrids)
    wdG = cp.empty((3, ngrids))
    g1 = 0
    for ao, idx, weight, _ in ni.block_loop(_sorted_mol, grids, nao, ao_deriv):
        g0, g1 = g1, g1 + weight.size
        rho, drho = zip(*[_rho_motion(ao, dm[idx[:, None], idx], xctype) for dm in dms])
        if singlet:
            # the functional of the total density
            rho0, rhoP, rhoT = rho
            drho0, drhoP, drhoT = drho
            rhoT = rhoT * 2  # *2 for alpha + beta
            drhoT = drhoT * 2
            exc, vxc, fxc, kxc = ni.eval_xc_eff(
                xc_code, rho0[0] if xctype == 'LDA' else rho0, 3, xctype=xctype, spin=0)[:4]
            rho_tot = rho0[0]
        else:
            if restricted:
                # RKS triplet: the spin densities of rho0 / 2, rho_P / 2 and the
                # transition densities t, -t
                r0, rP, rT = rho
                d0, dP, dT = drho
                rho0 = cp.concatenate((r0, r0)) * .5
                rhoP = cp.concatenate((rP, rP)) * .5
                rhoT = cp.concatenate((rT, -rT))
                drho0 = cp.concatenate((d0, d0), axis=1) * .5
                drhoP = cp.concatenate((dP, dP), axis=1) * .5
                drhoT = cp.concatenate((dT, -dT), axis=1)
            else:
                rho0, rhoP, rhoT = [cp.concatenate(rho[i:i+2]) for i in (0, 2, 4)]
                drho0, drhoP, drhoT = [cp.concatenate(drho[i:i+2], axis=1) for i in (0, 2, 4)]
            # spin and component in one index, [2*ncomp,ng]
            rho_in = rho0.reshape(2, ncomp, -1)
            exc, vxc, fxc, kxc = ni.eval_xc_eff(
                xc_code, rho_in[:, 0] if xctype == 'LDA' else rho_in, 3, xctype=xctype,
                spin=1)[:4]
            rho_in = None
            n2 = 2 * ncomp
            vxc = vxc.reshape(n2, -1)
            fxc = fxc.reshape(n2, n2, -1)
            kxc = kxc.reshape(n2, n2, n2, -1)
            rho_tot = rho0[0] + rho0[ncomp]
        rho = drho = None
        fT = contract('xyg,yg->xg', fxc, rhoT)
        G[g0:g1] = (exc * rho_tot + (vxc * rhoP).sum(axis=0) + (fT * rhoT).sum(axis=0))
        u0 = (vxc + contract('xyg,yg->xg', fxc, rhoP)
              + contract('xyg,yg->xg', contract('xyzg,zg->xyg', kxc, rhoT), rhoT))
        dG = (contract('xg,dxg->dg', u0, drho0) + contract('xg,dxg->dg', vxc, drhoP)
              + contract('xg,dxg->dg', fT, drhoT) * 2)
        wdG[:, g0:g1] = dG * weight
        rho0 = rhoP = rhoT = drho0 = drhoP = drhoT = rho_tot = None
        exc = vxc = fxc = kxc = fT = u0 = dG = None
    assert g1 == ngrids
    dms = None

    # the weights, and the motion of the points
    de = _weight_motion(_sorted_mol, grids, G)
    _add_point_motion_(de, grids.atm_idx, wdG)
    return de.get()

def _vv10_f_t_source_two_copies(gs, rho_t, gamma_t):
    '''S of _vv10_f_t_one (for a library without its kernel) from the kernel of
    _vv10_f_t on two copies of the points: the second copy as they are, the
    first without trial density and with zero derivatives of kappa and omega
    there, so that the sums over the pairs of a point of the first copy have the
    derivatives at the other point alone. (2n)^2 ordered pairs, half of them zero
    by construction.'''
    from types import SimpleNamespace
    n = gs.rho_i.size
    zero = cp.zeros(n)
    def two(x, first=None):
        return cp.ascontiguousarray(cp.concatenate((x if first is None else first, x)))
    copies = SimpleNamespace(**{key: two(getattr(gs, key)) for key in (
        'grids_coords', 'grids_weights', 'rho_i', 'omega_i', 'kappa_i', 'U_i', 'W_i',
        'A_i', 'B_i', 'C_i', 'd2omega_drho2_i', 'd2omega_dgamma2_i',
        'd2omega_drho_dgamma_i', 'd2kappa_drho2_i')})
    for key in ('domega_drho_i', 'domega_dgamma_i', 'dkappa_drho_i'):
        setattr(copies, key, two(getattr(gs, key), zero))
    f_rho_t = _vv10_f_t(copies, two(rho_t, zero), two(gamma_t, zero))[0][0]
    return gs.rho_i * f_rho_t[:n]

def _vv10_pair_motion(gs, own, natm, al, dk, dw):
    '''sum_g w_g rho_g (al_g dE_g + dk_g dU_g + dw_g dW_g) [natm,3] for al, dk, dw
    on the points of gs (own: the atoms of the points), dE, dU, dW the changes of
    the pair sums E, U, W with the motion of the points: the kernel
    VXC_vv10nlc_hess_eval_pair_motion, each pair once (as pyscf's
    _VV10HessData.pair_motion); a compiled library without it:
    _vv10_pair_motion_hessian_kernel.'''
    import ctypes
    from gpu4pyscf.hessian.rks import libgdft
    rw = gs.grids_weights * gs.rho_i
    if not hasattr(libgdft, 'VXC_vv10nlc_hess_eval_pair_motion'):
        return _vv10_pair_motion_hessian_kernel(gs, own, (rw * al, rw * dk, rw * dw), natm)
    assert int(own.min()) >= 0
    ngrids = rw.size
    V = cp.empty((3, ngrids))
    args = [cp.ascontiguousarray(x, dtype=np.float64) for x in
            (gs.grids_coords, gs.omega_i, gs.kappa_i, rw, al, dk, dw, own)]
    stream = cp.cuda.get_current_stream()
    err = libgdft.VXC_vv10nlc_hess_eval_pair_motion(
        ctypes.cast(stream.ptr, ctypes.c_void_p),
        ctypes.cast(V.data.ptr, ctypes.c_void_p),
        *[ctypes.cast(x.data.ptr, ctypes.c_void_p) for x in args],
        ctypes.c_int(ngrids))
    if err != 0:
        raise RuntimeError('VXC_vv10nlc_hess_eval_pair_motion failed')
    de = cp.zeros((natm, 3))
    return _add_point_motion_(de, own, V)

def _vv10_pair_motion_hessian_kernel(gs, own, coefs, natm):
    '''sum_g c_g dX_g/dR_B [natm,3] for the pair sums X = E, U, W of the points of
    gs (coefs: c for each, on those points; own: the atoms of the points), with the
    motion of the other point of each pair (the kernel of the Hessians) and of the
    point itself (minus the sum over the other atoms). The kernel takes the points
    sorted by atom and gives [nB,3,ngrids] for the atoms B of a chunk.'''
    import ctypes
    from gpu4pyscf.hessian.rks import libgdft
    from gpu4pyscf.lib.cupy_helper import get_avail_mem
    perm = cp.argsort(own)
    own = own[perm]
    assert int(own[0]) >= 0
    n = own.size
    offsets = cp.zeros(natm + 1, dtype=np.int32)
    offsets[1:] = cp.cumsum(cp.bincount(own, minlength=natm))
    coords = cp.ascontiguousarray(gs.grids_coords[perm])
    rho_weight = cp.ascontiguousarray((gs.rho_i * gs.grids_weights)[perm])
    omega = cp.ascontiguousarray(gs.omega_i[perm])
    kappa = cp.ascontiguousarray(gs.kappa_i[perm])
    coefs = [c[perm] for c in coefs]
    stream = cp.cuda.get_current_stream()
    # E, U, W [nB,3,n] of a chunk of atoms
    nB = max(1, min(natm, int(get_avail_mem() * .2 / (9 * n * 8))))
    de = cp.zeros((natm, 3))
    for b0 in range(0, natm, nB):
        b1 = min(natm, b0 + nB)
        # the kernel compares the atom of each point with the index of B in the
        # chunk: the atoms shifted by b0, modulo natm so that none is negative
        own_shifted = cp.asarray((own - b0) % natm, dtype=np.int32)
        euw = [cp.empty((b1 - b0, 3, n)) for i in range(3)]
        err = libgdft.VXC_vv10nlc_hess_eval_EUW_grid_response_offdiagonal(
            ctypes.cast(stream.ptr, ctypes.c_void_p),
            *[ctypes.cast(x.data.ptr, ctypes.c_void_p) for x in euw],
            ctypes.cast(coords.data.ptr, ctypes.c_void_p),
            ctypes.cast(rho_weight.data.ptr, ctypes.c_void_p),
            ctypes.cast(omega.data.ptr, ctypes.c_void_p),
            ctypes.cast(kappa.data.ptr, ctypes.c_void_p),
            ctypes.cast(own_shifted.data.ptr, ctypes.c_void_p),
            ctypes.c_void_p(offsets.data.ptr + b0 * offsets.itemsize),
            ctypes.c_int(n), ctypes.c_int(b1 - b0))
        if err != 0:
            raise RuntimeError('VXC_vv10nlc_hess_eval_EUW_grid_response_offdiagonal failed')
        for x, c in zip(euw, coefs):
            de[b0:b1] += contract('bdg,g->bd', x, c)
            # the point itself: minus the sum over the other atoms
            _add_point_motion_(de, own, -x.sum(axis=0) * c)
        euw = None
    return de

def _vv10_grid_response(td_grad, dmP, kept=None, f_t=None):
    '''The grid response of the VV10 terms of the gradients (exclude_nlc), [natm,3]
    on the host: of the ground-state VV10 energy and of int v_nlc[rho0] rho_P,
    rho_P the relaxed difference density (total) of dmP, on mf.nlcgrids. With the
    pair sums E_g, U_g, W_g of hessian.rks.get_nlc_response_ground_state, q = (rho,
    gamma) at each point, the potential f = (f_rho, f_gamma) and q_P = (rho_P,
    2 nabla rho . nabla rho_P),

        E_nlc = sum_g w_g rho_g (beta + E_g / 2),    L = sum_g w_g f_g . q_P,g

    and the terms of the points, which move with their atoms, and of the weights:

        weights:   sum_g dw_g [rho_g (beta + E_g) + f_g . q_P,g + S_g]
        densities at the moving points: sum_g w_g [(f_g + f_t,g) . nabla q_g
                                                   + f_g . nabla q_P,g]
        distances of the pairs: sum_g w_g [(rho_g / 2 + rho_P,g) dE_g
                                           + rho_g (dkappa_g dU_g + domega_g dW_g)]

    f_t: the response of f to q_P (the VV10 kernel); S_g: the change of the pair
    sums with q_P at the other point of each pair, given as (f_rho_t, f_gamma_t,
    S) on the points of the mask when the caller has them (grad_elec, from
    _vv10_terms), otherwise from _vv10_f_t_one; dkappa, domega: the changes of
    kappa and omega with q_P; dE, dU, dW: those of the pair sums with the motion
    of the points (_vv10_pair_motion, each pair once). As in pyscf.grad.tdrks.
    kept: as in _vv10_terms.'''
    from gpu4pyscf.hessian.rks import get_nlc_response_ground_state
    mol = td_grad.mol
    mf = td_grad.base._scf
    ni = mf._numint
    natm = mol.natm
    mo_coeff = cp.asarray(mf.mo_coeff)
    mo_occ = cp.asarray(mf.mo_occ)
    gs = get_nlc_response_ground_state(mf, mol, mo_coeff, mo_occ, kept)
    grids = gs.grids
    opt = gs.opt
    _sorted_mol = opt._sorted_mol
    nao = _sorted_mol.nao
    if grids.atm_idx is None or grids.quadrature_weights is None:
        raise RuntimeError('grid_response needs the atoms and quadrature weights of the '
                           'grid points (grids.build())')
    if numint.libxc.is_nlc(mf.xc):
        xc_code = mf.xc
    else:
        xc_code = mf.nlc
    nlc_pars = ni.nlc_coeff(xc_code)[0][0]
    beta = 0.03125 * (3.0 / nlc_pars[0]**2)**0.75

    dm0 = _dense(mf.make_rdm1(mo_coeff, mo_occ))
    if dm0.ndim == 3:  # the total density of UKS
        dm0 = dm0[0] + dm0[1]
    dm0 = opt.sort_orbitals(dm0, axis=[0, 1])
    dmP = _dense(dmP)
    dmP = opt.sort_orbitals((dmP + dmP.T) * .5, axis=[0, 1])
    mask = gs.rho_nonzero_mask
    ngrids = gs.rho_i.size

    # rho_P, nabla rho_P and the derivatives of q and q_P with respect to the
    # points, on the points of the mask
    rhoP = cp.empty((4, ngrids))
    drho0 = cp.empty((3, 4, ngrids))
    drhoP = cp.empty((3, 4, ngrids))
    g1 = q1 = 0
    for ao, idx, weight, _ in ni.block_loop(_sorted_mol, grids, nao, 2):
        g0, g1 = g1, g1 + weight.size
        sel = mask[g0:g1]
        q0, q1 = q1, q1 + int(cp.count_nonzero(sel))
        if q1 == q0:
            continue
        ao = ao[:, :, sel]
        d0 = _rho_motion(ao, dm0[idx[:, None], idx], 'GGA')[1]
        rP, dP = _rho_motion(ao, dmP[idx[:, None], idx], 'GGA')
        drho0[:, :, q0:q1] = d0
        rhoP[:, q0:q1] = rP
        drhoP[:, :, q0:q1] = dP
        ao = d0 = rP = dP = None
    assert q1 == ngrids
    dm0 = dmP = None
    rho = gs.rho_i
    nabla_rho = gs.nabla_rho_i
    w = gs.grids_weights
    gammaP = 2 * (nabla_rho * rhoP[1:4]).sum(axis=0)
    dgamma0 = 2 * contract('dxg,xg->dg', drho0[:, 1:4], nabla_rho)
    dgammaP = 2 * (contract('dxg,xg->dg', drho0[:, 1:4], rhoP[1:4])
                   + contract('dxg,xg->dg', drhoP[:, 1:4], nabla_rho))
    with logger.Progress(td_grad, 'VV10 pair kernels, grid response', 0):
        if f_t is None:
            f_t = _vv10_f_t_one(gs, rhoP[0], gammaP)
        f_rho_t, f_gamma_t, S = f_t
        f_rho = beta + gs.E_i + rho * (gs.dkappa_drho_i * gs.U_i + gs.domega_drho_i * gs.W_i)
        f_gamma = gs.f_gamma_i

        # the weights
        Gw = cp.zeros(grids.weights.size)
        Gw[mask] = rho * (beta + gs.E_i) + f_rho * rhoP[0] + f_gamma * gammaP + S
        de = _weight_motion(_sorted_mol, grids, Gw)
        Gw = S = None
        # the densities at the moving points
        own = grids.atm_idx[mask]
        dq = ((f_rho + f_rho_t) * drho0[:, 0] + (f_gamma + f_gamma_t) * dgamma0
              + f_rho * drhoP[:, 0] + f_gamma * dgammaP)
        _add_point_motion_(de, own, dq * w)
        dq = drho0 = drhoP = dgamma0 = dgammaP = None
        # the distances of the pairs: the coefficients of dE, dU, dW over w rho
        de += _vv10_pair_motion(gs, own, natm, .5 + rhoP[0] / rho, gs.dkappa_drho_i * rhoP[0],
                                gs.domega_drho_i * rhoP[0] + gs.domega_dgamma_i * gammaP)
    return de.get()


def _lda_eval_mat_(mol, vmat, ao, wv, mask, shls_slice, ao_loc):
    aow = numint._scale_ao(ao[0], wv[0])
    for k in range(4):
        vtmp = numint._dot_ao_ao(mol, ao[k], aow, mask, shls_slice, ao_loc)
        add_sparse(vmat[k], vtmp, mask)
    return vmat


def _gga_eval_mat_(mol, vmat, ao, wv, mask, shls_slice, ao_loc):
    wv[0] *= 0.5  # *.5 because vmat + vmat.T at the end
    aow = numint._scale_ao(ao[:4], wv[:4])
    tmp = numint._dot_ao_ao(mol, ao[0], aow, mask, shls_slice, ao_loc)
    vtmp = tmp + tmp.T
    add_sparse(vmat[0], vtmp, mask)
    wv = cp.asarray(wv, order="C")
    vtmp = rks_grad._gga_grad_sum_(ao, wv)
    add_sparse(vmat[1:], vtmp, mask)
    return vmat


def _mgga_eval_mat_(mol, vmat, ao, wv, mask, shls_slice, ao_loc):
    wv[0] *= 0.5  # *.5 because vmat + vmat.T at the end
    aow = numint._scale_ao(ao[:4], wv[:4])
    tmp = numint._dot_ao_ao(mol, ao[0], aow, mask, shls_slice, ao_loc)
    vtmp = tmp + tmp.T
    add_sparse(vmat[0], vtmp, mask)
    vtmp = numint._tau_dot(ao, ao, wv[4])
    add_sparse(vmat[0], vtmp, mask)
    # ! The following line should only be here, because the tau is *0.5 in the _tau_dot function
    wv[4] *= 0.5  # *.5 for 1/2 in tau
    wv = cp.asarray(wv, order="C")
    vtmp = rks_grad._gga_grad_sum_(ao, wv[:4])
    vtmp += rks_grad._tau_grad_dot_(ao, wv[4])
    add_sparse(vmat[1:], vtmp, mask)
    return vmat


class Gradients(tdrhf.Gradients):
    '''TDDFT (TDA) nuclear gradients of an excited state.

    Attributes:
        grid_response : bool
            Whether to include the response of the XC grids, whose points move
            with the atoms (and the Becke weights with all atom positions). The
            gradients are those of the energy on grids that move with the atoms,
            as those of the ground state with grid_response. Without it (the
            default) they are those of the energy on fixed grids.
        cphf_nlcgrids_level : int
            The VV10 part of the Z-vector's response on the grids of this level
            (scf.two_level.coarse_grids of mf.nlcgrids), as the Hessians'
            cphf_nlcgrids_level; None (the default): on mf.nlcgrids. The VV10
            response is most of the Z-vector's cost, and its kernel a small part
            of the orbital Hessian: level 1 took the TDA gradient of caffeine
            (wB97M-V/def2-SVP, default grids) from 651 to 225 s on a GTX 1650
            Super and moved it by 2.1e-7 Eh/Bohr at most; level 0 by 2.6e-6. In
            the CPU tree, mf.set_second_nlcgrids does the same.
    '''

    _keys = {'ris_zvector_solver', 'grid_response', 'cphf_nlcgrids_level'}

    ris_zvector_solver = False
    grid_response = False
    cphf_nlcgrids_level = None

    def dump_flags(self, verbose=None):
        tdrhf.Gradients.dump_flags(self, verbose)
        log = logger.new_logger(self, verbose)
        log.info('grid_response = %s', self.grid_response)
        if self.cphf_nlcgrids_level is not None:
            log.info('cphf_nlcgrids_level = %s', self.cphf_nlcgrids_level)
        return self

    grad_elec = grad_elec


Grad = Gradients
