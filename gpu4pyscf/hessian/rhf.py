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

'''
Non-relativistic RHF analytical Hessian
'''

import math
import ctypes
import numpy
import cupy
import cupy as cp
import numpy as np
from pyscf.hessian import rhf as rhf_hess_cpu
from pyscf import lib, gto
from pyscf.gto import ATOM_OF
from gpu4pyscf.gto.ecp import get_ecp_ip, get_ecp_ipip
from gpu4pyscf.scf import cphf, j_engine
from gpu4pyscf.lib.cupy_helper import (
    contract, tag_array, transpose_sum, get_avail_mem, condense, krylov)
from gpu4pyscf import __config__
from gpu4pyscf.__config__ import props as gpu_specs
from gpu4pyscf.__config__ import num_devices
from gpu4pyscf.lib import logger
from gpu4pyscf.lib import multi_gpu
from gpu4pyscf.lib import utils
from gpu4pyscf import scf
from gpu4pyscf.scf.jk import (
    LMAX, QUEUE_DEPTH, SHM_SIZE, THREADS, GROUP_SIZE, libvhf_rys, _VHFOpt,
    _nearest_power2, _cache_q_cond_and_non0pairs, _check_rsh_factors,
    _TimingCollector)
from gpu4pyscf.grad import rhf as rhf_grad
from . import dispersion
from gpu4pyscf.gto.mole import extract_pgto_params, SortedMole

libvhf_rys.RYS_per_atom_jk_ip2_type12.restype = ctypes.c_int
libvhf_rys.RYS_per_atom_jk_ip2_type3.restype = ctypes.c_int
libvhf_rys.RYS_build_jk_ip1.restype = ctypes.c_int
# RYS_build_jk_ip1 with a second density for K (_get_jk_ip1): in the
# libraries that export this symbol
JK_IP1_TWO_DENSITIES = hasattr(libvhf_rys, 'RYS_jk_ip1_n_dm_max')

GB = 1024*1024*1024
ALIGNED = 4
DD_CACHE_MAX = rhf_grad.DD_CACHE_MAX
# J and K of the CPHF densities in one pass of the Rys J+K kernels (_get_jk_mo)
JK_MO_ONE_PASS = getattr(__config__, 'hessian_rhf_jk_mo_one_pass', True)

def hess_elec(hessobj, mo_energy=None, mo_coeff=None, mo_occ=None,
              mo1=None, mo_e1=None, h1mo=None,
              atmlst=None, max_memory=4000, verbose=None):
    ''' Different from PySF, using h1mo instead of h1ao for saving memory
    '''
    from gpu4pyscf.pbc.gto import int1e
    log = logger.new_logger(hessobj, verbose)
    time0 = t1 = log.init_timer()
    mol = hessobj.mol
    mf = hessobj.base
    if mo_energy is None: mo_energy = mf.mo_energy
    if mo_occ is None:    mo_occ = mf.mo_occ
    if mo_coeff is None:  mo_coeff = mf.mo_coeff
    if atmlst is not None:
        assert len(atmlst) == mol.natm

    assert mo_coeff.dtype == cp.float64
    mo_energy = cupy.asarray(mo_energy)
    mo_occ = cupy.asarray(mo_occ)
    mo_coeff = cupy.asarray(mo_coeff)
    de2 = hessobj.partial_hess_elec(mo_energy, mo_coeff, mo_occ, atmlst,
                                    max_memory, log)
    t1 = log.timer_debug1('partial hess elec', *t1)
    if h1mo is None:
        h1mo = hessobj.make_h1(mo_coeff, mo_occ, None, atmlst, log)
        if h1mo.size * 8 * 5 > get_avail_mem():
            # Reduce GPU memory footprint
            h1mo = h1mo.get()
        t1 = log.timer_debug1('making H1', *t1)
    de2_second_order = None
    if mo1 is None or mo_e1 is None:
        fx = hessobj.gen_vind(mo_coeff, mo_occ)
        mo1, mo_e1 = hessobj.solve_mo1(mo_energy, mo_coeff, mo_occ, h1mo,
                                       fx, atmlst, max_memory, log)
        # what takes the terms of these orbitals to second order in the
        # residuals of the CPHF equations (solve_mo1)
        de2_second_order = hessobj.__dict__.pop('_cphf_second_order', None)
        t1 = log.timer_debug1('solving MO1', *t1)
    mo1 = cupy.asarray(mo1)
    # *2 for double occupancy, *2 for +c.c.
    de2 += contract('kxpi,lypi->klxy', cupy.asarray(h1mo), mo1) * 4
    if de2_second_order is not None:
        de2 += cupy.asarray(de2_second_order)
    mo1 = contract('kxai,pa->kxpi', mo1, mo_coeff)
    mo_e1 = cupy.asarray(mo_e1)

    nao = mo_coeff.shape[0]
    mocc = mo_coeff[:,mo_occ>0]
    mocc_e = mocc * mo_energy[mo_occ>0]
    s1a = -int1e.int1e_ipovlp(mol)

    aoslices = mol.aoslice_by_atom()
    for i0, (p0, p1) in enumerate(aoslices[:,2:]):
        s1ao = cupy.zeros((3,nao,nao))
        s1ao[:,p0:p1] += s1a[:,p0:p1]
        s1ao[:,:,p0:p1] += s1a[:,p0:p1].transpose(0,2,1)

        tmp = contract('xpq,pi->xiq', s1ao, mocc)
        s1oo = contract('xiq,qj->xij', tmp, mocc)
        de2[i0] -= contract('xij,kyij->kxy', s1oo, mo_e1) * 2

        s1mo = contract('xpq,qi->xpi', s1ao, mocc_e)
        de2[i0] -= contract('xpi,kypi->kxy', s1mo, mo1) * 4

    de2 = de2 + de2.transpose(1,0,3,2)
    de2 *= .5
    log.timer('RHF hessian', *time0)
    return de2

def partial_hess_elec(hessobj, mo_energy=None, mo_coeff=None, mo_occ=None,
                      atmlst=None, max_memory=4000, verbose=None):
    e1, ejk = _partial_hess_ejk(hessobj, mo_energy, mo_coeff, mo_occ,
                                atmlst, max_memory, verbose)
    return e1 + ejk

def _partial_hess_ejk(hessobj, mo_energy=None, mo_coeff=None, mo_occ=None,
                      atmlst=None, max_memory=4000, verbose=None,
                      j_factor=1., k_factor=1.):
    log = logger.new_logger(hessobj, verbose)
    time0 = t1 = (logger.process_clock(), logger.perf_counter())
    mol = hessobj.mol
    mf = hessobj.base
    if mo_energy is None: mo_energy = mf.mo_energy
    if mo_occ is None:    mo_occ = mf.mo_occ
    if mo_coeff is None:  mo_coeff = mf.mo_coeff
    if atmlst is None:
        atmlst = range(mol.natm)

    mocc = mo_coeff[:,mo_occ>0]
    dm0 = mocc.dot(mocc.T) * 2
    vhfopt = mf._opt_gpu.get(mol.omega)
    ejk = _partial_ejk_ip2(mol, dm0, vhfopt, j_factor, k_factor, verbose=log)
    t1 = log.timer_debug1('hessian of 2e part', *t1)

    # Energy weighted density matrix
    dme0 = (mocc * mo_energy[mo_occ>0]).dot(mocc.T) * 2
    de_hcore = _hcore_energy(hessobj, dm0, dme0)
    log.timer('RHF partial hessian', *time0)
    return de_hcore, ejk

def _hcore_energy(hessobj, dm0, dme0):
    mol = hessobj.mol
    if mol._pseudo:
        raise NotImplementedError("Pseudopotential hessian not supported for molecular system yet")

    de_hcore = _hess_nuc_without_ecp(mol, dm0)
    with_ecp = len(mol._ecpbas) > 0
    if with_ecp:
        de_hcore += hess_nuc_elec_ecp(mol, dm0).transpose(2,3,0,1) * 2.

    h1aa = cp.asarray(mol.intor('int1e_ipipkin', comp=9))
    h1ab = cp.asarray(mol.intor('int1e_ipkinip', comp=9))
    if with_ecp:
        h1aa += get_ecp_ipip(mol, 'ipipv').sum(axis=0)
        h1ab += get_ecp_ipip(mol, 'ipvip').sum(axis=0)
    nao = h1ab.shape[1]
    h1aa = contract('xypq,qp->pxy', h1aa.reshape(3, 3, nao, nao), dm0)
    h1ab = contract('xypq,qp->pqxy', h1ab.reshape(3, 3, nao, nao), dm0)

    s1aa, s1ab, _ = get_ovlp(mol)
    s1aa = contract('xypq,qp->pxy', s1aa.reshape(3, 3, nao, nao), dme0)
    s1ab = contract('xypq,qp->pqxy', s1ab.reshape(3, 3, nao, nao), dme0)

    natm = mol.natm
    ao_loc = mol.ao_loc
    atm_labels = np.repeat(mol._bas[:,ATOM_OF], ao_loc[1:]-ao_loc[:-1])
    de = _aggregate_to_atoms(h1ab-s1ab, natm, atm_labels, axis=(0,1))

    de_diag = cp.zeros((natm, 3, 3))
    cp.add.at(de_diag, atm_labels, h1aa-s1aa)
    de[np.diag_indices(natm)] += de_diag
    de_hcore += de + de.transpose(1,0,3,2)
    return de_hcore

def _aggregate_to_atoms(a, natm, atom_labels, axis):
    if axis == 0:
        shape = list(a.shape)
        shape[0] = natm
        indices = atom_labels
    elif axis == 1:
        shape = list(a.shape)
        shape[1] = natm
        indices = (slice(None), atom_labels)
    elif axis == (0, 1):
        shape = [natm if i in axis else n for i, n in enumerate(a.shape)]
        indices = (atom_labels[:,None], atom_labels)
    else:
        raise NotImplementedError
    out = cp.zeros(shape)
    cp.add.at(out, indices, a)
    return out

def _hess_nuc_without_ecp(mol, dm0):
    from gpu4pyscf.df.int3c2e_bdiv import Int3c2eOpt
    from gpu4pyscf.df.hessian.rhf import int3c2e_scheme_ip2, get_ao_pair_loc
    natm = mol.natm
    coords = mol.atom_coords()
    charges = cp.asarray(-mol.atom_charges(), dtype=np.float64)
    fakemol = gto.fakemol_for_charges(coords)

    sorted_mol = SortedMole.from_mol(mol, decontract=True)
    int3c2e_opt = Int3c2eOpt(sorted_mol, fakemol).build()
    dm = sorted_mol.apply_C_mat_CT(dm0)

    omega, lr_factor, sr_factor = 0., 1., 1.

    nsp_per_block, gout_stride, shm_size = int3c2e_scheme_ip2()
    gout_stride = cp.asarray(gout_stride, dtype=np.int32)
    lmax = sorted_mol.uniq_l_ctr[:,0].max()
    shm_size_max = shm_size[0,:lmax+1,:lmax+1].max()
    bas_ij_idx, shl_pair_offsets = sorted_mol.aggregate_shl_pairs(
        int3c2e_opt.bas_ij_cache, nsp_per_block[0]*4)
    ao_pair_loc = get_ao_pair_loc(sorted_mol.uniq_l_ctr[:,0], int3c2e_opt.bas_ij_cache)
    auxmol = int3c2e_opt.auxmol
    ksh_offsets_cpu = np.append(0, np.cumsum(auxmol.l_ctr_counts))
    ksh_offsets_gpu = cp.asarray(ksh_offsets_cpu+sorted_mol.nbas, dtype=np.int32)

    int3c2e_envs = int3c2e_opt.int3c2e_envs
    de = cp.zeros((natm, natm, 3, 3))
    err = libvhf_rys.ejk_int3c2e_ip2(
        ctypes.cast(de.data.ptr, ctypes.c_void_p),
        ctypes.cast(dm.data.ptr, ctypes.c_void_p),
        ctypes.cast(charges.data.ptr, ctypes.c_void_p),
        ctypes.c_double(omega),
        ctypes.c_double(lr_factor),
        ctypes.c_double(sr_factor),
        ctypes.byref(int3c2e_envs), ctypes.c_double(0.),
        ctypes.c_double(1.), ctypes.c_double(1.),
        ctypes.c_int(shm_size_max),
        ctypes.c_int(len(shl_pair_offsets) - 1),
        ctypes.c_int(len(ksh_offsets_gpu) - 1),
        ctypes.cast(shl_pair_offsets.data.ptr, ctypes.c_void_p),
        ctypes.cast(bas_ij_idx.data.ptr, ctypes.c_void_p),
        ctypes.cast(ksh_offsets_gpu.data.ptr, ctypes.c_void_p),
        ctypes.cast(gout_stride.data.ptr, ctypes.c_void_p),
        ctypes.cast(ao_pair_loc.data.ptr, ctypes.c_void_p),
        ctypes.c_int(0),
        ctypes.c_int(natm))
    if err != 0:
        raise RuntimeError('ejk_int3c2e_ip2 failed')
    de = de + de.transpose(1,0,3,2)
    de *= 2
    return de

def _partial_ejk_ip2(mol, dm, vhfopt=None, j_factor=1., k_factor=1.,
                     omega=None, lr_factor=None, sr_factor=None,
                     verbose=None):
    '''Compute the energy per atom for
        j_factor * J_derivatives - k_factor * K_derivatives
    '''
    assert lr_factor is None and sr_factor is None
    log = logger.new_logger(mol, verbose)
    cput0 = log.init_timer()
    if vhfopt is None:
        vhfopt = _VHFOpt(mol).build()
    mol = vhfopt.sorted_mol
    nao_orig = vhfopt.mol.nao

    dm = cp.asarray(dm, order='C')
    dms = dm.reshape(-1,nao_orig,nao_orig)

    #:dms = cp.einsum('pi,nij,qj->npq', vhfopt.coeff, dms, vhfopt.coeff)
    dms = vhfopt.apply_coeff_C_mat_CT(dms)
    n_dm, nao = dms.shape[:2]
    assert n_dm <= 2

    omega, lr_factor, sr_factor = _check_rsh_factors(mol, omega, lr_factor, sr_factor)

    ao_loc = mol.ao_loc
    uniq_l_ctr = mol.uniq_l_ctr
    uniq_l = uniq_l_ctr[:,0]
    l_ctr_bas_loc = np.append(0, np.cumsum(mol.l_ctr_counts))
    l_symb = [lib.param.ANGULAR[i] for i in uniq_l]
    assert uniq_l.max() <= LMAX

    log_cutoff = math.log(vhfopt.direct_scf_tol)
    dm_penalty = 0
    diffuse_exps, diffuse_ctr_coef = extract_pgto_params(mol, 'diffuse')

    n_groups = len(uniq_l_ctr)
    # Materialize task metadata before sharing the iterator across workers.
    tasks = [(i, j, k, l)
             for i in range(n_groups)
             for j in range(i+1)
             for k in range(i+1)
             for l in range(k+1)]
    costs = {t: _quartets_cost(uniq_l_ctr, t, vhfopt.bas_pair_cache[t[:2]][0].size,
                               vhfopt.bas_pair_cache[t[2:]][0].size, 2) for t in tasks}
    prog = logger.Progress(
        log, 'two-electron second derivatives, ' + _jk_label(j_factor, k_factor, omega, lr_factor, sr_factor),
        sum(costs.values()), 'integrals', sync=True)
    tasks = iter(tasks)

    def proc():
        device_id = cp.cuda.device.get_device_id()
        log = logger.new_logger(mol, verbose)
        cput0 = log.init_timer()

        timing_collection = _TimingCollector(log.timer_debug1)
        kern_counts = 0
        kern1 = libvhf_rys.RYS_per_atom_jk_ip2_type12
        kern2 = libvhf_rys.RYS_per_atom_jk_ip2_type3

        _dms = cp.asarray(dms, order='C')
        natm = mol.natm
        ejk = cp.zeros((natm, natm, 3, 3))

        dm_cond = cp.log(condense('absmax', _dms, ao_loc) + 1e-300).astype(np.float32)
        _diffuse_exps = cp.asarray(diffuse_exps, dtype=np.float32)
        bas_pair_cache = {k: [cp.asarray(x) for x in v]
                          for k, v in vhfopt.bas_pair_cache.items()}

        rys_envs = vhfopt.rys_envs
        workers = gpu_specs['multiProcessorCount']
        pool = cp.empty(workers*QUEUE_DEPTH+1, dtype=np.int32)
        dd_pool = cp.empty((workers, DD_CACHE_MAX), dtype=np.float64)
        t1 = log.timer_debug1(f'q_cond and dm_cond on Device {device_id}', *cput0)

        for i, j, k, l in tasks:
            shls_slice = l_ctr_bas_loc[[i, i+1, j, j+1, k, k+1, l, l+1]]
            llll = f'({l_symb[i]}{l_symb[j]}|{l_symb[k]}{l_symb[l]})'
            pair_ij_mapping, q_cond_ij, s_cond_ij = bas_pair_cache[i,j]
            pair_kl_mapping, q_cond_kl, s_cond_kl = bas_pair_cache[k,l]
            npairs_ij = pair_ij_mapping.size
            npairs_kl = pair_kl_mapping.size
            if npairs_ij == 0 or npairs_kl == 0:
                continue
            scheme1 = _ip2_quartets_scheme(mol, uniq_l_ctr[[i, j, k, l]])
            scheme3 = _ip2_type3_quartets_scheme(mol, uniq_l_ctr[[i, j, k, l]])
            blksize = QUEUE_DEPTH - 512
            for b0, b1 in lib.prange(0, npairs_kl, blksize):
                err1 = kern1(
                    ctypes.cast(ejk.data.ptr, ctypes.c_void_p),
                    ctypes.c_double(j_factor), ctypes.c_double(k_factor),
                    ctypes.cast(_dms.data.ptr, ctypes.c_void_p),
                    ctypes.c_int(n_dm), ctypes.c_int(nao),
                    ctypes.c_double(omega),
                    ctypes.c_double(lr_factor),
                    ctypes.c_double(sr_factor),
                    rys_envs, (ctypes.c_int*2)(*scheme1),
                    (ctypes.c_int*8)(*shls_slice),
                    ctypes.c_int(npairs_ij), ctypes.c_int(b1-b0),
                    ctypes.cast(pair_ij_mapping.data.ptr, ctypes.c_void_p),
                    ctypes.cast(pair_kl_mapping[b0:].data.ptr, ctypes.c_void_p),
                    ctypes.cast(q_cond_ij.data.ptr, ctypes.c_void_p),
                    ctypes.cast(q_cond_kl[b0:].data.ptr, ctypes.c_void_p),
                    ctypes.cast(s_cond_ij.data.ptr, ctypes.c_void_p),
                    ctypes.cast(s_cond_kl[b0:].data.ptr, ctypes.c_void_p),
                    ctypes.cast(_diffuse_exps.data.ptr, ctypes.c_void_p),
                    ctypes.cast(dm_cond.data.ptr, ctypes.c_void_p),
                    ctypes.c_float(log_cutoff),
                    ctypes.c_float(dm_penalty),
                    ctypes.cast(pool.data.ptr, ctypes.c_void_p),
                    ctypes.cast(dd_pool.data.ptr, ctypes.c_void_p),
                    mol._atm.ctypes, ctypes.c_int(mol.natm),
                    mol._bas.ctypes, ctypes.c_int(mol.nbas), mol._env.ctypes)

                err2 = kern2(
                    ctypes.cast(ejk.data.ptr, ctypes.c_void_p),
                    ctypes.c_double(j_factor), ctypes.c_double(k_factor),
                    ctypes.cast(_dms.data.ptr, ctypes.c_void_p),
                    ctypes.c_int(n_dm), ctypes.c_int(nao),
                    ctypes.c_double(omega),
                    ctypes.c_double(lr_factor),
                    ctypes.c_double(sr_factor),
                    rys_envs, (ctypes.c_int*2)(*scheme3),
                    (ctypes.c_int*8)(*shls_slice),
                    ctypes.c_int(npairs_ij), ctypes.c_int(b1-b0),
                    ctypes.cast(pair_ij_mapping.data.ptr, ctypes.c_void_p),
                    ctypes.cast(pair_kl_mapping[b0:].data.ptr, ctypes.c_void_p),
                    ctypes.cast(q_cond_ij.data.ptr, ctypes.c_void_p),
                    ctypes.cast(q_cond_kl[b0:].data.ptr, ctypes.c_void_p),
                    ctypes.cast(s_cond_ij.data.ptr, ctypes.c_void_p),
                    ctypes.cast(s_cond_kl[b0:].data.ptr, ctypes.c_void_p),
                    ctypes.cast(_diffuse_exps.data.ptr, ctypes.c_void_p),
                    ctypes.cast(dm_cond.data.ptr, ctypes.c_void_p),
                    ctypes.c_float(log_cutoff),
                    ctypes.c_float(dm_penalty),
                    ctypes.cast(pool.data.ptr, ctypes.c_void_p),
                    ctypes.cast(dd_pool.data.ptr, ctypes.c_void_p),
                    mol._atm.ctypes, ctypes.c_int(mol.natm),
                    mol._bas.ctypes, ctypes.c_int(mol.nbas), mol._env.ctypes)

                if err1 != 0 or err2 != 0:
                    raise RuntimeError(f'RYS_per_atom_jk_ip2 kernel for {llll} failed')
                kern_counts += 2
            prog.add(costs[i,j,k,l])
            if log.verbose >= logger.DEBUG1:
                ntasks = npairs_ij * npairs_kl
                msg = f'processing {llll} on Device {device_id} tasks ~= {ntasks}'
                t1 = timing_collection.collect(llll, t1, msg)

        ejk = ejk + ejk.transpose(1,0,3,2)
        return ejk, kern_counts, timing_collection

    results = multi_gpu.run(proc, non_blocking=True)
    prog.done(always=True)

    if log.verbose >= logger.DEBUG1:
        log.debug1('kernel launches %d', sum(x[1] for x in results))
        _TimingCollector.summary(log.debug1, (x[2] for x in results))

    ejk = multi_gpu.array_reduce([x[0] for x in results], inplace=True)

    log.timer_debug1('ejk_ip2', *cput0)
    return ejk

def _quartets_cost(uniq_l_ctr, task, npairs_ij, npairs_kl, deriv):
    '''A measure of the work of the derivative integrals (of order deriv) of
    a class of shell quartets, the groups task = (i, j, k, l) of uniq_l_ctr
    with npairs_ij and npairs_kl shell pairs: the shares of the progress lines
    of the drivers.

    The pairs of shell pairs times their primitive quartets, the Cartesian
    components and the roots of the quadrature, and a constant for the launch
    of a class; the powers and the constants are fitted to the times of the
    classes of two radicals (11 and 16 atoms, def2-TZVPD, a GTX 1650 Super).
    There the fraction of this cost that is done stays within 0.06 (first
    derivatives) and 0.09 (second derivatives) of the fraction of the time.
    The kernels screen the quartets of a class as they go, so the count of
    those they compute is not known before.'''
    if npairs_ij == 0 or npairs_kl == 0:
        return 0.
    ls = [int(uniq_l_ctr[x,0]) for x in task]
    prims = 1
    nf = 1
    for x, l in zip(task, ls):
        prims *= int(uniq_l_ctr[x,1])
        nf *= (l + 1) * (l + 2) // 2
    nroots = (sum(ls) + deriv) // 2 + 1
    quartets = float(npairs_ij) * float(npairs_kl) * prims
    if deriv == 1:
        return quartets * nf * nroots + 1.15e6
    return quartets * nf**1.25 * nroots**2 + 9.68e6

def _jk_label(j_factor, k_factor, omega, lr_factor, sr_factor):
    '''For the progress lines: which of J and K (if any factor is given), and
    the range of the Coulomb operator if it is not the whole'''
    what = ''
    if j_factor != 0 or k_factor != 0:
        what = 'J and K' if j_factor != 0 and k_factor != 0 else 'J' if j_factor != 0 else 'K'
    if omega is None or omega == 0:
        return what
    lr = 1. if lr_factor is None else lr_factor
    sr = 0. if sr_factor is None else sr_factor
    return what + (' (long range)' if sr == 0 else ' (short range)' if lr == 0
                   else ' (range-separated)')

def _ip2_quartets_scheme(mol, l_ctr_pattern, shm_size=SHM_SIZE):
    ls = l_ctr_pattern[:,0]
    li, lj, lk, ll = ls
    order = li + lj + lk + ll
    g_size = (li+2)*(lj+2)*(lk+2)*(ll+2)
    nps = l_ctr_pattern[:,1]
    ij_prims = nps[0] * nps[1]
    nroots = (order + 2) // 2 + 1
    unit = nroots*2 + g_size*3 + 6
    if mol.omega < 0: # SR
        unit += nroots * 2
    counts = (shm_size - ij_prims*8) // (unit*8)
    n = min(THREADS, _nearest_power2(counts))
    gout_stride = THREADS // n
    return n, gout_stride

def _ip2_type3_quartets_scheme(mol, l_ctr_pattern, shm_size=SHM_SIZE):
    ls = l_ctr_pattern[:,0]
    li, lj, lk, ll = ls
    order = li + lj + lk + ll
    g_size = (li+2)*(lj+1)*(lk+2)*(ll+1)
    nps = l_ctr_pattern[:,1]
    ij_prims = nps[0] * nps[1]
    nroots = (order + 2) // 2 + 1
    unit = nroots*2 + g_size*3 + 6
    if mol.omega < 0: # SR
        unit += nroots * 2
    counts = (shm_size - ij_prims*8) // (unit*8)
    n = min(THREADS, _nearest_power2(counts))
    gout_stride = THREADS // n
    return n, gout_stride

def make_h1(hessobj, mo_coeff, mo_occ, chkfile=None, atmlst=None, verbose=None):
    '''Compute the first order Fock matrix (the force term of the CPHF
    equation). Returns of this function are different to the PySCF CPU version.
    This function returns matrices in the MO-occupied_orb basis, while the CPU
    version returns matrices in MO basis.
    '''
    mol = hessobj.mol
    natm = mol.natm
    assert atmlst is None or atmlst == range(natm)
    mo_coeff = cp.asarray(mo_coeff)
    mocc = cp.asarray(mo_coeff[:,mo_occ>0])
    dm0 = mocc.dot(mocc.T) * 2
    h1mo = rhf_grad.get_grad_hcore(hessobj.base.Gradients())

    # Estimate the size of intermediate variables
    # dm, vj, and vk in [natm,3,nao_cart,nao_cart]
    nao_cart = mol.nao_cart()
    avail_mem = get_avail_mem()
    slice_size = int(avail_mem*0.5) // (8*3*nao_cart*nao_cart*3)
    for atoms_slice in lib.prange(0, natm, slice_size):
        vj, vk = _get_jk_ip1(mol, dm0, atoms_slice=atoms_slice, verbose=verbose)
        #:vhf = vj - vk * .5
        vhf = vk
        vhf *= -.5
        vhf += vj
        atom0, atom1 = atoms_slice
        for i, ia in enumerate(range(atom0, atom1)):
            for ix in range(3):
                h1mo[ia,ix] += mo_coeff.T.dot(vhf[i,ix].dot(mocc))
        vj = vk = vhf = None
    return h1mo

def _get_jk_ip1(mol, dm, with_j=True, with_k=True, atoms_slice=None,
                omega=None, lr_factor=None, sr_factor=None, verbose=None):
    r'''
    For each atom, compute
    J = ((\nabla_X i) j| kl) (D_lk + D_ji)
    K = ((\nabla_X i) j| kl) (D_jk + D_li)

    dm may hold the densities of the two spins, [2,nao,nao]: J is then that
    of their sum, [natm,3,nao,nao], and K has an array for each of them,
    [2,natm,3,nao,nao], from one pass over the integrals instead of one for
    each spin. (The kernel contracts K with a second density, and J with the
    first one alone: it is given the sum and the difference of the two. A
    library without that kernel, JK_IP1_TWO_DENSITIES, gets a pass for each
    spin.)
    '''
    assert mol.omega >= 0
    if getattr(dm, 'ndim', 0) == 3 and len(dm) == 2 and not JK_IP1_TWO_DENSITIES:
        vj, vk0 = _get_jk_ip1(mol, dm[0], with_j, with_k, atoms_slice,
                              omega, lr_factor, sr_factor, verbose)
        vk = None
        if with_k:
            vk = cp.empty((2,) + vk0.shape)
            vk[0] = vk0
        vk0 = None
        vj1, vk1 = _get_jk_ip1(mol, dm[1], with_j, with_k, atoms_slice,
                               omega, lr_factor, sr_factor, verbose)
        if with_j:
            vj += vj1
        if with_k:
            vk[1] = vk1
        return vj, vk
    log = logger.new_logger(mol, verbose)
    cput0 = log.init_timer()
    vhfopt = _VHFOpt(mol).build()

    mol = vhfopt.sorted_mol
    dm = cp.asarray(dm, order='C')
    nao_orig = dm.shape[-1]
    dms = dm.reshape(-1,nao_orig,nao_orig)
    n_dm = dms.shape[0]
    assert n_dm == 1 or (n_dm == 2 and dm.ndim == 3)
    if n_dm == 2:
        dms = cp.stack([dms[0] + dms[1], dms[0] - dms[1]])
    #:dms = cp.einsum('pi,nij,qj->npq', vhfopt.coeff, dms, vhfopt.coeff)
    dms = vhfopt.apply_coeff_C_mat_CT(dms)
    nao = dms.shape[1]

    omega, lr_factor, sr_factor = _check_rsh_factors(mol, omega, lr_factor, sr_factor)

    natm = mol.natm
    if atoms_slice is None:
        atoms_slice = 0, natm
    atom0, atom1 = atoms_slice

    ao_loc = mol.ao_loc
    uniq_l_ctr = mol.uniq_l_ctr
    uniq_l = uniq_l_ctr[:,0]
    l_ctr_bas_loc = np.append(0, np.cumsum(mol.l_ctr_counts))
    l_symb = [lib.param.ANGULAR[i] for i in uniq_l]
    assert uniq_l.max() <= LMAX

    log_cutoff = math.log(vhfopt.direct_scf_tol)
    diffuse_exps, diffuse_ctr_coef = extract_pgto_params(mol, 'diffuse')

    bas_ij_cache = _cache_q_cond_and_non0pairs(
        mol, vhfopt.rys_envs, vhfopt.direct_scf_tol, 6, tril=False)
    bas_ij_cache = _make_pair_mappings_for_atoms_slice(
        mol, bas_ij_cache, atoms_slice)

    n_groups = len(uniq_l_ctr)
    # Materialize task metadata before sharing the iterator across workers.
    tasks = [(i, j, k, l)
             for i in range(n_groups)
             for j in range(n_groups)
             for k in range(n_groups)
             for l in range(k+1)]
    costs = {t: _quartets_cost(uniq_l_ctr, t, bas_ij_cache[t[:2]][0].size,
                               vhfopt.bas_pair_cache[t[2:]][0].size, 1) for t in tasks}
    what = 'J and K' if with_j and with_k else 'J' if with_j else 'K'
    prog = logger.Progress(
        log, '%s Fock matrix derivatives%s' % (what, _jk_label(0, 0, omega, lr_factor, sr_factor)),
        sum(costs.values()), 'integrals', sync=True)
    tasks = iter(tasks)

    def proc():
        device_id = cp.cuda.device.get_device_id()
        log = logger.new_logger(mol, verbose)
        cput0 = log.init_timer()
        timing_collection = _TimingCollector(log.timer_debug1)
        kern_counts = 0
        kern = libvhf_rys.RYS_build_jk_ip1

        _dms = cp.asarray(dms)

        vj = vk = None
        vj_ptr = vk_ptr = lib.c_null_ptr()
        assert with_j or with_k
        if with_k:
            vk = cp.zeros(((atom1-atom0)*3, n_dm, nao, nao))
            vk_ptr = ctypes.cast(vk.data.ptr, ctypes.c_void_p)
        if with_j:
            vj = cp.zeros(((atom1-atom0)*3, nao, nao))
            vj_ptr = ctypes.cast(vj.data.ptr, ctypes.c_void_p)

        dm_cond = cp.log(condense('absmax', _dms, ao_loc) + 1e-300).astype(np.float32)
        dm_penalty = float(dm_cond.max())
        _diffuse_exps = cp.asarray(diffuse_exps, dtype=np.float32)
        bas_kl_cache = {k: [cp.asarray(x) for x in v]
                        for k, v in vhfopt.bas_pair_cache.items()}
        _bas_ij_cache = {k: [cp.asarray(x) for x in v]
                         for k, v in bas_ij_cache.items()}

        rys_envs = vhfopt.rys_envs
        workers = gpu_specs['multiProcessorCount']
        pool = cp.empty(workers*QUEUE_DEPTH+1, dtype=np.int32)
        t1 = log.timer_debug1(f'q_cond and dm_cond on Device {device_id}', *cput0)

        for i, j, k, l in tasks:
            shls_slice = l_ctr_bas_loc[[i, i+1, j, j+1, k, k+1, l, l+1]]
            pair_ij_mapping, q_cond_ij, s_cond_ij = _bas_ij_cache[i,j]
            pair_kl_mapping, q_cond_kl, s_cond_kl = bas_kl_cache[k,l]
            npairs_ij = pair_ij_mapping.size
            npairs_kl = pair_kl_mapping.size
            if npairs_ij == 0 or npairs_kl == 0:
                continue
            llll = f'({l_symb[i]}{l_symb[j]}|{l_symb[k]}{l_symb[l]})'
            scheme = _ip1_quartets_scheme(mol, uniq_l_ctr[[i, j, k, l]])
            err = kern(
                vj_ptr, vk_ptr, ctypes.cast(_dms.data.ptr, ctypes.c_void_p),
                ctypes.c_int(n_dm), ctypes.c_int(nao), ctypes.c_int(atom0),
                ctypes.c_double(omega),
                ctypes.c_double(lr_factor),
                ctypes.c_double(sr_factor),
                rys_envs, (ctypes.c_int*2)(*scheme),
                (ctypes.c_int*8)(*shls_slice),
                ctypes.c_int(npairs_ij), ctypes.c_int(npairs_kl),
                ctypes.cast(pair_ij_mapping.data.ptr, ctypes.c_void_p),
                ctypes.cast(pair_kl_mapping.data.ptr, ctypes.c_void_p),
                ctypes.cast(q_cond_ij.data.ptr, ctypes.c_void_p),
                ctypes.cast(q_cond_kl.data.ptr, ctypes.c_void_p),
                ctypes.cast(s_cond_ij.data.ptr, ctypes.c_void_p),
                ctypes.cast(s_cond_kl.data.ptr, ctypes.c_void_p),
                ctypes.cast(_diffuse_exps.data.ptr, ctypes.c_void_p),
                ctypes.cast(dm_cond.data.ptr, ctypes.c_void_p),
                ctypes.c_float(log_cutoff),
                ctypes.c_float(dm_penalty),
                ctypes.cast(pool.data.ptr, ctypes.c_void_p),
                mol._bas.ctypes, mol._env.ctypes)
            if err != 0:
                raise RuntimeError(f'RYS_build_jk kernel for {llll} failed')
            kern_counts += 1
            prog.add(costs[i,j,k,l])
            if log.verbose >= logger.DEBUG1:
                ntasks = npairs_ij * npairs_kl
                msg = f'processing {llll} on Device {device_id} tasks ~= {ntasks}'
                t1 = timing_collection.collect(llll, t1, msg)
        return vj, vk, kern_counts, timing_collection

    results = multi_gpu.run(proc, non_blocking=True)
    prog.done(always=True)

    if log.verbose >= logger.DEBUG1:
        log.debug1('kernel launches %d', sum(x[2] for x in results))
        _TimingCollector.summary(log.debug1, (x[3] for x in results))

    vj = vk = None
    if with_k:
        vk = multi_gpu.array_reduce([x[1] for x in results], inplace=True)
        vk = vhfopt.apply_coeff_CT_mat_C(vk.reshape(-1, nao, nao))
        vk = transpose_sum(vk)
        if n_dm == 1:
            vk = vk.reshape(atom1-atom0, 3, nao_orig, nao_orig)
        else:
            # K of the sum and of the difference of the two densities -> K of each
            vk = vk.reshape(atom1-atom0, 3, 2, nao_orig, nao_orig).transpose(2,0,1,3,4)
            vk[0] += vk[1]
            vk[0] *= .5
            vk[1] *= -1
            vk[1] += vk[0]
    if with_j:
        vj = multi_gpu.array_reduce([x[0] for x in results], inplace=True)
        vj = vhfopt.apply_coeff_CT_mat_C(vj)
        vj = transpose_sum(vj)
        vj *= 2.
        vj = vj.reshape(atom1-atom0, 3, nao_orig, nao_orig)
    log.timer('vj and vk gradients', *cput0)
    return vj, vk

def _ip1_quartets_scheme(mol, l_ctr_pattern, shm_size=SHM_SIZE):
    ls = l_ctr_pattern[:,0]
    li, lj, lk, ll = ls
    order = li + lj + lk + ll
    nfi = (li + 1) * (li + 2) // 2
    nfj = (lj + 1) * (lj + 2) // 2
    nfk = (lk + 1) * (lk + 2) // 2
    nfl = (ll + 1) * (ll + 2) // 2
    gout_size = nfi * nfj * nfk * nfl
    g_size = (li+2)*(lj+1)*(lk+1)*(ll+1)
    nps = l_ctr_pattern[:,1]
    ij_prims = nps[0] * nps[1]
    nroots = (order + 1) // 2 + 1

    unit = nroots*2 + g_size*3 + 6
    counts = (shm_size - ij_prims * 8) // (unit*8)
    n = min(THREADS, _nearest_power2(counts))
    gout_stride = THREADS // n
    gout_width = 27
    while gout_stride < 16 and gout_size / (gout_stride*gout_width) > 1:
        n //= 2
        gout_stride *= 2
    return n, gout_stride

def _make_pair_mappings_for_atoms_slice(mol, bas_pair_cache, atoms_slice):
    nbas = mol.nbas
    atom0, atom1 = atoms_slice
    atom_id = cp.array(mol._bas[:,ATOM_OF])
    out = {}
    for k, (pair, q_cond, s_cond) in bas_pair_cache.items():
        pair = cp.asarray(pair)
        q_cond = cp.asarray(q_cond)
        s_cond = cp.asarray(s_cond)
        ish = pair // nbas
        i_atom = atom_id[ish]
        mask = (i_atom >= atom0) & (i_atom < atom1)
        idx = cp.where(mask)[0]
        out[k] = pair[idx], q_cond[idx], s_cond[idx]
    return out

def get_ovlp(mol):
    from gpu4pyscf.pbc.gto import int1e
    s1a = -int1e.int1e_ipovlp(mol)
    nao = s1a.shape[-1]
    s1aa = mol.intor('int1e_ipipovlp', comp=9).reshape(3,3,nao,nao)
    s1ab = mol.intor('int1e_ipovlpip', comp=9).reshape(3,3,nao,nao)
    return cp.asarray(s1aa), cp.asarray(s1ab), cp.asarray(s1a)

def solve_mo1(mf, mo_energy, mo_coeff, mo_occ, h1mo,
              fx=None, atmlst=None, max_memory=4000, verbose=None,
              max_cycle=50, level_shift=0, residual_tol=None, scale_trials=False,
              fx_cheap=None, second_order=None):
    '''Solve the CPHF equation for the first orbitals.
    Note: These orbitals are represented in MO basis. This is different to the
    solve_mo1 function in the PySCF CPU version, which transforms the mo1 to AO
    basis. Additionally, the return format is also different to the CPU version.
    This function returns orbitals in a single tensor while the CPU version
    returns a list of mo1 orbitals.

    Kwargs:
        fx : function(dm_mo) => v1_mo
            A function to generate the induced potential.
            See also the function gen_vind.
        residual_tol : float
            If set, solve with cphf.solve_residual to this tolerance, otherwise
            with the Krylov solver to mf.conv_tol_cpscf times the atoms of a
            block. Hessian objects pass their cphf_residual_tol
        scale_trials : bool
            scale_trials of cphf.solve_residual
        fx_cheap : function(dm_mo) => v1_mo
            The induced potential of a cheaper model (with residual_tol). The
            equations of this model are solved first, and the solver for fx
            starts from their solution and takes its trial vectors from this
            model's corrections of its residuals: fx is then evaluated for
            the start and for one or two sets of trial vectors, and the
            solution is that of fx to residual_tol.
        second_order : dict
            Gets 'de2' [natm,natm,3,3] (with residual_tol): what hess_elec
            adds to the terms it takes from these orbitals, so that they are
            right to second order in the residuals of the equations. With x
            the solution, x0 the uncoupled one and r the residual, the terms
            of the perturbations A and B are off by 4 (x_A - x0_A) r_B at
            first order: nothing for the plain solver on one block of atoms
            (r is orthogonal to the trial vectors that x - x0 is made of),
            but not for a start from a cheaper model's solution, nor between
            two blocks.
    '''
    from gpu4pyscf.pbc.gto import int1e
    mol = mf.mol
    log = logger.new_logger(mf, verbose)
    t0 = log.init_timer()

    occidx = mo_occ > 0
    viridx = mo_occ == 0
    e_a = mo_energy[viridx]
    e_i = mo_energy[occidx]
    e_ai = 1 / (e_a[:,None] + level_shift - e_i)
    nvir, nocc = e_ai.shape

    if cupy.any(cp.isinf(e_ai)) or cupy.any(cp.isnan(e_ai)):
        raise ValueError(f"e_ai = {e_ai} contains inf or nan, likely because HOMO-LUMO gap is zero.")

    mocc = mo_coeff[:,occidx]
    nao, nmo = mo_coeff.shape
    natm = mol.natm

    if fx is None:
        fx = gen_vind(mf, mo_coeff, mo_occ)

    def fvind_vo(mo1):
        mo1 = mo1.reshape(-1,nmo, nocc)
        v = fx(mo1).reshape(-1,nmo, nocc)
        if level_shift != 0:
            v -= mo1 * level_shift
        v[:,viridx,:] *= e_ai
        v[:,occidx,:] = 0
        return v.reshape(-1,nmo*nocc)

    ipovlp = -int1e.int1e_ipovlp(mol)
    cp.get_default_memory_pool().free_all_blocks()

    avail_mem = get_avail_mem()
    # *4 for input dm, vj, vk, and vxc
    blksize = int(min(avail_mem*.5 / (8*3*(nao*nocc*3+nao*nao)), # in MO
                      avail_mem*.5 / (8*nao*nao*3*3))) # vj, vk, dm in AO
    blksize = _cphf_atom_block(blksize, natm)
    log.debug(f'GPU memory {avail_mem/GB:.1f} GB available')
    log.debug(f'{blksize} atoms in each block CPHF equation')

    mo1s = np.zeros(h1mo.shape)
    e1s = np.zeros((natm, 3, nocc, nocc))
    aoslices = mol.aoslice_by_atom()
    kept = [] if second_order is not None else None
    for i0, i1 in lib.prange(0, natm, blksize):
        log.info('Solving CPHF equation for atoms [%d:%d]', i0, i1)

        h1mo_blk = cp.asarray(h1mo[i0:i1])
        s1mo_blk = cp.empty_like(h1mo_blk)
        for k, (p0, p1) in enumerate(aoslices[i0:i1,2:]):
            s1ao = cp.zeros((3,nao,nao))
            s1ao[:,p0:p1] += ipovlp[:,p0:p1]
            s1ao[:,:,p0:p1] += ipovlp[:,p0:p1].transpose(0,2,1)
            tmp = contract('xij,jo->xio', s1ao, mocc)
            s1mo_blk[k] = contract('xio,ip->xpo', tmp, mo_coeff)

        if residual_tol is not None:
            nset = (i1 - i0) * 3
            x0 = trials = None
            if fx_cheap is not None:
                x0, trials = _cheap_start_and_trials(
                    fx_cheap, mo_energy, mo_occ, h1mo_blk.reshape(nset,nmo,nocc),
                    s1mo_blk.reshape(nset,nmo,nocc), max_cycle, residual_tol,
                    level_shift, log, scale_trials)
            mo1, mo_e1 = cphf.solve_residual(
                fx, mo_energy, mo_occ, h1mo_blk.reshape(nset,nmo,nocc),
                s1mo_blk.reshape(nset,nmo,nocc), max_cycle=max_cycle,
                tol=residual_tol, verbose=log, level_shift=level_shift,
                scale_trials=scale_trials, x0=x0, trials=trials,
                second_order=kept)
            mo1s[i0:i1] = mo1.reshape(i1-i0,3,nmo,nocc).get()
            e1s[i0:i1] = mo_e1.reshape(i1-i0,3,nocc,nocc).get()
            mo1 = mo_e1 = s1mo_blk = h1mo_blk = None
            if kept and blksize < natm:
                # several blocks: off the device until all are solved
                kept[-1] = tuple(x.get() for x in kept[-1])
            continue

        mo1 = hs = h1mo_blk - s1mo_blk * e_i
        mo_e1 = hs[:,:,occidx]
        mo1[:,:,viridx] *= -e_ai
        mo1[:,:,occidx] = -s1mo_blk[:,:,occidx] * .5
        hs = s1mo_blk = h1mo_blk = None

        tol = mf.conv_tol_cpscf * (i1 - i0)
        lindep = max(tol**2, np.finfo(mo1.real.dtype).eps)
        raw_mo1 = krylov(fvind_vo, mo1.reshape(-1,nmo*nocc),
                         tol=tol, max_cycle=max_cycle, lindep=lindep, verbose=log)
        raw_mo1 = raw_mo1.reshape(i1-i0,3,nmo,nocc)
        raw_mo1[:,:,occidx] = mo1[:,:,occidx]

        v1 = fx(raw_mo1).reshape(i1-i0,3,nmo,nocc)
        mo1[:,:,viridx] -= v1[:,:,viridx] * e_ai
        mo_e1 += v1[:,:,occidx]
        mo_e1 += mo1[:,:,occidx] * (e_i[:,None] - e_i)

        mo1s[i0:i1] = mo1.get()
        e1s[i0:i1] = mo_e1.get()
        mo1 = raw_mo1 = mo_e1 = v1 = None
    if kept:
        second_order['de2'] = _second_order_term(kept, natm, 4.)
    log.timer('CPHF solver', *t0)
    return mo1s, e1s

def _cphf_atom_block(blksize, natm):
    '''The atoms of a block of the CPHF equations (solve_mo1), from the number
    blksize that the available memory takes at once: all natm atoms, or a
    multiple of ALIGNED**2, or, below that, as many as fit (more blocks, each
    with its own responses: slower, where upstream stopped for lack of the
    memory for ALIGNED**2 atoms, also for molecules with fewer atoms).'''
    if blksize < 1:
        raise RuntimeError('GPU memory insufficient for solving CPHF equations')
    if blksize >= natm:
        return natm
    if blksize >= ALIGNED**2:
        return (blksize // ALIGNED**2) * ALIGNED**2
    return blksize

def _second_order_term(kept, natm, factor):
    '''-factor (x_A - x0_A) r_B as [natm,natm,3,3], from the pairs (x - x0, r)
    of the blocks of perturbations (second_order of cphf.solve_residual): see
    solve_mo1'''
    n = sum(len(d) for d, r in kept)
    assert n == natm * 3
    w = cupy.empty((n,n))
    p0 = 0
    for d, _ in kept:
        p1 = p0 + len(d)
        d = cupy.asarray(d)
        q0 = 0
        for _, r in kept:
            q1 = q0 + len(r)
            w[p0:p1,q0:q1] = d.dot(cupy.asarray(r).T)
            q0 = q1
        p0 = p1
    w *= -factor
    return w.reshape(natm,3,natm,3).transpose(0,2,1,3)

# A correction step of the two-level CPHF, for the perturbations whose residual
# with the model's own response is above the tolerance: where the largest of
# these residuals is within this factor of the tolerance, the trial vectors are
# the preconditioned residuals, as in the plain solver, whose step takes a
# residual down by an order of magnitude (one more response of the model, none
# of the cheap model); beyond it, the cheap model's solutions for the residuals
# (several responses of the cheap model, each with the model's own J and K by
# default).
TWO_LEVEL_PLAIN_STEP = 4.

def _cheap_start_and_trials(fx_cheap, mo_energy, mo_occ, h1, s1, max_cycle, tol,
                            level_shift, log, scale_trials=False):
    '''x0 and trials of cphf.solve_residual from the response fx_cheap of a
    cheaper model: the virtual block of that model's solution, and, for a set
    of residuals r, its solutions d of ((e_a - e_i) + fx_cheap) d = r, to a
    fifth of the tolerance or a hundredth of their size (the preconditioned
    residuals where they are small, see TWO_LEVEL_PLAIN_STEP). scale_trials:
    as for the model's own solver.'''
    viridx = mo_occ == 0
    nset, nmo, nocc = h1.shape
    e_ai = mo_energy[viridx][:,None] - mo_energy[mo_occ > 0]
    nvir = e_ai.shape[0]
    log.info('CPHF: the cheap model')
    x0 = cphf.solve_residual(fx_cheap, mo_energy, mo_occ, h1, s1, max_cycle=max_cycle,
                             tol=tol, verbose=log, level_shift=level_shift,
                             scale_trials=scale_trials)[0][:,viridx]

    def trials(r):
        n = len(r)
        size = float(cupy.linalg.norm(r / e_ai.ravel(), axis=1).max())
        if size <= tol * TWO_LEVEL_PLAIN_STEP:
            log.info('CPHF: %d residuals of size %.3g, preconditioned', n, size)
            return r / (e_ai.ravel() + level_shift)
        h = cupy.zeros((n,nmo,nocc))
        h[:,viridx] = -r.reshape(n,nvir,nocc)
        log.info('CPHF: the cheap model for %d residuals of size %.3g', n, size)
        d = cphf.solve_residual(fx_cheap, mo_energy, mo_occ, h, cupy.zeros_like(h),
                                max_cycle=max_cycle, tol=max(tol*.2, size*1e-2),
                                verbose=log, level_shift=level_shift,
                                scale_trials=scale_trials)[0]
        return d[:,viridx].reshape(n,-1)
    return x0, trials

def gen_vind(hessobj, mo_coeff, mo_occ):
    mol = hessobj.mol
    mo_coeff = cupy.asarray(mo_coeff)
    mo_occ = cupy.asarray(mo_occ)
    nao, nmo = mo_coeff.shape
    orbo = mo_coeff[:,mo_occ>0]
    nocc = orbo.shape[1]
    orbo_2 = orbo * 2

    def fx(mo1):
        mo1 = cupy.asarray(mo1)
        mo1 = mo1.reshape(-1,nmo,nocc)
        mo1_mo = contract('npo,ip->nio', mo1, mo_coeff)
        dm1 = cp.asarray(contract('npi,qi->npq', mo1_mo, orbo_2), order='C')
        transpose_sum(dm1, inplace=True, hermi=1)
        dm1 = tag_array(dm1, mo1=mo1_mo, occ_coeff=orbo, symmetrize=1)
        return hessobj.get_veff_resp_mo(mol, dm1, mo_coeff, mo_occ, hermi=1)
    return fx

def hess_nuc_elec_ecp(mol, dm):
    '''
    Calculate hessian contribution due to (nuc, elec) pair with ECP
    '''
    nao = mol.nao
    natm = mol.natm
    aoslices = mol.aoslice_by_atom()
    ecp_atoms = sorted(set(mol._ecpbas[:,ATOM_OF]))
    n_ecp_atm = len(ecp_atoms)
    de_ecp = cupy.zeros([3,3,natm,natm])
    rinv2aa = -get_ecp_ipip(mol, ip_type='ipipv').reshape(n_ecp_atm,3,3,nao,nao)
    for idx, atm_id in enumerate(ecp_atoms):
        de = contract('xypq,pq->xyp', rinv2aa[idx], dm)
        de = cupy.asarray([cupy.sum(de[:,:,p0:p1], axis=2) for p0,p1 in aoslices[:,2:]])
        de_ecp[:,:,atm_id] += de.transpose([1,2,0])
        de_ecp[:,:,:,atm_id] += de.transpose([2,1,0])

        # 2nd derivative on ECP basis
        de = contract('xypq,pq->xy', rinv2aa[idx], dm)
        de_ecp[:,:,atm_id,atm_id] -= de

    rinv2ab = -get_ecp_ipip(mol, ip_type='ipvip').reshape(n_ecp_atm,3,3,nao,nao)
    for idx, atm_id in enumerate(ecp_atoms):
        de = contract('xypq,pq->xyp', rinv2ab[idx], dm).transpose(1,0,2)
        de = cupy.asarray([cupy.sum(de[:,:,p0:p1], axis=2) for p0,p1 in aoslices[:,2:]])
        de_ecp[:,:,atm_id] += de.transpose([1,2,0])
        de_ecp[:,:,:,atm_id] += de.transpose([2,1,0])

        # 2nd derivative on ECP basis
        de = contract('xypq,pq->xy', rinv2ab[idx], dm)
        de_ecp[:,:,atm_id,atm_id] -= de

    return de_ecp

def kernel(hessobj, mo_energy=None, mo_coeff=None, mo_occ=None, atmlst=None):
    cput0 = (logger.process_clock(), logger.perf_counter())
    if mo_energy is None:
        if hessobj.base.mo_energy is None:
            hessobj.base.run()
        mo_energy = hessobj.base.mo_energy
    if mo_coeff is None: mo_coeff = hessobj.base.mo_coeff
    if mo_occ is None: mo_occ = hessobj.base.mo_occ
    if atmlst is None:
        atmlst = hessobj.atmlst
    else:
        hessobj.atmlst = atmlst

    if hessobj.verbose >= logger.INFO:
        hessobj.dump_flags()

    de = hessobj.hess_elec(mo_energy, mo_coeff, mo_occ, atmlst=atmlst)
    hessobj.de = de.get() + hessobj.hess_nuc(hessobj.mol, atmlst=atmlst)
    mf = hessobj.base
    if mf.do_disp():
        h_disp = hessobj.get_dispersion()
        hessobj.hess_disp = h_disp
        hessobj.hess_mf = hessobj.de
        atmlst = range(hessobj.mol.natm)
        for k, katm in enumerate(atmlst):
            for l, latm in enumerate(atmlst):
                hessobj.de[k,l] += h_disp[k,l]
    logger.timer(hessobj, 'SCF hessian', *cput0)

    return hessobj.de

def hcore_generator(hessobj, mol=None):
    raise NotImplementedError

def _ao2mo(v_ao, mocc, mo_coeff):
    v_ao = contract('nij,jo->nio', v_ao, mocc)
    return contract('nio,ip->npo', v_ao, mo_coeff)

def _get_jk_mo(hessobj, mol, dms, mo_coeff, mo_occ,
               hermi=1, with_j=True, with_k=True,
               omega=None, lr_factor=None, sr_factor=None):
    ''' Compute J/K matrices in MO for multiple DMs
    '''
    assert hermi == 1
    mf = hessobj.base
    omega, lr_factor, sr_factor = _check_rsh_factors(mol, omega, lr_factor, sr_factor)
    vj = vk = None
    nao = dms.shape[-1]
    dms = dms.reshape(-1,nao,nao)
    n_dm = len(dms)
    if (with_j and with_k and JK_MO_ONE_PASS and
        omega == 0 and lr_factor == 1 and sr_factor == 1):
        # The Rys J+K kernels evaluate each integral once for all densities. The
        # J-engine evaluates its integrals again for every block of 8 densities,
        # and the CPHF solver passes 3*natm of them.
        if omega not in mf._opt_gpu:
            with mol.with_range_coulomb(omega):
                mf._opt_gpu[omega] = _VHFOpt(mol, mf.direct_scf_tol).build()
        kopt = mf._opt_gpu[omega]
        _dms = kopt.apply_coeff_C_mat_CT(dms)
        vj, vk = kopt.get_jk(_dms, hermi, mf.verbose)
        _mo_coeff = kopt.apply_coeff_C_mat(mo_coeff)
        _mocc = _mo_coeff[:,mo_occ>0.5]
        vj = _ao2mo(vj, _mocc, _mo_coeff).reshape(n_dm,-1)
        vk = _ao2mo(vk, _mocc, _mo_coeff).reshape(n_dm,-1)
        return vj, vk
    # When hessian obj is converted from CPU instance, _opt_jengine and _opt_gpu
    # might not be initialized
    if with_j:
        if omega not in mf._opt_jengine:
            mf._opt_jengine[omega] = j_engine._VHFOpt(mol, mf.direct_scf_tol).build()
        jopt = mf._opt_jengine[omega]
        _dms = jopt.apply_coeff_C_mat_CT(dms)
        vj = jopt.get_j(_dms, mf.verbose)
        _mo_coeff = jopt.apply_coeff_C_mat(mo_coeff)
        _mocc = _mo_coeff[:,mo_occ>0.5]
        vj = _ao2mo(vj, _mocc, _mo_coeff).reshape(n_dm,-1)
    if with_k:
        if omega not in mf._opt_gpu:
            with mol.with_range_coulomb(omega):
                mf._opt_gpu[omega] = _VHFOpt(mol, mf.direct_scf_tol).build()
        kopt = mf._opt_gpu[omega]
        _dms = kopt.apply_coeff_C_mat_CT(dms)
        vk = kopt.get_k(_dms, hermi, mf.verbose, omega, lr_factor, sr_factor)
        _mo_coeff = kopt.apply_coeff_C_mat(mo_coeff)
        _mocc = _mo_coeff[:,mo_occ>0.5]
        vk = _ao2mo(vk, _mocc, _mo_coeff).reshape(n_dm,-1)
    return vj, vk

def _get_veff_resp_mo(hessobj, mol, dms, mo_coeff, mo_occ, hermi=1, omega=None):
    vj, vk = hessobj.get_jk_mo(mol, dms, mo_coeff, mo_occ,
                     hermi=hermi, with_j=True, with_k=True, omega=omega)
    return vj - 0.5 * vk

def _sgx_response_k(hessobj):
    '''The SGX object of the CPHF response under hessobj.sgx_response, made at
    the first call and kept on hessobj; None without sgx_response'''
    if not getattr(hessobj, 'sgx_response', False):
        return None
    mol = hessobj.mol
    key = (mol, hessobj.sgx_response_level, hessobj.sgx_response_dtype)
    kept = hessobj.__dict__.get('_sgx_response_k')
    if kept is None or kept[0] != key:
        from gpu4pyscf.sgx import sgx
        with_sgx = sgx.SGX(mol)
        with_sgx.grids_level = hessobj.sgx_response_level
        with_sgx.kernel_dtype = hessobj.sgx_response_dtype
        with_sgx.verbose = hessobj.verbose
        with_sgx.stdout = hessobj.stdout
        with_sgx.build()
        logger.info(hessobj, 'CPHF response with %s and SGX K on grid level %d, %d points, %s kernels',
                    'the exact J' if hessobj.sgx_response_auxbasis is None else
                    'RI-J (%s)' % hessobj.sgx_response_auxbasis,
                    with_sgx.grids_level, with_sgx.size, with_sgx.kernel_dtype)
        kept = hessobj._sgx_response_k = (key, with_sgx)
    return kept[1]

def _response_j_mo(hessobj, mol, dms, mo_coeff, mo_occ):
    '''The J of the response densities dms in the MO form of hessobj.get_jk_mo:
    RI-J in sgx_response_auxbasis under sgx_response, else get_jk_mo's own.
    Unrestricted orbitals: dms [2,nset,nao,nao] (or [2*nset,nao,nao]), J of
    the summed spin densities in the blocks of the two spins.'''
    auxbasis = None
    if getattr(hessobj, 'sgx_response', False):
        auxbasis = hessobj.sgx_response_auxbasis
    if auxbasis is None:
        return hessobj.get_jk_mo(mol, dms, mo_coeff, mo_occ, hermi=1, with_k=False)[0]
    from gpu4pyscf.df import df, df_jk
    key = (mol, str(auxbasis))
    kept = hessobj.__dict__.get('_sgx_response_dfj')
    if kept is None or kept[0] != key:
        aux = auxbasis
        if isinstance(aux, str) and aux.lower().replace('-', '_') == 'aug_etb':
            from pyscf.df import aug_etb
            aux = aug_etb(mol)
        dfj = df.DF(mol, auxbasis=aux)
        dfj.verbose = hessobj.verbose
        dfj.stdout = hessobj.stdout
        kept = hessobj._sgx_response_dfj = (key, dfj)
    dfj = kept[1]
    mo_coeff = cupy.asarray(mo_coeff)
    mo_occ = cupy.asarray(mo_occ)
    nao = dms.shape[-1]
    dms = cupy.asarray(dms).reshape(-1, nao, nao)
    if mo_coeff.ndim == 2:
        vj = df_jk.get_j(dfj, dms, hermi=1)
        mocc = mo_coeff[:,mo_occ>0.5]
        return _ao2mo(vj, mocc, mo_coeff).reshape(len(dms), -1)
    n2 = len(dms) // 2
    vj = df_jk.get_j(dfj, dms[:n2] + dms[n2:], hermi=1)
    out = []
    for s in range(2):
        mocc = mo_coeff[s][:,mo_occ[s]>0.5]
        out.append(_ao2mo(vj, mocc, mo_coeff[s]).reshape(n2, -1))
    return cupy.hstack(out)

class HessianBase(lib.StreamObject):

    to_cpu = utils.to_cpu
    to_gpu = utils.to_gpu
    device = utils.device

    # attributes
    max_cycle   = rhf_hess_cpu.HessianBase.max_cycle
    level_shift = rhf_hess_cpu.HessianBase.level_shift
    # The CPHF equations are solved until the residual of every perturbation,
    # divided by the orbital energy differences, is below this
    # (cphf.solve_residual). None: the Krylov solver, to base.conv_tol_cpscf
    # times the atoms of a block, which stops on the size of its vectors and
    # short of a converged solution for DFT.
    cphf_residual_tol = getattr(__config__, 'hessian_rhf_cphf_residual_tol', 1e-4)
    # Two-level CPHF (with cphf_residual_tol): the equations of a cheap model
    # are solved first, and the model's own response is then built for that
    # solution, and for the cheap model's corrections of its residuals where
    # these are above cphf_residual_tol: once or twice where the plain solver
    # builds it in every cycle. The solution is the model's own, to
    # cphf_residual_tol. False: the plain solver.
    cphf_two_level = getattr(__config__, 'hessian_rhf_cphf_two_level', True)
    # The parts of the response that the cheap model takes on its own terms
    # (hessian.rks._gen_vind_cheap): 'nlc', the VV10 term on the grids of
    # cphf_two_level_nlcgrids_level, whose all-pairs kernel is most of a
    # response and whose coarse grid leaves the residuals below the default
    # tolerance, so that the model's own response is built once; 'xc', the XC
    # term on the grids of cphf_two_level_grids_level, and 'k', the
    # seminumerical exchange of scf.two_level, which each cost a second
    # response of the model and save less than that for small basis sets.
    # Without a cheap model (no VV10 term, for the default) the solver is the
    # plain one.
    cphf_two_level_parts = getattr(__config__, 'hessian_rhf_cphf_two_level_parts', ('nlc',))
    cphf_two_level_grids_level = getattr(__config__, 'hessian_rhf_cphf_two_level_grids_level', 0)
    cphf_two_level_nlcgrids_level = getattr(__config__, 'hessian_rhf_cphf_two_level_nlcgrids_level', 0)
    # An approximation, off by default (the CPU tree's sgx_response): the J and
    # K of the CPHF response, only those, from RI-J in sgx_response_auxbasis
    # (None: the exact J) and the seminumerical K of gpu4pyscf.sgx on its grid
    # of level sgx_response_level, its kernels in sgx_response_dtype. The SCF,
    # the derivative integrals and the XC and VV10 responses stay exact. RKS
    # and UKS. 'aug_etb' is the even-tempered basis of pyscf.df.aug_etb(mol).
    sgx_response = getattr(__config__, 'hessian_rhf_sgx_response', False)
    sgx_response_level = getattr(__config__, 'hessian_rhf_sgx_response_level', 1)
    sgx_response_dtype = getattr(__config__, 'hessian_rhf_sgx_response_dtype', 'float')
    sgx_response_auxbasis = getattr(__config__, 'hessian_rhf_sgx_response_auxbasis', None)
    _keys       = rhf_hess_cpu.HessianBase._keys | {
        'cphf_residual_tol', 'cphf_two_level', 'cphf_two_level_parts',
        'cphf_two_level_grids_level', 'cphf_two_level_nlcgrids_level',
        'sgx_response', 'sgx_response_level', 'sgx_response_dtype', 'sgx_response_auxbasis'}

    # methods
    hess_elec       = rhf_hess_cpu.HessianBase.hess_elec
    make_h1         = rhf_hess_cpu.HessianBase.make_h1
    hcore_generator = hcore_generator  # the functionality is different from cpu version
    hess_nuc        = rhf_hess_cpu.HessianBase.hess_nuc
    get_dispersion  = dispersion.get_dispersion
    gen_vind        = NotImplemented
    get_jk          = NotImplemented
    get_hcore       = NotImplemented
    kernel = hess = kernel

    def solve_mo1(self, mo_energy, mo_coeff, mo_occ, h1mo,
                  fx=None, atmlst=None, max_memory=4000, verbose=None):
        from gpu4pyscf.dft import rks
        if self.sgx_response and not isinstance(self.base, rks.KohnShamDFT):
            raise NotImplementedError('sgx_response of Hartree-Fock Hessians')
        # The J and K of direct SCF skip more for the smaller trial vectors of
        # the later cycles; density fitting has no such screening to gain from.
        scale_trials = getattr(self.base, 'with_df', None) is None
        fx_cheap = None
        if (self.cphf_two_level and self.cphf_residual_tol is not None
                and getattr(self, 'gen_vind_cheap', None) is not None):
            fx_cheap = self.gen_vind_cheap(mo_coeff, mo_occ)
        second_order = {}
        out = solve_mo1(self.base, mo_energy, mo_coeff, mo_occ, h1mo,
                        fx, atmlst, max_memory, verbose,
                        max_cycle=self.max_cycle, level_shift=self.level_shift,
                        residual_tol=self.cphf_residual_tol, scale_trials=scale_trials,
                        fx_cheap=fx_cheap, second_order=second_order)
        # for hess_elec, which takes it when it has called this function
        self._cphf_second_order = second_order.get('de2')
        return out

    def dump_flags(self, verbose=None):
        log = logger.new_logger(self, verbose)
        log.info('\n')
        if hasattr(self.base, 'converged') and not self.base.converged:
            log.warn('Ground state %s not converged',
                     self.base.__class__.__name__)
        log.info('******** %s for %s ********',
                 self.__class__, self.base.__class__)
        log.info('Max_memory %d MB (current use %d MB)',
                 self.max_memory, lib.current_memory()[0])
        return self

    def reset(self, mol=None):
        if mol is not None:
            self.mol = mol
        self.base.reset(mol)
        return self

class Hessian(HessianBase):
    '''Non-relativistic restricted Hartree-Fock hessian'''

    def __init__(self, scf_method):
        assert isinstance(scf_method, scf.hf.SCF)
        self.verbose = scf_method.verbose
        self.stdout = scf_method.stdout
        self.mol = scf_method.mol
        self.base = scf_method
        self.max_memory = self.mol.max_memory
        self.atmlst = None
        self.de = numpy.zeros((0,0,3,3))  # (A,B,dR_A,dR_B)
        self._keys = set(self.__dict__.keys())

    partial_hess_elec = partial_hess_elec
    hess_elec = hess_elec
    make_h1 = make_h1
    gen_hop = NotImplemented
    gen_vind = gen_vind
    get_jk_mo = _get_jk_mo
    get_veff_resp_mo = _get_veff_resp_mo

# Inject to RHF class
scf.hf.RHF.Hessian = lib.class_as_method(Hessian)
