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

'''The excited-state derivatives that leave out the VV10 terms (those of the
VV10 potential of the ground-state Fock matrix, which the TDA/TDDFT gradients
of grad.tdrks and grad.tduks have) raise for VV10 functionals instead of
returning results without them: the TDDFT-ris gradients, the nonadiabatic
couplings (ground-excited, excited-excited, NAC_multistates, TDDFT-ris) and the
spin-flip gradients and couplings, also with density fitting.'''

import unittest
import pytest
import pyscf
from pyscf import dft
from gpu4pyscf.tdscf import ris
from gpu4pyscf.tdscf import uhf as tduhf

atom = """
O       0.0000000000     0.0000000000     0.0000000000
H       0.0000000000    -0.7570000000     0.5870000000
H       0.0000000000     0.7570000000     0.5870000000
"""


def _ks(spin=0, density_fit=False):
    mol = pyscf.M(atom=atom, basis="631g", spin=spin, verbose=0)
    mf = dft.KS(mol, xc="wb97x-v").to_gpu()
    if density_fit:
        mf = mf.density_fit()
    mf.grids.atom_grid = (50, 194)
    mf.nlcgrids.atom_grid = (14, 50)
    mf.kernel()
    assert mf.do_nlc()
    return mf


def setUpModule():
    global mf_rks, mf_rks_df, mf_triplet, mf_triplet_df
    mf_rks = _ks()
    mf_rks_df = _ks(density_fit=True)
    mf_triplet = _ks(spin=2)
    mf_triplet_df = _ks(spin=2, density_fit=True)


def tearDownModule():
    global mf_rks, mf_rks_df, mf_triplet, mf_triplet_df
    del mf_rks, mf_rks_df, mf_triplet, mf_triplet_df


def _ris_tda(mf):
    td = ris.TDA(mf=mf, nstates=3, spectra=False, single=False, gram_schmidt=True)
    td.Ktrunc = 0.0
    td.conv_tol = 1e-4
    td.kernel()
    return td


class KnownValues(unittest.TestCase):
    def test_ris_gradients(self):
        for mf in (mf_rks, mf_rks_df):
            td = _ris_tda(mf)
            with pytest.raises(NotImplementedError, match="VV10"):
                td.nuc_grad_method().kernel(state=1)

    def test_nac(self):
        for mf in (mf_rks, mf_rks_df):
            td = mf.TDA().set(nstates=3)
            td.kernel()
            for states in ((0, 1), (1, 2)):
                nac = td.nac_method()
                nac.states = states
                with pytest.raises(NotImplementedError, match="VV10"):
                    nac.kernel()

    def test_nac_multistates(self):
        for mf in (mf_rks, mf_rks_df):
            td = mf.TDA().set(nstates=3)
            td.kernel()
            nac = td.nac_gradient_method()
            nac.states = (0, 1, 2)
            with pytest.raises(NotImplementedError, match="VV10"):
                nac.kernel()

    def test_ris_nac(self):
        for mf in (mf_rks, mf_rks_df):
            td = _ris_tda(mf)
            for states in ((0, 1), (1, 2)):
                nac = td.nac_method()
                nac.states = states
                with pytest.raises(NotImplementedError, match="VV10"):
                    nac.kernel()
            nac = td.nac_gradient_method()
            nac.states = (0, 1, 2)
            with pytest.raises(NotImplementedError, match="VV10"):
                nac.kernel()

    def test_spin_flip(self):
        for mf in (mf_triplet, mf_triplet_df):
            td = tduhf.SpinFlipTDA(mf).set(nstates=3, extype=1, collinear="mcol",
                                           collinear_samples=20)
            td.kernel()
            with pytest.raises(NotImplementedError, match="VV10"):
                td.Gradients().kernel(state=1)
            with pytest.raises(NotImplementedError, match="VV10"):
                td.NAC().kernel(states=(1, 2))

    def test_tda_gradients_run(self):
        # the TDA gradients have the VV10 terms: no error
        td = mf_rks.TDA().set(nstates=3)
        td.kernel()
        td.nuc_grad_method().kernel(state=1)


if __name__ == "__main__":
    print("Excited-state derivatives without VV10 terms raise for VV10 functionals")
    unittest.main()
