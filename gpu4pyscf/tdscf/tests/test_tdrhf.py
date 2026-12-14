# Copyright 2021-2024 The PySCF Developers. All Rights Reserved.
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

import unittest
import numpy as np
import cupy as cp
from pyscf import lib, gto, scf
from gpu4pyscf import tdscf

class KnownValues(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        mol = gto.Mole()
        mol.verbose = 7
        mol.output = '/dev/null'
        mol.atom = [
            ['H' , (0. , 0. , .917)],
            ['F' , (0. , 0. , 0.)], ]
        mol.basis = '631g'
        mol.symmetry = True
        cls.mol = mol.build()
        cls.mf = scf.RHF(mol).to_gpu().run()
        cls.df_mf = scf.RHF(mol).to_gpu().density_fit().run()
        cls.nstates = 5 # make sure first 3 states are converged

    @classmethod
    def tearDownClass(cls):
        cls.mol.stdout.close()

    def test_tda_singlet(self):
        mf = self.mf
        nstates = self.nstates
        td = mf.TDA().set(nstates=nstates)
        assert td.device == 'gpu'
        e = td.kernel()[0]
        ref = [11.9027511, 11.9027511, 16.8603101]
        self.assertAlmostEqual(abs(e[:len(ref)] * 27.2114 - ref).max(), 0, 4)
        dip = td.transition_dipole()
        self.assertAlmostEqual(lib.fp(np.linalg.norm(dip, axis=1)), -0.65616659, 5)

        df_mf = self.df_mf
        td = df_mf.TDA().set(nstates=nstates)
        e = td.kernel()[0]
        ref = td.to_cpu().kernel()[0][:3]
        self.assertAlmostEqual(abs(e[:len(ref)] - ref).max(), 0, 7)
        dip = td.transition_dipole()
        self.assertAlmostEqual(lib.fp(np.linalg.norm(dip, axis=1)), -0.65618093, 5)

    def test_tda_triplet(self):
        mf = self.mf
        nstates = self.nstates
        td = mf.TDA().set(nstates=nstates)
        assert td.device == 'gpu'
        td.singlet = False
        e = td.kernel()[0]
        ref = [11.0174650, 11.0174650, 13.1694960]
        self.assertAlmostEqual(abs(e[:len(ref)] * 27.2114 - ref).max(), 0, 4)
        dip = td.transition_dipole()
        self.assertAlmostEqual(abs(dip).max(), 0, 8)

        df_mf = self.df_mf
        td = df_mf.TDA().set(nstates=nstates)
        td.singlet = False
        e = td.kernel()[0]
        ref = td.to_cpu().kernel()[0][:3]
        self.assertAlmostEqual(abs(e[:len(ref)] - ref).max(), 0, 7)
        dip = td.transition_dipole()
        self.assertAlmostEqual(abs(dip).max(), 0, 8)

    def test_tdhf_singlet(self):
        mf = self.mf
        nstates = self.nstates
        td = mf.TDHF().set(nstates=nstates)
        assert td.device == 'gpu'
        e = td.kernel()[0]
        ref = [11.8348584, 11.8348584, 16.6630381]
        self.assertAlmostEqual(abs(e[:len(ref)] * 27.2114 - ref).max(), 0, 4)
        dip = td.transition_dipole()
        self.assertAlmostEqual(lib.fp(np.linalg.norm(dip, axis=1)), -0.64009191, 5)

        df_mf = self.df_mf
        td = df_mf.TDHF().set(nstates=nstates)
        e = td.kernel()[0]
        ref = td.to_cpu().kernel()[0][:3]
        self.assertAlmostEqual(abs(e[:len(ref)] - ref).max(), 0, 7)
        dip = td.transition_dipole()
        self.assertAlmostEqual(lib.fp(np.linalg.norm(dip, axis=1)), -0.64011895, 5)

    def test_tdhf_triplet(self):
        mf = self.mf
        nstates = self.nstates
        td = mf.TDHF().set(nstates=nstates)
        assert td.device == 'gpu'
        td.singlet = False
        e = td.kernel()[0]
        ref = [10.8919091, 10.8919091, 12.6343507]
        self.assertAlmostEqual(abs(e[:len(ref)] * 27.2114 - ref).max(), 0, 4)
        dip = td.transition_dipole()
        self.assertAlmostEqual(abs(dip).max(), 0, 8)

        df_mf = self.df_mf
        td = df_mf.TDHF().set(nstates=nstates)
        td.singlet = False
        e = td.kernel()[0]
        ref = td.to_cpu().kernel()[0][:3]
        self.assertAlmostEqual(abs(e[:len(ref)] - ref).max(), 0, 7)
        dip = td.transition_dipole()
        self.assertAlmostEqual(abs(dip).max(), 0, 8)

    def test_tda_vind(self):
        mf = self.mf
        nocc = self.mol.nelectron // 2
        nmo = mf.mo_energy.size
        nvir = nmo - nocc
        zs = np.random.rand(3,nocc,nvir)
        ref = mf.to_cpu().TDA().set(singlet=False).gen_vind()[0](zs)
        dat = mf.TDA().set(singlet=False).gen_vind()[0](cp.asarray(zs)).get()
        self.assertAlmostEqual(abs(ref - dat).max(), 0, 9)

        df_mf = self.df_mf
        ref = df_mf.to_cpu().TDA().set(singlet=True).gen_vind()[0](zs)
        dat = df_mf.TDA().set(singlet=True).gen_vind()[0](cp.asarray(zs)).get()
        self.assertAlmostEqual(abs(ref - dat).max(), 0, 9)

    def test_tdhf_vind(self):
        mf = self.mf
        nocc = self.mol.nelectron // 2
        nmo = mf.mo_energy.size
        nvir = nmo - nocc
        zs = np.random.rand(3,2,nocc,nvir)
        ref = mf.to_cpu().TDHF().set(singlet=True).gen_vind()[0](zs)
        dat = mf.TDHF().set(singlet=True).gen_vind()[0](zs).get()
        self.assertAlmostEqual(abs(ref - dat).max(), 0, 9)

        df_mf = self.df_mf
        ref = df_mf.to_cpu().TDHF().set(singlet=False).gen_vind()[0](zs)
        dat = df_mf.TDHF().set(singlet=False).gen_vind()[0](zs).get()
        self.assertAlmostEqual(abs(ref - dat).max(), 0, 9)

    def test_tda_scanner(self):
        mol = gto.M(
            verbose = 0,
            atom = '''
              H  0.2  0.   .8
              F  0.   0.2  0.''',
            basis = '631g')
        mf = mol.RHF().to_gpu().density_fit().run()
        td = mf.TDA()
        td.nstates = 5
        ref = td.kernel()[0]
        td_scan = td.as_scanner()
        td_scan.max_cycle = 1
        td_scan(mol)
        self.assertAlmostEqual(abs(td_scan.e - ref).max(), 0, delta=2e-6)

    def test_tdhf_scanner(self):
        mol = gto.M(
            verbose = 0,
            atom = '''
              H  0.2  0.   .8
              F  0.   0.2  0.''',
            basis = '631g')
        mf = mol.RHF().to_gpu().density_fit().run()
        td = mf.TDHF()
        td.nstates = 5
        ref = td.kernel()[0]
        td_scan = td.as_scanner()
        td_scan.max_cycle = 1
        td_scan(mol)
        self.assertAlmostEqual(abs(td_scan.e - ref).max(), 0, delta=2e-6)

    def test_min_guess(self):
        # Uracil, planar (Cs; the ring a regular hexagon): HOMO -> LUMO is
        # pi -> pi* (A'), S1 n -> pi* (A''). From the one-gap guess of
        # nstates = 1 the trial space stays in A', and TDA and TDHF returned S2
        # (0.2331743924, 0.2200413646) as converged; the kernel's own guess
        # holds at least td.min_guess = 5 gaps. References: the lowest roots
        # of the full matrices (SCF to 1e-12) of PySCF's td.get_ab()
        mol = gto.M(atom='''N    0.000000    1.390000  0.000000
H    0.000000    2.400000  0.000000
C    1.203775    0.695000  0.000000
O    2.260326    1.305000  0.000000
N    1.203775   -0.695000  0.000000
H    2.078461   -1.200000  0.000000
C    0.000000   -1.390000  0.000000
O    0.000000   -2.610000  0.000000
C   -1.203775   -0.695000  0.000000
H   -2.139083   -1.235000  0.000000
C   -1.203775    0.695000  0.000000
H   -2.139083    1.235000  0.000000''', basis='631g', verbose=0)
        mf = scf.RHF(mol).to_gpu().run(conv_tol=1e-10)
        e = mf.TDA().kernel(nstates=1)[0]
        self.assertAlmostEqual(float(e[0]), 0.2134660036, 6)
        e = mf.TDHF().kernel(nstates=1)[0]
        self.assertAlmostEqual(float(e[0]), 0.2076312548, 6)

if __name__ == "__main__":
    print("Full Tests for rhf-TDA and rhf-TDHF")
    unittest.main()
