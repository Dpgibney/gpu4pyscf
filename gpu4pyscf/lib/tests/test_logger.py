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

import io
import re
import unittest
import numpy as np
import pyscf
from pyscf import lib
from gpu4pyscf.lib import logger


class _Rec:
    def __init__(self, verbose):
        self.stdout = io.StringIO()
        self.verbose = verbose

    def lines(self):
        return self.stdout.getvalue().splitlines()


class KnownValues(unittest.TestCase):
    def test_progress_lines(self):
        # a line once the step has run for `after` seconds, then one at each multiple of `step`
        # percent, and the time at the end
        rec = _Rec(logger.INFO)
        prog = logger.Progress(rec, 'a step', 200, 'grid', after=0., step=25)
        for i in range(8):
            prog.add(25)
        prog.done()
        lines = rec.lines()
        assert [int(re.search(r'(\d+)% of the grid', x).group(1)) for x in lines[:-1]] == [12, 25, 50, 75]
        assert all(x.startswith('    a step: ') for x in lines)
        assert re.fullmatch(r'    a step: done in \d+ s', lines[-1])
        # nothing more from a second call
        prog.done()
        assert len(rec.lines()) == 5

    def test_progress_quiet(self):
        # no line below verbose 4, and none for a step shorter than `after`
        rec = _Rec(logger.NOTE)
        prog = logger.Progress(rec, 'a step', 10, after=0., step=10)
        for i in range(10):
            prog.add()
        prog.done(always=True)
        assert rec.lines() == []
        rec = _Rec(logger.INFO)
        prog = logger.Progress(rec, 'a step', 10, sync=True)
        for i in range(10):
            prog.add()
        prog.done(always=True)
        assert rec.lines() == []
        # without a total: the time alone, when the step was long enough
        with logger.Progress(rec, 'a step', 0, after=0.) as prog:
            prog.add(5)
        assert len(rec.lines()) == 1 and rec.lines()[0].startswith('    a step: done in ')
        # not after an exception
        rec = _Rec(logger.INFO)
        with self.assertRaises(ValueError):
            with logger.Progress(rec, 'a step', 0, after=0.):
                raise ValueError
        assert rec.lines() == []

    def test_progress_loops(self):
        # the wrappers of the loops over grid blocks, over ranges and over items
        rec = _Rec(logger.INFO)
        blocks = [(None, None, np.zeros(n), None) for n in (10, 30, 40, 20)]
        prog = logger.Progress(rec, 'blocks', 100, after=0., step=50)
        assert [len(x[2]) for x in prog.blocks(blocks)] == [10, 30, 40, 20]
        prog = logger.Progress(rec, 'ranges', 100, 'points', after=0., step=50)
        assert list(prog.ranges(lib.prange(0, 100, 40))) == [(0, 40), (40, 80), (80, 100)]
        prog = logger.Progress(rec, 'items', 4, 'atoms', after=0., step=50)
        assert list(prog.items(range(4))) == [0, 1, 2, 3]
        lines = [re.sub(r' \d+ s$', ' N s', x) for x in rec.lines()]
        assert lines == ['    blocks: 10% of the grid after N s',
                         '    blocks: 80% of the grid after N s',
                         '    blocks: done in N s',
                         '    ranges: 40% of the points after N s',
                         '    ranges: 80% of the points after N s',
                         '    ranges: done in N s',
                         '    items: 25% of the atoms after N s',
                         '    items: 50% of the atoms after N s',
                         '    items: done in N s']

    def test_hessian_progress_lines(self):
        # the steps of a Hessian with their progress lines at verbose 4, each ending with its time; with
        # the grid response, where other functions do the XC terms, and without
        mol = pyscf.M(atom='O 0 0 0; H 0 -0.757 0.587; H 0 0.757 0.587', basis='def2-svp', verbose=0)
        mf = mol.RKS(xc='wb97x-v').to_gpu()
        mf.grids.atom_grid = (50, 194)
        mf.nlcgrids.atom_grid = (30, 86)
        mf.kernel()
        common = ['two-electron second derivatives, J and K',
                  'two-electron second derivatives, K (long range)',
                  'J and K Fock matrix derivatives',
                  'K Fock matrix derivatives (long range)',
                  'VV10 second derivatives, the density',
                  'VV10 second derivatives, density derivatives',
                  'VV10 second derivatives, pairs of grid points (kernels)',
                  'VV10 second derivatives, pairs of grid points (density derivatives)',
                  'VV10 Fock matrix derivatives, density derivatives',
                  'VV10 Fock matrix derivatives, potentials',
                  # hobj.nlc_fock_grid_response, on by default
                  'VV10 Fock matrix derivatives, grid response']
        cases = [(True, ['XC second derivatives, the weights of the grid',
                         'XC second derivatives (with grid response)',
                         'XC Fock matrix derivatives (with grid response)',
                         'VV10 second derivatives, grid response']),
                 (False, ['XC second derivatives, diagonal terms',
                          'XC second derivatives, pair terms',
                          'XC Fock matrix derivatives'])]
        for grid_response, labels in cases:
            hobj = mf.Hessian()
            hobj.grid_response = grid_response
            out = io.StringIO()
            with lib.temporary_env(logger, PROGRESS_AFTER=0., PROGRESS_STEP=20):
                with lib.temporary_env(mol, stdout=out), lib.temporary_env(mf, stdout=out):
                    hobj.verbose = 4
                    hobj.stdout = out
                    hobj.kernel()
            text = out.getvalue()
            for label in common + labels:
                assert re.search(r'^    %s: done in \d+ s$' % re.escape(label), text, re.M), label
            for other_response, other_labels in cases:
                if other_response != grid_response:
                    for label in other_labels:
                        assert '    %s: ' % label not in text, label
            assert re.search(r'^    two-electron second derivatives, J and K: \d+% of the integrals after \d+ s$',
                             text, re.M)
        # nothing of it at verbose 3
        hobj = mf.Hessian()
        out = io.StringIO()
        with lib.temporary_env(logger, PROGRESS_AFTER=0., PROGRESS_STEP=20):
            with lib.temporary_env(mol, stdout=out), lib.temporary_env(mf, stdout=out):
                hobj.verbose = 3
                hobj.stdout = out
                hobj.kernel()
        assert ' done in ' not in out.getvalue() and '% of the ' not in out.getvalue()


if __name__ == "__main__":
    print("Full Tests for the progress lines")
    unittest.main()
