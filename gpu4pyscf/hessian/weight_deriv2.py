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

r'''
The second derivatives of the Becke weights, contracted with values at the
grid points

    sum_g d2w_g/dAdB values[g]                              [natm,natm,3,3]

with the work of a grid point limited to the atoms that share it.

With the cell functions P_C = prod_{D != C} s(mu_CD), their logarithms L_C,
the shares p_C = P_C / sum_C' P_C' and the weight w = q p_G of a grid point of
the atom G,

    dw/dA = w a'_G[A],           a'_C = dL_C/dA - sum_C' p_C' dL_C'/dA

    d2w/dAdB = w sum_C (delta_CG - p_C) (a'_C[A] a'_C[B]^T + d2L_C/dAdB)

Only the atoms C with a share above OWNER_TOL enter, a handful at a grid
point. The first term is a product of the rows a'_C, one row for each of
those atoms at each grid point: a matrix product. The second one is a sum over
the pairs of atoms (C, D), d2L_C being a sum of terms of one mu_CD each:
blocks on the two atoms of a pair, summed over the grid points by a kernel
that takes one pair in each of its blocks.

The derivatives are taken at a fixed grid point with respect to the atoms
other than its own, G. Those with respect to G, which carries the grid point,
follow from translational invariance: minus the sum over the other atoms.

GDFTbecke_partition_weight_second_derivative, the kernel behind
get_d2weight_dAdB, does the work of every triple of atoms at every grid point
instead (rks.contract_d2weight_dAdB_by_array contracts its array).
'''

import numpy
import cupy

# The atoms C with a share p_C of a grid point's partition below this do not
# enter its derivatives. (The CPU code, VXCbecke_weight_derivs, has 1e-15
# here, which changes the contracted derivatives by 1e-13 of their size;
# 1e-20 by 1e-17, with few more rows.)
OWNER_TOL = 1e-20

_KERNEL_CODE = r'''
// 1/x for a distance, as gen_grids.cu takes it: zero for a grid point on an atom
__device__ static inline double inv_(const double x) { return (fabs(x) > 1e-14) ? (1.0 / x) : 0.0; }
// 1/s for a switch function of an atom that has a row: its share is above
// OWNER_TOL, and so is each of its switch functions
__device__ static inline double inv_s(const double s) { return (s > 0.) ? (1.0 / s) : 0.0; }

// The switch function s = (1 - g) / 2 of a pair of atoms. It and 1 - s are
// formed as products, not as the difference of g from 1 or -1: an atom about
// to lose a grid point has a small s there, which the rows divide by, and the
// difference leaves few of its digits or none. (With g from its polynomial
// and Stratmann's function, whose 1 - g has a zero of fourth order at the
// cutoff, the contracted derivatives of a small molecule were off by 1e-11 of
// their largest element; so are those of the kernel over the triples of
// atoms.)
//   Becke: g = f(f(f(nu))), f(x) = (3 x - x^3) / 2, and with u = 1 - x, v = 1 + x
//     1 - f(x) = u^2 (3 - u) / 2,  1 + f(x) = v^2 (3 - v) / 2
//   Stratmann: x = nu / 0.64, g = (35 x - 35 x^3 + 21 x^5 - 5 x^7) / 16 within the cutoff,
//     1 - g = (1 - x)^4 (16 + 29 x + 20 x^2 + 5 x^3) / 16,  1 + g: the same of -x
__device__ static inline double switch_s(const double mu, const double a)
{
    const double nu = mu + a * (1. - mu * mu);
#if SCHEME == 100
    double u = 1. - nu;
    u = u * u * (3. - u) * .5;
    u = u * u * (3. - u) * .5;
    u = u * u * (3. - u) * .5;
    return .5 * u;
#else
    const double x = nu * (1. / 0.64);
    if (x <= -1.) return 1.;
    if (x >= 1.) return 0.;
    const double um = 1. - x;
    const double um2 = um * um;
    return (1./32.) * um2 * um2 * (16. + x * (29. + x * (20. + 5. * x)));
#endif
}

// The switch function and its derivatives with respect to mu: sm = s,
// sp = 1 - s, d1 = ds/dmu, d2 = d2s/dmu2. sm as in switch_s.
__device__ static inline void switch_derivs(const double mu, const double a,
                                            double &sm, double &sp, double &d1, double &d2)
{
    const double nu = mu + a * (1. - mu * mu);
    const double nu1 = 1. - 2. * a * mu;
    const double nu2 = -2. * a;
    double g1, g2;
#if SCHEME == 100
    const double u0 = 1. - nu, v0 = 1. + nu;
    const double u1 = u0 * u0 * (3. - u0) * .5, v1 = v0 * v0 * (3. - v0) * .5;
    const double u2 = u1 * u1 * (3. - u1) * .5, v2 = v1 * v1 * (3. - v1) * .5;
    const double u3 = u2 * u2 * (3. - u2) * .5, v3 = v2 * v2 * (3. - v2) * .5;
    sm = .5 * u3;
    sp = .5 * v3;
    const double f1 = (3. - nu * nu) * nu * .5;
    const double f2 = (3. - f1 * f1) * f1 * .5;
    // f'(x) = 3 (1 - x^2) / 2 = 3 u v / 2
    const double df1 = 1.5 * u0 * v0;
    const double df2 = 1.5 * u1 * v1;
    const double df3 = 1.5 * u2 * v2;
    g1 = df3 * df2 * df1;
    g2 = -3. * f2 * (df2 * df1) * (df2 * df1) + df3 * (-3. * f1 * df1 * df1 - 3. * nu * df2);
#else
    const double x = nu * (1. / 0.64);
    if (x <= -1.) {
        sm = 1.; sp = 0.; g1 = 0.; g2 = 0.;
    } else if (x >= 1.) {
        sm = 0.; sp = 1.; g1 = 0.; g2 = 0.;
    } else {
        const double um = 1. - x, up = 1. + x;
        const double um2 = um * um, up2 = up * up;
        const double w = um * up;
        sm = (1./32.) * um2 * um2 * (16. + x * (29. + x * (20. + 5. * x)));
        sp = (1./32.) * up2 * up2 * (16. - x * (29. - x * (20. - 5. * x)));
        // dg/dnu = 35 (1 - x^2)^3 / (16 * 0.64)
        g1 = (35./16. / 0.64) * w * w * w;
        g2 = -(105./8. / (0.64 * 0.64)) * x * w * w;
    }
#endif
    d1 = -.5 * g1 * nu1;
    d2 = -.5 * (g2 * nu1 * nu1 + g1 * nu2);
}

// The cell functions P_B = prod_{C != B} s(mu_BC) of the ng grid points of a
// chunk, p (natm, ng), from the distances of the grid points to the atoms,
// dist (natm, ng): one thread for each atom at each grid point
extern "C" __global__
void becke_cell_functions(double *p, const double *dist, const double *a_factor, const double *inv_R,
                          const int ng, const int natm, const int radii_adjust)
{
    const long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (long long)ng * natm) return;
    const int B = (int)(idx / ng);
    const int g = (int)(idx - (long long)B * ng);
    const double rB = dist[idx];
    double P = 1.;
    for (int C = 0; C < natm && P > 0.; ++C) {
        if (C == B) continue;
        const double mu = (rB - dist[(size_t)C * ng + g]) * inv_R[B * natm + C];
        P *= switch_s(mu, radii_adjust ? a_factor[B * natm + C] : 0.);
    }
    p[idx] = P;
}

// The rows a'_C of the grid points g0:g1 of a chunk of ng points, one thread
// for each grid point. c and p are (natm, ng): the factors
// w values (delta_CG - p_C) of the rows, zero for an atom C that has no row,
// and the shares p_C. row_offset[g] is the first row of the grid point g.
// rows: (the rows of g0:g1, 3 natm); crow, prow: c and p of each row.
extern "C" __global__
void becke_d2w_rows(double *rows, double *crow, double *prow,
                    const double *c, const double *p, const double *coords, const double *atm_coords,
                    const double *a_factor, const double *inv_R, const int *atm_idx,
                    const long long *row_offset, const int g0, const int g1, const int ng, const int natm,
                    const int radii_adjust)
{
    const int g = g0 + blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= g1) return;
    const int n = (int)(row_offset[g+1] - row_offset[g]);
    if (n == 0) return;
    const long long k0 = row_offset[g] - row_offset[g0];
    const int G = atm_idx[g];
    const int n3 = 3 * natm;
    const double rx = coords[3*g], ry = coords[3*g+1], rz = coords[3*g+2];
    int k = 0;
    for (int C = 0; C < natm; ++C) {
        const double cC = c[(size_t)C * ng + g];
        if (cC == 0.) continue;
        double *row = rows + (k0 + k) * n3;
        crow[k0 + k] = cC;
        prow[k0 + k] = p[(size_t)C * ng + g];
        ++k;
        for (int q = 0; q < n3; ++q) row[q] = 0.;
        const double Cx = atm_coords[3*C], Cy = atm_coords[3*C+1], Cz = atm_coords[3*C+2];
        double ux = Cx - rx, uy = Cy - ry, uz = Cz - rz;
        const double rC = sqrt(ux * ux + uy * uy + uz * uz);
        const double irC = inv_(rC);
        ux *= irC; uy *= irC; uz *= irC;
        double ax = 0., ay = 0., az = 0.;
        for (int D = 0; D < natm; ++D) {
            if (D == C) continue;
            const double Dx = atm_coords[3*D], Dy = atm_coords[3*D+1], Dz = atm_coords[3*D+2];
            double vx = Dx - rx, vy = Dy - ry, vz = Dz - rz;
            const double rD = sqrt(vx * vx + vy * vy + vz * vz);
            const double irD = inv_(rD);
            vx *= irD; vy *= irD; vz *= irD;
            const double iR = inv_R[C * natm + D];
            const double ex = (Cx - Dx) * iR, ey = (Cy - Dy) * iR, ez = (Cz - Dz) * iR;
            const double mu = (rC - rD) * iR;
            const double a = radii_adjust ? a_factor[C * natm + D] : 0.;
            double sm, sp, d1, d2;
            switch_derivs(mu, a, sm, sp, d1, d2);
            // dL_C = sum_D (ds/dmu) / s dmu_CD
            const double l1 = d1 * inv_s(sm) * iR;
            ax += l1 * (ux - mu * ex);
            ay += l1 * (uy - mu * ey);
            az += l1 * (uz - mu * ez);
            if (D != G) {
                row[3*D  ] = l1 * (mu * ex - vx);
                row[3*D+1] = l1 * (mu * ey - vy);
                row[3*D+2] = l1 * (mu * ez - vz);
            }
        }
        if (C != G) {
            row[3*C  ] = ax;
            row[3*C+1] = ay;
            row[3*C+2] = az;
        }
    }
    // a'_C = a_C - sum_C' p_C' a_C'
    for (int A = 0; A < natm; ++A) {
        if (A == G) continue;
        for (int x = 0; x < 3; ++x) {
            const int q = 3 * A + x;
            double s = 0.;
            for (int kk = 0; kk < n; ++kk) s += prow[k0 + kk] * rows[(k0 + kk) * n3 + q];
            for (int kk = 0; kk < n; ++kk) rows[(k0 + kk) * n3 + q] -= s;
        }
    }
    // the atom of the grid point: minus the sum over the other atoms
    if (G < 0) return;
    for (int kk = 0; kk < n; ++kk) {
        double *row = rows + (k0 + kk) * n3;
        double tx = 0., ty = 0., tz = 0.;
        for (int A = 0; A < natm; ++A) {
            tx += row[3*A];
            ty += row[3*A+1];
            tz += row[3*A+2];
        }
        row[3*G  ] = -tx;
        row[3*G+1] = -ty;
        row[3*G+2] = -tz;
    }
}

// sum_g sum_C c[C,g] d2L_C over the grid points order[o0:o1], all of the atom
// G, added to out (natm, 3, natm, 3) with the rows and columns of G. One block
// of 32 threads for each pair of atoms (i, j) of pair_ij: the terms of
// log s(mu_ij) in L_i and of log (1 - s(mu_ij)) in L_j.
extern "C" __global__
void becke_d2w_pairs(double *out, const double *c, const double *coords, const double *atm_coords,
                     const double *a_factor, const double *inv_R, const int *pair_ij, const int *order,
                     const int o0, const int o1, const int ng, const int natm, const int G,
                     const int radii_adjust)
{
    const int i = pair_ij[2 * blockIdx.x];
    const int j = pair_ij[2 * blockIdx.x + 1];
    const double xi = atm_coords[3*i], yi = atm_coords[3*i+1], zi = atm_coords[3*i+2];
    const double xj = atm_coords[3*j], yj = atm_coords[3*j+1], zj = atm_coords[3*j+2];
    const double iR = inv_R[i * natm + j];
    const double iR2 = iR * iR;
    const double e[3] = {(xi - xj) * iR, (yi - yj) * iR, (zi - zj) * iR};
    const double a = radii_adjust ? a_factor[i * natm + j] : 0.;
    const double *ci = c + (size_t)i * ng;
    const double *cj = c + (size_t)j * ng;
    double bii[6] = {0., 0., 0., 0., 0., 0.};
    double bjj[6] = {0., 0., 0., 0., 0., 0.};
    double bij[9] = {0., 0., 0., 0., 0., 0., 0., 0., 0.};
    for (int k = o0 + threadIdx.x; k < o1; k += blockDim.x) {
        const int g = order[k];
        const double wi = ci[g], wj = cj[g];
        if (wi == 0. && wj == 0.) continue;
        const double rx = coords[3*g], ry = coords[3*g+1], rz = coords[3*g+2];
        double u[3] = {xi - rx, yi - ry, zi - rz};
        double v[3] = {xj - rx, yj - ry, zj - rz};
        const double ri = sqrt(u[0] * u[0] + u[1] * u[1] + u[2] * u[2]);
        const double rj = sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
        const double iri = inv_(ri), irj = inv_(rj);
        u[0] *= iri; u[1] *= iri; u[2] *= iri;
        v[0] *= irj; v[1] *= irj; v[2] *= irj;
        const double mu = (ri - rj) * iR;
        double sm, sp, d1, d2;
        switch_derivs(mu, a, sm, sp, d1, d2);
        // c1, c2: the first and second derivatives of the two logarithms
        // with respect to mu, with the factors of their atoms
        double c1 = 0., c2 = 0.;
        if (wi != 0.) {
            const double is = inv_s(sm);
            const double l1 = d1 * is;
            c1 += wi * l1;
            c2 += wi * (d2 * is - l1 * l1);
        }
        if (wj != 0.) {
            const double is = inv_s(sp);
            const double l1 = -d1 * is;
            c1 += wj * l1;
            c2 += wj * (-d2 * is - l1 * l1);
        }
        double mi[3], mj[3];
        for (int x = 0; x < 3; ++x) {
            mi[x] = (u[x] - mu * e[x]) * iR;
            mj[x] = (mu * e[x] - v[x]) * iR;
        }
        // c2 dmu dmu^T + c1 d2mu
        const double fi = c1 * iri * iR;
        const double fj = -c1 * irj * iR;
        const double f2 = c1 * iR2;
        int q = 0;
        for (int x = 0; x < 3; ++x) {
            for (int y = x; y < 3; ++y, ++q) {
                const double dxy = (x == y) ? 1. : 0.;
                const double com = mu * (3. * e[x] * e[y] - dxy);
                bii[q] += c2 * mi[x] * mi[y] + fi * (dxy - u[x] * u[y]) + f2 * (com - u[x] * e[y] - e[x] * u[y]);
                bjj[q] += c2 * mj[x] * mj[y] + fj * (dxy - v[x] * v[y]) + f2 * (com - v[x] * e[y] - e[x] * v[y]);
            }
        }
        q = 0;
        for (int x = 0; x < 3; ++x) {
            for (int y = 0; y < 3; ++y, ++q) {
                const double dxy = (x == y) ? 1. : 0.;
                const double com = mu * (3. * e[x] * e[y] - dxy);
                bij[q] += c2 * mi[x] * mj[y] + f2 * (u[x] * e[y] + e[x] * v[y] - com);
            }
        }
    }
    // the sum over the threads of the block, one warp
    for (int off = 16; off > 0; off >>= 1) {
        for (int q = 0; q < 6; ++q) {
            bii[q] += __shfl_down_sync(0xffffffff, bii[q], off);
            bjj[q] += __shfl_down_sync(0xffffffff, bjj[q], off);
        }
        for (int q = 0; q < 9; ++q) {
            bij[q] += __shfl_down_sync(0xffffffff, bij[q], off);
        }
    }
    if (threadIdx.x != 0) return;

    double Bii[3][3], Bjj[3][3], Bij[3][3];
    int q = 0;
    for (int x = 0; x < 3; ++x) {
        for (int y = x; y < 3; ++y, ++q) {
            Bii[x][y] = Bii[y][x] = bii[q];
            Bjj[x][y] = Bjj[y][x] = bjj[q];
        }
    }
    double big = 0.;
    for (int x = 0; x < 3; ++x) {
        for (int y = 0; y < 3; ++y) {
            Bij[x][y] = bij[3*x+y];
            // the blocks of the atom of the grid points are left to
            // translational invariance
            if (i == G) { Bii[x][y] = 0.; Bij[x][y] = 0.; }
            if (j == G) { Bjj[x][y] = 0.; Bij[x][y] = 0.; }
            big = fmax(big, fmax(fabs(Bii[x][y]), fmax(fabs(Bjj[x][y]), fabs(Bij[x][y]))));
        }
    }
    if (big == 0.) return;
    const size_t n3 = 3 * (size_t)natm;
#define OUT(A, x, B, y) (out + ((A) * 3 + (x)) * n3 + (B) * 3 + (y))
    for (int x = 0; x < 3; ++x) {
        for (int y = 0; y < 3; ++y) {
            const double ii = Bii[x][y], jj = Bjj[x][y], ij = Bij[x][y], ji = Bij[y][x];
            atomicAdd(OUT(i, x, i, y), ii);
            atomicAdd(OUT(j, x, j, y), jj);
            atomicAdd(OUT(i, x, j, y), ij);
            atomicAdd(OUT(j, x, i, y), ji);
            atomicAdd(OUT(G, x, i, y), -(ii + ji));
            atomicAdd(OUT(G, x, j, y), -(ij + jj));
            atomicAdd(OUT(i, x, G, y), -(ii + ij));
            atomicAdd(OUT(j, x, G, y), -(ji + jj));
            atomicAdd(OUT(G, x, G, y), ii + ij + ji + jj);
        }
    }
#undef OUT
}
'''

_modules = {}

def _kernels(scheme_id):
    '''The three kernels for a partition scheme (100: Becke, 101: Stratmann,
    the ids of gen_grid.get_C_interface_scheme_id)'''
    if scheme_id not in _modules:
        assert scheme_id in (100, 101)
        mod = cupy.RawModule(code='#define SCHEME %d\n' % scheme_id + _KERNEL_CODE)
        _modules[scheme_id] = tuple(mod.get_function(name) for name in (
            'becke_cell_functions', 'becke_d2w_rows', 'becke_d2w_pairs'))
    return _modules[scheme_id]

def contract_d2weight_dAdB(mol, grids, grid_range, values, max_bytes):
    '''sum_g d2w_g/dAdB values[g] over the grid points g of grid_range, as
    [natm,natm,3,3], within max_bytes of arrays. See the module's docstring.'''
    from gpu4pyscf.dft import radi
    from gpu4pyscf.dft.gen_grid import get_C_interface_scheme_id
    g0, g1 = grid_range
    natm = mol.natm
    n3 = 3 * natm
    values = cupy.asarray(values, dtype=numpy.float64)
    assert values.shape == (g1 - g0,)
    assert grids.atm_idx.shape[0] == grids.coords.shape[0]
    assert grids.quadrature_weights.shape[0] == grids.coords.shape[0]
    out = cupy.zeros((n3, n3))
    if natm < 2 or g1 <= g0:
        return out.reshape(natm, 3, natm, 3).transpose(0, 2, 1, 3)

    atm_coords = cupy.asarray(mol.atom_coords(), order='C')
    inv_R = 1 / cupy.linalg.norm(atm_coords[:, None, :] - atm_coords[None, :, :], axis=2)
    cupy.fill_diagonal(inv_R, 0)
    if grids.radii_adjust is None:
        radii_adjust = 0
        a_factor = inv_R  # not read
    else:
        assert grids.radii_adjust == radi.treutler_atomic_radii_adjust
        radii_adjust = 1
        a_factor = cupy.ascontiguousarray(radi.get_treutler_fac(mol, grids.atomic_radii))
    scheme_id = get_C_interface_scheme_id(grids.becke_scheme)
    cell_kernel, rows_kernel, pairs_kernel = _kernels(scheme_id)

    pair_ij = numpy.array([(i, j) for i in range(natm) for j in range(i)], dtype=numpy.int32)
    npair = len(pair_ij)
    pair_ij = cupy.asarray(pair_ij)

    # the rows and their copy with the factors: a third of max_bytes each;
    # the (natm, chunk) arrays of a chunk of grid points: a sixteenth each,
    # two of them at a time
    max_rows = max(natm, int(max_bytes // (3 * 8 * n3)))
    chunk = max(16, int(max_bytes // (16 * 8 * natm)))
    a_rows = b_rows = crow = prow = None
    for s0 in range(g0, g1, chunk):
        s1 = min(s0 + chunk, g1)
        n = s1 - s0
        coords = cupy.ascontiguousarray(grids.coords[s0:s1])
        atm_idx = cupy.asarray(grids.atm_idx[s0:s1], dtype=numpy.int32)
        qw = cupy.asarray(grids.quadrature_weights[s0:s1])
        dist = cupy.empty((natm, n))
        for ia in range(natm):
            dist[ia] = cupy.linalg.norm(coords - atm_coords[ia], axis=1)
        # the shares, from this module's switch function (not GDFTbecke_eval_PB:
        # the rows divide by the factors of these)
        p = cupy.empty((natm, n))
        cell_kernel(
            ((n * natm + 255) // 256,), (256,),
            (p, dist, a_factor, inv_R, numpy.int32(n), numpy.int32(natm), numpy.int32(radii_adjust)))
        dist = None
        z = p.sum(axis=0)
        z_ok = z > 1e-14
        z[~z_ok] = 1
        p /= z
        z = None
        # the atom of each grid point (padded points belong to none), its share
        own = atm_idx >= 0
        ig = cupy.arange(n)
        p_own = p[cupy.maximum(atm_idx, 0), ig]
        fac = qw * p_own * values[s0-g0:s1-g0]
        fac[~(own & z_ok & (p_own > OWNER_TOL))] = 0
        # c[C,g] = w values (delta_CG - p_C), zero for the atoms without a row
        c = p * (-fac)
        c[cupy.maximum(atm_idx, 0), ig] += fac
        c[p <= OWNER_TOL] = 0
        fac = p_own = own = z_ok = ig = None

        nrow = cupy.count_nonzero(c, axis=0)
        row_offset = cupy.zeros(n + 1, dtype=numpy.int64)
        cupy.cumsum(nrow, out=row_offset[1:])
        offsets = cupy.asnumpy(row_offset)
        nrow = None
        if offsets[-1] == 0:
            continue

        # the products of the rows
        p0 = 0
        while p0 < n:
            p1 = int(numpy.searchsorted(offsets, offsets[p0] + max_rows, side='right')) - 1
            p1 = min(max(p1, p0 + 1), n)
            nr = int(offsets[p1] - offsets[p0])
            if nr > 0:
                if a_rows is None or a_rows.shape[0] < nr:
                    a_rows = b_rows = crow = prow = None
                    nalloc = max(nr, min(max_rows, int(offsets[-1])))
                    a_rows = cupy.empty((nalloc, n3))
                    b_rows = cupy.empty((nalloc, n3))
                    crow = cupy.empty(nalloc)
                    prow = cupy.empty(nalloc)
                rows_kernel(
                    ((p1 - p0 + 63) // 64,), (64,),
                    (a_rows, crow, prow, c, p, coords, atm_coords, a_factor, inv_R, atm_idx, row_offset,
                     numpy.int32(p0), numpy.int32(p1), numpy.int32(n), numpy.int32(natm),
                     numpy.int32(radii_adjust)))
                cupy.multiply(a_rows[:nr], crow[:nr, None], out=b_rows[:nr])
                out += b_rows[:nr].T.dot(a_rows[:nr])
            p0 = p1

        # the terms of the pairs of atoms, for the grid points of each atom
        atm_idx_host = cupy.asnumpy(atm_idx)
        order_host = numpy.argsort(atm_idx_host, kind='stable').astype(numpy.int32)
        order = cupy.asarray(order_host)
        sorted_idx = atm_idx_host[order_host]
        for ia in numpy.unique(sorted_idx):
            if ia < 0:
                continue
            o0 = int(numpy.searchsorted(sorted_idx, ia, side='left'))
            o1 = int(numpy.searchsorted(sorted_idx, ia, side='right'))
            pairs_kernel(
                (npair,), (32,),
                (out, c, coords, atm_coords, a_factor, inv_R, pair_ij, order,
                 numpy.int32(o0), numpy.int32(o1), numpy.int32(n), numpy.int32(natm), numpy.int32(ia),
                 numpy.int32(radii_adjust)))
        c = p = None
    return cupy.ascontiguousarray(out.reshape(natm, 3, natm, 3).transpose(0, 2, 1, 3))
