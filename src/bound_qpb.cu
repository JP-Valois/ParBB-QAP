// Batched QPB bounds: one GPU thread computes the bound of one subproblem.
//
// Matrices are stored in single precision; sums, eigenvalues, dual variables
// and bounds are computed in double precision. Each thread works in its own
// private memory, without synchronization.

#include "bound_qpb.hpp"

#include <cmath>
#include <cstdint>

// Numerical tolerances.
namespace {
constexpr double BIG_DBL        = 1e30;
constexpr double SK_EPS         = 1e-10;   // smallest row or column sum that is normalized
constexpr double Q_CURV_EPS     = 1e-9;    // smallest curvature used by the line search
constexpr double ASYM_EPS       = 1e-6;    // matrices below this asymmetry are symmetric
constexpr double JAC_OFF_TOL    = 1e-10;   // off-diagonal norm that ends the Jacobi sweeps
constexpr int    JAC_MAX_SWEEPS = 60;
constexpr double BOUND_TOL_ABS  = 1e-6;    // margin subtracted before the bound is
constexpr double BOUND_TOL_REL  = 1e-5;    // rounded up (absolute and relative)
}


// C = A B, with A of size m x k, B of size k x p, and row strides sA, sB, sC.
__device__ __forceinline__
void matmul(const float* __restrict__ A, const float* __restrict__ B,
            float* __restrict__ C,
            int m, int k, int p, int sA, int sB, int sC)
{
    for (int i = 0; i < m; ++i)
        for (int j = 0; j < p; ++j) {
            double sum = 0.0;
            for (int l = 0; l < k; ++l)
                sum += (double)A[i*sA + l] * (double)B[l*sB + j];
            C[i*sC + j] = (float)sum;
        }
}


// C = A^T B, with A of size k x m, B of size k x p, and row strides sA, sB, sC.
__device__ __forceinline__
void matmul_TN(const float* __restrict__ A, const float* __restrict__ B,
               float* __restrict__ C,
               int m, int k, int p, int sA, int sB, int sC)
{
    for (int i = 0; i < m; ++i)
        for (int j = 0; j < p; ++j) {
            double sum = 0.0;
            for (int l = 0; l < k; ++l)
                sum += (double)A[l*sA + i] * (double)B[l*sB + j];
            C[i*sC + j] = (float)sum;
        }
}


// out = V^T M V, where the m - 1 columns of V are the Helmert basis of the
// orthogonal complement of the all-ones vector. The structure of V reduces the
// product to O(m^2) operations on two-dimensional prefix sums of M.
__device__ __forceinline__
void helmert_VtMV(const float* __restrict__ M, int m, int M_stride,
                  float* __restrict__ out, int out_stride)
{
    int mm = m - 1;
    if (mm <= 0) return;

    double c[sizeMax];
    double d[sizeMax];
    for (int j = 0; j < mm; ++j) {
        const double inv_norm = 1.0 / sqrt((double)(j + 1) * (double)(j + 2));
        c[j] = inv_norm;
        d[j] = (double)(j + 1) * inv_norm;
    }

    // P_prev and P_curr: rows k and k + 1 of the prefix sums of M.
    double P_prev[sizeMax];
    double P_curr[sizeMax];
    {
        double running = 0.0;
        for (int l = 0; l < m; ++l) {
            running   += (double)M[0 * M_stride + l];
            P_prev[l]  = running;
        }
    }

    for (int k = 0; k < mm; ++k) {
        {
            double running = 0.0;
            const float* M_row = M + (size_t)(k + 1) * (size_t)M_stride;
            for (int l = 0; l < m; ++l) {
                running   += (double)M_row[l];
                P_curr[l]  = P_prev[l] + running;
            }
        }

        const double c_k = c[k];
        const double d_k = d[k];

        for (int l = 0; l < mm; ++l) {
            const double c_l = c[l];
            const double d_l = d[l];

            const double rect    = P_prev[l];
            const double col_lp1 = P_prev[l + 1] - rect;
            const double row_kp1 = P_curr[l]     - rect;
            const double corner  = (double)M[(size_t)(k + 1) * (size_t)M_stride + (l + 1)];

            const double val = c_k * c_l * rect
                             - c_k * d_l * col_lp1
                             - d_k * c_l * row_kp1
                             + d_k * d_l * corner;
            out[(size_t)k * (size_t)out_stride + l] = (float)val;
        }

        for (int l = 0; l < m; ++l) P_prev[l] = P_curr[l];
    }
}


// out = V U, in O(m^2) operations on column suffix sums of U.
__device__ __forceinline__
void helmert_VU(const float* __restrict__ U, int m, int U_stride,
                float* __restrict__ out, int out_stride)
{
    int mm = m - 1;
    if (mm <= 0) return;

    double c[sizeMax];
    double d[sizeMax];
    for (int j = 0; j < mm; ++j) {
        const double inv_norm = 1.0 / sqrt((double)(j + 1) * (double)(j + 2));
        c[j] = inv_norm;
        d[j] = (double)(j + 1) * inv_norm;
    }

    // T: suffix sums of the rows of U, weighted by c.
    double T[sizeMax];
    for (int l = 0; l < mm; ++l) {
        double sum = 0.0;
        for (int k = 0; k < mm; ++k)
            sum += c[k] * (double)U[(size_t)k * (size_t)U_stride + l];
        T[l] = sum;
    }

    for (int l = 0; l < mm; ++l)
        out[0 * out_stride + l] = (float)T[l];

    for (int i = 1; i < m; ++i) {
        const double  c_prev   = c[i - 1];
        const double  d_prev   = d[i - 1];
        const float*  U_prev   = U   + (size_t)(i - 1) * (size_t)U_stride;
        float*        out_row  = out + (size_t)i       * (size_t)out_stride;
        for (int l = 0; l < mm; ++l) {
            const double u = (double)U_prev[l];
            T[l]      -= c_prev * u;
            out_row[l] = (float)(T[l] - d_prev * u);
        }
    }
}


// Sinkhorn sweeps: clamps X to nonnegative values, then normalizes its rows and
// columns alternately.
__device__ void sinkhorn_normalize(float* __restrict__ X, int n, int maxIter)
{
    int cells = n * n;
    for (int idx = 0; idx < cells; ++idx) if (X[idx] < 0.0f) X[idx] = 0.0f;
    for (int it = 0; it < maxIter; ++it) {
        for (int i = 0; i < n; ++i) {
            double rs = 0.0;
            for (int j = 0; j < n; ++j) rs += (double)X[i*n + j];
            if (rs > SK_EPS) {
                float inv = (float)(1.0 / rs);
                for (int j = 0; j < n; ++j) X[i*n + j] *= inv;
            }
        }
        for (int j = 0; j < n; ++j) {
            double cs = 0.0;
            for (int i = 0; i < n; ++i) cs += (double)X[i*n + j];
            if (cs > SK_EPS) {
                float inv = (float)(1.0 / cs);
                for (int i = 0; i < n; ++i) X[i*n + j] *= inv;
            }
        }
    }
}


// First iterate of a child: the final iterate of its parent without row ri and
// column ci, rescaled toward a doubly stochastic matrix.
__device__ void extract_warm_start(const float* __restrict__ parentX,
                                   float* __restrict__ Xchild,
                                   int m_parent, int ri, int ci, int sinkhorn)
{
    int mc = m_parent - 1;
    for (int r2 = 0; r2 < mc; ++r2) {
        int r = (r2 < ri) ? r2 : r2 + 1;
        for (int c2 = 0; c2 < mc; ++c2) {
            int c = (c2 < ci) ? c2 : c2 + 1;
            Xchild[r2*mc + c2] = parentX[r*m_parent + c];
        }
    }
    sinkhorn_normalize(Xchild, mc, sinkhorn);
}


// Makes the dual variables feasible for a new cost matrix (u_i + v_j <= c_ij),
// then raises v as much as possible.
__device__ __forceinline__
void repair_lap_duals(const float* __restrict__ cost, int n,
                      double* __restrict__ u,
                      double* __restrict__ v)
{
    for (int i = 1; i <= n; ++i) {
        double ui   = u[i];
        double viol = 0.0;
        for (int j = 1; j <= n; ++j) {
            double cand = ui + v[j] - (double)cost[(i - 1)*n + (j - 1)];
            if (cand > viol) viol = cand;
        }
        u[i] = ui - viol;
    }

    for (int j = 1; j <= n; ++j) {
        double max_v = (double)cost[(0)*n + (j - 1)] - u[1];
        for (int i = 2; i <= n; ++i) {
            double slack = (double)cost[(i - 1)*n + (j - 1)] - u[i];
            if (slack < max_v) max_v = slack;
        }
        v[j] = max_v;
    }
}


// Linear assignment problem, solved by shortest augmenting paths
// (Jonker-Volgenant). perm[i] is the column assigned to row i. The internal arrays
// are 1-based; with warm_start, u and v must hold feasible dual variables.
__device__ void solve_lap(const float* __restrict__ cost, int n,
                          int* __restrict__ perm,
                          double* __restrict__ rowDual,
                          double* __restrict__ colDual,
                          double* __restrict__ u,
                          double* __restrict__ v,
                          int* __restrict__ p,
                          int* __restrict__ way,
                          double* __restrict__ minv,
                          char* __restrict__ used,
                          bool warm_start)
{
    if (n == 0) return;
    if (n == 1) {
        perm[0]    = 0;
        rowDual[0] = (double)cost[0];
        colDual[0] = 0.0;
        u[1]       = (double)cost[0];
        v[1]       = 0.0;
        return;
    }
    if (!warm_start) {
        for (int k = 0; k <= n; ++k) { u[k] = 0.0; v[k] = 0.0; }
    }
    for (int k = 0; k <= n; ++k) { p[k] = 0; way[k] = 0; }
    for (int i = 1; i <= n; ++i) {
        for (int k = 0; k <= n; ++k) { minv[k] = BIG_DBL; used[k] = 0; }
        p[0] = i;
        int j0 = 0;
        do {
            used[j0] = 1;
            int i0 = p[j0];
            double delta = BIG_DBL;
            int j1 = 0;
            for (int j = 1; j <= n; ++j) {
                if (used[j]) continue;
                double cur = (double)cost[(i0 - 1)*n + (j - 1)] - u[i0] - v[j];
                if (cur < minv[j]) { minv[j] = cur; way[j] = j0; }
                if (minv[j] < delta) { delta = minv[j]; j1 = j; }
            }
            for (int j = 0; j <= n; ++j) {
                if (used[j]) { u[p[j]] += delta; v[j] -= delta; }
                else         { minv[j] -= delta; }
            }
            j0 = j1;
        } while (p[j0] != 0);
        do {
            int j1 = way[j0];
            p[j0]  = p[j1];
            j0     = j1;
        } while (j0 != 0);
    }
    for (int j = 1; j <= n; ++j) {
        int i = p[j];
        perm[i - 1] = j - 1;
    }
    for (int i = 0; i < n; ++i) {
        rowDual[i] = u[i + 1];
        colDual[i] = v[i + 1];
    }
}


// Eigendecomposition of a symmetric matrix by cyclic Jacobi sweeps. A is
// overwritten; the eigenvalues are in ascending order.
__device__ void jacobi_eig_sym(float*  __restrict__ A,
                               float*  __restrict__ eigvecs,
                               double* __restrict__ eigvals, int n)
{
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j)
            eigvecs[i*n + j] = (i == j) ? 1.0f : 0.0f;

    if (n <= 1) {
        if (n == 1) eigvals[0] = (double)A[0];
        return;
    }

    for (int sweep = 0; sweep < JAC_MAX_SWEEPS; ++sweep) {
        double off = 0.0;
        for (int i = 0; i < n; ++i)
            for (int j = i + 1; j < n; ++j) {
                double a = (double)A[i*n + j];
                off += a * a;
            }
        if (off < JAC_OFF_TOL) break;

        for (int p = 0; p < n - 1; ++p) {
            for (int q = p + 1; q < n; ++q) {
                double apq = (double)A[p*n + q];
                if (fabs(apq) < 1e-30) continue;

                double app = (double)A[p*n + p];
                double aqq = (double)A[q*n + q];
                double theta = (aqq - app) / (2.0 * apq);
                double t;
                if (fabs(theta) > 1e15) {
                    t = 1.0 / (2.0 * theta);
                } else {
                    double at  = fabs(theta);
                    double sgn = (theta >= 0.0) ? 1.0 : -1.0;
                    t = sgn / (at + sqrt(theta*theta + 1.0));
                }
                double c   = 1.0 / sqrt(1.0 + t*t);
                double s   = t * c;
                double tau = s / (1.0 + c);

                A[p*n + p] = (float)(app - t * apq);
                A[q*n + q] = (float)(aqq + t * apq);
                A[p*n + q] = 0.0f;
                A[q*n + p] = 0.0f;

                for (int k = 0; k < n; ++k) {
                    if (k == p || k == q) continue;
                    double akp = (double)A[k*n + p];
                    double akq = (double)A[k*n + q];
                    double newKp = akp - s * (akq + tau * akp);
                    double newKq = akq + s * (akp - tau * akq);
                    A[k*n + p] = (float)newKp;
                    A[p*n + k] = (float)newKp;
                    A[k*n + q] = (float)newKq;
                    A[q*n + k] = (float)newKq;
                }
                for (int k = 0; k < n; ++k) {
                    double vkp = (double)eigvecs[k*n + p];
                    double vkq = (double)eigvecs[k*n + q];
                    eigvecs[k*n + p] = (float)(vkp - s * (vkq + tau * vkp));
                    eigvecs[k*n + q] = (float)(vkq + s * (vkp - tau * vkq));
                }
            }
        }
    }

    for (int i = 0; i < n; ++i) eigvals[i] = (double)A[i*n + i];
    for (int i = 1; i < n; ++i) {
        double ei = eigvals[i];
        int j = i - 1;
        while (j >= 0 && eigvals[j] > ei) {
            eigvals[j + 1] = eigvals[j];
            for (int r = 0; r < n; ++r) {
                float tmp = eigvecs[r*n + (j + 1)];
                eigvecs[r*n + (j + 1)] = eigvecs[r*n + j];
                eigvecs[r*n + j]       = tmp;
            }
            j -= 1;
        }
        eigvals[j + 1] = ei;
    }
}


// Correction for asymmetric instances: minus the sum of the products of the sorted
// singular values of the antisymmetric parts of A and B. It is zero as soon as A
// or B is symmetric. The part that depends on A is cached per parent.
__device__ double compute_asym_correction(const float* __restrict__ A_raw,
                                          const float* __restrict__ B_raw, int m,
                                          float*  __restrict__ Fa,
                                          float*  __restrict__ Da,
                                          float*  __restrict__ FtF,
                                          float*  __restrict__ DtD,
                                          float*  __restrict__ evec_F,
                                          float*  __restrict__ evec_D,
                                          double* __restrict__ evF,
                                          double* __restrict__ evD,
                                          const double* __restrict__ cached_normFa,
                                          const double* __restrict__ cached_singFa)
{
    // Asymmetry of A and B.
    double norm_Fa;
    if (cached_normFa != nullptr) {
        norm_Fa = *cached_normFa;
    } else {
        norm_Fa = 0.0;
        for (int i = 0; i < m; ++i)
            for (int j = i + 1; j < m; ++j) {
                double dF = (double)A_raw[i*m + j] - (double)A_raw[j*m + i];
                norm_Fa += dF * dF;
            }
    }
    if (norm_Fa < ASYM_EPS) return 0.0;

    double norm_Da = 0.0;
    for (int i = 0; i < m; ++i)
        for (int j = i + 1; j < m; ++j) {
            double dD = (double)B_raw[i*m + j] - (double)B_raw[j*m + i];
            norm_Da += dD * dD;
        }
    if (norm_Da < ASYM_EPS) return 0.0;

    // Singular values of the antisymmetric parts.
    if (cached_singFa == nullptr) {
        for (int i = 0; i < m; ++i)
            for (int j = 0; j < m; ++j) {
                Fa[i*m + j] = 0.5f * (A_raw[i*m + j] - A_raw[j*m + i]);
            }
        matmul_TN(Fa, Fa, FtF, m, m, m, m, m, m);
        for (int i = 0; i < m; ++i)
            for (int j = i + 1; j < m; ++j) {
                float sF = 0.5f * (FtF[i*m + j] + FtF[j*m + i]);
                FtF[i*m + j] = sF; FtF[j*m + i] = sF;
            }
        jacobi_eig_sym(FtF, evec_F, evF, m);
    }

    for (int i = 0; i < m; ++i)
        for (int j = 0; j < m; ++j) {
            Da[i*m + j] = 0.5f * (B_raw[i*m + j] - B_raw[j*m + i]);
        }
    matmul_TN(Da, Da, DtD, m, m, m, m, m, m);
    for (int i = 0; i < m; ++i)
        for (int j = i + 1; j < m; ++j) {
            float sD = 0.5f * (DtD[i*m + j] + DtD[j*m + i]);
            DtD[i*m + j] = sD; DtD[j*m + i] = sD;
        }
    jacobi_eig_sym(DtD, evec_D, evD, m);

    double asym_norm = 0.0;
    for (int k = 0; k < m; ++k) {
        double sF;
        if (cached_singFa != nullptr) {
            sF = cached_singFa[k];
        } else {
            double eF = evF[k]; if (eF < 0.0) eF = 0.0;
            sF = sqrt(eF);
        }
        double eD = evD[k]; if (eD < 0.0) eD = 0.0;
        asym_norm += sF * sqrt(eD);
    }
    return -asym_norm;
}


// Convexification: builds the matrices Sp, Tp and the constant gamma of the convex
// objective <A X B - Sp X - X Tp, X> + <C, X> + gamma from the spectra of V^T A V
// and V^T B V. The part that depends on A is cached per parent.
__device__ void qpb_setup(const float*  __restrict__ A,
                          const float*  __restrict__ B, int m,
                          float*  __restrict__ Sp,
                          float*  __restrict__ Tp,
                          double* __restrict__ gamma_s,
                          float*  __restrict__ W,
                          float*  __restrict__ U_eig,
                          float*  __restrict__ tmpM,
                          double* __restrict__ sigma,
                          double* __restrict__ lam,
                          double* __restrict__ sbar,
                          double* __restrict__ tbar,
                          const float*  __restrict__ cached_W,
                          const double* __restrict__ cached_sigma,
                          const float*  __restrict__ cached_VW)
{
    int mm = m - 1;

    // Eigenvalues (descending) and eigenvectors of V^T A V.
    if (cached_W != nullptr) {
        for (int i = 0; i < mm; ++i)
            for (int k = 0; k < mm; ++k)
                W[i*mm + k] = cached_W[i*sizeMax + k];
        for (int i = 0; i < mm; ++i)
            sigma[i] = cached_sigma[i];
    } else {
        helmert_VtMV(A, m, m, W, mm);
        for (int i = 0; i < mm; ++i)
            for (int j = i + 1; j < mm; ++j) {
                float s = 0.5f * (W[i*mm + j] + W[j*mm + i]);
                W[i*mm + j] = s; W[j*mm + i] = s;
            }
        jacobi_eig_sym(W, tmpM, sigma, mm);
        for (int i = 0; i < mm / 2; ++i) {
            double tmp = sigma[i];
            sigma[i] = sigma[mm - 1 - i];
            sigma[mm - 1 - i] = tmp;
        }
        for (int i = 0; i < mm; ++i)
            for (int k = 0; k < mm; ++k)
                W[i*mm + k] = tmpM[i*mm + (mm - 1 - k)];
    }

    // Eigenvalues (ascending) and eigenvectors of V^T B V.
    helmert_VtMV(B, m, m, U_eig, mm);
    for (int i = 0; i < mm; ++i)
        for (int j = i + 1; j < mm; ++j) {
            float s = 0.5f * (U_eig[i*mm + j] + U_eig[j*mm + i]);
            U_eig[i*mm + j] = s; U_eig[j*mm + i] = s;
        }
    jacobi_eig_sym(U_eig, tmpM, lam, mm);
    for (int i = 0; i < mm; ++i)
        for (int k = 0; k < mm; ++k)
            U_eig[i*mm + k] = tmpM[i*mm + k];

    // gamma, and the optimal dual solution (sbar, tbar) of the spectral bound.
    double g = 0.0;
    for (int i = 0; i < mm; ++i) g += lam[i] * sigma[i];
    *gamma_s = g;
    if (mm > 0) {
        tbar[0] = 0.0;
        for (int k = 0; k < mm - 1; ++k) {
            sbar[k]     = lam[k] * sigma[k] - tbar[k];
            tbar[k + 1] = sigma[k + 1] * (lam[k + 1] - lam[k]) + tbar[k];
        }
        sbar[mm - 1] = lam[mm - 1] * sigma[mm - 1] - tbar[mm - 1];
    }

    // Sp = (V W) diag(sbar) (V W)^T.
    if (cached_VW != nullptr) {
        for (int i = 0; i < m; ++i)
            for (int k = 0; k < mm; ++k)
                tmpM[i*mm + k] = cached_VW[i*sizeMax + k];
    } else {
        helmert_VU(W, m, mm, tmpM, mm);
    }
    for (int i = 0; i < m; ++i)
        for (int j = 0; j < m; ++j) {
            double sum = 0.0;
            for (int k = 0; k < mm; ++k)
                sum += (double)tmpM[i*mm + k] * sbar[k] * (double)tmpM[j*mm + k];
            Sp[i*m + j] = (float)sum;
        }

    // Tp = (V U) diag(tbar) (V U)^T.
    helmert_VU(U_eig, m, mm, tmpM, mm);
    for (int i = 0; i < m; ++i)
        for (int j = 0; j < m; ++j) {
            double sum = 0.0;
            for (int k = 0; k < mm; ++k)
                sum += (double)tmpM[i*mm + k] * tbar[k] * (double)tmpM[j*mm + k];
            Tp[i*m + j] = (float)sum;
        }
}


// Frank-Wolfe iterations on X. z_best is the best bound found, and z_last the
// bound of the last iterate, whose gradient is left in G.
//
// The products T1 = Sp X, T2 = A X B and T3 = X Tp are kept across iterations:
// since each direction d = P - X points to a permutation matrix P, they are updated
// in O(m^2) operations, and only A P B requires a matrix product (stored in G).
__device__ void qpb_fw(const float* __restrict__ A,
                       const float* __restrict__ B,
                       const float* __restrict__ C,
                       const float* __restrict__ Sp,
                       const float* __restrict__ Tp, double gamma_s,
                       int m,
                       float* __restrict__ X,
                       const float* __restrict__ warmX, int hasWarm,
                       int piIdx, int pjIdx, int mParentWarm,
                       double UB, int maxFW, double tol, int sinkhorn,
                       double* __restrict__ z_best,
                       double* __restrict__ z_last,
                       float* __restrict__ G,
                       float* __restrict__ T1,
                       float* __restrict__ T2,
                       float* __restrict__ T3,
                       float* __restrict__ d,
                       int* __restrict__ perm,
                       double* __restrict__ rowD,
                       double* __restrict__ colD,
                       double* __restrict__ u_lap,
                       double* __restrict__ v_lap,
                       int* __restrict__ p_lap,
                       int* __restrict__ way_lap,
                       double* __restrict__ minv_lap,
                       char* __restrict__ used_lap
#ifdef STATS
                       , int* __restrict__ st_iters
                       , int* __restrict__ st_exit
#endif
                       )
{
    int cells = m * m;
#ifdef STATS
    *st_iters = maxFW;
    *st_exit  = 2;
#endif

    // First iterate.
    if (hasWarm) {
        extract_warm_start(warmX, X, mParentWarm, piIdx, pjIdx, sinkhorn);
    } else {
        float u = (float)(1.0 / (double)m);
        for (int idx = 0; idx < cells; ++idx) X[idx] = u;
    }

    *z_best = -BIG_DBL;
    *z_last = -BIG_DBL;

    bool   lap_warm  = false;      // u_lap and v_lap hold the duals of an iteration
    int8_t perm_inv[sizeMax];      // inverse of the last permutation
    bool   have_prev = false;      // T1, T2, T3 and G hold the products of an iteration
    double t_prev    = 0.0;        // step of this iteration
    bool   g_clobbered = false;    // G holds A P B instead of the gradient

    for (int it = 0; it < maxFW; ++it) {
        // Products of the current iterate.
        if (!have_prev) {
            matmul(A,  X, G,  m, m, m, m, m, m);
            matmul(G,  B, T2, m, m, m, m, m, m);
            matmul(Sp, X, T1, m, m, m, m, m, m);
            matmul(X, Tp, T3, m, m, m, m, m, m);
        } else {
            const double one_minus_t = 1.0 - t_prev;
            const double t_d         = t_prev;

            for (int idx = 0; idx < cells; ++idx) {
                double v = one_minus_t * (double)T2[idx] + t_d * (double)G[idx];
                T2[idx]  = (float)v;
            }

            for (int i = 0; i < m; ++i) {
                for (int j = 0; j < m; ++j) {
                    double v = one_minus_t * (double)T1[i*m + j]
                             + t_d         * (double)Sp[i*m + perm_inv[j]];
                    T1[i*m + j] = (float)v;
                }
            }

            for (int i = 0; i < m; ++i) {
                int pi = perm[i];
                for (int j = 0; j < m; ++j) {
                    double v = one_minus_t * (double)T3[i*m + j]
                             + t_d         * (double)Tp[pi*m + j];
                    T3[i*m + j] = (float)v;
                }
            }
        }

        // Gradient.
        for (int idx = 0; idx < cells; ++idx)
            G[idx] = 2.0f * (T2[idx] - T1[idx] - T3[idx]) + C[idx];
        g_clobbered = false;

        // Linear assignment problem on the gradient.
        if (lap_warm) {
            repair_lap_duals(G, m, u_lap, v_lap);
        }
        solve_lap(G, m, perm, rowD, colD,
                  u_lap, v_lap, p_lap, way_lap, minv_lap, used_lap,
                  lap_warm);
        lap_warm = true;

        // Objective value, Frank-Wolfe gap, and bound.
        double GdotX = 0.0, CdotX = 0.0;
        for (int idx = 0; idx < cells; ++idx) {
            GdotX += (double)G[idx] * (double)X[idx];
            CdotX += (double)C[idx] * (double)X[idx];
        }
        double GdotY = 0.0;
        for (int i = 0; i < m; ++i) GdotY += (double)G[i*m + perm[i]];
        double fX     = 0.5 * (GdotX + CdotX) + gamma_s;
        double fw_gap = GdotY - GdotX;
        double z      = fX + fw_gap;

        if (z > *z_best) *z_best = z;
        *z_last = z;

        if (ceil(*z_best - 1e-6) >= UB) {
#ifdef STATS
            *st_iters = it + 1;
            *st_exit  = 0;
#endif
            break;
        }
        if (-fw_gap < tol * fmax(1.0, fabs(fX))) {
#ifdef STATS
            *st_iters = it + 1;
            *st_exit  = 1;
#endif
            break;
        }

        // Direction d = P - X.
        for (int idx = 0; idx < cells; ++idx) d[idx] = -X[idx];
        for (int i = 0; i < m; ++i) d[i*m + perm[i]] += 1.0f;
        for (int i = 0; i < m; ++i) perm_inv[perm[i]] = (int8_t)i;

        // Curvature along d: <d, A d B - Sp d - d Tp>.
        double qdd2 = 0.0;
        for (int i = 0; i < m; ++i) {
            for (int j = 0; j < m; ++j) {
                double dij    = (double)d[i*m + j];
                double spp_ij = (double)Sp[i*m + perm_inv[j]];
                double spx_ij = (double)T1[i*m + j];
                qdd2 += dij * (spp_ij - spx_ij);
            }
        }

        double qdd3 = 0.0;
        for (int i = 0; i < m; ++i) {
            int pi = perm[i];
            for (int j = 0; j < m; ++j) {
                double dij    = (double)d[i*m + j];
                double ptp_ij = (double)Tp[pi*m + j];
                double xtp_ij = (double)T3[i*m + j];
                qdd3 += dij * (ptp_ij - xtp_ij);
            }
        }

        for (int i = 0; i < m; ++i) {
            for (int j = 0; j < m; ++j) {
                double sum = 0.0;
                for (int k = 0; k < m; ++k)
                    sum += (double)A[i*m + perm_inv[k]] * (double)B[k*m + j];
                G[i*m + j] = (float)sum;
            }
        }
        double qdd1 = 0.0;
        for (int idx = 0; idx < cells; ++idx) {
            double dij    = (double)d[idx];
            double apb_ij = (double)G[idx];
            double axb_ij = (double)T2[idx];
            qdd1 += dij * (apb_ij - axb_ij);
        }
        g_clobbered = true;

        double Qdd = qdd1 - qdd2 - qdd3;

        // Exact line search.
        double t_step;
        if (Qdd > Q_CURV_EPS) {
            t_step = -fw_gap / (2.0 * Qdd);
            if (t_step < 0.0) t_step = 0.0;
            if (t_step > 1.0) t_step = 1.0;
        } else {
            t_step = 1.0;
        }

        float t_step_f = (float)t_step;
        for (int idx = 0; idx < cells; ++idx) X[idx] += t_step_f * d[idx];

        t_prev    = t_step;
        have_prev = true;
    }

    // Gradient of the last iterate, if it was overwritten.
    if (g_clobbered) {
        for (int idx = 0; idx < cells; ++idx)
            G[idx] = 2.0f * (T2[idx] - T1[idx] - T3[idx]) + C[idx];
    }
}


// QPB bound of one subproblem.
__device__ void qpb_bound(const NodeIn& in, NodeOut& out, longint& bound,
                          float* iterates_d,
                          const float* parentW_d,
                          const double* parentSigma_d,
                          const float* parentVW_d,
                          const double* parentNormFa_d,
                          const double* parentSingFa_d,
                          const float* parentC_d,
                          const int* F, const int* D, const int* queue_fac,
                          int n, longint UB,
                          int maxFW, double tol, int sinkhorn
#ifdef STATS
                          , unsigned long long* stats
#endif
                          )
{
    float A [sizeMaxSq];      // residual flow matrix
    float B [sizeMaxSq];      // residual distance matrix
    float C [sizeMaxSq];      // cross-cost matrix
    float X [sizeMaxSq];      // Frank-Wolfe iterate
    float Sp[sizeMaxSq];      // convexification matrices
    float Tp[sizeMaxSq];
    float S1[sizeMaxSq];      // scratch matrices
    float S2[sizeMaxSq];
    float S3[sizeMaxSq];
    float S4[sizeMaxSq];
    float S5[sizeMaxSq];

    double sigma[sizeMax];
    double lam  [sizeMax];
    double sbar [sizeMax];
    double tbar [sizeMax];
    double evF  [sizeMax];
    double evD  [sizeMax];
    double rowD [sizeMax];
    double colD [sizeMax];
    int    perm [sizeMax];

    double u_lap   [sizeMax + 1];
    double v_lap   [sizeMax + 1];
    double minv_lap[sizeMax + 1];
    int    p_lap   [sizeMax + 1];
    int    way_lap [sizeMax + 1];
    char   used_lap[sizeMax + 1];

    int unassigned_fac[sizeMax];
    int unassigned_loc[sizeMax];
    int assigned_fac  [sizeMax];

    int nAss = 0, m = 0, p = 0;
    for (int i = 0; i < n; ++i) {
        if (in.mapping[i] != -1) assigned_fac[nAss++] = i;
        else                     unassigned_fac[m++]  = i;
    }
    for (int k = 0; k < n; ++k)
        if (in.available[k]) unassigned_loc[p++] = k;

    // Cost of the assigned part.
    double fc = 0.0;
    for (int i = 0; i < n; ++i) {
        int mi = (int)in.mapping[i];
        if (mi == -1) continue;
        for (int j = 0; j < n; ++j) {
            int mj = (int)in.mapping[j];
            if (mj == -1) continue;
            fc += (double)F[i*n + j] * (double)D[mi*n + mj];
        }
    }
    longint fixed_cost = (longint)fc;

    // Residual matrices.
    for (int i = 0; i < m; ++i)
        for (int j = 0; j < m; ++j) {
            int fi = unassigned_fac[i];
            int fj = unassigned_fac[j];
            A[i*m + j] = (float)F[fi*n + fj];
        }
    for (int i = 0; i < m; ++i)
        for (int j = 0; j < m; ++j) {
            int li = unassigned_loc[i];
            int lj = unassigned_loc[j];
            B[i*m + j] = (float)D[li*n + lj];
        }

    // Cross-cost matrix, derived from that of the parent when it is cached.
    const int cacheIdx = (int)in.cacheIdx;
    if (cacheIdx >= 0) {
        const int parentFac     = (int)in.parentFac;
        const int parentLoc     = (int)in.parentLoc;
        const int branching_fac = queue_fac[(int)in.depth - 1];
        const int branching_loc = (int)in.mapping[branching_fac];
        const float* parent_C   = parentC_d + (size_t)cacheIdx * (size_t)sizeMaxSq;

        for (int i = 0; i < m; ++i) {
            int pi = i + (i >= parentFac ? 1 : 0);
            int fi = unassigned_fac[i];
            for (int k = 0; k < m; ++k) {
                int pk = k + (k >= parentLoc ? 1 : 0);
                int lk = unassigned_loc[k];
                double base = (double)parent_C[pi * sizeMax + pk];
                double new_term =
                      (double)F[fi*n + branching_fac] * (double)D[lk*n + branching_loc]
                    + (double)F[branching_fac*n + fi] * (double)D[branching_loc*n + lk];
                C[i*m + k] = (float)(base + new_term);
            }
        }
    } else {
        for (int i = 0; i < m; ++i)
            for (int k = 0; k < m; ++k) {
                int fi = unassigned_fac[i];
                int lk = unassigned_loc[k];
                double cross = 0.0;
                for (int a = 0; a < nAss; ++a) {
                    int fa = assigned_fac[a];
                    int lb = (int)in.mapping[fa];
                    cross += (double)F[fi*n + fa] * (double)D[lk*n + lb];
                    cross += (double)F[fa*n + fi] * (double)D[lb*n + lk];
                }
                C[i*m + k] = (float)cross;
            }
    }

    // Spectral data shared with the siblings.
    const float*  cached_W      = nullptr;
    const double* cached_sigma  = nullptr;
    const float*  cached_VW     = nullptr;
    const double* cached_normFa = nullptr;
    const double* cached_singFa = nullptr;
    if (cacheIdx >= 0 && m >= 3) {
        cached_W      = parentW_d      + (size_t)cacheIdx * (size_t)sizeMaxSq;
        cached_sigma  = parentSigma_d  + (size_t)cacheIdx * (size_t)sizeMax;
        cached_VW     = parentVW_d     + (size_t)cacheIdx * (size_t)sizeMaxSq;
        cached_normFa = parentNormFa_d + (size_t)cacheIdx;
        cached_singFa = parentSingFa_d + (size_t)cacheIdx * (size_t)sizeMax;
    }

    double asym_correction =
        compute_asym_correction(A, B, m, S1, S2, S3, S4, X, Sp, evF, evD,
                                cached_normFa, cached_singFa);

    // Symmetric parts of A and B.
    for (int i = 0; i < m; ++i)
        for (int j = i + 1; j < m; ++j) {
            float sA = 0.5f * (A[i*m + j] + A[j*m + i]);
            A[i*m + j] = sA; A[j*m + i] = sA;
            float sB = 0.5f * (B[i*m + j] + B[j*m + i]);
            B[i*m + j] = sB; B[j*m + i] = sB;
        }

    double gamma_s = 0.0;
    qpb_setup(A, B, m, Sp, Tp, &gamma_s, S2, S3, S4, sigma, lam, sbar, tbar,
              cached_W, cached_sigma, cached_VW);

    const int    hasWarm = (in.parentSlot >= 0) ? 1 : 0;
    const float* warmX   = hasWarm ? iterates_d + (size_t)in.parentSlot * (size_t)sizeMaxSq
                                   : (const float*)nullptr;
    double z_best = 0.0, z_last = 0.0;
#ifdef STATS
    int st_iters = 0, st_exit = 2;
#endif
    qpb_fw(A, B, C, Sp, Tp, gamma_s, m, X,
           warmX, hasWarm, (int)in.parentFac, (int)in.parentLoc, m + 1,
           (double)(UB - fixed_cost), maxFW, tol, sinkhorn,
           &z_best, &z_last,
           S1, S2, S3, S5, S4,
           perm, rowD, colD,
           u_lap, v_lap, p_lap, way_lap, minv_lap, used_lap
#ifdef STATS
           , &st_iters, &st_exit
#endif
           );

    // Integer bound, with a margin that absorbs the rounding errors.
    double corrected     = z_best + asym_correction;
    double correctedLast = z_last + asym_correction;
    double lb_tol        = fmax(BOUND_TOL_ABS, BOUND_TOL_REL * fabs(corrected));
    longint remaining_lb = (longint)ceil(corrected - lb_tol);
    out.fixedCost        = fixed_cost;
    out.boundLast        = correctedLast;
    bound                = fixed_cost + remaining_lb;

    // Final iterate, and reduced costs of the next branching facility.
    if (in.slot >= 0) {
        float* myX = iterates_d + (size_t)in.slot * (size_t)sizeMaxSq;
        for (int i = 0; i < m; ++i)
            for (int j = 0; j < m; ++j)
                myX[i*m + j] = X[i*m + j];
    }
    int row = (int)in.nextFac;
    if (row >= 0 && row < m) {
        double ru = rowD[row];
        for (int j = 0; j < m; ++j)
            out.redCosts[j] = (float)((double)S1[row*m + j] - ru - colD[j]);
    }

#ifdef STATS
    atomicAdd(&stats[ST_EVALS], 1ULL);
    atomicAdd(&stats[ST_FW_ITERS], (unsigned long long)st_iters);
    atomicAdd(&stats[ST_EXIT_PRUNE + st_exit], 1ULL);
#endif
}


// Data shared by the children of a parent. They branch on the same facility, and
// thus share the residual flow matrix A, its spectral decomposition, and most of
// their cross-cost matrix. The parent is recovered from one of its children.
__device__ void parent_setup(const NodeIn& in,
                             const int* F, const int* D, const int* queue_fac, int n,
                             float*  W_out,
                             double* sigma_out,
                             float*  VW_out,
                             double* normFa_out,
                             double* singFa_out,
                             float*  C_out)
{
    int unassigned_fac[sizeMax];
    int m = 0;
    for (int i = 0; i < n; ++i)
        if (in.mapping[i] == -1) unassigned_fac[m++] = i;

    // Cross-cost matrix of the parent.
    {
        int branching_fac = queue_fac[(int)in.depth - 1];
        int branching_loc = (int)in.mapping[branching_fac];

        int parent_uf[sizeMax];
        int parent_ul[sizeMax];
        int parent_assigned[sizeMax];
        int mp = 0, pp = 0, nass = 0;
        for (int f = 0; f < n; ++f) {
            if (in.mapping[f] == -1 || f == branching_fac) parent_uf[mp++] = f;
            else                                           parent_assigned[nass++] = f;
        }
        for (int l = 0; l < n; ++l)
            if (in.available[l] || l == branching_loc) parent_ul[pp++] = l;

        for (int ii = 0; ii < mp; ++ii) {
            int fi = parent_uf[ii];
            for (int kk = 0; kk < pp; ++kk) {
                int lk = parent_ul[kk];
                double cross = 0.0;
                for (int a = 0; a < nass; ++a) {
                    int fa = parent_assigned[a];
                    int lb = (int)in.mapping[fa];
                    cross += (double)F[fi*n + fa] * (double)D[lk*n + lb];
                    cross += (double)F[fa*n + fi] * (double)D[lb*n + lk];
                }
                C_out[ii * sizeMax + kk] = (float)cross;
            }
        }
    }

    // The children use the spectral data only for m >= 3.
    if (m < 3) return;

    float A[sizeMaxSq];
    for (int i = 0; i < m; ++i)
        for (int j = 0; j < m; ++j) {
            int fi = unassigned_fac[i];
            int fj = unassigned_fac[j];
            A[i*m + j] = (float)F[fi*n + fj];
        }

    // Singular values of the antisymmetric part of A.
    double norm_Fa = 0.0;
    for (int i = 0; i < m; ++i)
        for (int j = i + 1; j < m; ++j) {
            double dF = (double)A[i*m + j] - (double)A[j*m + i];
            norm_Fa += dF * dF;
        }
    *normFa_out = norm_Fa;
    if (norm_Fa >= ASYM_EPS) {
        float  Fa     [sizeMaxSq];
        float  FtF    [sizeMaxSq];
        float  evec_F [sizeMaxSq];
        double evF    [sizeMax];
        for (int i = 0; i < m; ++i)
            for (int j = 0; j < m; ++j)
                Fa[i*m + j] = 0.5f * (A[i*m + j] - A[j*m + i]);
        matmul_TN(Fa, Fa, FtF, m, m, m, m, m, m);
        for (int i = 0; i < m; ++i)
            for (int j = i + 1; j < m; ++j) {
                float sF = 0.5f * (FtF[i*m + j] + FtF[j*m + i]);
                FtF[i*m + j] = sF; FtF[j*m + i] = sF;
            }
        jacobi_eig_sym(FtF, evec_F, evF, m);
        for (int k = 0; k < m; ++k) {
            double e = evF[k]; if (e < 0.0) e = 0.0;
            singFa_out[k] = sqrt(e);
        }
    }

    // Spectral decomposition of V^T A V, in descending order, and V W.
    for (int i = 0; i < m; ++i)
        for (int j = i + 1; j < m; ++j) {
            float s = 0.5f * (A[i*m + j] + A[j*m + i]);
            A[i*m + j] = s; A[j*m + i] = s;
        }
    int mm = m - 1;
    float tmpM [sizeMaxSq];
    float A_hat[sizeMaxSq];
    helmert_VtMV(A, m, m, A_hat, mm);
    for (int i = 0; i < mm; ++i)
        for (int j = i + 1; j < mm; ++j) {
            float s = 0.5f * (A_hat[i*mm + j] + A_hat[j*mm + i]);
            A_hat[i*mm + j] = s; A_hat[j*mm + i] = s;
        }
    double sigma_asc[sizeMax];
    jacobi_eig_sym(A_hat, tmpM, sigma_asc, mm);
    for (int i = 0; i < mm; ++i)
        sigma_out[i] = sigma_asc[mm - 1 - i];
    for (int i = 0; i < mm; ++i)
        for (int k = 0; k < mm; ++k)
            W_out[i*sizeMax + k] = tmpM[i*mm + (mm - 1 - k)];
    helmert_VU(W_out, m, sizeMax, VW_out, sizeMax);
}


// One thread per parent.
__global__ void parent_setup_kernel(const int*    __restrict__ first_child_d,
                                    const NodeIn* __restrict__ inputs_d,
                                    const int*    __restrict__ F_d,
                                    const int*    __restrict__ D_d,
                                    const int*    __restrict__ queue_fac_d,
                                    float*        __restrict__ parentW_d,
                                    double*       __restrict__ parentSigma_d,
                                    float*        __restrict__ parentVW_d,
                                    double*       __restrict__ parentNormFa_d,
                                    double*       __restrict__ parentSingFa_d,
                                    float*        __restrict__ parentC_d,
                                    int parent_count, int n)
{
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= parent_count) return;
    parent_setup(inputs_d[first_child_d[k]], F_d, D_d, queue_fac_d, n,
                 parentW_d      + (size_t)k * (size_t)sizeMaxSq,
                 parentSigma_d  + (size_t)k * (size_t)sizeMax,
                 parentVW_d     + (size_t)k * (size_t)sizeMaxSq,
                 parentNormFa_d + (size_t)k,
                 parentSingFa_d + (size_t)k * (size_t)sizeMax,
                 parentC_d      + (size_t)k * (size_t)sizeMaxSq);
}

// One thread per subproblem.
__global__ void bound_kernel(const NodeIn* __restrict__ inputs_d,
                             NodeOut*      __restrict__ outputs_d,
                             longint*      __restrict__ bounds_d,
                             float*        __restrict__ iterates_d,
                             const float*  __restrict__ parentW_d,
                             const double* __restrict__ parentSigma_d,
                             const float*  __restrict__ parentVW_d,
                             const double* __restrict__ parentNormFa_d,
                             const double* __restrict__ parentSingFa_d,
                             const float*  __restrict__ parentC_d,
                             const int*    __restrict__ F_d,
                             const int*    __restrict__ D_d,
                             const int*    __restrict__ queue_fac_d,
                             int count, int n, longint UB,
                             int maxFW, double tol, int sinkhorn
#ifdef STATS
                             , unsigned long long* __restrict__ stats_d
#endif
                             )
{
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= count) return;
    qpb_bound(inputs_d[k], outputs_d[k], bounds_d[k], iterates_d,
              parentW_d, parentSigma_d, parentVW_d,
              parentNormFa_d, parentSingFa_d, parentC_d,
              F_d, D_d, queue_fac_d, n, UB, maxFW, tol, sinkhorn
#ifdef STATS
              , stats_d
#endif
              );
}

// Copy iterates from slots of the pool to a contiguous buffer, and back, with one
// block per iterate.
__global__ void gather_kernel(const float* __restrict__ iterates_d,
                              const int*   __restrict__ slots_d,
                              float*       __restrict__ buffer_d)
{
    const float* src = iterates_d + (size_t)slots_d[blockIdx.x] * (size_t)sizeMaxSq;
    float*       dst = buffer_d   + (size_t)blockIdx.x          * (size_t)sizeMaxSq;
    for (int cell = threadIdx.x; cell < sizeMaxSq; cell += blockDim.x)
        dst[cell] = src[cell];
}

__global__ void scatter_kernel(const float* __restrict__ buffer_d,
                               const int*   __restrict__ slots_d,
                               float*       __restrict__ iterates_d)
{
    const float* src = buffer_d   + (size_t)blockIdx.x          * (size_t)sizeMaxSq;
    float*       dst = iterates_d + (size_t)slots_d[blockIdx.x] * (size_t)sizeMaxSq;
    for (int cell = threadIdx.x; cell < sizeMaxSq; cell += blockDim.x)
        dst[cell] = src[cell];
}


void launch_parent_setup(const int* first_child_d, const NodeIn* inputs_d,
                         const DeviceInstance& inst, const ParentCache& cache,
                         int parent_count, int block, cudaStream_t stream)
{
    if (parent_count <= 0) return;
    const int grid = (parent_count + block - 1) / block;
    parent_setup_kernel<<<grid, block, 0, stream>>>(
        first_child_d, inputs_d, inst.F, inst.D, inst.queue_fac,
        cache.W, cache.sigma, cache.VW, cache.normFa, cache.singFa, cache.C,
        parent_count, inst.n);
    GPU_CHECK(cudaGetLastError());
}

void launch_bounds(const NodeIn* inputs_d, NodeOut* outputs_d, longint* bounds_d,
                   float* iterates_d,
                   const DeviceInstance& inst, const ParentCache& cache,
                   int count, longint UB, const BoundParams& params,
                   cudaStream_t stream, unsigned long long* stats_d)
{
    if (count <= 0) return;
    const int grid = (count + params.block - 1) / params.block;
#ifndef STATS
    (void)stats_d;
#endif
    bound_kernel<<<grid, params.block, 0, stream>>>(
        inputs_d, outputs_d, bounds_d, iterates_d,
        cache.W, cache.sigma, cache.VW, cache.normFa, cache.singFa, cache.C,
        inst.F, inst.D, inst.queue_fac, count, inst.n, UB,
        params.fw_iter, params.fw_tol, params.sinkhorn
#ifdef STATS
        , stats_d
#endif
        );
    GPU_CHECK(cudaGetLastError());
}

void launch_gather(const float* iterates_d, const int* slots_d, float* buffer_d,
                   int count, cudaStream_t stream)
{
    if (count <= 0) return;
    gather_kernel<<<count, 128, 0, stream>>>(iterates_d, slots_d, buffer_d);
    GPU_CHECK(cudaGetLastError());
}

void launch_scatter(const float* buffer_d, const int* slots_d, float* iterates_d,
                    int count, cudaStream_t stream)
{
    if (count <= 0) return;
    scatter_kernel<<<count, 128, 0, stream>>>(buffer_d, slots_d, iterates_d);
    GPU_CHECK(cudaGetLastError());
}
