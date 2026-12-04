#pragma once
#include "common.hpp"
#include "mpc_net.hpp"
#include <cassert>

// ---------------------------------------------------------------------------
// Secret-sharing helpers
// ---------------------------------------------------------------------------

// Deal `vals` (already encoded field elements) into 3 additive shares.
// Every party calls this with identical `vals` and an identically-driven
// Dealer, so the shares are mutually consistent.
inline Mat share_encoded(const std::vector<Share>& vals, int r, int c, int pid, Dealer& dealer) {
    Mat out(r, c);
    const size_t n = static_cast<size_t>(r) * c;
    for (size_t i = 0; i < n; ++i) {
        Share s0 = dealer.rand();
        Share s1 = dealer.rand();
        Share s2 = subm(vals[i], addm(s0, s1));
        out.d[i] = (pid == 0) ? s0 : ((pid == 1) ? s1 : s2);
    }
    return out;
}

// ---------------------------------------------------------------------------
// Linear (free) operations
// ---------------------------------------------------------------------------

inline Mat mat_add(const Mat& a, const Mat& b) {
    assert(a.rows == b.rows && a.cols == b.cols);
    Mat o(a.rows, a.cols);
    for (size_t i = 0; i < a.d.size(); ++i) o.d[i] = addm(a.d[i], b.d[i]);
    return o;
}

inline Mat mat_sub(const Mat& a, const Mat& b) {
    assert(a.rows == b.rows && a.cols == b.cols);
    Mat o(a.rows, a.cols);
    for (size_t i = 0; i < a.d.size(); ++i) o.d[i] = subm(a.d[i], b.d[i]);
    return o;
}

inline Mat mat_scale(const Mat& a, double c) {
    Mat o(a.rows, a.cols);
    for (size_t i = 0; i < a.d.size(); ++i) o.d[i] = scale_public(a.d[i], c);
    return o;
}

// Broadcast a 1 x cols shared bias across rows.
inline void mat_add_bias(Mat& a, const Mat& bias) {
    assert(bias.rows == 1 && bias.cols == a.cols);
    for (int r = 0; r < a.rows; ++r)
        for (int c = 0; c < a.cols; ++c)
            a.at(r, c) = addm(a.at(r, c), bias.at(0, c));
}

inline Mat mat_colsum(const Mat& a) {
    Mat o(1, a.cols);
    for (int r = 0; r < a.rows; ++r)
        for (int c = 0; c < a.cols; ++c)
            o.at(0, c) = addm(o.at(0, c), a.at(r, c));
    return o;
}

inline Mat mat_gather_rows(const Mat& a, const std::vector<uint64_t>& idx) {
    Mat o(static_cast<int>(idx.size()), a.cols);
    for (size_t i = 0; i < idx.size(); ++i) {
        const uint64_t src = idx[i];
        for (int c = 0; c < a.cols; ++c) o.at(static_cast<int>(i), c) = a.at(static_cast<int>(src), c);
    }
    return o;
}

inline Mat mat_scatter_add(const std::vector<uint64_t>& idx, const Mat& src, int num_rows) {
    Mat o(num_rows, src.cols);
    for (int i = 0; i < src.rows; ++i) {
        const uint64_t dst = idx[static_cast<size_t>(i)];
        for (int c = 0; c < src.cols; ++c) o.at(static_cast<int>(dst), c) = addm(o.at(static_cast<int>(dst), c), src.at(i, c));
    }
    return o;
}

inline Mat mat_concat3(const Mat& a, const Mat& b, const Mat& c) {
    assert(a.rows == b.rows && a.rows == c.rows);
    Mat o(a.rows, a.cols + b.cols + c.cols);
    for (int r = 0; r < a.rows; ++r) {
        for (int j = 0; j < a.cols; ++j) o.at(r, j) = a.at(r, j);
        for (int j = 0; j < b.cols; ++j) o.at(r, a.cols + j) = b.at(r, j);
        for (int j = 0; j < c.cols; ++j) o.at(r, a.cols + b.cols + j) = c.at(r, j);
    }
    return o;
}

inline void mat_apply_mask(Mat& a, const std::vector<uint8_t>& mask) {
    for (size_t i = 0; i < a.d.size(); ++i) if (!mask[i]) a.d[i] = 0;
}

// ---------------------------------------------------------------------------
// Correct Beaver matrix multiplication:  C = A . B  (optional transposes)
//
// Computes Y = X . W where X and W are shared fixed-point matrices.  The
// dealer produces random A, B and C = A.B; parties open E = X-A and F = W-B
// and reconstruct
//     Y = C + E.B + A.F + E.F
// which is exactly X.W mod p, then multiplies by 2^-FRAC_BITS.
// ---------------------------------------------------------------------------

inline Mat matmul(const Mat& X, const Mat& W, bool tx, bool tw,
                  int pid, MPCNetwork& net, Dealer& dealer) {
    const int m = tx ? X.cols : X.rows;
    const int K = tx ? X.rows : X.cols;
    const int Kr = tw ? W.cols : W.rows;
    const int n = tw ? W.rows : W.cols;
    if (K != Kr) throw std::runtime_error("matmul dimension mismatch");

    auto xat = [&](int i, int k) -> Share { return tx ? X.at(k, i) : X.at(i, k); };
    auto wat = [&](int k, int j) -> Share { return tw ? W.at(j, k) : W.at(k, j); };

    std::vector<Share> Av(static_cast<size_t>(m) * K);
    std::vector<Share> Bv(static_cast<size_t>(K) * n);
    for (auto& v : Av) v = dealer.rand();
    for (auto& v : Bv) v = dealer.rand();

    Mat Ash = share_encoded(Av, m, K, pid, dealer);
    Mat Bsh = share_encoded(Bv, K, n, pid, dealer);

    std::vector<Share> Cv(static_cast<size_t>(m) * n, 0);
    for (int i = 0; i < m; ++i)
        for (int k = 0; k < K; ++k) {
            const Share a = Av[static_cast<size_t>(i) * K + k];
            if (a == 0) continue;
            for (int j = 0; j < n; ++j)
                Cv[static_cast<size_t>(i) * n + j] =
                    addm(Cv[static_cast<size_t>(i) * n + j], mulm(a, Bv[static_cast<size_t>(k) * n + j]));
        }
    Mat Csh = share_encoded(Cv, m, n, pid, dealer);

    std::vector<Share> Esh(static_cast<size_t>(m) * K);
    std::vector<Share> Fsh(static_cast<size_t>(K) * n);
    for (int i = 0; i < m; ++i)
        for (int k = 0; k < K; ++k)
            Esh[static_cast<size_t>(i) * K + k] = subm(xat(i, k), Ash.at(i, k));
    for (int k = 0; k < K; ++k)
        for (int j = 0; j < n; ++j)
            Fsh[static_cast<size_t>(k) * n + j] = subm(wat(k, j), Bsh.at(k, j));

    std::vector<Share> E = net.open_vector(Esh);
    std::vector<Share> F = net.open_vector(Fsh);

    Mat Y(m, n);
    const bool addEF = (pid == 0);
    const uint64_t invS = inv_scale();
    for (int i = 0; i < m; ++i) {
        for (int j = 0; j < n; ++j) {
            Share acc = Csh.at(i, j);
            for (int k = 0; k < K; ++k) {
                acc = addm(acc, mulm(E[static_cast<size_t>(i) * K + k], Bsh.at(k, j)));
                acc = addm(acc, mulm(Ash.at(i, k), F[static_cast<size_t>(k) * n + j]));
                if (addEF) acc = addm(acc, mulm(E[static_cast<size_t>(i) * K + k],
                                                F[static_cast<size_t>(k) * n + j]));
            }
            Y.at(i, j) = mulm(acc, invS);
        }
    }
    return Y;
}

// ---------------------------------------------------------------------------
// Nonlinear / opening based operations (simulation-grade)
// ---------------------------------------------------------------------------

// ReLU with a publicly revealed comparison bit.  Output share is the input
// share when the reconstructed value is positive, otherwise 0.  The public
// mask is cached for the backward pass.
inline Mat relu_forward(const Mat& pre, int /*pid*/, MPCNetwork& net,
                        std::vector<uint8_t>& mask) {
    std::vector<Share> opened = net.open_vector(pre.d);
    Mat out(pre.rows, pre.cols);
    mask.assign(pre.d.size(), 0);
    for (size_t i = 0; i < pre.d.size(); ++i) {
        const bool pos = decode(opened[i]) > 0.0;
        mask[i] = pos ? 1 : 0;
        out.d[i] = pos ? pre.d[i] : 0;
    }
    return out;
}

// Zero-round normalisation: (x - rowmean(x)) / (sqrt(cols) * gamma).
inline Mat zero_round_norm(const Mat& x, double gamma) {
    Mat out(x.rows, x.cols);
    const double inv_cols = 1.0 / static_cast<double>(x.cols);
    const double s = 1.0 / (std::sqrt(static_cast<double>(x.cols)) * gamma);
    for (int r = 0; r < x.rows; ++r) {
        Share sum = 0;
        for (int c = 0; c < x.cols; ++c) sum = addm(sum, x.at(r, c));
        const Share mean = scale_public(sum, inv_cols);
        for (int c = 0; c < x.cols; ++c)
            out.at(r, c) = scale_public(subm(x.at(r, c), mean), s);
    }
    return out;
}

// Backward of zero_round_norm (gradient w.r.t. its input).
inline Mat zero_round_norm_bwd(const Mat& dout, int cols, double gamma) {
    Mat dx(dout.rows, dout.cols);
    const double inv_cols = 1.0 / static_cast<double>(cols);
    const double s = 1.0 / (std::sqrt(static_cast<double>(cols)) * gamma);
    for (int r = 0; r < dout.rows; ++r) {
        Share sum = 0;
        for (int c = 0; c < cols; ++c) sum = addm(sum, dout.at(r, c));
        const Share mean = scale_public(sum, inv_cols);
        for (int c = 0; c < cols; ++c)
            dx.at(r, c) = scale_public(subm(dout.at(r, c), mean), s);
    }
    return dx;
}

// ---------------------------------------------------------------------------
// SGD with momentum.  Both are linear in the shares, so this is valid MPC.
// ---------------------------------------------------------------------------

inline void sgd_update(Mat& W, Mat& V, const Mat& G, double lr, double momentum) {
    for (size_t i = 0; i < W.d.size(); ++i) {
        const Share v = addm(scale_public(V.d[i], momentum), G.d[i]);
        V.d[i] = v;
        W.d[i] = subm(W.d[i], scale_public(v, lr));
    }
}
