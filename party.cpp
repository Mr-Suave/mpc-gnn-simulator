#include "mpc_ops.hpp"
#include <iostream>
#include <iomanip>
#include <cmath>
#include <random>
#include <unistd.h>

// ---------------------------------------------------------------------------
// Parameter containers (the same layout is reused for gradients / velocity).
// ---------------------------------------------------------------------------
struct GineW { Mat W1, b1, W2, b2; };
struct EdgeW { Mat W1, b1, W2, b2; };

struct Params {
    Mat Wn, bn, We, be;
    std::vector<GineW> gine;
    std::vector<EdgeW> edge;
    Mat Wh1, bh1, Wh2, bh2;
};

static Mat zl(const Mat& m) { return Mat(m.rows, m.cols); }

static Params zero_like(const Params& p) {
    Params z;
    z.Wn = zl(p.Wn); z.bn = zl(p.bn);
    z.We = zl(p.We); z.be = zl(p.be);
    z.gine.resize(p.gine.size());
    for (size_t i = 0; i < p.gine.size(); ++i) {
        z.gine[i].W1 = zl(p.gine[i].W1); z.gine[i].b1 = zl(p.gine[i].b1);
        z.gine[i].W2 = zl(p.gine[i].W2); z.gine[i].b2 = zl(p.gine[i].b2);
    }
    z.edge.resize(p.edge.size());
    for (size_t i = 0; i < p.edge.size(); ++i) {
        z.edge[i].W1 = zl(p.edge[i].W1); z.edge[i].b1 = zl(p.edge[i].b1);
        z.edge[i].W2 = zl(p.edge[i].W2); z.edge[i].b2 = zl(p.edge[i].b2);
    }
    z.Wh1 = zl(p.Wh1); z.bh1 = zl(p.bh1);
    z.Wh2 = zl(p.Wh2); z.bh2 = zl(p.bh2);
    return z;
}

static Mat init_weight(int r, int c, double stddev, int pid, Dealer& dealer,
                       std::mt19937_64& wrng) {
    std::normal_distribution<double> nd(0.0, stddev);
    std::vector<Share> vals(static_cast<size_t>(r) * c);
    for (auto& v : vals) v = encode(nd(wrng));
    return share_encoded(vals, r, c, pid, dealer);
}

struct LayerCache {
    Mat xe, a1;
    std::vector<uint8_t> mask1;
    Mat cat, au1;
    std::vector<uint8_t> masku1;
};

struct HeadCache {
    Mat cat, a1;
    std::vector<uint8_t> mask;
};

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "Usage: ./party <party_id 0|1|2> [shares_dir] [epochs] [lr] [momentum]\n";
        return 1;
    }

    const int pid = std::stoi(argv[1]);
    const std::string shares_dir = (argc > 2) ? argv[2] : "shares_data";
    const int epochs = (argc > 3) ? std::stoi(argv[3]) : 10;
    const double lr = (argc > 4) ? std::stod(argv[4]) : 0.05;
    const double momentum = (argc > 5) ? std::stod(argv[5]) : 0.9;

    const std::string bin_path = shares_dir + "/party_" + std::to_string(pid) + ".bin";
    std::ifstream in(bin_path, std::ios::binary);
    if (!in.is_open()) {
        std::cerr << "[Party " << pid << "] Failed to load " << bin_path << "\n";
        return 1;
    }

    GraphMeta meta{};
    in.read(reinterpret_cast<char*>(&meta), sizeof(GraphMeta));

    const uint64_t M = meta.num_edges;
    const uint64_t N = meta.num_nodes;
    const uint64_t E_DIM = meta.edge_dim;
    const uint64_t X_DIM = meta.node_dim;
    const int H = static_cast<int>(meta.n_hidden);
    const int L = static_cast<int>(meta.n_layers);
    const bool edge_updates = meta.edge_updates != 0;

    std::vector<uint64_t> edge_index(M * 2);
    std::vector<uint8_t> labels(M), split(M);
    Mat X_node(static_cast<int>(N), static_cast<int>(X_DIM));
    Mat E_attr(static_cast<int>(M), static_cast<int>(E_DIM));

    in.read(reinterpret_cast<char*>(edge_index.data()), edge_index.size() * sizeof(uint64_t));
    in.read(reinterpret_cast<char*>(labels.data()), labels.size() * sizeof(uint8_t));
    in.read(reinterpret_cast<char*>(split.data()), split.size() * sizeof(uint8_t));
    in.read(reinterpret_cast<char*>(X_node.d.data()), X_node.d.size() * sizeof(Share));
    in.read(reinterpret_cast<char*>(E_attr.d.data()), E_attr.d.size() * sizeof(Share));
    if (!in) { std::cerr << "[Party " << pid << "] Truncated share file.\n"; return 1; }

    std::vector<uint64_t> src(M), dst(M);
    for (uint64_t i = 0; i < M; ++i) { src[i] = edge_index[i * 2]; dst[i] = edge_index[i * 2 + 1]; }

    std::cout << "========================================================\n";
    std::cout << "  MPC PARTY " << pid << " | OS PID: " << getpid() << "\n";
    std::cout << "  Nodes: " << N << " | Edges: " << M
              << " | Train: " << meta.num_train << " | Val: " << meta.num_val << "\n";
    std::cout << "  H=" << H << " | layers=" << L << " | edge_updates=" << edge_updates
              << " | lr=" << lr << " | momentum=" << momentum << "\n";
    std::cout << "========================================================\n";

    MPCNetwork net(pid, 19500);
    net.setup_mesh();
    net.barrier();
    std::cout << "[Party " << pid << " | PID " << getpid() << "] 3-Party TCP Mesh Connected.\n";

    Dealer dealer(0x51ed270b3d1e9a77ULL);
    std::mt19937_64 wrng(777);

    // ------------------------------ parameters ----------------------------
    Params P;
    P.Wn = init_weight(static_cast<int>(X_DIM), H, std::sqrt(2.0 / X_DIM), pid, dealer, wrng);
    P.bn = Mat(1, H);
    P.We = init_weight(static_cast<int>(E_DIM), H, std::sqrt(2.0 / E_DIM), pid, dealer, wrng);
    P.be = Mat(1, H);

    P.gine.resize(L);
    P.edge.resize(L);
    for (int l = 0; l < L; ++l) {
        P.gine[l].W1 = init_weight(H, H, std::sqrt(2.0 / H), pid, dealer, wrng);
        P.gine[l].b1 = Mat(1, H);
        P.gine[l].W2 = init_weight(H, H, std::sqrt(2.0 / H), pid, dealer, wrng);
        P.gine[l].b2 = Mat(1, H);
        if (edge_updates) {
            P.edge[l].W1 = init_weight(3 * H, H, std::sqrt(2.0 / (3 * H)), pid, dealer, wrng);
            P.edge[l].b1 = Mat(1, H);
            P.edge[l].W2 = init_weight(H, H, std::sqrt(2.0 / H), pid, dealer, wrng);
            P.edge[l].b2 = Mat(1, H);
        }
    }
    P.Wh1 = init_weight(3 * H, 32, std::sqrt(2.0 / (3 * H)), pid, dealer, wrng);
    P.bh1 = Mat(1, 32);
    P.Wh2 = init_weight(32, 2, std::sqrt(2.0 / 32.0), pid, dealer, wrng);
    P.bh2 = Mat(1, 2);

    Params V = zero_like(P);
    Params G = zero_like(P);

    const double w_ce1 = 1.0;
    const double w_ce2 = 6.275;
    const double Btrain = static_cast<double>(meta.num_train);

    for (int epoch = 0; epoch < epochs; ++epoch) {
        const double gamma = 1.0 + std::log(1.0 + epoch * 0.5);

        // ------------------------------ forward ---------------------------
        Mat x = matmul(X_node, P.Wn, false, false, pid, net, dealer);
        mat_add_bias(x, P.bn);
        Mat e = matmul(E_attr, P.We, false, false, pid, net, dealer);
        mat_add_bias(e, P.be);

        std::vector<LayerCache> cache(L);
        for (int l = 0; l < L; ++l) {
            LayerCache& c = cache[l];

            c.xe = mat_add(mat_gather_rows(x, src), e);
            Mat pre1 = matmul(c.xe, P.gine[l].W1, false, false, pid, net, dealer);
            mat_add_bias(pre1, P.gine[l].b1);
            c.a1 = relu_forward(pre1, pid, net, c.mask1);

            Mat msg = matmul(c.a1, P.gine[l].W2, false, false, pid, net, dealer);
            mat_add_bias(msg, P.gine[l].b2);
            Mat h = mat_scatter_add(dst, msg, static_cast<int>(N));

            Mat hn = zero_round_norm(h, gamma);
            x = mat_scale(mat_add(x, hn), 0.5);

            if (edge_updates) {
                c.cat = mat_concat3(mat_gather_rows(x, src), mat_gather_rows(x, dst), e);
                Mat preu1 = matmul(c.cat, P.edge[l].W1, false, false, pid, net, dealer);
                mat_add_bias(preu1, P.edge[l].b1);
                c.au1 = relu_forward(preu1, pid, net, c.masku1);
                Mat eu = matmul(c.au1, P.edge[l].W2, false, false, pid, net, dealer);
                mat_add_bias(eu, P.edge[l].b2);
                e = mat_add(e, mat_scale(eu, 0.5));
            }
        }

        HeadCache hc;
        hc.cat = mat_concat3(mat_gather_rows(x, src), mat_gather_rows(x, dst), e);
        Mat z1 = matmul(hc.cat, P.Wh1, false, false, pid, net, dealer);
        mat_add_bias(z1, P.bh1);
        hc.a1 = relu_forward(z1, pid, net, hc.mask);
        Mat logits = matmul(hc.a1, P.Wh2, false, false, pid, net, dealer);
        mat_add_bias(logits, P.bh2);

        // --------------------------- loss + grads -------------------------
        std::vector<Share> opened = net.open_vector(logits.d);
        Mat dLogits(static_cast<int>(M), 2);

        double loss_sum = 0.0;
        uint64_t tp = 0, fp = 0, fn = 0;
        uint64_t vtp = 0, vfp = 0, vfn = 0;
        uint64_t ttp = 0, tfp = 0, tfn = 0;

        for (uint64_t i = 0; i < M; ++i) {
            const double l0 = decode(opened[i * 2 + 0]);
            const double l1 = decode(opened[i * 2 + 1]);
            const double m = std::max(l0, l1);
            const double e0 = std::exp(l0 - m), e1 = std::exp(l1 - m);
            const double p0 = e0 / (e0 + e1);
            const double p1 = e1 / (e0 + e1);
            const int pred = (p1 > p0) ? 1 : 0;
            const int gt = labels[i];

            if (split[i] == 0) {
                const double w = (gt == 1) ? w_ce2 : w_ce1;
                const double prob = (gt == 1) ? std::max(p1, 1e-12) : std::max(p0, 1e-12);
                loss_sum += -w * std::log(prob);

                if (pid == 0) {
                    const double g0 = w * (p0 - (gt == 0 ? 1.0 : 0.0)) / Btrain;
                    const double g1 = w * (p1 - (gt == 1 ? 1.0 : 0.0)) / Btrain;
                    dLogits.at(static_cast<int>(i), 0) = encode(g0);
                    dLogits.at(static_cast<int>(i), 1) = encode(g1);
                }
                if (pred == 1 && gt == 1) tp++;
                if (pred == 1 && gt == 0) fp++;
                if (pred == 0 && gt == 1) fn++;
            } else if (split[i] == 1) {
                if (pred == 1 && gt == 1) vtp++;
                if (pred == 1 && gt == 0) vfp++;
                if (pred == 0 && gt == 1) vfn++;
            } else {
                if (pred == 1 && gt == 1) ttp++;
                if (pred == 1 && gt == 0) tfp++;
                if (pred == 0 && gt == 1) tfn++;
            }
        }

        // ------------------------------ backward --------------------------
        G = zero_like(P);

        G.Wh2 = matmul(hc.a1, dLogits, true, false, pid, net, dealer);
        G.bh2 = mat_colsum(dLogits);
        Mat dA1h = matmul(dLogits, P.Wh2, false, true, pid, net, dealer);
        mat_apply_mask(dA1h, hc.mask);
        G.Wh1 = matmul(hc.cat, dA1h, true, false, pid, net, dealer);
        G.bh1 = mat_colsum(dA1h);
        Mat dCat = matmul(dA1h, P.Wh1, false, true, pid, net, dealer);

        Mat dX(static_cast<int>(N), H);
        Mat dE(static_cast<int>(M), H);
        for (uint64_t i = 0; i < M; ++i) {
            const uint64_t u = src[i], v = dst[i];
            for (int c = 0; c < H; ++c) {
                dX.at(static_cast<int>(u), c) = addm(dX.at(static_cast<int>(u), c), dCat.at(static_cast<int>(i), c));
                dX.at(static_cast<int>(v), c) = addm(dX.at(static_cast<int>(v), c), dCat.at(static_cast<int>(i), H + c));
                dE.at(static_cast<int>(i), c) = addm(dE.at(static_cast<int>(i), c), dCat.at(static_cast<int>(i), 2 * H + c));
            }
        }

        for (int l = L - 1; l >= 0; --l) {
            LayerCache& c = cache[l];

            if (edge_updates) {
                Mat dEu(static_cast<int>(M), H);
                for (size_t i = 0; i < dEu.d.size(); ++i) dEu.d[i] = scale_public(dE.d[i], 0.5);

                G.edge[l].W2 = matmul(c.au1, dEu, true, false, pid, net, dealer);
                G.edge[l].b2 = mat_colsum(dEu);
                Mat dAu1 = matmul(dEu, P.edge[l].W2, false, true, pid, net, dealer);
                mat_apply_mask(dAu1, c.masku1);
                G.edge[l].W1 = matmul(c.cat, dAu1, true, false, pid, net, dealer);
                G.edge[l].b1 = mat_colsum(dAu1);
                Mat dCatU = matmul(dAu1, P.edge[l].W1, false, true, pid, net, dealer);

                for (uint64_t i = 0; i < M; ++i) {
                    const uint64_t u = src[i], v = dst[i];
                    for (int cc = 0; cc < H; ++cc) {
                        dX.at(static_cast<int>(u), cc) = addm(dX.at(static_cast<int>(u), cc), dCatU.at(static_cast<int>(i), cc));
                        dX.at(static_cast<int>(v), cc) = addm(dX.at(static_cast<int>(v), cc), dCatU.at(static_cast<int>(i), H + cc));
                        dE.at(static_cast<int>(i), cc) = addm(dE.at(static_cast<int>(i), cc), dCatU.at(static_cast<int>(i), 2 * H + cc));
                    }
                }
            }

            Mat dXold(static_cast<int>(N), H);
            Mat dHn(static_cast<int>(N), H);
            for (size_t i = 0; i < dX.d.size(); ++i) {
                dXold.d[i] = scale_public(dX.d[i], 0.5);
                dHn.d[i] = scale_public(dX.d[i], 0.5);
            }

            Mat dh = zero_round_norm_bwd(dHn, H, gamma);
            Mat dMsg = mat_gather_rows(dh, dst);

            G.gine[l].W2 = matmul(c.a1, dMsg, true, false, pid, net, dealer);
            G.gine[l].b2 = mat_colsum(dMsg);
            Mat dA1 = matmul(dMsg, P.gine[l].W2, false, true, pid, net, dealer);
            mat_apply_mask(dA1, c.mask1);
            G.gine[l].W1 = matmul(c.xe, dA1, true, false, pid, net, dealer);
            G.gine[l].b1 = mat_colsum(dA1);
            Mat dXe = matmul(dA1, P.gine[l].W1, false, true, pid, net, dealer);

            for (uint64_t i = 0; i < M; ++i) {
                const uint64_t u = src[i];
                for (int cc = 0; cc < H; ++cc) {
                    dXold.at(static_cast<int>(u), cc) = addm(dXold.at(static_cast<int>(u), cc), dXe.at(static_cast<int>(i), cc));
                    dE.at(static_cast<int>(i), cc) = addm(dE.at(static_cast<int>(i), cc), dXe.at(static_cast<int>(i), cc));
                }
            }
            dX = std::move(dXold);
        }

        G.Wn = matmul(X_node, dX, true, false, pid, net, dealer);
        G.bn = mat_colsum(dX);
        G.We = matmul(E_attr, dE, true, false, pid, net, dealer);
        G.be = mat_colsum(dE);

        // ------------------------------ step ------------------------------
        sgd_update(P.Wn, V.Wn, G.Wn, lr, momentum);
        sgd_update(P.bn, V.bn, G.bn, lr, momentum);
        sgd_update(P.We, V.We, G.We, lr, momentum);
        sgd_update(P.be, V.be, G.be, lr, momentum);
        for (int l = 0; l < L; ++l) {
            sgd_update(P.gine[l].W1, V.gine[l].W1, G.gine[l].W1, lr, momentum);
            sgd_update(P.gine[l].b1, V.gine[l].b1, G.gine[l].b1, lr, momentum);
            sgd_update(P.gine[l].W2, V.gine[l].W2, G.gine[l].W2, lr, momentum);
            sgd_update(P.gine[l].b2, V.gine[l].b2, G.gine[l].b2, lr, momentum);
            if (edge_updates) {
                sgd_update(P.edge[l].W1, V.edge[l].W1, G.edge[l].W1, lr, momentum);
                sgd_update(P.edge[l].b1, V.edge[l].b1, G.edge[l].b1, lr, momentum);
                sgd_update(P.edge[l].W2, V.edge[l].W2, G.edge[l].W2, lr, momentum);
                sgd_update(P.edge[l].b2, V.edge[l].b2, G.edge[l].b2, lr, momentum);
            }
        }
        sgd_update(P.Wh1, V.Wh1, G.Wh1, lr, momentum);
        sgd_update(P.bh1, V.bh1, G.bh1, lr, momentum);
        sgd_update(P.Wh2, V.Wh2, G.Wh2, lr, momentum);
        sgd_update(P.bh2, V.bh2, G.bh2, lr, momentum);

        // ------------------------------ report ----------------------------
        const double tr_f1 = (2.0 * tp) / std::max(1.0, static_cast<double>(2 * tp + fp + fn));
        const double va_f1 = (2.0 * vtp) / std::max(1.0, static_cast<double>(2 * vtp + vfp + vfn));
        const double te_f1 = (2.0 * ttp) / std::max(1.0, static_cast<double>(2 * ttp + tfp + tfn));
        const double comm_mb = static_cast<double>(net.bytes_sent + net.bytes_recv) / (1024.0 * 1024.0);

        std::cout << "[P" << pid << " | PID:" << getpid() << "] Ep " << std::setw(2) << epoch
                  << " | Loss: " << std::fixed << std::setprecision(4) << (loss_sum / Btrain)
                  << " | TrF1: " << std::setprecision(3) << tr_f1
                  << " | VaF1: " << va_f1
                  << " | TeF1: " << te_f1
                  << " | Rounds: " << net.comm_rounds.load()
                  << " | Comm: " << std::setprecision(1) << comm_mb << " MB\n";
    }

    return 0;
}
