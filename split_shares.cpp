#include "common.hpp"
#include <iostream>
#include <sstream>
#include <unordered_map>
#include <unordered_set>
#include <numeric>
#include <filesystem>
#include <cstdlib>

namespace fs = std::filesystem;

struct RawEdge {
    uint64_t from_id;
    uint64_t to_id;
    double timestamp;
    double amount_received;
    double received_currency;
    double payment_format;
    int label;
};

static std::string get_field(const std::string& line, int idx) {
    size_t start = 0;
    for (int i = 0; i < idx; ++i) {
        size_t pos = line.find(',', start);
        if (pos == std::string::npos) return "";
        start = pos + 1;
    }
    size_t end = line.find(',', start);
    if (end == std::string::npos) end = line.size();
    return line.substr(start, end - start);
}

static std::vector<std::string> split_csv(const std::string& line) {
    std::vector<std::string> cols;
    std::stringstream ss(line);
    std::string item;
    while (std::getline(ss, item, ',')) cols.push_back(item);
    return cols;
}

static double mean_of(const std::vector<double>& v) {
    if (v.empty()) return 0.0;
    double s = 0.0;
    for (double x : v) s += x;
    return s / static_cast<double>(v.size());
}

static double sample_std(const std::vector<double>& v) {
    if (v.size() < 2) return 0.0;
    double m = mean_of(v);
    double sq = 0.0;
    for (double x : v) sq += (x - m) * (x - m);
    return std::sqrt(sq / static_cast<double>(v.size() - 1));
}

int main(int argc, char** argv) {
    std::string csv_path = "formatted_transactions.csv";
    std::string out_dir = "shares_data";
    uint64_t max_edges = 20000;
    double pos_rate = 0.05;

    if (argc > 1) csv_path = argv[1];
    if (argc > 2) out_dir = argv[2];
    if (argc > 3) max_edges = std::stoull(argv[3]);
    if (argc > 4) pos_rate = std::stod(argv[4]);

    uint64_t n_hidden = 32;
    uint64_t n_layers = 2;
    uint64_t edge_updates = 1;
    if (const char* e = std::getenv("HIDDEN")) n_hidden = std::stoull(e);
    if (const char* e = std::getenv("LAYERS")) n_layers = std::stoull(e);
    if (const char* e = std::getenv("EDGE_UPDATES")) edge_updates = std::stoull(e);

    fs::create_directories(out_dir);

    // ------------------------- pass 1: count + positives -------------------
    std::ifstream file(csv_path);
    if (!file.is_open()) {
        std::cerr << "Failed to open " << csv_path << "\n";
        return 1;
    }

    std::string line;
    std::getline(file, line);

    uint64_t total_rows = 0;
    double min_ts = 1e300;
    std::vector<uint64_t> positive_rows;

    while (std::getline(file, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty()) continue;
        const std::string ts_s = get_field(line, 3);
        const std::string lab_s = get_field(line, 9);
        if (!ts_s.empty()) {
            double ts = std::stod(ts_s);
            if (ts < min_ts) min_ts = ts;
        }
        int lab = lab_s.empty() ? 0 : std::stoi(lab_s);
        if (lab == 1) positive_rows.push_back(total_rows);
        ++total_rows;
    }
    file.close();

    std::cout << "[Splitter] Scanned " << total_rows << " rows, "
              << positive_rows.size() << " positives, min_ts=" << min_ts << "\n";

    if (max_edges == 0 || max_edges > total_rows) max_edges = total_rows;

    // ------------------------- choose row subset --------------------------
    std::unordered_set<uint64_t> chosen;
    if (max_edges == total_rows) {
        for (uint64_t i = 0; i < total_rows; ++i) chosen.insert(i);
    } else {
        std::unordered_set<uint64_t> pos_set(positive_rows.begin(), positive_rows.end());
        uint64_t target_pos = static_cast<uint64_t>(std::llround(static_cast<double>(max_edges) * pos_rate));
        if (target_pos > positive_rows.size()) target_pos = positive_rows.size();

        std::vector<uint64_t> pshuf = positive_rows;
        std::mt19937_64 rng_pos(42);
        std::shuffle(pshuf.begin(), pshuf.end(), rng_pos);
        for (uint64_t i = 0; i < target_pos; ++i) chosen.insert(pshuf[i]);

        std::mt19937_64 rng_neg(1234);
        while (chosen.size() < max_edges && chosen.size() < total_rows) {
            uint64_t r = rng_neg() % total_rows;
            if (pos_set.count(r)) continue;
            chosen.insert(r);
        }
    }

    // ------------------------- pass 2: parse chosen -----------------------
    file.open(csv_path);
    std::getline(file, line);
    std::vector<RawEdge> edges;
    edges.reserve(chosen.size());

    uint64_t row = 0;
    while (std::getline(file, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty()) continue;
        if (chosen.count(row)) {
            auto cols = split_csv(line);
            if (cols.size() >= 10) {
                RawEdge e;
                e.from_id = std::stoull(cols[1]);
                e.to_id = std::stoull(cols[2]);
                e.timestamp = std::stod(cols[3]);
                e.amount_received = std::stod(cols[6]);
                e.received_currency = std::stod(cols[7]);
                e.payment_format = std::stod(cols[8]);
                e.label = std::stoi(cols[9]);
                e.timestamp -= min_ts;
                edges.push_back(e);
            }
        }
        ++row;
    }
    file.close();

    const uint64_t num_edges = edges.size();
    if (num_edges == 0) {
        std::cerr << "No edges parsed.\n";
        return 1;
    }

    // ------------------------- compact node ids ---------------------------
    std::vector<uint64_t> ids;
    ids.reserve(num_edges * 2);
    for (const auto& e : edges) { ids.push_back(e.from_id); ids.push_back(e.to_id); }
    std::sort(ids.begin(), ids.end());
    ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
    const uint64_t num_nodes = ids.size();

    std::unordered_map<uint64_t, uint64_t> remap;
    remap.reserve(ids.size() * 2);
    for (uint64_t i = 0; i < num_nodes; ++i) remap[ids[i]] = i;

    std::vector<uint64_t> from_c(num_edges), to_c(num_edges);
    for (uint64_t i = 0; i < num_edges; ++i) {
        from_c[i] = remap[edges[i].from_id];
        to_c[i] = remap[edges[i].to_id];
    }

    const uint64_t num_train = static_cast<uint64_t>(num_edges * 0.6);
    const uint64_t num_val = static_cast<uint64_t>(num_edges * 0.2);
    // remaining are test

    // ------------------------- node features ------------------------------
    // net_flow, amount_std, dwell_time computed from the training edges only.
    std::vector<double> in_vol(num_nodes, 0.0), out_vol(num_nodes, 0.0);
    std::vector<std::vector<double>> in_amts(num_nodes), out_amts(num_nodes);
    std::vector<std::vector<double>> node_times(num_nodes);

    for (uint64_t i = 0; i < num_train; ++i) {
        const uint64_t f = from_c[i], t = to_c[i];
        const double a = edges[i].amount_received;
        out_vol[f] += a; in_vol[t] += a;
        out_amts[f].push_back(a); in_amts[t].push_back(a);
        node_times[f].push_back(edges[i].timestamp);
        node_times[t].push_back(edges[i].timestamp);
    }

    std::vector<double> node_x(num_nodes * 3, 0.0);
    for (uint64_t u = 0; u < num_nodes; ++u) {
        const double nf = (in_vol[u] - out_vol[u]) / (in_vol[u] + out_vol[u] + 1e-6);
        const double a_std = (sample_std(out_amts[u]) + sample_std(in_amts[u])) / 2.0;
        double dwell = 0.0;
        if (node_times[u].size() > 1) {
            std::sort(node_times[u].begin(), node_times[u].end());
            double sum_dt = 0.0;
            for (size_t k = 1; k < node_times[u].size(); ++k)
                sum_dt += (node_times[u][k] - node_times[u][k - 1]);
            dwell = sum_dt / static_cast<double>(node_times[u].size());
        }
        node_x[u * 3 + 0] = nf;
        node_x[u * 3 + 1] = a_std;
        node_x[u * 3 + 2] = dwell;
    }

    // z-normalise node features over all nodes.
    for (int f = 0; f < 3; ++f) {
        std::vector<double> col(num_nodes);
        for (uint64_t u = 0; u < num_nodes; ++u) col[u] = node_x[u * 3 + f];
        const double m = mean_of(col);
        double sd = sample_std(col);
        if (sd == 0.0) sd = 1.0;
        for (uint64_t u = 0; u < num_nodes; ++u)
            node_x[u * 3 + f] = std::clamp((col[u] - m) / sd, -CLIP_VAL, CLIP_VAL);
    }

    // ------------------------- edge features ------------------------------
    std::vector<double> edge_attr(num_edges * 4, 0.0);
    for (uint64_t i = 0; i < num_edges; ++i) {
        edge_attr[i * 4 + 0] = edges[i].timestamp;
        edge_attr[i * 4 + 1] = edges[i].amount_received;
        edge_attr[i * 4 + 2] = edges[i].received_currency;
        edge_attr[i * 4 + 3] = edges[i].payment_format;
    }
    // z-normalise using training-edge statistics.
    for (int f = 0; f < 4; ++f) {
        std::vector<double> col(num_train);
        for (uint64_t i = 0; i < num_train; ++i) col[i] = edge_attr[i * 4 + f];
        const double m = mean_of(col);
        double sd = sample_std(col);
        if (sd == 0.0) sd = 1.0;
        for (uint64_t i = 0; i < num_edges; ++i)
            edge_attr[i * 4 + f] = std::clamp((edge_attr[i * 4 + f] - m) / sd, -CLIP_VAL, CLIP_VAL);
    }

    // ------------------------- split + labels -----------------------------
    std::vector<uint64_t> edge_index(num_edges * 2);
    std::vector<uint8_t> labels(num_edges);
    std::vector<uint8_t> split(num_edges);
    uint64_t pos_tr = 0, pos_va = 0, pos_te = 0;
    for (uint64_t i = 0; i < num_edges; ++i) {
        edge_index[i * 2 + 0] = from_c[i];
        edge_index[i * 2 + 1] = to_c[i];
        labels[i] = static_cast<uint8_t>(edges[i].label);
        if (i < num_train) { split[i] = 0; pos_tr += labels[i]; }
        else if (i < num_train + num_val) { split[i] = 1; pos_va += labels[i]; }
        else { split[i] = 2; pos_te += labels[i]; }
    }

    // ------------------------- split features into shares -----------------
    std::mt19937_64 rng(2024);
    auto make_shares = [&](const std::vector<double>& plain, std::vector<Share> out[NUM_PARTIES]) {
        const size_t n = plain.size();
        for (int p = 0; p < NUM_PARTIES; ++p) out[p].assign(n, 0);
        for (size_t i = 0; i < n; ++i) {
            Share target = encode(plain[i]);
            Share s0 = rng() % MOD;
            Share s1 = rng() % MOD;
            Share s2 = subm(target, addm(s0, s1));
            out[0][i] = s0;
            out[1][i] = s1;
            out[2][i] = s2;
        }
    };

    std::vector<Share> node_shares[NUM_PARTIES];
    std::vector<Share> edge_shares[NUM_PARTIES];
    make_shares(node_x, node_shares);
    make_shares(edge_attr, edge_shares);

    GraphMeta meta{num_nodes, num_edges, num_train, num_val, 3, 4,
                   n_hidden, n_layers, edge_updates};

    for (int p = 0; p < NUM_PARTIES; ++p) {
        std::string path = out_dir + "/party_" + std::to_string(p) + ".bin";
        std::ofstream out(path, std::ios::binary);
        out.write(reinterpret_cast<const char*>(&meta), sizeof(GraphMeta));
        out.write(reinterpret_cast<const char*>(edge_index.data()), edge_index.size() * sizeof(uint64_t));
        out.write(reinterpret_cast<const char*>(labels.data()), labels.size() * sizeof(uint8_t));
        out.write(reinterpret_cast<const char*>(split.data()), split.size() * sizeof(uint8_t));
        out.write(reinterpret_cast<const char*>(node_shares[p].data()), node_shares[p].size() * sizeof(Share));
        out.write(reinterpret_cast<const char*>(edge_shares[p].data()), edge_shares[p].size() * sizeof(Share));
    }

    std::cout << "[Splitter] Nodes: " << num_nodes << " | Edges: " << num_edges
              << " | Train: " << num_train << " (pos " << pos_tr << ")"
              << " | Val: " << num_val << " (pos " << pos_va << ")"
              << " | Test: " << (num_edges - num_train - num_val) << " (pos " << pos_te << ")\n";
    std::cout << "[Splitter] H=" << n_hidden << " layers=" << n_layers
              << " edge_updates=" << edge_updates
              << " | Saved 3 share files to " << out_dir << "/\n";
    return 0;
}
