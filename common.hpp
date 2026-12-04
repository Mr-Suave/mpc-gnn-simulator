#pragma once
#include <cstdint>
#include <vector>
#include <cmath>
#include <random>
#include <fstream>
#include <string>
#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <cstdio>

// ---------------------------------------------------------------------------
// 3-party additive secret sharing over the prime field F_p with
// p = 2^61 - 1 (a Mersenne prime).  All MPC arithmetic is done mod p.
//
// Fixed point: a real value v is encoded as round(v * 2^FRAC_BITS) mod p.
// Because p is prime and 2^FRAC_BITS is invertible, fixed-point
// multiplication is just a modular product followed by multiplication by
// INV_SCALE = (2^FRAC_BITS)^-1 mod p.  This is the standard "multiply then
// truncate" trick and is exact in F_p as long as the represented product
// stays inside the signed range of the field.
// ---------------------------------------------------------------------------

constexpr int NUM_PARTIES = 3;
constexpr uint64_t MOD = (1ULL << 61) - 1;        // 2^61 - 1
constexpr int FRAC_BITS = 16;
constexpr double SCALE = static_cast<double>(1ULL << FRAC_BITS);
constexpr double CLIP_VAL = 10.0;

using Share = uint64_t;

inline uint64_t addm(uint64_t a, uint64_t b) {
    uint64_t s = a + b;
    if (s >= MOD) s -= MOD;
    return s;
}

inline uint64_t subm(uint64_t a, uint64_t b) {
    return (a >= b) ? (a - b) : (a + MOD - b);
}

// Fast reduction mod 2^61 - 1 (no 128-bit division).
inline uint64_t mulm(uint64_t a, uint64_t b) {
    __uint128_t x = static_cast<__uint128_t>(a) * static_cast<__uint128_t>(b);
    uint64_t lo = static_cast<uint64_t>(x & static_cast<__uint128_t>(MOD));
    uint64_t hi = static_cast<uint64_t>(x >> 61);
    uint64_t r = lo + hi;                 // < 2^62
    r = (r & MOD) + (r >> 61);            // fold 2^61 == 1
    if (r >= MOD) r -= MOD;
    return r;
}

inline uint64_t powm(uint64_t a, uint64_t e) {
    uint64_t r = 1;
    while (e) {
        if (e & 1) r = mulm(r, a);
        a = mulm(a, a);
        e >>= 1;
    }
    return r;
}

inline uint64_t invm(uint64_t a) { return powm(a, MOD - 2); }

inline uint64_t inv_scale() {
    static const uint64_t v = invm(static_cast<uint64_t>(1ULL << FRAC_BITS));
    return v;
}

inline Share encode(double v) {
    long long X = static_cast<long long>(std::llround(v * SCALE));
    if (X >= 0) return static_cast<uint64_t>(X) % MOD;
    uint64_t a = static_cast<uint64_t>(-X) % MOD;
    return (a == 0) ? 0 : (MOD - a);
}

inline double decode(Share s) {
    long long v;
    if (s > (MOD >> 1)) v = -static_cast<long long>(MOD - s);
    else                v = static_cast<long long>(s);
    return static_cast<double>(v) / SCALE;
}

// Multiply a shared fixed-point value by a public real scalar.
inline Share scale_public(Share s, double c) {
    return mulm(mulm(s, encode(c)), inv_scale());
}

// Deterministic, counter-based PRNG used as a simulated correlated-randomness
// dealer.  All parties instantiate it with the same seed and call it in the
// same order, so they derive identical triples/shares.
struct Dealer {
    uint64_t seed;
    uint64_t counter;

    explicit Dealer(uint64_t s = 0x2b992ddfa23249d6ULL) : seed(s), counter(0) {}

    uint64_t next() {
        uint64_t z = seed + (counter++) * 0x9E3779B97F4A7C15ULL;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }

    Share rand() { return next() % MOD; }
};

struct GraphMeta {
    uint64_t num_nodes;
    uint64_t num_edges;
    uint64_t num_train;
    uint64_t num_val;
    uint64_t node_dim;
    uint64_t edge_dim;
    uint64_t n_hidden;
    uint64_t n_layers;
    uint64_t edge_updates;
};

// Dense row-major matrix of secret shares.
struct Mat {
    int rows = 0;
    int cols = 0;
    std::vector<Share> d;

    Mat() = default;
    Mat(int r, int c) : rows(r), cols(c), d(static_cast<size_t>(r) * c, 0) {}

    Share& at(int r, int c) { return d[static_cast<size_t>(r) * cols + c]; }
    const Share& at(int r, int c) const { return d[static_cast<size_t>(r) * cols + c]; }

    size_t size() const { return d.size(); }
    void zero() { std::fill(d.begin(), d.end(), 0); }
};
