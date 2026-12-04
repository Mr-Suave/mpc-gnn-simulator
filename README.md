# 3-Party MPC Graph Neural Network Simulator

A small C++ simulator that trains a graph neural network for cryptocurrency
laundering detection under three-party secure multi-party computation (MPC).
Three independent processes each hold additive shares of the input features and
the model parameters, and jointly perform the forward pass, the backward pass
and the SGD update without any single process holding the plaintext data.

This is a research / teaching simulator. Its goal is to reproduce the
*communication and computation structure* of a three-party MPC training run.
It is not a hardened production system, and it is not privacy-preserving in a
cryptographic sense (see the Security Notes section).

---

## Model

The network is a GraphSAGE-style message passing model with GINE edge
aggregation and an optional per-layer edge feature update:

1. Node features (`3` dims) and edge features (`4` dims) are embedded to a
   hidden width `H` with linear layers.
2. For each of `L` layers:
   - Messages are formed from source-node embeddings plus edge embeddings,
     passed through a two-layer ReLU MLP, then scattered onto destination nodes.
   - The aggregated messages are normalised (zero-round normalisation) and
     mixed into the node embeddings.
   - If edge updates are enabled, an edge MLP updates the edge embeddings using
     the source node, destination node and current edge embedding.
3. A shared head concatenates source node, destination node and edge embeddings
   and produces two logits per edge. The task is binary edge classification
   (laundering / not laundering) with a class-weighted cross-entropy loss.
4. Parameters are updated with SGD plus momentum. Every arithmetic step is
   performed on secret shares.

Input data is the Elliptic-style transaction CSV (`formatted_transactions.csv`),
with edges split into train / validation / test portions.

---

## MPC Design

- **Field:** prime field `F_p` with `p = 2^61 - 1` (Mersenne prime).
- **Sharing:** 3-party additive secret sharing. The value `x` is split into
  `x0 + x1 + x2 = x (mod p)` and each party holds one share.
- **Fixed point:** real values are encoded as `round(v * 2^16)` and decoded by
  the inverse, so a shared multiplication is a modular product followed by a
  multiplication by `(2^16)^-1 mod p`.
- **Multiplication:** Beaver triples for matrix products. Each party generates
  a shared random `A`, `B` and `C = A·B` from a deterministic seeded dealer
  (identical seed and call order on all parties), opens `E = X - A` and
  `F = W - B`, and reconstructs `X·W = C + E·B + A·F + E·F`.
- **Nonlinearities:** ReLU and softmax are evaluated by opening the relevant
  shared values and revealing the resulting masks / probabilities. This is the
  standard "simulation-grade" shortcut and is the main source of information
  leakage.
- **Networking:** A full TCP mesh on the loopback interface. Each party listens
  on `19500 + party_id` and connects to every higher-numbered party, then runs a
  barrier before training begins.

---

## Files

| File | Purpose |
|------|---------|
| `common.hpp` | Field arithmetic (`addm`, `subm`, `mulm`, `powm`, `invm`), fixed-point `encode`/`decode`, the deterministic `Dealer` used as simulated correlated randomness, and the `GraphMeta` / `Mat` data structures. |
| `mpc_net.hpp` | `MPCNetwork`: TCP mesh setup, `send_all` / `recv_all`, all-to-all `open_vector` reconstruction, and a `barrier`. Tracks bytes and round counts. |
| `mpc_ops.hpp` | Secret-sharing helpers and the MPC operations: `share_encoded`, linear ops (`mat_add`, `mat_sub`, `mat_scale`, gathers/scatters/concat), Beaver `matmul`, `relu_forward`, zero-round normalisation (forward and backward), and the SGD-with-momentum update. |
| `split_shares.cpp` | Data preparation. Scans the CSV, samples up to `max_edges` rows with a target positive rate, engineers and z-normalises node and edge features, compacts node ids, builds train/val/test splits, splits features into three additive shares, and writes one `.bin` file per party. |
| `party.cpp` | The training process. Loads a party's share file, builds the mesh, initialises shared parameters, and runs the forward pass, loss, backward pass and SGD updates for the requested number of epochs, printing metrics each epoch. |
| `Makefile` | Builds the `split_shares` and `party` binaries with `g++ -O3 -std=c++20 -march=native -pthread`. |
| `run_sim.sh` | Convenience launcher. Builds, regenerates shares, then launches the three parties (new Terminal windows on macOS, background processes with log files elsewhere). |
| `formatted_transactions.csv` | Input dataset (not part of the source code). |
| `shares_data/` | Generated output of `split_shares`; contains `party_0.bin`, `party_1.bin`, `party_2.bin`. |
| `party`, `split_shares` | Compiled executables produced by `make`. |

### Share file layout

Each `party_<id>.bin` contains, in order:

1. `GraphMeta` (nine `uint64_t`: nodes, edges, train count, val count, node dim,
   edge dim, hidden width, layer count, edge-updates flag).
2. `edge_index` (`2 * num_edges` `uint64_t`).
3. `labels` (`num_edges` `uint8_t`).
4. `split` (`num_edges` `uint8_t`; 0 = train, 1 = val, 2 = test).
5. This party's node feature shares (`num_nodes * node_dim` values).
6. This party's edge feature shares (`num_edges * edge_dim` values).

Labels and splits are stored identically in all three files (they are treated
as public). Only the feature values are secret-shared.

---

## Requirements

- A C++20 compiler (tested with `g++`).
- POSIX sockets and `pthreads` (Linux or macOS).
- The dataset `formatted_transactions.csv`.
- Around 250 MB of disk for the full CSV, plus the generated share files.

---

## Build

```bash
make
```

This produces two executables: `split_shares` and `party`. To remove them:

```bash
make clean
```

---

## Running

### Quick start (one command)

```bash
./run_sim.sh
```

Or with explicit arguments:

```bash
./run_sim.sh <csv> <max_edges> <epochs> <lr> <momentum> <pos_rate>
```

For example:

```bash
./run_sim.sh formatted_transactions.csv 20000 10 0.05 0.9 0.05
```

The arguments are, in order:

| Position | Argument | Default | Meaning |
|----------|----------|---------|---------|
| 1 | `csv` | `formatted_transactions.csv` | Input dataset path. |
| 2 | `max_edges` | `20000` | Number of edges to sample. |
| 3 | `epochs` | `10` | Training epochs. |
| 4 | `lr` | `0.05` | SGD learning rate. |
| 5 | `momentum` | `0.9` | SGD momentum. |
| 6 | `pos_rate` | `0.05` | Target positive-label rate in the sampled edges. |

On macOS, `run_sim.sh` opens three separate Terminal windows, one per party. On
other systems it launches the three processes in the background and redirects
each one to `party0.log`, `party1.log` and `party2.log`.

### Manual run (three terminals)

The three parties must run **at the same time**; they block until all three are
connected on the loopback mesh.

```bash
make
./split_shares formatted_transactions.csv shares_data 20000 0.05
```

Then, in three separate terminals:

```bash
./party 0 shares_data 10 0.05 0.9
./party 1 shares_data 10 0.05 0.9
./party 2 shares_data 10 0.05 0.9
```

The `party` arguments are:

| Position | Argument | Default | Meaning |
|----------|----------|---------|---------|
| 1 | `party_id` | — (required) | `0`, `1` or `2`. |
| 2 | `shares_dir` | `shares_data` | Directory containing `party_<id>.bin`. |
| 3 | `epochs` | `10` | Training epochs. |
| 4 | `lr` | `0.05` | Learning rate. |
| 5 | `momentum` | `0.9` | Momentum. |

### Regenerating shares with a different model size

The hidden width, layer count and edge-update flag are set when the shares are
generated. They are stored in `GraphMeta`, so the `party` binary picks them up
from the share file automatically — the party command line does not take them.

```bash
HIDDEN=16 LAYERS=2 EDGE_UPDATES=1 ./split_shares formatted_transactions.csv shares_data 20000 0.05
```

| Variable | Default | Meaning |
|----------|---------|---------|
| `HIDDEN` | `32` | Hidden width `H`. |
| `LAYERS` | `2` | Number of message-passing layers `L`. |
| `EDGE_UPDATES` | `1` | Enable the per-layer edge feature update (0 or 1). |

`run_sim.sh` also honours these variables, e.g.:

```bash
HIDDEN=16 LAYERS=1 EDGE_UPDATES=0 ./run_sim.sh
```

---

## Tracking the three parties during a run

On macOS, `run_sim.sh` launches each party in its own Terminal window, so the
progress is visible directly in those three windows. Each epoch prints one line
per party.

To follow all three from a single shell (or on Linux), launch them with output
redirected and tail the files:

```bash
./party 0 shares_data 10 0.05 0.9 > party0.log 2>&1 &
./party 1 shares_data 10 0.05 0.9 > party1.log 2>&1 &
./party 2 shares_data 10 0.05 0.9 > party2.log 2>&1 &

# follow all three simultaneously
tail -f party0.log party1.log party2.log
```

Or watch them individually:

```bash
tail -f party0.log
```

Each epoch line has the form:

```
[P0 | PID:12345] Ep  0 | Loss: 0.1234 | TrF1: 0.850 | VaF1: 0.810 | TeF1: 0.800 | Rounds: 412 | Comm: 1530.2 MB
```

- `Loss` is the weighted cross-entropy on the training split.
- `TrF1`, `VaF1`, `TeF1` are F1 scores on the train, validation and test splits.
- `Rounds` counts the MPC communication rounds performed so far.
- `Comm` is the cumulative bytes sent and received, in megabytes.

Because all parties open the same intermediate values, the loss and F1 figures
should match across the three logs. The communication figures may differ
slightly per process.

If the three parties do not all start, they will wait indefinitely for the mesh
to complete; start the third one to unblock the other two. Re-running quickly
after a previous run is normally fine because the listening sockets use
`SO_REUSEADDR`, but if a bind fails, wait a few seconds and try again.

---

## Security notes

This simulator is intended for correctness and performance experiments, not for
deployment on sensitive data. Specifically:

- ReLU masks and the output logits are revealed in the clear during training.
- The loss gradient is assembled on party 0, which then participates in the
  backward pass; the other parties hold zero shares of it. This is a valid
  additive sharing, but it leaks the gradient to party 0.
- Labels and train/val/test splits are stored in plaintext in every share file.
- The Beaver-triple dealer is a deterministic seeded PRNG, not a real
  cryptographic dealer or oblivious transfer protocol.

The MPC arithmetic itself (additive sharing, fixed-point encoding and Beaver
matrix multiplication) is implemented correctly, so the results match a
plaintext execution of the same model.

---

## Notes and limitations

- The train/validation/test split is taken in row order (which is roughly
  chronological in this dataset), not shuffled.
- Positive examples are sub-sampled to approach the requested `pos_rate`; the
  actual rate can be lower if the dataset has few positives in the sampled
  window.
- The CSV parser assumes simple comma-separated fields without embedded commas
  or quoting, which is sufficient for `formatted_transactions.csv`.
- All communication is over loopback; the code is not set up for multi-host
  runs without changing the addresses in `mpc_net.hpp`.
