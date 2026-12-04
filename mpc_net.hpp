#pragma once
#include "common.hpp"
#include <sys/socket.h>
#include <netinet/in.h>
#include <arpa/inet.h>
#include <unistd.h>
#include <cstring>
#include <stdexcept>
#include <thread>
#include <chrono>
#include <atomic>

class MPCNetwork {
public:
    int party_id;
    int base_port;
    int peer_sock[NUM_PARTIES];
    std::atomic<uint64_t> bytes_sent{0};
    std::atomic<uint64_t> bytes_recv{0};
    std::atomic<uint64_t> comm_rounds{0};

    MPCNetwork(int pid, int port_base = 19000) : party_id(pid), base_port(port_base) {
        for (int i = 0; i < NUM_PARTIES; ++i) peer_sock[i] = -1;
    }

    ~MPCNetwork() {
        for (int i = 0; i < NUM_PARTIES; ++i) {
            if (peer_sock[i] >= 0) close(peer_sock[i]);
        }
    }

    void setup_mesh() {
        int server_fd = socket(AF_INET, SOCK_STREAM, 0);
        if (server_fd < 0) throw std::runtime_error("socket() failed");
        int opt = 1;
        setsockopt(server_fd, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));

        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        addr.sin_port = htons(base_port + party_id);

        if (bind(server_fd, (struct sockaddr*)&addr, sizeof(addr)) < 0) {
            throw std::runtime_error("Bind failed on port " + std::to_string(base_port + party_id));
        }
        listen(server_fd, NUM_PARTIES);

        std::thread accept_thread([&]() {
            int expected_incoming = party_id;
            for (int k = 0; k < expected_incoming; ++k) {
                int client_fd = accept(server_fd, nullptr, nullptr);
                if (client_fd < 0) throw std::runtime_error("accept() failed");
                int remote_id = -1;
                recv_all(client_fd, &remote_id, sizeof(int));
                peer_sock[remote_id] = client_fd;
            }
        });

        for (int target = party_id + 1; target < NUM_PARTIES; ++target) {
            sockaddr_in target_addr{};
            target_addr.sin_family = AF_INET;
            target_addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
            target_addr.sin_port = htons(base_port + target);

            int sock = -1;
            while (true) {
                sock = socket(AF_INET, SOCK_STREAM, 0);
                if (sock < 0) throw std::runtime_error("socket() failed");
                if (connect(sock, (struct sockaddr*)&target_addr, sizeof(target_addr)) == 0) {
                    break;
                }
                close(sock);
                std::this_thread::sleep_for(std::chrono::milliseconds(50));
            }
            send_all(sock, &party_id, sizeof(int));
            peer_sock[target] = sock;
        }

        accept_thread.join();
        close(server_fd);
    }

    void send_all(int fd, const void* buf, size_t len) {
        const char* p = static_cast<const char*>(buf);
        size_t total = 0;
        while (total < len) {
            ssize_t n = send(fd, p + total, len - total, 0);
            if (n <= 0) throw std::runtime_error("Socket send error");
            total += static_cast<size_t>(n);
        }
        bytes_sent += len;
    }

    void recv_all(int fd, void* buf, size_t len) {
        char* p = static_cast<char*>(buf);
        size_t total = 0;
        while (total < len) {
            ssize_t n = recv(fd, p + total, len - total, 0);
            if (n <= 0) throw std::runtime_error("Socket recv error");
            total += static_cast<size_t>(n);
        }
        bytes_recv += len;
    }

    // Reconstructs the plain sum (in F_p) of every party's share.
    std::vector<Share> open_vector(const std::vector<Share>& local_shares) {
        size_t n = local_shares.size();
        std::vector<Share> result = local_shares;
        std::vector<Share> buf(n);

        for (int p = 0; p < NUM_PARTIES; ++p) {
            if (p == party_id) continue;
            if (party_id < p) {
                send_all(peer_sock[p], local_shares.data(), n * sizeof(Share));
                recv_all(peer_sock[p], buf.data(), n * sizeof(Share));
            } else {
                recv_all(peer_sock[p], buf.data(), n * sizeof(Share));
                send_all(peer_sock[p], local_shares.data(), n * sizeof(Share));
            }
            for (size_t i = 0; i < n; ++i) {
                result[i] = addm(result[i], buf[i]);
            }
        }
        comm_rounds++;
        return result;
    }

    void barrier() {
        std::vector<Share> ping = {static_cast<Share>(party_id + 1)};
        open_vector(ping);
    }
};
