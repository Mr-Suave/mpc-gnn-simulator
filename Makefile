CXX = g++
CXXFLAGS = -O3 -std=c++20 -march=native -pthread -Wall

all: split_shares party

split_shares: split_shares.cpp common.hpp
	$(CXX) $(CXXFLAGS) split_shares.cpp -o split_shares

party: party.cpp common.hpp mpc_net.hpp mpc_ops.hpp
	$(CXX) $(CXXFLAGS) party.cpp -o party

clean:
	rm -f split_shares party
