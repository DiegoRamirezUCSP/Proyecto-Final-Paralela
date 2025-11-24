// algoritmo1_disjoint_fixed.cpp
// Versión del reduce-scatter disjoint (Algoritmo 1) con correcciones mínimas
// - conserva la rotación y halving que ya tenías
// - corrige índices y reduce solo las posiciones indicadas por el paper
// - usa envío contiguo desde R[half*block] para evitar copias de packing
// - recv buffer es del tamaño mínimo necesario
//
// Compilar:
//   mpic++ -std=c++17 -O3 algoritmo1_disjoint_fixed.cpp -o algoritmo1_disjoint_fixed
//
// Ejecutar (ejemplo):
//   mpirun -np 8 --hostfile hosts.txt ./algoritmo1_disjoint_fixed 8000


#include <iostream>
#include <vector>
#include <cmath>
#include <numeric>
#include <algorithm>
#include <mpi.h>

using namespace std;

inline int mod(int a, int b) { int r = a % b; return (r < 0) ? r + b : r; }

void reduce_scatter_disjoint(const int* V_in, int vector_size, int* W_out, MPI_Comm comm) {
    int p, rank;
    MPI_Comm_size(comm, &p);
    MPI_Comm_rank(comm, &rank);

    if (vector_size % p != 0) {
        if (rank == 0) cerr << "Error: vector_size must be divisible by p\n";
        return;
    }
    int block_size = vector_size / p;
    int m = p; // active region length (corresponds to s' in some descriptions)

    // R: p blocks each of length block_size: R[0], R[1], ..., R[p-1]
    vector<int> R(vector_size);
    // Fill rotated R: R[i] <- V_in[(rank + i) mod p]
    for (int i = 0; i < p; ++i) {
        int src = mod(rank + i, p);
        std::copy(V_in + src * block_size,
                  V_in + src * block_size + block_size,
                  R.begin() + i * block_size);
    }

    // W = R[0]
    vector<int> W(block_size);
    std::copy(R.begin(), R.begin() + block_size, W.begin());

    // Main loop: reduce the number of active blocks m -> ceil(m/2) -> ... until m == 1
    while (m > 1) {
        int half = (m + 1) / 2;            // ceil(m/2)
        int send_count_blocks = m - half;  // number of blocks to send (the high half)
        int recv_count_blocks = half;      // number of blocks to receive (low half)

        // partners (as in the paper)
        int dest = mod(rank + half, p);
        int src  = mod(rank - half, p);

        // send region starts at R[half], length = send_count_blocks * block_size elements
        int send_elems = send_count_blocks * block_size;
        int recv_elems = recv_count_blocks * block_size;

        // allocate minimal recv buffer
        vector<int> T_recv(recv_elems, 0);

        // Note: if send_count_blocks == 0, send_elems == 0 -> send pointer can be nullptr
        const int* send_ptr = (send_elems > 0) ? (R.data() + half * block_size) : nullptr;
        int send_count = send_elems;

        // Use MPI_Sendrecv with contiguous region pointers (no manual packing)
        MPI_Sendrecv(const_cast<int*>(send_ptr), send_count, MPI_INT, dest, 123 + m,
                     T_recv.data(), recv_elems, MPI_INT, src,  123 + m,
                     comm, MPI_STATUS_IGNORE);

        // Now combine according to the paper:
        // W <- W ⊕ T_recv[0]
        for (int i = 0; i < block_size; ++i) {
            W[i] += T_recv[0 * block_size + i];
        }

        // for i = 1 .. recv_count_blocks - 1 :
        //    R[i] <- R[i] ⊕ T_recv[i]
        // Note: we must update R[0]..R[half-1] for the next iteration.
        for (int b = 1; b < recv_count_blocks; ++b) {
            int* R_block = &R[b * block_size];
            int* T_block = &T_recv[b * block_size];
            for (int j = 0; j < block_size; ++j) R_block[j] += T_block[j];
        }

        // Before next iteration, set R[0] = W (the reduced block)
        std::copy(W.begin(), W.end(), R.begin()); // R[0] = W

        // Shrink active region to half
        m = half;
    }

    // At the end, R[0] (==W) contains the reduced block for this process' index.
    // Copy to W_out (length block_size)
    std::copy(R.begin(), R.begin() + block_size, W_out);
}

int main(int argc, char* argv[]) {
    MPI_Init(&argc, &argv);

    int p, rank;
    MPI_Comm_size(MPI_COMM_WORLD, &p);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);

    int vector_size = (argc > 1) ? atoi(argv[1]) : 8 * p;
    if (vector_size % p != 0) {
        if (rank == 0) cerr << "Vector size must be divisible by number of processes (p).\n";
        MPI_Finalize();
        return 1;
    }

    int block_size = vector_size / p;
    int runs = 5;

    if (rank == 0) {
        cout << "--- Disjoint Reduce-Scatter Benchmark (fixed) ---\n";
        cout << "P=" << p << ", Vector Size=" << vector_size << ", Block Size=" << block_size << ", Runs=" << runs << "\n";
    }

    for (int run = 0; run < runs; ++run) {
        // Prepare V_in: each process fills its global V_in with (rank+1)
        vector<int> V_in(vector_size);
        std::generate(V_in.begin(), V_in.end(), [rank]() { return rank + 1; });

        vector<int> W_out(block_size, 0);

        double t1 = MPI_Wtime();
        reduce_scatter_disjoint(V_in.data(), vector_size, W_out.data(), MPI_COMM_WORLD);
        double t2 = MPI_Wtime();
        double local_time_custom = t2 - t1;

        double max_time_custom;
        MPI_Reduce(&local_time_custom, &max_time_custom, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

        // Native MPI_Reduce_scatter for comparison
        vector<int> native_out(block_size, 0);
        vector<int> recv_counts(p, 0);
        recv_counts[rank] = block_size;

        double t3 = MPI_Wtime();
        MPI_Reduce_scatter(V_in.data(), native_out.data(), recv_counts.data(), MPI_INT, MPI_SUM, MPI_COMM_WORLD);
        double t4 = MPI_Wtime();
        double local_time_native = t4 - t3;

        double max_time_native;
        MPI_Reduce(&local_time_native, &max_time_native, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

        // Validate results: expected = p * (rank + 1)
        long long expected = (long long)p * (rank + 1);
        bool ok_custom = true, ok_native = true;
        for (int v : W_out) if (v != expected) ok_custom = false;
        for (int v : native_out) if (v != expected) ok_native = false;

        if (rank == 0) {
            cout << "Run " << run+1 << ": Custom = " << max_time_custom*1e6 << " us (" << (ok_custom ? "OK" : "FAIL") << ")"
                 << ", Native = " << max_time_native*1e6 << " us (" << (ok_native ? "OK" : "FAIL") << ")\n";
        }
    }

    MPI_Finalize();
    return 0;
}
