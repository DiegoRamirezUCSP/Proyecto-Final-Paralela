#include <mpi.h>
#include <vector>
#include <iostream>
#include <fstream>
#include <iomanip>
#include <cmath>
#include <cstring>
#include <cassert>

using namespace std;

/********* UTILIDADES *********/

inline int mod(int a, int b) { int r = a % b; return (r < 0) ? r + b : r; }

static vector<int> compute_halving_skips(int p) {
    vector<int> rev;
    int v = p;
    rev.push_back(v);
    while (v > 1) {
        v = (v + 1) / 2;
        rev.push_back(v);
    }
    return vector<int>(rev.rbegin(), rev.rend());
}

inline void add_block(double* dst, const double* src, int len) {
    for (int i = 0; i < len; ++i) dst[i] += src[i];
}

/********* REDUCE-SCATTER (ALGORITMO 2) CON PRINTS *********/

void DisjointReduceScatter_Alg2(const double* sendbuf, double* outblock, int n, MPI_Comm comm) {
    int rank, p;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &p);
    int block = n / p;

    vector<int> skips = compute_halving_skips(p);
    int rounds = skips.size() - 1;

    double* partial = nullptr;
    MPI_Alloc_mem(sizeof(double) * n, MPI_INFO_NULL, &partial);

    for (int i = 0; i < p; ++i) {
        int src = mod(rank + i, p);
        memcpy(&partial[i * block], &sendbuf[src * block], sizeof(double) * block);
    }

    MPI_Barrier(comm);
    cout << "Rank " << rank << " - Estado inicial partial: [ ";
    for (int i = 0; i < min(5, p); ++i)
        cout << partial[i * block] << " ";
    cout << (p > 5 ? "... ]\n" : "]\n");

    for (int r = 0; r < rounds; ++r) {
        int s = skips[r];
        int s_next = skips[r + 1];
        int send_blocks = s_next - s;

        int to = mod(rank + s, p);
        int from = mod(rank - s, p);

        MPI_Barrier(comm);
        cout << "\nRank " << rank 
             << " -- Reduce-Scatter Ronda " << r
             << " (skip=" << s << ", send_blocks=" << send_blocks << ")\n";
        cout << "   Enviando a " << to << ", Recibiendo de " << from << "\n";

        double* sendbuf_blocks = nullptr;
        double* recvbuf_blocks = nullptr;
        MPI_Alloc_mem(sizeof(double) * block * send_blocks, MPI_INFO_NULL, &sendbuf_blocks);
        MPI_Alloc_mem(sizeof(double) * block * send_blocks, MPI_INFO_NULL, &recvbuf_blocks);

        cout << "   Bloques enviados: [ ";
        for (int i = 0; i < send_blocks; ++i) {
            memcpy(&sendbuf_blocks[i * block], &partial[(s + i) * block], sizeof(double) * block);
            cout << partial[(s + i) * block] << " ";
        }
        cout << "]\n";

        MPI_Request reqs[2];
        MPI_Irecv(recvbuf_blocks, send_blocks * block, MPI_DOUBLE, from, 1234+r, comm, &reqs[0]);
        MPI_Isend(sendbuf_blocks, send_blocks * block, MPI_DOUBLE, to,   1234+r, comm, &reqs[1]);
        MPI_Waitall(2, reqs, MPI_STATUSES_IGNORE);

        cout << "   Datos recibidos desde " << from << ": [ ";
        for (int i = 0; i < send_blocks; ++i)
            cout << recvbuf_blocks[i * block] << " ";
        cout << "]\n";

        for (int i = 0; i < send_blocks; ++i)
            add_block(&partial[i * block], &recvbuf_blocks[i * block], block);

        for (int k = 1; k < send_blocks; ++k)
            add_block(&partial[k * block], &partial[(k + send_blocks) * block], block);

        MPI_Barrier(comm);
        cout << "   Partial después ronda " << r << ": [ ";
        for (int i = 0; i < min(5, p); ++i)
            cout << partial[i * block] << " ";
        cout << (p > 5 ? "... ]\n" : "]\n");

        MPI_Free_mem(sendbuf_blocks);
        MPI_Free_mem(recvbuf_blocks);
    }

    memcpy(outblock, &partial[0], sizeof(double) * block);
    MPI_Free_mem(partial);
}

/********* ALLGATHER (DOUBLING) CON PRINTS *********/

void Allgather_Doubling(double* buf, int n, MPI_Comm comm) {
    int rank, p;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &p);

    int block = n / p;
    int have = 1;

    MPI_Barrier(comm);
    cout << "Rank " << rank << " -- Inicio Allgather (tiene bloque 0)\n";

    while (have < p) {
        int to   = mod(rank + have, p);
        int from = mod(rank - have, p);

        int send_blocks = have;
        int recv_blocks = min(have, p - have);

        MPI_Barrier(comm);
        cout << "\nRank " << rank 
             << " -- Allgather ronda (have=" << have
             << " send=" << send_blocks
             << " recv=" << recv_blocks
             << ")\n   Enviando a " << to 
             << ", Recibiendo de " << from << "\n";

        double* sendbuf = nullptr;
        double* recvbuf = nullptr;
        MPI_Alloc_mem(sizeof(double) * block * send_blocks, MPI_INFO_NULL, &sendbuf);
        MPI_Alloc_mem(sizeof(double) * block * recv_blocks, MPI_INFO_NULL, &recvbuf);

        cout << "   Enviando bloques: [ ";
        for (int i = 0; i < send_blocks; ++i) {
            memcpy(&sendbuf[i * block], &buf[i * block], sizeof(double) * block);
            cout << buf[i * block] << " ";
        }
        cout << "]\n";

        MPI_Request reqs[2];
        MPI_Irecv(recvbuf, recv_blocks * block, MPI_DOUBLE, from, 2222 + have, comm, &reqs[0]);
        MPI_Isend(sendbuf, send_blocks * block, MPI_DOUBLE, to,   2222 + have, comm, &reqs[1]);
        MPI_Waitall(2, reqs, MPI_STATUSES_IGNORE);

        cout << "   Recibidos: [ ";
        for (int i = 0; i < recv_blocks; ++i)
            cout << recvbuf[i * block] << " ";
        cout << "]\n";

        for (int i = 0; i < recv_blocks; ++i)
            memcpy(&buf[(have + i) * block], &recvbuf[i * block], sizeof(double) * block);

        MPI_Barrier(comm);
        cout << "   Estado buf: [ ";
        for (int i = 0; i < min(5, p); ++i)
            cout << buf[i * block] << " ";
        cout << (p > 5 ? "... ]\n" : "]\n");

        have += recv_blocks;

        MPI_Free_mem(sendbuf);
        MPI_Free_mem(recvbuf);
    }
}

/********* ALLREDUCE COMPLETO *********/

void AllReduce_Circulant_Alg2(double* sendbuf, double* outbuf, int n, MPI_Comm comm) {
    int rank, p;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &p);

    int block = n / p;

    double* myblock = nullptr;
    MPI_Alloc_mem(sizeof(double) * block, MPI_INFO_NULL, &myblock);

    DisjointReduceScatter_Alg2(sendbuf, myblock, n, comm);

    double* gather_buf = nullptr;
    MPI_Alloc_mem(sizeof(double) * n, MPI_INFO_NULL, &gather_buf);
    memset(gather_buf, 0, sizeof(double) * n);

    memcpy(gather_buf, myblock, sizeof(double) * block);

    Allgather_Doubling(gather_buf, n, comm);

    for (int i = 0; i < p; ++i) {
        int dest = mod(rank + i, p);
        memcpy(&outbuf[dest * block], &gather_buf[i * block], sizeof(double) * block);
    }

    MPI_Free_mem(myblock);
    MPI_Free_mem(gather_buf);
}

/********* MAIN CON CSV *********/

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);

    int rank, p;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &p);

    vector<int> sizes = {100000, 200000, 400000};

    ofstream csv;
    if (rank == 0) {
        csv.open("resultados_allreduce_circulant.csv");
        csv << "n,procesos,tiempo_ms\n";
    }

    for (int n_orig : sizes) {

        int n = ((n_orig + p - 1) / p) * p;
        int block = n / p;

        double* sendbuf = nullptr;
        double* outbuf  = nullptr;

        MPI_Alloc_mem(sizeof(double) * n, MPI_INFO_NULL, &sendbuf);
        MPI_Alloc_mem(sizeof(double) * n, MPI_INFO_NULL, &outbuf);

        for (int i = 0; i < n; ++i)
            sendbuf[i] = rank + 1;

        MPI_Barrier(MPI_COMM_WORLD);
        double t0 = MPI_Wtime();

        AllReduce_Circulant_Alg2(sendbuf, outbuf, n, MPI_COMM_WORLD);

        MPI_Barrier(MPI_COMM_WORLD);
        double t1 = MPI_Wtime();
        double elapsed = (t1 - t0) * 1000.0;

        if (rank == 0) {
          cout << "\n=== Resultado final (n=" << n_orig << ") ===\n[ ";
          for (int i = 0; i < std::min(20, n); ++i) {
              cout << outbuf[i] << " ";
          }
          if (n > 20)
              cout << "... ]\n";
          else
              cout << "]\n";

          csv << n_orig << "," << p << "," << elapsed << "\n";
        }


        MPI_Free_mem(sendbuf);
        MPI_Free_mem(outbuf);
    }

    if (rank == 0) csv.close();

    MPI_Finalize();
    return 0;
}
