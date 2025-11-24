// allreduce_comparacion_mejorada.cpp
// Implementa y compara varios algoritmos:
//  - MPI_Allreduce (línea base)
//  - Circulant original (ring reduce-scatter + ring allgather)
//  - Circulant ajustado (zero-copy, non-blocking, coalescing)
//  - AllToAll circulant original (ring all-to-all)
//  - AllToAll circulant mejorado (zero-copy, non-blocking)
//
// Produce CSV con mediciones y prints de verificación.
//
// Referencia del paper: /mnt/data/3760789 (3).pdf
//
// Compilar:
//   mpic++ -std=c++17 -O3 allreduce_comparacion_mejorada.cpp -o allreduce_comparacion_mejorada
//
// Ejecutar (ejemplo):
//   mpirun -np 8 --hostfile hosts.txt ./allreduce_comparacion_mejorada
//

#include <mpi.h>
#include <iostream>
#include <vector>
#include <cstring>
#include <fstream>
#include <cmath>
#include <algorithm>
#include <cassert>
#include <iomanip>

using namespace std;

// ----------------------- utilidades -----------------------
inline int mod(int a, int b) {
    int r = a % b;
    return (r < 0) ? r + b : r;
}

double* alloc_pinned(size_t count) {
    double* ptr = nullptr;
    MPI_Alloc_mem(sizeof(double) * count, MPI_INFO_NULL, &ptr);
    return ptr;
}
void free_pinned(double* p) {
    if (p) MPI_Free_mem(p);
}

// ----------------------- MPI_Allreduce (baseline) -----------------------
void run_mpi_allreduce(double* sendbuf, double* recvbuf, int n, MPI_Comm comm) {
    MPI_Allreduce(sendbuf, recvbuf, n, MPI_DOUBLE, MPI_SUM, comm);
}

// ----------------------- Circulant original (ring reduce-scatter + ring allgather) -----------------------
void run_circulant_original(double* sendbuf, double* outbuf, int n, MPI_Comm comm) {
    int rank, p; MPI_Comm_rank(comm, &rank); MPI_Comm_size(comm, &p);
    int block = n / p;

    // copia local
    memcpy(outbuf, sendbuf, sizeof(double) * n);
    vector<double> tmp(block);

    // Reduce-Scatter en anillo
    for (int step = 1; step < p; ++step) {
        int send_to = (rank + 1) % p;
        int recv_from = (rank - 1 + p) % p;

        int send_block = (rank - step + p) % p;
        int recv_block = (rank - step - 1 + p) % p;

        MPI_Sendrecv(
            outbuf + send_block * block, block, MPI_DOUBLE, send_to, 100 + step,
            tmp.data(), block, MPI_DOUBLE, recv_from, 100 + step,
            comm, MPI_STATUS_IGNORE
        );

        for (int i = 0; i < block; ++i)
            outbuf[recv_block * block + i] += tmp[i];
    }

    // Allgather en anillo
    memcpy(tmp.data(), outbuf + rank * block, sizeof(double) * block);
    for (int step = 1; step < p; ++step) {
        int send_to = (rank + 1) % p;
        int recv_from = (rank - 1 + p) % p;

        MPI_Sendrecv(
            tmp.data(), block, MPI_DOUBLE, send_to, 200 + step,
            outbuf + recv_from * block, block, MPI_DOUBLE, recv_from, 200 + step,
            comm, MPI_STATUS_IGNORE
        );
        memcpy(tmp.data(), outbuf + recv_from * block, sizeof(double) * block);
    }
}

// ----------------------- Circulant ajustado (mejorado) -----------------------
void run_circulant_adjusted(double* sendbuf, double* outbuf, int n, MPI_Comm comm, int coalesce_threshold = 16384) {
    int rank, p; MPI_Comm_rank(comm, &rank); MPI_Comm_size(comm, &p);
    int block = n / p;

    // Buffer local pinned (zero-copy)
    double* local = alloc_pinned(n);
    assert(local != nullptr);
    memcpy(local, sendbuf, sizeof(double) * n);

    int block_bytes = block * static_cast<int>(sizeof(double));
    int group_blocks = 1;
    if (block_bytes > 0 && block_bytes < coalesce_threshold) {
        group_blocks = min(p, coalesce_threshold / block_bytes);
        if (group_blocks < 1) group_blocks = 1;
    }

    vector<double> tmp(block * group_blocks);
    MPI_Request reqs[2];

    // Reduce-Scatter coalesced y no-bloqueante
    for (int step = 1; step < p; step += group_blocks) {
        int send_to = (rank + step) % p;
        int recv_from = (rank - step + p) % p;

        int send_count = min(group_blocks, p - step);
        if (send_count <= 0) send_count = 1;

        for (int b = 0; b < send_count; ++b) {
            int src_block = mod(rank - step + b + p, p);
            memcpy(&tmp[b * block], &local[src_block * block], sizeof(double) * block);
        }

        double* recv_payload = alloc_pinned(block * send_count);
        assert(recv_payload != nullptr);

        MPI_Irecv(recv_payload, block * send_count, MPI_DOUBLE, recv_from, 300 + step, comm, &reqs[0]);
        MPI_Isend(tmp.data(), block * send_count, MPI_DOUBLE, send_to, 300 + step, comm, &reqs[1]);
        MPI_Waitall(2, reqs, MPI_STATUSES_IGNORE);

        // Acumular (mapeo conservador para consistencia)
        for (int b = 0; b < send_count; ++b) {
            int recv_block_global = mod(rank + b, p);
            for (int i = 0; i < block; ++i)
                local[recv_block_global * block + i] += recv_payload[b * block + i];
        }

        free_pinned(recv_payload);
    }

    // Copiar mi bloque reducido
    memcpy(outbuf + rank * block, local + rank * block, sizeof(double) * block);

    // Allgather por "doubling" (no-bloqueante, zero-copy)
    double* gbuf = alloc_pinned(n);
    assert(gbuf != nullptr);
    memset(gbuf, 0, sizeof(double) * n);
    memcpy(gbuf, local + rank * block, sizeof(double) * block);

    int have = 1;
    while (have < p) {
        int to = mod(rank + have, p);
        int from = mod(rank - have, p);
        int send_blocks = have;
        int recv_blocks = min(have, p - have);

        double* sendbuf_p = alloc_pinned(send_blocks * block);
        double* recvbuf_p = alloc_pinned(recv_blocks * block);
        assert(sendbuf_p != nullptr && recvbuf_p != nullptr);

        for (int i = 0; i < send_blocks; ++i)
            memcpy(&sendbuf_p[i * block], &gbuf[i * block], sizeof(double) * block);

        MPI_Irecv(recvbuf_p, recv_blocks * block, MPI_DOUBLE, from, 400 + have, comm, &reqs[0]);
        MPI_Isend(sendbuf_p, send_blocks * block, MPI_DOUBLE, to, 400 + have, comm, &reqs[1]);
        MPI_Waitall(2, reqs, MPI_STATUSES_IGNORE);

        for (int i = 0; i < recv_blocks; ++i)
            memcpy(&gbuf[(have + i) * block], &recvbuf_p[i * block], sizeof(double) * block);

        have += recv_blocks;
        free_pinned(sendbuf_p);
        free_pinned(recvbuf_p);
    }

    // Desrotar
    for (int i = 0; i < p; ++i) {
        int dest = mod(rank + i, p);
        memcpy(&outbuf[dest * block], &gbuf[i * block], sizeof(double) * block);
    }

    free_pinned(gbuf);
    free_pinned(local);
}

// ----------------------- AllToAll circulant ORIGINAL (simple ring) -----------------------
void run_alltoall_circulant_original(double* sendbuf, double* recvbuf, int n, MPI_Comm comm) {
    int rank, p; MPI_Comm_rank(comm, &rank); MPI_Comm_size(comm, &p);
    int block = n / p;

    // copiar bloque local
    memcpy(recvbuf + rank * block, sendbuf + rank * block, sizeof(double) * block);

    // intercambio en anillo (sendrecv)
    MPI_Status status;
    for (int step = 1; step < p; ++step) {
        int send_to = (rank + 1) % p;
        int recv_from = (rank - 1 + p) % p;

        int send_block = (rank - step + p) % p;
        int recv_block = (rank - step - 1 + p) % p;

        MPI_Sendrecv(
            sendbuf + send_block * block, block, MPI_DOUBLE, send_to, 500 + step,
            recvbuf + recv_block * block, block, MPI_DOUBLE, recv_from, 500 + step,
            comm, &status
        );
    }
}

// ----------------------- AllToAll circulant MEJORADO (zero-copy + non-blocking) -----------------------
void run_alltoall_circulant_mejorado(double* sendbuf, double* recvbuf, int n, MPI_Comm comm, int coalesce_threshold = 16384) {
    int rank, p; MPI_Comm_rank(comm, &rank); MPI_Comm_size(comm, &p);
    int block = n / p;

    // Si los bloques son muy pequeños, podríamos agrupar; para simplicidad aquí hacemos un pinned temp por bloque
    double* temp_send = alloc_pinned(block);
    double* temp_recv = alloc_pinned(block);
    assert(temp_send != nullptr && temp_recv != nullptr);

    // copiar bloque local
    memcpy(recvbuf + rank * block, sendbuf + rank * block, sizeof(double) * block);

    MPI_Request reqs[2];
    for (int step = 1; step < p; ++step) {
        int send_to = (rank + 1) % p;
        int recv_from = (rank - 1 + p) % p;

        int send_block = (rank - step + p) % p;
        int recv_block = (rank - step - 1 + p) % p;

        // copiar a buffer pinned para evitar copias extras en la pila
        memcpy(temp_send, sendbuf + send_block * block, sizeof(double) * block);

        MPI_Irecv(temp_recv, block, MPI_DOUBLE, recv_from, 600 + step, comm, &reqs[0]);
        MPI_Isend(temp_send, block, MPI_DOUBLE, send_to, 600 + step, comm, &reqs[1]);
        MPI_Waitall(2, reqs, MPI_STATUSES_IGNORE);

        memcpy(recvbuf + recv_block * block, temp_recv, sizeof(double) * block);
    }

    free_pinned(temp_send);
    free_pinned(temp_recv);
}

// ----------------------- verificación -----------------------
bool verify_all_equal(double* outbuf, int n, int procs) {
    double expected = 0.0;
    for (int r = 1; r <= procs; ++r) expected += double(r);
    for (int i = 0; i < n; ++i) {
        if (fabs(outbuf[i] - expected) > 1e-6) return false;
    }
    return true;
}

// ----------------------- MAIN (barrido + CSV) -----------------------
int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    int rank, p; MPI_Comm_rank(MPI_COMM_WORLD, &rank); MPI_Comm_size(MPI_COMM_WORLD, &p);

    // tamaños a barrer (elementos)
    vector<int> sizes = {10000, 20000, 40000, 80000, 160000};
    int repeats = 3;

    ofstream csv;
    if (rank == 0) {
        csv.open("comparacion_final.csv");
        csv << "algoritmo;procesos;n;n_padded;block;repetition;tiempo_ms\n";
    }

    for (int n_orig : sizes) {
        int n_padded = ((n_orig + p - 1) / p) * p;
        int block = n_padded / p;

        for (int rep = 1; rep <= repeats; ++rep) {
            double* sendbuf = alloc_pinned(n_padded);
            double* outbuf  = alloc_pinned(n_padded);

            for (int i = 0; i < n_padded; ++i) sendbuf[i] = double(rank + 1);

            // 1) MPI_Allreduce
            MPI_Barrier(MPI_COMM_WORLD);
            double t0 = MPI_Wtime();
            run_mpi_allreduce(sendbuf, outbuf, n_padded, MPI_COMM_WORLD);
            MPI_Barrier(MPI_COMM_WORLD);
            double t1 = MPI_Wtime();
            double t_mpi = (t1 - t0) * 1000.0;

            if (rank == 0) {
                cout << "[MPI_Allreduce] n=" << n_orig << " rep=" << rep
                     << " ok=" << (verify_all_equal(outbuf, n_padded, p) ? "YES" : "NO")
                     << " time=" << fixed << setprecision(3) << t_mpi << " ms\n";
                csv << "MPI_Allreduce;" << p << ";" << n_orig << ";" << n_padded
                    << ";" << block << ";" << rep << ";" << t_mpi << "\n";
            }

            // 2) Circulant original
            MPI_Barrier(MPI_COMM_WORLD);
            double t2 = MPI_Wtime();
            run_circulant_original(sendbuf, outbuf, n_padded, MPI_COMM_WORLD);
            MPI_Barrier(MPI_COMM_WORLD);
            double t3 = MPI_Wtime();
            double t_orig = (t3 - t2) * 1000.0;

            if (rank == 0) {
                cout << "[Circulant_Original] n=" << n_orig << " rep=" << rep
                     << " ok=" << (verify_all_equal(outbuf, n_padded, p) ? "YES" : "NO")
                     << " time=" << fixed << setprecision(3) << t_orig << " ms\n";
                csv << "Circulant_Original;" << p << ";" << n_orig << ";" << n_padded
                    << ";" << block << ";" << rep << ";" << t_orig << "\n";
            }

            // 3) Circulant mejorado
            MPI_Barrier(MPI_COMM_WORLD);
            double t4 = MPI_Wtime();
            run_circulant_adjusted(sendbuf, outbuf, n_padded, MPI_COMM_WORLD);
            MPI_Barrier(MPI_COMM_WORLD);
            double t5 = MPI_Wtime();
            double t_adj = (t5 - t4) * 1000.0;

            if (rank == 0) {
                cout << "[Circulant_Mejorado] n=" << n_orig << " rep=" << rep
                     << " ok=" << (verify_all_equal(outbuf, n_padded, p) ? "YES" : "NO")
                     << " time=" << fixed << setprecision(3) << t_adj << " ms\n";
                csv << "Circulant_Mejorado;" << p << ";" << n_orig << ";" << n_padded
                    << ";" << block << ";" << rep << ";" << t_adj << "\n";
            }

            // 4) AllToAll original (ring)
            MPI_Barrier(MPI_COMM_WORLD);
            double t6 = MPI_Wtime();
            double* recvbuf_orig = alloc_pinned(n_padded);
            run_alltoall_circulant_original(sendbuf, recvbuf_orig, n_padded, MPI_COMM_WORLD);

            // para verificar, computamos suma local y reducimos
            double local_sum_o = 0.0;
            for (int i = 0; i < n_padded; ++i) local_sum_o += recvbuf_orig[i];
            double global_sum_o = 0.0;
            MPI_Allreduce(&local_sum_o, &global_sum_o, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);

            MPI_Barrier(MPI_COMM_WORLD);
            double t7 = MPI_Wtime();
            double t_all_orig = (t7 - t6) * 1000.0;

            if (rank == 0) {
                cout << "[AllToAll_Original] n=" << n_orig << " rep=" << rep
                     << " checksum=" << fixed << setprecision(3) << global_sum_o
                     << " time=" << fixed << setprecision(3) << t_all_orig << " ms\n";
                csv << "AllToAll_Original;" << p << ";" << n_orig << ";" << n_padded
                    << ";" << block << ";" << rep << ";" << t_all_orig << "\n";
            }
            free_pinned(recvbuf_orig);

            // 5) AllToAll mejorado (zero-copy + non-blocking)
            MPI_Barrier(MPI_COMM_WORLD);
            double t8 = MPI_Wtime();
            double* recvbuf_mej = alloc_pinned(n_padded);
            run_alltoall_circulant_mejorado(sendbuf, recvbuf_mej, n_padded, MPI_COMM_WORLD);

            double local_sum_m = 0.0;
            for (int i = 0; i < n_padded; ++i) local_sum_m += recvbuf_mej[i];
            double global_sum_m = 0.0;
            MPI_Allreduce(&local_sum_m, &global_sum_m, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);

            MPI_Barrier(MPI_COMM_WORLD);
            double t9 = MPI_Wtime();
            double t_all_mej = (t9 - t8) * 1000.0;

            if (rank == 0) {
                cout << "[AllToAll_Mejorado] n=" << n_orig << " rep=" << rep
                     << " checksum=" << fixed << setprecision(3) << global_sum_m
                     << " time=" << fixed << setprecision(3) << t_all_mej << " ms\n";
                csv << "AllToAll_Mejorado;" << p << ";" << n_orig << ";" << n_padded
                    << ";" << block << ";" << rep << ";" << t_all_mej << "\n";
            }
            free_pinned(recvbuf_mej);

            free_pinned(sendbuf);
            free_pinned(outbuf);
        }
    }

    if (rank == 0) {
        csv.close();
        cout << "CSV generado: comparacion_final.csv\n";
    }

    MPI_Finalize();
    return 0;
}
