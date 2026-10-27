#include "hlsh.hpp"
#include "hlsh_c_api.h"
#include <cstring>

extern "C" {

void c_rand_hadamard_c(
    const double* A, int m, int n,
    MPI_Fint fcomm,
    uint64_t seedLocal,
    double* out, double* timing)
{
    MPI_Comm comm = MPI_Comm_f2c(fcomm);
    auto result = c_rand_hadamard(A, m, n, comm, seedLocal, timing);
    int rank;
    MPI_Comm_rank(comm, &rank);
    if (rank == 0 && out && !result.empty())
        std::memcpy(out, result.data(), result.size() * sizeof(double));
}

void c_hrht_c(
    const double* A, int m, int n, int l,
    MPI_Fint fcomm,
    uint64_t seedLocal, uint64_t seedGlobal, int s,
    double* out, double* timing)
{
    MPI_Comm comm = MPI_Comm_f2c(fcomm);
    auto result = c_hrht(A, m, n, l, comm, seedLocal, seedGlobal, s, timing);
    int rank;
    MPI_Comm_rank(comm, &rank);
    if (rank == 0 && out && !result.empty())
        std::memcpy(out, result.data(), result.size() * sizeof(double));
}

void c_rand_kac_c(
    const double* A, int m, int n,
    MPI_Fint fcomm,
    int nRounds, uint64_t seedLocal,
    double* out, double* timing)
{
    MPI_Comm comm = MPI_Comm_f2c(fcomm);
    auto result = c_rand_kac(A, m, n, comm, nRounds, seedLocal, timing);
    int rank;
    MPI_Comm_rank(comm, &rank);
    if (rank == 0 && out && !result.empty())
        std::memcpy(out, result.data(), result.size() * sizeof(double));
}

void rkw_1d_c(
    const double* A, int m, int n, int l,
    MPI_Fint fcomm,
    int nRounds, uint64_t seedLocal, uint64_t seedGlobal, int s,
    double* out, double* timing)
{
    MPI_Comm comm = MPI_Comm_f2c(fcomm);
    auto result = rkw_1d(A, m, n, l, comm, nRounds, seedLocal, seedGlobal, s, timing);
    int rank;
    MPI_Comm_rank(comm, &rank);
    if (rank == 0 && out && !result.empty())
        std::memcpy(out, result.data(), result.size() * sizeof(double));
}

void bd_hrht_c(
    const double* A, int m, int n, int l,
    MPI_Fint fcomm,
    uint64_t seedLocal, uint64_t seedGlobal, int s,
    double* out, double* timing)
{
    MPI_Comm comm = MPI_Comm_f2c(fcomm);
    auto result = bd_hrht(A, m, n, l, comm, seedLocal, seedGlobal, s, timing);
    int rank;
    MPI_Comm_rank(comm, &rank);
    if (rank == 0 && out && !result.empty())
        std::memcpy(out, result.data(), result.size() * sizeof(double));
}

}  // extern "C"
