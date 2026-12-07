// Reproducer: device -> host Kokkos::deep_copy on SYCL (Intel Data Center GPU Max 1100) leaves part
// of the host buffer unwritten after large earlier copies. Mirrors what NeoN does in the cavity test
// at 300^3 (LinearSystem::matrixEquals / Vector::copyToHost):
//   * device memory: Kokkos::kokkos_malloc<DefaultExecutionSpace::memory_space> (SYCL device USM)
//   * host memory:   Kokkos::kokkos_malloc<HostSpace>, zero-filled (a new host Vector)
//   * copy:          Kokkos::deep_copy(unmanaged HostSpace view, unmanaged device view)
// Sequence per round, as in the diagnostic: rhs A, rhs B (648 MB each), matrix A, matrix B (1.5 GB
// each), rhs A, rhs B; every host buffer is checked against the known device contents, then freed.
//
// usage: copy_repro [mode] [rounds] [matrix doubles] [rhs doubles]
//   mode kokkos  Kokkos::deep_copy as NeoN (default)
//        sycl    sycl::queue::memcpy(...).wait() on Kokkos' own queue (no Kokkos DeepCopy)
//        chunk   Kokkos::deep_copy in 64 MiB pieces
//        usm     host buffers from SYCLHostUSMSpace (pinned) instead of HostSpace
//        keep    as kokkos, but the matrix host buffers stay allocated until the end of the round
//                (their address range cannot be reused by the following rhs buffers)
//        nofree  as kokkos, but no host buffer is ever freed (no address is used twice)
//        reuse   as kokkos, but one host buffer per size, allocated once and zero-filled before every copy
// chunk mode: piece size CHUNK_MB (64)
//
// usage: copy_repro seq X:MB Y:MB ...   copies (Kokkos::deep_copy into a new zero-filled HostSpace
//   buffer, checked and freed) of device buffers in this order; equal letters are the same device
//   buffer, created with the size of its first appearance, e.g. seq A:648 M:1508 A:648
#include <Kokkos_Core.hpp>
#include <algorithm>
#include <cstdio>
#include <iostream>
#include <cstdlib>
#include <cstring>
#include <string>
#include <map>
#include <vector>

using DevSpace = Kokkos::DefaultExecutionSpace::memory_space;
template<typename Space> using Unmanaged = Kokkos::View<double*, Space, Kokkos::MemoryUnmanaged>;

static std::string mode = "kokkos";
static std::vector<double*> kept;  // mode keep
static double* reused[2] = {nullptr, nullptr};  // mode reuse: rhs size, matrix size

// value of element i of buffer tag: nonzero and exact in double
KOKKOS_INLINE_FUNCTION double value(int tag, std::size_t i) { return 1.0 + double(i) + 1e9 * tag; }

double* deviceBuffer(int tag, std::size_t n)
{
    auto* p = static_cast<double*>(Kokkos::kokkos_malloc<DevSpace>("dev", n * sizeof(double)));
    Kokkos::parallel_for("fill", Kokkos::RangePolicy<>(0, n), KOKKOS_LAMBDA(std::size_t i) { p[i] = value(tag, i); });
    Kokkos::fence();
    return p;
}

double* hostAlloc(std::size_t n)
{
    if (mode == "usm") return static_cast<double*>(Kokkos::kokkos_malloc<Kokkos::SYCLHostUSMSpace>("host", n * sizeof(double)));
    return static_cast<double*>(Kokkos::kokkos_malloc<Kokkos::HostSpace>("host", n * sizeof(double)));
}
void hostFree(double* p)
{
    if (mode == "usm") Kokkos::kokkos_free<Kokkos::SYCLHostUSMSpace>(p);
    else Kokkos::kokkos_free<Kokkos::HostSpace>(p);
}

// a new zero-filled host buffer with a copy of the device buffer, checked; returns the number of wrong entries
std::size_t copyAndCheck(const char* what, int tag, const double* dev, std::size_t n)
{
    double* host;
    if (mode == "reuse")
    {
        double*& r = reused[n > 100000000];
        if (!r) r = hostAlloc(n);
        host = r;
    }
    else host = hostAlloc(n);
    for (std::size_t i = 0; i < n; ++i) host[i] = 0.0;
    if (mode == "sycl")
    {
        Kokkos::DefaultExecutionSpace().sycl_queue().memcpy(host, dev, n * sizeof(double)).wait();
    }
    else if (mode == "chunk")
    {
        const char* mb = std::getenv("CHUNK_MB");
        const std::size_t chunk = (std::size_t(mb ? std::atoi(mb) : 64) << 20) / sizeof(double);
        for (std::size_t s = 0; s < n; s += chunk)
        {
            const std::size_t m = std::min(chunk, n - s);
            Kokkos::deep_copy(Unmanaged<Kokkos::HostSpace>(host + s, m), Unmanaged<DevSpace>(const_cast<double*>(dev) + s, m));
        }
    }
    else if (mode == "usm")
        Kokkos::deep_copy(Unmanaged<Kokkos::SYCLHostUSMSpace>(host, n), Unmanaged<DevSpace>(const_cast<double*>(dev), n));
    else
        Kokkos::deep_copy(Unmanaged<Kokkos::HostSpace>(host, n), Unmanaged<DevSpace>(const_cast<double*>(dev), n));
    std::size_t bad = 0, zeros = 0, first = n, last = 0, shown = 0;
    char samples[1024] = "";
    for (std::size_t i = 0; i < n; ++i)
        if (host[i] != value(tag, i))
        {
            ++bad; zeros += host[i] == 0.0;
            if (first == n) first = i;
            last = i;
            // what a wrong nonzero entry holds: element j of buffer t (value(t, j))
            if (host[i] != 0.0 && shown < 4 && (bad == 1 || bad % 9999991 == 0))
            {
                const double v = host[i];
                const int t = int(v / 1e9);
                const long long j = (long long)(v - 1e9 * t) - 1;
                std::snprintf(samples + std::strlen(samples), sizeof(samples) - std::strlen(samples),
                              " [%zu] = buffer %d element %lld (shift %lld B);", i, t, j, (j - (long long)i) * 8);
                ++shown;
            }
        }
    std::printf("  %-9s host %p, %6.0f MB: ", what, (void*)host, n * 8 / 1e6);
    if (bad) std::printf("%zu WRONG (%zu zero), entries %zu..%zu (bytes %zu..%zu);%s\n", bad, zeros, first, last, first * 8, (last + 1) * 8, samples);
    else std::printf("ok\n");
    std::fflush(stdout);
    if (mode == "keep" && n > 100000000) kept.push_back(host);  // the matrices
    else if (mode != "nofree" && mode != "reuse") hostFree(host);
    return bad;
}

int main(int argc, char** argv)
{
    Kokkos::initialize(argc, argv);
    {
        if (argc > 1) mode = argv[1];
        if (mode == "seq")
        {
            mode = "kokkos";
            std::map<char, std::pair<int, std::pair<double*, std::size_t>>> buffers;  // letter -> tag, (device, n)
            std::size_t total = 0;
            std::printf("seq");
            for (int a = 2; a < argc; ++a) std::printf(" %s", argv[a]);
            std::printf("\n");
            for (int a = 2; a < argc; ++a)
            {
                const char letter = argv[a][0];
                if (!buffers.count(letter))
                {
                    const std::size_t n = std::size_t(std::atof(argv[a] + 2) * 1e6 / 8);
                    const int tag = int(buffers.size());
                    buffers[letter] = {tag, {deviceBuffer(tag, n), n}};
                }
                auto& [tag, buf] = buffers[letter];
                char what[16];
                std::snprintf(what, sizeof(what), "%c (#%d)", letter, a - 1);
                total += copyAndCheck(what, tag, buf.first, buf.second);
            }
            std::printf("%s: %zu wrong entries in total\n", total ? "FAILED" : "PASSED", total);
            for (auto& [l, b] : buffers) Kokkos::kokkos_free<DevSpace>(b.second.first);
            Kokkos::finalize();
            return 0;
        }
        const int rounds = argc > 2 ? std::atoi(argv[2]) : 3;
        const std::size_t nMat = argc > 3 ? std::strtoull(argv[3], nullptr, 10) : 188460000;  // 300^3 scalar matrix
        const std::size_t nRhs = argc > 4 ? std::strtoull(argv[4], nullptr, 10) : 81000000;   // 300^3 Vec3 rhs
        Kokkos::print_configuration(std::cout, false);
        std::printf("mode %s, %d rounds, matrix %zu doubles (%.0f MB), rhs %zu doubles (%.0f MB)\n", mode.c_str(), rounds, nMat, nMat * 8 / 1e6, nRhs * 8 / 1e6);
        double* rhsA = deviceBuffer(0, nRhs);
        double* rhsB = deviceBuffer(1, nRhs);
        double* matA = deviceBuffer(2, nMat);
        double* matB = deviceBuffer(3, nMat);
        std::size_t total = 0;
        for (int r = 0; r < rounds; ++r)
        {
            std::printf("round %d\n", r);
            total += copyAndCheck("rhs A", 0, rhsA, nRhs);
            total += copyAndCheck("rhs B", 1, rhsB, nRhs);
            total += copyAndCheck("matrix A", 2, matA, nMat);
            total += copyAndCheck("matrix B", 3, matB, nMat);
            total += copyAndCheck("rhs A", 0, rhsA, nRhs);
            total += copyAndCheck("rhs B", 1, rhsB, nRhs);
            for (double* p : kept) hostFree(p);
            kept.clear();
        }
        std::printf("%s: %zu wrong entries in total\n", total ? "FAILED" : "PASSED", total);
        for (double* p : {rhsA, rhsB, matA, matB}) Kokkos::kokkos_free<DevSpace>(p);
    }
    Kokkos::finalize();
}
