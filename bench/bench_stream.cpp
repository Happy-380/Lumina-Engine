#include <immintrin.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <chrono>
#include <thread>
#include <vector>

static double now_s(){ using c=std::chrono::steady_clock; return std::chrono::duration<double>(c::now().time_since_epoch()).count(); }

int main(int argc, char** argv) {
    const size_t bytes = argc > 1 ? (size_t)atoll(argv[1]) : (size_t)512 * 1024 * 1024;
    const int nthr = argc > 2 ? atoi(argv[2]) : 6;
    const int iters = argc > 3 ? atoi(argv[3]) : 5;
    char * buf = (char*)_aligned_malloc(bytes, 64);
    memset(buf, 1, bytes);
    auto run = [&](double & dt) {
        std::vector<std::thread> th;
        std::vector<float> res(nthr, 0);
        double t0 = now_s();
        for (int t = 0; t < nthr; ++t) {
            th.emplace_back([&, t]() {
                const size_t chunk = bytes / nthr;
                const char * p = buf + t * chunk;
                __m256i a0 = _mm256_setzero_si256(), a1 = a0, a2 = a0, a3 = a0;
                size_t cnt = chunk / 32;
                const __m256i * v = (const __m256i*)p;
                for (size_t i = 0; i + 3 < cnt; i += 4) {
                    a0 = _mm256_xor_si256(a0, _mm256_load_si256(v + i));
                    a1 = _mm256_xor_si256(a1, _mm256_load_si256(v + i + 1));
                    a2 = _mm256_xor_si256(a2, _mm256_load_si256(v + i + 2));
                    a3 = _mm256_xor_si256(a3, _mm256_load_si256(v + i + 3));
                }
                __m256i a = _mm256_xor_si256(_mm256_xor_si256(a0, a1), _mm256_xor_si256(a2, a3));
                res[t] = (float)_mm256_extract_epi32(a, 0);
            });
        }
        for (auto & x : th) x.join();
        dt = now_s() - t0;
        return res[0];
    };
    for (int it = 0; it < iters; ++it) {
        double dt; float r = run(dt);
        printf("threads=%d  %.1f MB  %.3f s  %.2f GB/s  (%f)\n", nthr, bytes/1e6, dt, bytes/dt/1e9, r);
    }
    _aligned_free(buf);
    return 0;
}
