// Standalone micro-benchmark for the AVX2 Q6_K x Q8_K dot kernel used by the
// tied lm_head (248320 x 1024 = 208 MB matrix) on Qwen3.5 / LuminaLite Q4_K_M.
#include <immintrin.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <chrono>
#include <vector>
#include <algorithm>

typedef uint16_t ggml_half;
#define QK_K 256
typedef struct { uint8_t ql[QK_K/2]; uint8_t qh[QK_K/4]; int8_t scales[QK_K/16]; ggml_half d; } block_q6_K;
typedef struct { float d; int8_t qs[QK_K]; int16_t bsums[QK_K/16]; } block_q8_K;
static_assert(sizeof(block_q6_K)==210,"size");

static inline float fp16_to_fp32(ggml_half h){ return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((int)h))); }
static inline __m128i get_scale_shuffle(int i) {
    static const uint8_t k_shuffle[128] = {
         0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1,
         2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3,
         4, 4, 4, 4, 4, 4, 4, 4, 5, 5, 5, 5, 5, 5, 5, 5,
         6, 6, 6, 6, 6, 6, 6, 6, 7, 7, 7, 7, 7, 7, 7, 7,
         8, 8, 8, 8, 8, 8, 8, 8, 9, 9, 9, 9, 9, 9, 9, 9,
        10,10,10,10,10,10,10,10, 11,11,11,11,11,11,11,11,
        12,12,12,12,12,12,12,12, 13,13,13,13,13,13,13,13,
        14,14,14,14,14,14,14,14, 15,15,15,15,15,15,15,15
    };
    return _mm_loadu_si128((const __m128i*)k_shuffle + i);
}
static inline float hsum_float_8(const __m256 x) {
    __m128 res = _mm256_extractf128_ps(x, 1);
    res = _mm_add_ps(res, _mm256_castps256_ps128(x));
    res = _mm_add_ps(res, _mm_movehl_ps(res, res));
    res = _mm_add_ss(res, _mm_movehdup_ps(res));
    return _mm_cvtss_f32(res);
}

// copy of ggml_vec_dot_q6_K_q8_K AVX2 body (nrc == 1)
static inline float dot_row(int n, const void * vx, const void * vy) {
    const block_q6_K * x = (const block_q6_K *) vx;
    const block_q8_K * y = (const block_q8_K *) vy;
    const int nb = n / QK_K;
    const __m256i m3 = _mm256_set1_epi8(3);
    const __m256i m15 = _mm256_set1_epi8(15);
    __m256 acc = _mm256_setzero_ps();
    for (int i = 0; i < nb; ++i) {
        const float d = y[i].d * fp16_to_fp32(x[i].d);
        const uint8_t * q4 = x[i].ql;
        const uint8_t * qh = x[i].qh;
        const int8_t  * q8 = y[i].qs;
        const __m256i q8sums = _mm256_loadu_si256((const __m256i*)y[i].bsums);
        const __m128i scales = _mm_loadu_si128((const __m128i*)x[i].scales);
        const __m256i scales_16 = _mm256_cvtepi8_epi16(scales);
        const __m256i q8sclsub = _mm256_slli_epi32(_mm256_madd_epi16(q8sums, scales_16), 5);
        __m256i sumi = _mm256_setzero_si256();
        int is = 0;
        for (int j = 0; j < QK_K/128; ++j) {
            const __m256i q4bits1 = _mm256_loadu_si256((const __m256i*)q4); q4 += 32;
            const __m256i q4bits2 = _mm256_loadu_si256((const __m256i*)q4); q4 += 32;
            const __m256i q4bitsH = _mm256_loadu_si256((const __m256i*)qh); qh += 32;
            const __m256i q4h_0 = _mm256_slli_epi16(_mm256_and_si256(q4bitsH, m3), 4);
            const __m256i q4h_1 = _mm256_slli_epi16(_mm256_and_si256(q4bitsH, _mm256_set1_epi8(12)), 2);
            const __m256i q4h_2 = _mm256_and_si256(q4bitsH, _mm256_set1_epi8(48));
            const __m256i q4h_3 = _mm256_srli_epi16(_mm256_and_si256(q4bitsH, _mm256_set1_epi8(-64)), 2);
            const __m256i q4_0 = _mm256_or_si256(_mm256_and_si256(q4bits1, m15), q4h_0);
            const __m256i q4_1 = _mm256_or_si256(_mm256_and_si256(q4bits2, m15), q4h_1);
            const __m256i q4_2 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(q4bits1, 4), m15), q4h_2);
            const __m256i q4_3 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(q4bits2, 4), m15), q4h_3);
            const __m256i q8_0 = _mm256_loadu_si256((const __m256i*)q8); q8 += 32;
            const __m256i q8_1 = _mm256_loadu_si256((const __m256i*)q8); q8 += 32;
            const __m256i q8_2 = _mm256_loadu_si256((const __m256i*)q8); q8 += 32;
            const __m256i q8_3 = _mm256_loadu_si256((const __m256i*)q8); q8 += 32;
            __m256i p16_0 = _mm256_maddubs_epi16(q4_0, q8_0);
            __m256i p16_1 = _mm256_maddubs_epi16(q4_1, q8_1);
            __m256i p16_2 = _mm256_maddubs_epi16(q4_2, q8_2);
            __m256i p16_3 = _mm256_maddubs_epi16(q4_3, q8_3);
            const __m128i scale_0 = _mm_shuffle_epi8(scales, get_scale_shuffle(is + 0));
            const __m128i scale_1 = _mm_shuffle_epi8(scales, get_scale_shuffle(is + 1));
            const __m128i scale_2 = _mm_shuffle_epi8(scales, get_scale_shuffle(is + 2));
            const __m128i scale_3 = _mm_shuffle_epi8(scales, get_scale_shuffle(is + 3));
            is += 4;
            p16_0 = _mm256_madd_epi16(_mm256_cvtepi8_epi16(scale_0), p16_0);
            p16_1 = _mm256_madd_epi16(_mm256_cvtepi8_epi16(scale_1), p16_1);
            p16_2 = _mm256_madd_epi16(_mm256_cvtepi8_epi16(scale_2), p16_2);
            p16_3 = _mm256_madd_epi16(_mm256_cvtepi8_epi16(scale_3), p16_3);
            sumi = _mm256_add_epi32(sumi, _mm256_add_epi32(p16_0, p16_1));
            sumi = _mm256_add_epi32(sumi, _mm256_add_epi32(p16_2, p16_3));
        }
        sumi = _mm256_sub_epi32(sumi, q8sclsub);
        acc = _mm256_fmadd_ps(_mm256_broadcast_ss(&d), _mm256_cvtepi32_ps(sumi), acc);
    }
    return hsum_float_8(acc);
}

// same kernel but prefetch the row PF rows ahead (stride = bytes per row)
static inline float dot_row_pf(int n, const char * vx, size_t stride, const void * vy, size_t nbytes, int pf_rows, bool l2) {
    const char * pf = vx + (size_t) pf_rows * stride;
    if (l2) { for (size_t off = 0; off < nbytes; off += 64) _mm_prefetch(pf + off, _MM_HINT_T1); }
    else    { for (size_t off = 0; off < nbytes; off += 64) _mm_prefetch(pf + off, _MM_HINT_T0); }
    return dot_row(n, vx, vy);
}

static double now_s(){ using c=std::chrono::steady_clock; return std::chrono::duration<double>(c::now().time_since_epoch()).count(); }

int main(int argc, char ** argv) {
    const int rows = argc > 1 ? atoi(argv[1]) : 248320;
    const int n    = 1024;
    const int nb   = n / QK_K;
    const int iters= argc > 2 ? atoi(argv[2]) : 5;
    const size_t nbytes = (size_t) rows * nb * sizeof(block_q6_K);
    printf("matrix %d x %d Q6_K = %.1f MB, iters %d\n", rows, n, nbytes/1e6, iters);
    char * W = (char*) _aligned_malloc(nbytes, 64);
    memset(W, 0x11, nbytes);
    for (size_t i = 0; i < nbytes/210; ++i) {
        block_q6_K * b = (block_q6_K*)(W + i*210);
        b->d = 0x3c00;
        for (int j = 0; j < 16; ++j) b->scales[j] = 1;
    }
    block_q8_K * y = (block_q8_K*) _aligned_malloc(nb*sizeof(block_q8_K), 64);
    memset(y, 0, nb*sizeof(block_q8_K));
    for (int i = 0; i < nb; ++i) { y[i].d = 0.01f; for (int j=0;j<QK_K;j++) y[i].qs[j] = 1; }
    const size_t stride = (size_t) nb * sizeof(block_q6_K);
    std::vector<float> out(rows);
    volatile float sink = 0;

    float ref0 = dot_row(n, W, y);
    float ref1 = dot_row_pf(n, W, stride, y, stride, 2, false);
    if (ref0 != ref1) printf("MISMATCH ref %.6f vs %.6f\n", ref0, ref1);

    auto stream_read = [&]() {
        __m256i a0=_mm256_setzero_si256(), a1=a0, a2=a0, a3=a0;
        const __m256i * p = (const __m256i*) W;
        size_t cnt = nbytes / 32;
        for (size_t i = 0; i < cnt; i += 4) {
            a0 = _mm256_xor_si256(a0, _mm256_load_si256(p + i));
            a1 = _mm256_xor_si256(a1, _mm256_load_si256(p + i + 1));
            a2 = _mm256_xor_si256(a2, _mm256_load_si256(p + i + 2));
            a3 = _mm256_xor_si256(a3, _mm256_load_si256(p + i + 3));
        }
        __m256i a = _mm256_xor_si256(_mm256_xor_si256(a0,a1), _mm256_xor_si256(a2,a3));
        return (float) _mm256_extract_epi32(a, 0);
    };

    auto bench = [&](const char* name, auto loopfn) {
        std::vector<double> ts;
        for (int it = 0; it < iters; ++it) {
            double t0 = now_s();
            loopfn();
            ts.push_back(now_s()-t0);
            sink += out[rows-1];
        }
        std::sort(ts.begin(), ts.end());
        double med = ts[ts.size()/2];
        double gbs = nbytes / med / 1e9;
        printf("  %-26s %7.3f s   %6.2f GB/s  (best %6.2f)\n", name, med, gbs, nbytes/ts[0]/1e9);
    };

    double dt = now_s(); sink += stream_read(); dt = now_s()-dt;
    printf("  %-26s %7.3f s   %6.2f GB/s\n", "stream-read (limit)", dt, nbytes/dt/1e9);

    bench("baseline per-row", [&]() {
        for (int r = 0; r < rows; ++r) out[r] = dot_row(n, W + (size_t)r*stride, y);
    });
    for (int pfd : {2, 4, 6, 8, 10, 12, 16, 24}) {
        char name[64]; snprintf(name, sizeof(name), "pf row+%d L1", pfd);
        bench(name, [&, pfd]() {
            for (int r = 0; r < rows; ++r) out[r] = dot_row_pf(n, W + (size_t)r*stride, stride, y, stride, pfd, false);
        });
    }
    for (int pfd : {4, 8, 12, 16}) {
        char name[64]; snprintf(name, sizeof(name), "pf row+%d L2", pfd);
        bench(name, [&, pfd]() {
            for (int r = 0; r < rows; ++r) out[r] = dot_row_pf(n, W + (size_t)r*stride, stride, y, stride, pfd, true);
        });
    }
    printf("sink %f\n", (double)(float)sink);
    _aligned_free(W); _aligned_free(y);
    return 0;
}
