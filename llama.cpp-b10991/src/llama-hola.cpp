// HOLA exact-memory side path for LuminaLite1 (additive; never used by qwen35).
#include "llama-hola.h"

#include "ggml.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <mutex>

struct HolaSeq {
    bool     init = false;
    uint64_t pos  = 0;
    int      buf_len = 0;
    std::vector<float> ck, cv, cs; // committed top-W: [H][W][D], score [H][W]
    std::vector<float> bk, bv, bs; // current chunk buffer: [H][C][D], score [H][C]
};

struct HolaLayer {
    std::vector<HolaSeq> seqs;
};

struct llama_hola_op_userdata {
    llama_hola_runtime * rt = nullptr;
    int layer = -1;
};

struct llama_hola_runtime {
    llama_hola_config cfg;
    int n_seq_max = 1;
    int n_heads = 16;
    int head_dim = 128;
    int n_layers_all = 24;
    std::vector<HolaLayer> layers;
    std::vector<llama_hola_op_userdata> uds;
    llama_hola_stats stats;
    std::mutex mtx;
};

static constexpr float HOLA_NEG = -std::numeric_limits<float>::max();
static constexpr float HOLA_EPS_NORM = 1e-6f;

std::vector<int> llama_hola_layer_ids() {
    return {0,1,2,4,5,6,8,9,10,12,13,14,16,17,18,20,21,22};
}

llama_hola_runtime * llama_hola_runtime_new(const llama_hola_config & cfg, int n_seq_max) {
    auto * rt = new llama_hola_runtime();
    rt->cfg = cfg;
    rt->n_seq_max = std::max(1, n_seq_max);
    // The 0.8B target is fixed by the task: 24 trunk layers, GDN pattern 3+1.
    // Actual head/dim values are verified lazily against the custom-op tensors.
    rt->n_layers_all = 24;
    rt->layers.resize(rt->n_layers_all);
    rt->uds.resize(rt->n_layers_all);
    for (int i = 0; i < rt->n_layers_all; ++i) {
        rt->uds[i].rt = rt;
        rt->uds[i].layer = i;
    }
    if (rt->cfg.window < 1 || rt->cfg.window > 4096) rt->cfg.window = 64;
    if (rt->cfg.chunk < 1 || rt->cfg.chunk > 8192) rt->cfg.chunk = 256;
    if (rt->cfg.chunk < rt->cfg.window) rt->cfg.chunk = rt->cfg.window;
    if (!(rt->cfg.tau > 0.0f)) rt->cfg.tau = 1.0f;
    return rt;
}

void llama_hola_runtime_free(llama_hola_runtime * rt) {
    delete rt;
}

const llama_hola_config & llama_hola_runtime_config(const llama_hola_runtime * rt) {
    return rt->cfg;
}

void * llama_hola_layer_userdata(llama_hola_runtime * rt, int layer) {
    if (layer < 0 || layer >= (int) rt->uds.size()) return nullptr;
    return &rt->uds[layer];
}

int llama_hola_n_gdn_layers(const llama_hola_runtime *) {
    return (int) llama_hola_layer_ids().size();
}

float llama_hola_gamma_from_norm(int head_dim, float norm, float eps) {
    // gamma_i = sqrt(d) / max(||x_i||, eps), target ||x_tilde|| ~= sqrt(d)
    return std::sqrt((float) head_dim) / std::max(norm, eps);
}

llama_hola_stats llama_hola_runtime_stats(const llama_hola_runtime * rt, int layer) {
    (void) layer;
    return rt->stats;
}

static void hola_seq_reset(HolaSeq & s, int H, int W, int C, int D, uint64_t pos) {
    s.ck.assign((size_t) H * W * D, 0.0f);
    s.cv.assign((size_t) H * W * D, 0.0f);
    s.cs.assign((size_t) H * W, HOLA_NEG);
    s.bk.assign((size_t) H * C * D, 0.0f);
    s.bv.assign((size_t) H * C * D, 0.0f);
    s.bs.assign((size_t) H * C, HOLA_NEG);
    s.buf_len = 0;
    s.pos = pos;
    s.init = true;
}

void llama_hola_runtime_reset(llama_hola_runtime * rt, int layer, int seq) {
    std::lock_guard<std::mutex> lk(rt->mtx);
    rt->stats.resets++;
    if (layer < 0 || layer >= (int) rt->layers.size()) return;
    auto & sq = rt->layers[layer].seqs;
    if (seq >= 0 && seq < (int) sq.size()) sq[seq].init = false;
}

static inline const float * hola_fptr(const ggml_tensor * t, int i0, int i1, int i2, int i3) {
    return (const float *)((const char *) t->data + i0*t->nb[0] + i1*t->nb[1] + i2*t->nb[2] + i3*t->nb[3]);
}

static inline float * hola_mptr(ggml_tensor * t, int i0, int i1, int i2, int i3) {
    return (float *)((char *) t->data + i0*t->nb[0] + i1*t->nb[1] + i2*t->nb[2] + i3*t->nb[3]);
}

static void hola_commit(HolaSeq & s, int H, int W, int C, int D) {
    struct Cand { float score; int kind; int slot; };
    std::vector<Cand> cands;
    cands.reserve(W + C);
    std::vector<float> nk((size_t) H * W * D), nv((size_t) H * W * D), ns((size_t) H * W, HOLA_NEG);
    for (int h = 0; h < H; ++h) {
        cands.clear();
        for (int r = 0; r < W; ++r) {
            float sc = s.cs[(size_t) h * W + r];
            if (sc > HOLA_NEG / 2) cands.push_back({sc, 0, r});
        }
        for (int j = 0; j < C; ++j) {
            float sc = s.bs[(size_t) h * C + j];
            if (sc > HOLA_NEG / 2) cands.push_back({sc, 1, j});
        }
        std::stable_sort(cands.begin(), cands.end(), [](const Cand & a, const Cand & b) {
            if (a.score != b.score) return a.score > b.score;
            if (a.kind != b.kind) return a.kind < b.kind;
            return a.slot < b.slot;
        });
        const int keep = std::min<int>(W, (int) cands.size());
        for (int r = 0; r < keep; ++r) {
            const Cand & c = cands[r];
            const float * src_k = c.kind == 0 ? &s.ck[((size_t) h * W + c.slot) * D] : &s.bk[((size_t) h * C + c.slot) * D];
            const float * src_v = c.kind == 0 ? &s.cv[((size_t) h * W + c.slot) * D] : &s.bv[((size_t) h * C + c.slot) * D];
            std::memcpy(&nk[((size_t) h * W + r) * D], src_k, sizeof(float) * D);
            std::memcpy(&nv[((size_t) h * W + r) * D], src_v, sizeof(float) * D);
            ns[(size_t) h * W + r] = c.score;
        }
        // clear remaining destination slots (first commit has fewer than W valid)
        for (int r = keep; r < W; ++r) {
            std::memset(&nk[((size_t) h * W + r) * D], 0, sizeof(float) * D);
            std::memset(&nv[((size_t) h * W + r) * D], 0, sizeof(float) * D);
        }
    }
    s.ck.swap(nk); s.cv.swap(nv); s.cs.swap(ns);
    std::fill(s.bk.begin(), s.bk.end(), 0.0f);
    std::fill(s.bv.begin(), s.bv.end(), 0.0f);
    std::fill(s.bs.begin(), s.bs.end(), HOLA_NEG);
    s.buf_len = 0;
}

void llama_hola_op(ggml_tensor * dst, int ith, int nth, void * userdata) {
    (void) nth;
    if (ith != 0) return;
    auto * ud = (llama_hola_op_userdata *) userdata;
    if (!ud || !ud->rt) return;
    llama_hola_runtime & rt = *ud->rt;
    std::lock_guard<std::mutex> lk(rt.mtx);

    ggml_tensor * q = dst->src[0];
    ggml_tensor * k = dst->src[1];
    ggml_tensor * v = dst->src[2];
    ggml_tensor * g = dst->src[3];
    ggml_tensor * be = dst->src[4];
    ggml_tensor * probe = dst->src[5];
    ggml_tensor * sbr = dst->src[6];
    ggml_tensor * pos_t = dst->src[7];
    if (!q || !k || !v || !g || !be || !probe || !sbr || !pos_t) return;

    const int D = (int) v->ne[0];
    const int H = (int) v->ne[1];
    const int T = (int) v->ne[2];
    const int B = (int) v->ne[3];
    const int W = rt.cfg.window;
    const int C = rt.cfg.chunk;
    const int layer = ud->layer;
    if (D <= 0 || H <= 0 || T <= 0 || B <= 0) return;
    if ((int) q->ne[0] != D || (int) k->ne[0] != D || (int) q->ne[1] != H || (int) k->ne[1] != H) {
        std::fprintf(stderr, "HOLA: unsupported q/k/v shapes in layer %d\n", layer);
        return;
    }
    if ((int) sbr->ne[0] != D || (int) sbr->ne[1] != D || (int) sbr->ne[2] != H) {
        std::fprintf(stderr, "HOLA: unexpected recurrent state shape in layer %d\n", layer);
        return;
    }
    rt.n_heads = H;
    rt.head_dim = D;
    if (layer < 0 || layer >= (int) rt.layers.size()) return;

    auto & layer_state = rt.layers[layer];
    const int32_t * pos = (const int32_t *) pos_t->data;

    // scratch per query head
    std::vector<float> qn(D), kn(D), logits((size_t) W + C);
    const double sqrtD = std::sqrt((double) D);
    const float inv_sqrtD = (float) (1.0 / sqrtD);
    float gate_logit = rt.cfg.inference_gate_logit;
    if (const char * e = std::getenv("LLAMA_HOLA_GATE")) gate_logit = std::strtof(e, nullptr);
    const float swa_gate = std::getenv("LLAMA_HOLA_ZERO") ? 0.0f : 1.0f / (1.0f + std::exp(-gate_logit));

    for (int b = 0; b < B; ++b) {
        if (b >= (int) layer_state.seqs.size()) layer_state.seqs.resize(b + 1);
        HolaSeq & s = layer_state.seqs[b];
        const uint64_t p0 = (uint64_t) (uint32_t) pos[T * b];
        if (!s.init || s.pos != p0) {
            hola_seq_reset(s, H, W, C, D, p0);
            rt.stats.resets++;
        }
        for (int t = 0; t < T; ++t) {
            const uint64_t pt = (uint64_t) (uint32_t) pos[t + T * b];
            if (pt != s.pos) {
                // New/reused sequence or a context rollback: restart the bounded cache
                // at this absolute position. Normal prefill chunks/decode continue.
                hola_seq_reset(s, H, W, C, D, pt);
                rt.stats.resets++;
            }
            for (int h = 0; h < H; ++h) {
                float nq = 0.0f, nk = 0.0f;
                for (int d = 0; d < D; ++d) {
                    float qv = *hola_fptr(q, d, h, t, b);
                    float kv = *hola_fptr(k, d, h, t, b);
                    qn[d] = qv; kn[d] = kv;
                    nq += qv * qv; nk += kv * kv;
                }
                // Closed-form RMSNorm-gamma initialisation. The GDN kernel already
                // L2-normalises q/k; drawing the scale from the actual norm keeps
                // ||q_tilde|| ~= ||k_tilde|| ~= sqrt(d) without starting from gamma=1.
                const float gq = llama_hola_gamma_from_norm(D, std::sqrt(nq), HOLA_EPS_NORM);
                const float gk = llama_hola_gamma_from_norm(D, std::sqrt(nk), HOLA_EPS_NORM);
                for (int d = 0; d < D; ++d) { qn[d] *= gq; kn[d] *= gk; }

                float alpha = std::exp(*hola_fptr(g, 0, h, t, b));
                float beta = *hola_fptr(be, 0, h, t, b);
                float e2 = 0.0f;
                for (int dv = 0; dv < D; ++dv) {
                    float rprev = 0.0f;
                    if (t == 0) {
                        // k_t^T S_{t-1}; S_before is the pre-update recurrent state.
                        const float * sr = hola_fptr(sbr, dv, 0, h, b);
                        const size_t stride_k = sbr->nb[1] / sizeof(float);
                        for (int dk = 0; dk < D; ++dk) rprev += kn[dk] * sr[dk * stride_k];
                    } else {
                        // probe output r_after[t-1] = k_t^T S_{t-1} (shifted-query probe).
                        rprev = *hola_fptr(probe, dv, h, t - 1, b);
                    }
                    const float vt = *hola_fptr(v, dv, h, t, b);
                    const float e = vt - alpha * rprev;
                    e2 += e * e;
                }
                const float score = beta * std::sqrt(e2);

                // ---- read: committed top-W + causal current buffer + self + zero-value sink
                int nlog = 0;
                float m = 0.0f; // sink logit b_sink = 0
                for (int r = 0; r < W; ++r) {
                    const float sc = s.cs[(size_t) h * W + r];
                    if (sc <= HOLA_NEG / 2) continue;
                    const float * kr = &s.ck[((size_t) h * W + r) * D];
                    float dot = 0.0f;
                    for (int d = 0; d < D; ++d) dot += qn[d] * kr[d];
                    const float lg = rt.cfg.tau * dot * inv_sqrtD;
                    logits[nlog++] = lg;
                    if (lg > m) m = lg;
                }
                for (int j = 0; j < s.buf_len; ++j) {
                    const float * kr = &s.bk[((size_t) h * C + j) * D];
                    float dot = 0.0f;
                    for (int d = 0; d < D; ++d) dot += qn[d] * kr[d];
                    const float lg = rt.cfg.tau * dot * inv_sqrtD;
                    logits[nlog++] = lg;
                    if (lg > m) m = lg;
                }
                {
                    float dot = 0.0f;
                    for (int d = 0; d < D; ++d) dot += qn[d] * kn[d];
                    const float lg = rt.cfg.tau * dot * inv_sqrtD;
                    logits[nlog++] = lg;
                    if (lg > m) m = lg;
                }
                float denom = std::exp(-m); // zero-value sink b_sink = 0
                std::vector<float> ow(D, 0.0f);
                int li = 0;
                for (int r = 0; r < W; ++r) {
                    const float sc = s.cs[(size_t) h * W + r];
                    if (sc <= HOLA_NEG / 2) continue;
                    const float ew = std::exp(logits[li++] - m);
                    denom += ew;
                    const float * vr = &s.cv[((size_t) h * W + r) * D];
                    for (int dv = 0; dv < D; ++dv) ow[dv] += ew * vr[dv];
                }
                for (int j = 0; j < s.buf_len; ++j) {
                    const float ew = std::exp(logits[li++] - m);
                    denom += ew;
                    const float * vr = &s.bv[((size_t) h * C + j) * D];
                    for (int dv = 0; dv < D; ++dv) ow[dv] += ew * vr[dv];
                }
                {
                    const float ew = std::exp(logits[li++] - m);
                    denom += ew;
                    for (int dv = 0; dv < D; ++dv) ow[dv] += ew * (*hola_fptr(v, dv, h, t, b));
                }
                const float invd = 1.0f / denom;
                static bool hola_debug_once = std::getenv("LLAMA_HOLA_DEBUG") != nullptr;
                if (hola_debug_once && layer == 0 && b == 0 && h == 0 && t <= 3) {
                    float mq = 0, mk = 0, mv = 0, mw = 0;
                    for (int dv = 0; dv < D; ++dv) {
                        mq = std::max(mq, std::fabs(qn[dv]));
                        mk = std::max(mk, std::fabs(kn[dv]));
                        mv = std::max(mv, std::fabs(*hola_fptr(v, dv, h, t, b)));
                        mw = std::max(mw, std::fabs(ow[dv] * invd));
                    }
                    std::fprintf(stderr, "HOLA_DEBUG layer=%d t=%d pos=%llu max|qnorm|=%.3f max|knorm|=%.3f max|v|=%.3f max|ow|=%.3e gate=%g beta=%g score=%g buf=%d commit_score_count=%d\n",
                            layer, t, (unsigned long long) pt, mq, mk, mv, mw, swa_gate, beta, score, s.buf_len,
                            (int) std::count_if(s.cs.begin(), s.cs.end(), [](float x) { return x > HOLA_NEG / 2; }));
                }
                for (int dv = 0; dv < D; ++dv) {
                    *hola_mptr(dst, dv, h, t, b) = swa_gate * ow[dv] * invd;
                }
                rt.stats.reads++;
                rt.stats.last_score = score;

                // ---- write: append exact (RMS-normalised k, v, beta*||e||) to the current chunk
                std::memcpy(&s.bk[((size_t) h * C + s.buf_len) * D], kn.data(), sizeof(float) * D);
                for (int dv = 0; dv < D; ++dv) s.bv[((size_t) h * C + s.buf_len) * D + dv] = *hola_fptr(v, dv, h, t, b);
                s.bs[(size_t) h * C + s.buf_len] = score;
                rt.stats.writes++;
            }
            s.buf_len++;
            if (s.buf_len >= C) {
                hola_commit(s, H, W, C, D);
                rt.stats.commits++;
            }
            s.pos = pt + 1;
        }
    }
}
