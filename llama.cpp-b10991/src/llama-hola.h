#pragma once

// LuminaLite1 / HOLA (Hippocampal Linear Attention) exact-memory side path.
//
// This is an additive, opt-in runtime used only by LLM_ARCH_LUMINALITE1.  The
// qwen35 graph and every other architecture never reach this code.  HOLA keeps
// the ordinary Gated DeltaNet recurrence as the backbone and adds, per GDN
// layer and per head, a bounded exact KV cache:
//
//   write score : beta * ||v - exp(g) * (k^T S_prev)||   (the delta-rule residual magnitude)
//   read        : causal current-chunk tokens + top-W committed prefix tokens + a zero-value sink
//   normaliser  : RMSNorm with a closed-form gamma = sqrt(d) / max(||k||, eps)
//                 (for the unit-L2 q/k produced by the qwen35 graph this is the
//                  scalar sqrt(d), hence the RMS-normalised vectors have norm sqrt(d))
//   cache       : top-W committed + current C-token buffer; a commit at every C boundary
//                 merges committed+buffer and keeps the W highest static scores
//
// The cache state lives in llama_hola_runtime owned by llama_context (never in
// a global), so ordinary qwen35 decoding has zero additional memory and zero
// additional graph nodes.  The HOLA read/update is a CPU GGML custom op; the
// scheduler is explicitly told to place it on the CPU even for hybrid offload.

#include <cstdint>
#include <memory>
#include <vector>

struct ggml_tensor;

struct llama_hola_config {
    bool    enabled   = false;
    int32_t window    = 64;
    int32_t chunk     = 256;
    float   tau       = 1.0f;
    float   gate_init = -4.0f;
    // Beta6 contains no trained HOLA tensors. Starting from gate=-4 causes the
    // untrained exact-memory read to dominate the 0.8B base (garbage output),
    // so the inference guard uses -6 by default. Training still initialises the
    // Learnable gate parameter at gate_init=-4 as specified.
    float   inference_gate_logit = -6.0f;
    float   eps       = 1e-6f;
    // If false, closed-form gamma is used (the deterministic Beta6 starting point).
    // If true, calibrated per-head scale vectors would come from the optional
    // training checkpoint loader below; the base Beta6 model has none.
    bool    learned_gamma = false;
};

struct llama_hola_runtime;

// Custom-op callback. userdata is a llama_hola_op_userdata* owned by runtime.
void llama_hola_op(struct ggml_tensor * dst, int ith, int nth, void * userdata);

// Runtime methods used by llama_context and the qwen35 graph.
llama_hola_runtime * llama_hola_runtime_new(const llama_hola_config & cfg, int n_seq_max);
void                 llama_hola_runtime_free(llama_hola_runtime * rt);
void                 llama_hola_runtime_reset(llama_hola_runtime * rt, int layer, int seq);
const llama_hola_config & llama_hola_runtime_config(const llama_hola_runtime * rt);
void *               llama_hola_layer_userdata(llama_hola_runtime * rt, int layer);
int                  llama_hola_n_gdn_layers(const llama_hola_runtime * rt);
std::vector<int>     llama_hola_layer_ids();

// Deterministic gamma from a raw unit-L2-normalised q/k head sample:
// gamma_i = sqrt(d) / max(||x_i||, eps). Exposed for unit testing.
float llama_hola_gamma_from_norm(int head_dim, float norm, float eps);

// Test/telemetry helpers.
struct llama_hola_stats {
    uint64_t writes = 0;
    uint64_t commits = 0;
    uint64_t reads = 0;
    uint64_t resets = 0;
    double   last_score = 0.0;
};
llama_hola_stats llama_hola_runtime_stats(const llama_hola_runtime * rt, int layer);
