# LuminaLite1：Qwen3.5-0.8B + HOLA 精确记忆旁路（Build 43）

> 本文件是 Build 43 新增内容的工程说明。原有 `qwen35` / `qwen35moe` 路径保持不变；
> 只有 `general.architecture == "LuminaLite1"` 的 GGUF 才会创建 HOLA 图节点和运行时状态。
> 设置环境变量 `LLAMA_HOLA_DISABLE=1` 可在同一 GGUF 上做 HOLA-off 消融。

## 1. 架构分派与身份

- `src/llama-arch.h/.cpp` 新增 `LLM_ARCH_LUMINALITE1`，GGUF 字符串为 `LuminaLite1`；加入 hybrid
  （线性注意力 + 全注意力）判断。没有把它加入 recurrent partial-rollback 名单，因为 HOLA 的
  bounded exact cache 不是 GDN recurrent state 的线性快照，不能安全地只回滚 S。
- `src/llama-model.cpp` 的 `LLM_ARCH_LUMINALITE1 -> llama_model_qwen35`：复用 Qwen3.5 trunk 的
  hparams/tensor loader，并保留 `LLM_ARCH_QWEN35 -> llama_model_qwen35` 的原有分派。
- LuminaLite1 的所有 qwen35 特判（split、tensor granularity、hybrid cache filter、M-RoPE、图节点预算）
  均已显式加入新 arch；原 arch 的 case 没有删除、没有改变顺序。
- GGUF 身份：`general.architecture=LuminaLite1`、`general.name=LuminaLite-V1`、
  `general.basename=LuminaLite-V1`、`general.organization=Lumina-Team`、`general.vendor=Lumina-Team`。
  加载时日志打印 `LuminaLite1 identity: model_name=... vendor=...`。
- HF 修改副本中的 `architectures` 为 `LuminaLite1ForCausalLM`，并写 `lumina_architecture=LuminaLite1`、
  `model_name=LuminaLite-V1`、`vendor=Lumina-Team`。原始 Kaggle 输出备份未被修改。

## 2. HOLA 挂载

新增 `src/llama-hola.h`、`src/llama-hola.cpp`，只在 `models/qwen35.cpp` 的
`build_layer_attn_linear` 里、`model.arch == LLM_ARCH_LUMINALITE1 && params.hola != nullptr`
时追加节点。挂载层为 Qwen3.5-0.8B 的 18 个 GDN 层：

```
0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14, 16, 17, 18, 20, 21, 22
```

全注意力层 `3,7,11,15,19,23` 完全不经过 HOLA（仍走原来的 `build_layer_attn`）。每个 GDN 层：
`q/k/v = 16 头 × 128 维`，hidden=1024。GDN 主干 `build_recurrent_attn` 的输入、输出、状态写回
全部保留，HOLA 输出是 `output = o_state + sigmoid(gate_init) * o_window` 的加法旁路。

### 2.1 写入分数 / Top-W

- 官方 FLA `betae` 分数是 `beta_eff * ||e_t||`，`e_t = v_t - alpha_t * (k_t^T S_{t-1})`，
  `alpha_t = exp(g_t)`，`beta_eff = sigmoid(beta)`；**不增加惊喜度预测头**。
- llama.cpp 用同一 GDN op 的 shifted-key probe 取得 `r_after`：`q_probe = roll(k, -1)`，
  `v_probe = v`，初始状态是主递推更新前的 `S_before` 的 `ggml_dup`。于是
  `r_after[t-1] = k_t^T S_{t-1}`。每个 ubatch 的第一个 token 直接用 `k_0^T S_before`；
  decode（T=1）也走这一支，因此增量 decode 与 prefill 的分数语义一致。
- 静态分数只在写入时计算一次（不参与反传）；每个 head 独立维护 `W=64` 已提交 Top-W 和
  `C=256` 当前 chunk 缓冲。缓冲到达 chunk 边界时把 committed(64) + buffer(256) 合并取
  Top-W（稳定排序，score 为 `beta * ||e||`）。低分 token 只留在循环状态，不写精确缓存。

### 2.2 锐利读取 / γ 闭式初始化

- 读取集合：当前 query 所在 chunk 内因果 token（含自身） + 当前 chunk 之前的前缀 Top-W
  exact KV + 一个 value=0、logit=b_sink=0 的 sink。每个 chunk 独立，等价于
  `torch.topk(sc[:, :c0], m, dim=1)` 后 gather 前缀 K/V。
- cache normalization：RMSNorm-γ。Beta6 没有训练好的 HOLA γ，使用任务给出的确定性捷径：
  `γ_i = sqrt(d) / max(||x_i||, ε)`，`d=128`。qwen35 的 GDN kernel 已经把 q/k L2 归一化，
  因此 C++ 对每个 token/head 的实际范数取 γ，`q̃=γ_q q`、`k̃=γ_k k`，目标
  `||k̃||≈sqrt(d)`；不是从平坦的 γ=1 开始。每头 `tau=1.0` frozen，`gate_init=-4.0`，
  `sink=0`。训练初始化 `gate_init=-4`；但 Beta6 **没有训练过 HOLA**，实测按 sigmoid(-4) 注入会让
  0.8B 输出退化，因此免训练推理的保守 guard 用 `inference_gate_logit=-6.0`（可由
  `LLAMA_HOLA_GATE` 覆盖；`LLAMA_HOLA_ZERO=1` 可做零注入消融）。训练配置仍从 -4 初始化，
  这个 guard 只是为了不破坏原模型的普通对话能力，不代表训练后的 gate 已存在。
- 配置从 GGUF `lumina.hola.*` 读取（默认 W=64/C=256/tau=1/gate_init=-4/eps=1e-6）；
  写出该元数据的逻辑在 `conversion/qwen.py::LuminaLite1TextModel`。

### 2.3 tuple / 状态打包与增量 decode

- 官方 FLA 的打包是 `(S, committed_k, committed_v, committed_score, buf_k, buf_v, buf_score, buf_len, pos)`。
  llama.cpp 没有 Python tuple；等价字段全部保存在 `llama_hola_runtime::layers[il].seqs[b]` 的
  `HolaSeq` 中（`ck,cv,cs,bk,bv,bs,buf_len,pos`），由 `llama_context` 拥有，生命周期跨越
  所有 `decode/llama_decode` 调用；GDN 的 `S` 仍由原有 `llama_memory_recurrent` 保存。
- 每次执行时按 `inp_pos` 的绝对位置校验 `pos`：新 prompt 从 0 开始、prefill 分块和 decode
  位置连续时沿用缓存；位置跳变/序列复用/回滚时重新开始该序列的精确窗口（不会把旧窗口
  串到新序列）。该 reset 行为在日志/统计中计数。这样 exact cache 不会在增量 decode 丢失。
- **CPU-only custom op**：`ggml_custom_4d` 回调 `llama_hola_op`，每个 GDN 层一个 CPU 节点；
  `ggml_backend_sched_set_tensor_backend` 明确把节点钉在 `backend_cpu`。因此 18 层的
  exact cache read/commit 都在 CPU 完成，不与 Vulkan offload 的 GDN 主核共享 ABI。
  这不是 GPU 加速实现；普通 `qwen35` 不创建任何 HOLA 节点、不分配 HOLA 运行时。
- 额外状态显存/内存估算：每层每序列 committed K/V `2*W*H*D*4` + buffer K/V
  `2*C*H*D*4` = 5 MiB；18 层 = **90 MiB / 序列**（另有 GDN 原有 ~18 MiB 状态）。
  该路径只支持单序列或等长无 padding 的 batch（GDN 图本身已有 `ubatch.equal_seqs()` 断言）；
  左 padding/不齐 batch 需长度分桶，不能依赖 HOLA 自动修复。

## 3. 训练支持（本机 Python）

- `D:\20261218\training\hola.py`：`HolAParams`（逐 GDN 层 gamma_q/gamma_k、per-head sink、gate、
  frozen tau）、`closed_form_gamma`、`beta_e_score`、与官方 `gdn_swa_ops.py` 同语义的
  `cache_window_read_vec`（训练时 chunk 内 batched top-k），`hola_forward` 可微参考路径。
- `D:\20261218\training\train_hola.py` + `hola_w64_config.json`：W=64、chunk=256、tau=1 frozen、
  gate init=-4，冻结 q/k/v/o、FFN、6 个全注意力层与 GDN 主干；训练 cache gamma/sink/gate，
  并解冻建议的 beta/g 投影。支持梯度、AdamW、梯度裁剪、checkpoint/resume、日志、冻结审计。
- **当前只在本机 CPU 上跑了真实形状的 smoke step（1 层、合成数据）验证梯度与 checkpoint**；
  这不是在 0.8B 完整模型上完成继续预训练/指令微调，也没有把训练后的 HOLA 权重接回 llama.cpp。
  C++ 当前使用闭式 γ/sink=0/gate=-4 的免训练近似；不能声称达到论文完整训练效果。
  后续完整训练/加载需要把上述参数导出为 HOLA GGUF tensor 或适配 HF `Qwen3_5` forward 的
  `past_key_values` tuple；已在 `D:\20261218\TRAINING.md` 给出计划和启动命令。

## 4. Build 43

```
cmd /c C:\Lumina-Engine\configure-release.bat
cmd /c C:\Lumina-Engine\build-release.bat
```

全部工具（CLI、server、train、perplexity、bench、quantize 等）均以 MSVC Release Build 43
链接；`--version` 输出 `build 43`，banner 为 `Build 43 (Based on llama.cpp b-10991)`。
完整日志在 `D:\20261218\logs\build43_*.log`，验证摘要见 `D:\20261218\DELIVERABLES.md`。

## 5. 低内存默认配置（2026-12-19 追加）

本机 7.81 GiB RAM 上 BF16 GGUF 的 Build43 CLI 峰值 WorkingSet 实测约 1845 MiB；生成的
`LuminaLite-V1-Beta6-Q8_0.gguf`（763.78 MiB）实测峰值约 1154 MiB，且可用物理内存余量从
约 0.82 GiB 提升到约 2.3 GiB。`configs/lumina-lite1.json` 默认 `model` 已指向 Q8_0，
`model_bf16` 保留原 BF16 路径；两者都是 LuminaLite1、同一 HOLA W=64 路径。完整诊断见
`D:\20261218\BUILD43_MEMORY_CHECK.md`。

## 6. Build 44（2026-12-23 追加）

Build 44 在工作区 MCP（`tools/mcp-win`）新增了无第三方依赖的 **`calculate` 计算工具**：

- 新文件：`tools/mcp-win/math-engine.h`、`tools/mcp-win/math-engine.cpp`；
  `tools/mcp-win/CMakeLists.txt` 的静态库加入 `math-engine.cpp` 并对 MSVC 启用 `/utf-8`。
- 覆盖：基础四则、精确分数、乘方/开方、对数、三角函数/反三角、角度制+弧度制（`angle_unit` 或
  `30deg`/`1rad` 显式单位）、`simplify` / `expand` / `factor`、一元方程与方程组 `solve(...)`。
- 注册：`mcp-win.cpp` 的 catalog 首项新增 `calculate`，schema 的 `expression` 描述给出全部语法和示例；
  initialize 的 instructions 提示模型“数学优先调用 calculate”。内置 server 的 `/tools` 与 HTTP MCP
  沿用 `win_` 前缀（`win_calculate`），独立 winmcp 用 `calculate`；总数 19 个工具。
- 版本：`CMakeLists.txt` 的 `LLAMA_BUILD_NUMBER` 43 → 44，`tools/mcp-win/main.cpp` banner 同步为
  build 44；README/HANDOFF 已更新。
- 构建：`build-bin.bat`（MSVC `build-release` + Clang `build-clang` → `bench/assemble_bin.bat`）全量
  重建并组装到 `Lumina-Engine-Bin`（56 文件），验证 `--version` 为 `build 44`。

直接调用示例（独立 winmcp 的 MCP `tools/call`）：

```json
{"name": "calculate", "arguments": {"expression": "solve(x^2-5x+6=0)", "angle_unit": "deg"}}
```

```json
{"name": "calculate", "arguments": {"expression": "sin(30)+cos(60)", "angle_unit": "deg"}}
```

结果分别是 `解为：x = 3；x = 2。` 和 `结果: 1`。

## 7. Build 45（2026-12-23 追加）：计算精度设置

Build 45 给 `calculate`（内置 server / HTTP MCP 为 `win_calculate`）增加两个可选参数：

- `result_form`：`both`（默认，精确式 + 小数近似）、`exact`（仅精确式，保留根号/`pi`/`e` 等）、
  `decimal`（仅小数）。非法值返回中文错误。
- `decimal_places`：`-1`（默认精度）或 `0`～`15`，使小数结果按固定小数位四舍五入。非法值返回中文错误。
- 实现：`math-engine.h` 的 `calculate` 增加 `form` 与 `decimal_places`（默认 `"both"`、`-1`，旧调用兼容）；
  `math-engine.cpp` 增加 `ResultForm` 状态、定点/有效数字格式化，并把 `exp(1)`/`exp(2)`…`exp(20)` 保持为
  `e`/`e^n` 精确式；`mcp-win.cpp` 的 `schema_calculate()` / `tool_calculate()` 已读写新参数，描述中有精度示例。
- 示例：`{"expression":"sqrt(8)","result_form":"exact"}` → `化简结果: sqrt(8)`；
  `{"expression":"sqrt(8)","decimal_places":3}` → `化简结果: sqrt(8) ≈ 2.828`；
  `{"expression":"1/3","result_form":"decimal","decimal_places":3}` → `结果: 0.333`；
  `{"expression":"exp(1)","result_form":"exact"}` → `化简结果: e`。
- 版本：`LLAMA_BUILD_NUMBER` 44 → 45，winmcp banner 同步 `build 45`；README / README.en / HANDOFF 已更新。
