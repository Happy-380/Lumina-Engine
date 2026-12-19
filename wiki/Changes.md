## Build 42（最新）：CLI 上下文预填充 + 集显 op-offload 自动关闭 + skill 目录自举

- **`--skill` 目录自举**：`common/skills.cpp` 新增 `common_skills_ensure_lumina_dir()`，server 与 CLI
  带 `--skill` 启动时若 `~/.Lumina/skills` 不存在则创建空目录（server 打印 `created empty skill directory ...`）。
- **CLI 后台 KV 预填充**：`tools/cli/cli-context.cpp` 每轮回复后起后台线程，以 `messages + 空 user 占位 "."`、
  `n_predict: 0`（带同一份 tools）向 `/v1/chat/completions` 预热 KV cache；下次输入后、发真实请求前 join。
  新增 `--preencode/--no-preencode`（`common/common.h`、`common/arg.cpp`）默认开。
  实测下一轮 prompt 重算 118→19 token（2726→257 ms）。
- **集显 op-offload 自动关闭**：`common/common.cpp` 在 `n_gpu_layers == 0` 且用户未显式指定
  `--op-offload/--no-op-offload` 时关闭 `cparams.op_offload`（原有 MoE 特例旁）。
  LuminaLite/Qwen3.5-0.8B Q4_K_M：prompt 处理 40→114 t/s（+185%），llama-bench pp128 57.9→111.7 t/s，
  单 token 生成不变（≈21.3 t/s）。
- **递推状态拷贝**：`src/llama-graph.cpp` 的 `build_rs` 在 extra 状态为 0 行时跳过 gather+cpy；
  `ggml/src/ggml-cpu/ops.cpp` 的 `get_rows_f32` 对宽行（nr<nth、nc≥1024）做多线程分段拷贝。
- **已回退**：`ggml-cpu.c` 中 Q6_K GEMV 行预取经 6 线程真机 A/B 无收益（21.37→21.27 t/s），未进交付。
- 版本号：`build 41` → `build 42`（`LLAMA_BUILD_NUMBER`、`LUMINA_RPC_BUILD_NUMBER`、winmcp 横幅同步）。

## 0. 技能支持（Skills，Build 41）

- **兼容目录**：项目级 `.agents/skills`、`.codex/skills`、`.claude/skills`、`.dsh/skills`、
  `.cursor/skills`、`.github/skills`、`.gemini/skills`、`.opencode/skills`、`.cline/skills`、
  `.kiro/skills`、`.junie/skills`、`.devin/skills`、`.windsurf/skills`、`.copilot/skills`；
  用户级 `~\.Lumina\skills`（Lumina 专有，优先级最高）以及各家共享目录。
- **默认关闭**：`--skill` 启动才加载（CLI 与 server 都支持）。
- **渐进式披露**：技能作为 `skill` 工具暴露，模型先只看到 `name + description` 目录，
  调用后才返回完整 `SKILL.md`（含路径与 `scripts/`、`references/` 所在目录）。
- **格式**：`<name>/SKILL.md`（YAML front matter 的 `name` / `description`）或扁平 `<name>.md`；
  同名技能项目级覆盖用户级。
- **去重**：同一对话重复加载同一技能只返回一次正文。
- **查看**：CLI `/skills`；WebUI 设置 → 聊天 → 工具 →「技能」列表；新增 `GET /skills`。
- 版本号：`build 40` → `build 41`。

## 1. 长对话自动上下文压缩（Build 40）

- **自动触发**：CLI 与 WebUI 每轮生成后读服务端 `timings`，`prompt_n + cache_n + predicted_n`
  达到 `n_ctx` 的 **95%** 时自动压缩，不再靠 `/clear` 或重开会话。
- **只压模型看到的上下文**：较早的消息交给模型自己做结构化摘要（目标/约束/决策/文件路径/命令/
  工具结果/未决问题），最近 1/4 窗口（256–20000 token，按 `n_ctx` 缩放）原文保留；切点落在 `user`
  轮次边界，不会拆开工具调用和它的结果。
- **原始历史不删除**：CLI 后续对话照常，WebUI 的 IndexedDB 与聊天界面保持完整，只有请求体变短。
- **超长历史**：按窗口分块摘要再两两合并（map-reduce），chunk 与 `max_tokens` 随 `n_ctx` 收敛。
- **提示文案**：压缩中 `Compressing context...` /「正在压缩上下文…」；完成后
  `Done, compressed N tokens` + `This conversation has been compacted M times`
  （「完成，压缩了 N Token」/「本对话已压缩 M 次。」）。CLI 为英语，WebUI 走多语言词典。
- **手动**：CLI 新增 `/compact`；WebUI 全自动。
- 版本号：`build 39` → `build 40`（`--version`、启动画面、`winmcp` 横幅同步）。

## 2. Qwen3.5 工具调用解析加固（Build 39）

- **紧凑 XML 也能解析**：参数闭合标签前后的换行/空白从"必须"改成"可选"，
  `…<parameter=city>北京</parameter>…`、`<tool_call><function=f>…` 这类不带换行的输出不再被扔进正文。
- **多调用不再丢**：`parallel_tool_calls=false` 时一轮里连发的多个 `<tool_call>` 也会全部解析
  （客户端按顺序执行），而不是只留第一个、其余变成裸标签。
- **`<think>` 之后直接接调用**：思考块内出现 `<tool_call>` 时正确截断推理并按调用解析。
- **构建修复**：应用图标 `.res` 改为一次编译、所有 exe 共用（`add_custom_command` + `rc.exe`），
  不再依赖 `cmake -E cmake_llvm_rc`（`TMP` 不是合法 Windows 路径时那条路会让整树编译失败）。
- 版本号：`build 37` → `build 39`（`--version`、启动画面、`winmcp` 横幅同步）。

## 3. 原生 C++ 桌面 MCP 工具（Build 37）

- **新目录** `tools/mcp-win/`：`mcp-win.h` / `mcp-win.cpp` / `main.cpp` / `CMakeLists.txt`，
  18 个工具全部用 Win32 + GDI+ 实现（截屏、窗口枚举/前置、启动程序、鼠标点击/移动/滚轮、
  Unicode 输入、组合键、剪贴板、PowerShell/cmd、文件读写、目录、进程、等待、系统信息）。
- **一份实现四个入口**：静态库 `mcp-win` 同时被 `Lumina-Engine-winmcp.exe`（stdio MCP 服务器）与
  `Lumina-Engine-server` 链接；`--win-tools` 时服务器**进程内**注册为服务器工具（`GET /tools`），
  `--win-mcp`（**默认关**）才另外开放 `POST /mcp`（streamable HTTP JSON-RPC，通知返回 202 空体）；
  WebUI 的 MCP 面板据 `/props.win_tools.mcp` 显示「内置 Windows 工具」卡片。
- **对话 CLI 也能用**：`Lumina-Engine-cli --mcp`（**默认关**，另有 `--mcp-input` / `--mcp-dangerous`）
  从 `GET /tools` 取目录，按 `delta.tool_calls` 累积调用，逐个 `POST /tools` 执行后以 `role: tool` 回灌，最多 8 轮。
- **不重复暴露**（37.1 修复）：`mcp-win` 新增 `tool_prefix`，内嵌服务器的 MCP 端点与 `/tools` 都发 `win_<tool>`，
  名字逐字相同，客户端去重后仍是 18 个（此前 18+18 双份 → 3567 token 提示词）；独立 winmcp 仍用不带前缀的名字。
- **权限默认值**：关机/重启/系统设置/注册表/服务/账号类命令与 `%WINDIR%` 下写入一律拒绝
  （`--win-tools-dangerous` 才放行）；`--no-win-tools-input` 关闭合成鼠标键盘；
  `--win-tools-dry-run` 只记录；`--win-tools-log PATH` 记录每次调用；单次输出上限 256 KB。
- **跨平台**：非 Windows 构建提供 POSIX 子集（shell/文件/目录/进程/等待/系统信息），
  工具目录自动隐藏 Windows 专属项。
- **验证**：`--selftest` 6 工具 0 失败；stdio 与 `/mcp` 走同一分发（18 工具、PNG 截图、危险命令被拒）；
  `bench/test_mcp_win.py` 在 Qwen3.5-0.8B（Q4_K_M + mmproj-f16 + stage5 LoRA）上跑通
  「问句 → 工具调用 → 真实结果 → 中文回答」全链路；`Lumina-Engine-cli --mcp` 实测 `list_windows` → 真实 11 个窗口 → 中文总结。
- **版本**：`LLAMA_BUILD_NUMBER` 36 → 37，`rpc-server.cpp` 的 `LUMINA_RPC_BUILD_NUMBER` 同步。

---

## 4. WebUI 多语言 + 图标缓存穿透 + logo 尺寸（Build 36）

- **i18n**：新增 `src/lib/i18n/index.ts`，键就是英文原文，值是该原文的中文；未收录的原样返回英文（漏翻只会
  露出英文，不会白屏）。语言选择顺序：`?lang=zh|en` → `localStorage('lumina-locale')` →
  `navigator.language`，**中文系统自动用中文**。
- **接入范围**：设置面板 67 个 `label`、61 段 `help`、7 个分区标题；侧边栏 tooltip（新对话/搜索/设置/收起导航）、
  标签页文案（`NEW_CHAT_LABEL` / `UNNAMED_CHAT_LABEL`）、会话列表标题「最近对话」、搜索框「搜索对话…」。
- **图标缓存**：`favicon.ico` / `favicon.svg` / `apple-touch-icon` 的链接加 `?v=36`（生成器早已把文件换成新图，
  浏览器一直用强缓存）。
- **尺寸**：侧边栏 logo `h-4.5 w-4.5` → `h-7 w-7`（1rem → 1.75rem），收起按钮图标保持原尺寸。

---

## 5. 品牌替换（logo/9.png）+ 内置 WebUI 中文界面（Build 35）

- **资产**：`logo/9.png` 圆形抠图（圆心 (768.5,768.5)、r=566、4× 超采样 + 1.2px 羽化，圆外近白像素按距离
  衰减 alpha），右下角"豆包 AI 生成"水印落在圆外 → alpha 为 0；紧贴裁切后导出 1024/512/256/128/64/32 PNG
  与多尺寸 ICO。
- **所有 exe 的图标**：`common/lumina-logo.ico` + 顶层 `CMakeLists.txt` 的 `enable_language(RC OPTIONAL)`，
  并递归收集全部可执行目标 `target_sources(lumina-icon.rc)` → 21 个目标都内嵌图标（不是字符/矢量重绘，
  用的是同一张位图）。
- **WebUI**：`src/lib/assets/logo.svg` 与 `favicon*.svg` 改为**内嵌 PNG 的 SVG**
  （`<image xlink:href="data:image/png;base64,…">`），于是侧边栏 logo、加载页、favicon、PWA 图标、
  apple-touch、maskable、splash 全部换成同一张图；`pwa-assets-generator` 重新生成全部尺寸。
- **标题与中文**：`APP_NAME` → `Lumina 引擎`（首页/会话页/错误页共用）、搜索页 `搜索 · Lumina 引擎`、
  `<html lang="zh-CN">`，主界面文案中文化（新对话 / 搜索 / 设置 / 还没有对话 / 你好 / 输入消息…）。
- **内置 UI**：`configure-clang.bat` / `configure-release.bat` 加
  `-DLLAMA_BUILD_UI=ON -DLLAMA_USE_PREBUILT_UI=OFF`（用本地 `tools/ui/dist`，不下载 HF 预编译包），
  `Lumina-Engine-server` 打开 `http://127.0.0.1:8099/` 即为新界面。

---

## 6. 训练器整段渲染：system / 工具结果对话可训（Build 34）

训练器原先逐条消息渲染（为了标出 assistant span）。Qwen3.5 的模板在"到目前为止没有任何 user 提问"时抛
`No user query found in messages`，于是**首条是 `system` 的对话被整份丢弃**，`<tool_response>` 开头的
工具结果对话也一样 —— 任何"系统提示 + 工具清单"的训练数据都进不来。

Build 34 在 `--no-mask-history`（本项目所有训练都在用）路径上改成**整段渲染一次**：该模式下每个 token
都可训练，本来就不需要逐条 span。`mask_history` 老路径保持原样（Build 29 已证明它本身有问题）。

```cpp
// tools/lumina-train/lumina-train.cpp
if (!params.mask_history) {
    common_chat_templates_inputs inputs;
    inputs.messages = msgs; inputs.add_generation_prompt = false; inputs.use_jinja = true;
    text = common_chat_templates_apply(tmpls.get(), inputs).prompt;
    lumina_append(out, common_tokenize(ctx, text, false, true), /*trainable=*/true);
    continue;
}
```

验证：新数据集（system + `<tool_response>`）**7,410 条 / 6,375,371 tokens / 0 skipped**；
老数据集的数值**逐位不变**（适配器 SHA-256 仍为 `04690bf8…69bd72`，loss 序列相同）。

---

## 7. PrismML `prism.hadamard.*` 权重旋转支持（Build 33）

PrismML 的三元模型（如 `Ternary-Bonsai-2-2B-Q2_0.gguf`，`qwen35` 架构 + `Q2_0` 三元量化）在 GGUF 里
带了一组 `prism.hadamard.*` 元数据：**每个量化权重都是“旋转后”存的**，

```text
W' = W · R,    R = 分块(512) 归一化 Sylvester–Hadamard  ∘  diag(±1 符号向量)
```

所以推理时必须把激活转回同一个基：`y = W x = W' · (Rᵀ x)`。Build 32 之前引擎不认识这些 key，
直接拿 `W'` 当原始权重用 —— 模型能加载、能解码、`perplexity` 也能跑完，但输出是乱码
（`Hello` → `věd三等ieri fitting vastuмот')`）。

Build 33 读取元数据并在正确的位置插入旋转：

| 位置 | 变换 |
|---|---|
| 每个被旋转的量化权重（`weight_names`，本模型 150 个）的 `mul_mat` 输入 | 正向 `H(diag(s)·x)`（分块 512） |
| `token_embd.weight` 查表输出（`inverse_weight_names`） | 逆向 `diag(s)·H(x)`；**原始 embedding（视觉）分支不动** |
| tied 输出头（`tied_output = true`） | 正向 `H(diag(s)·x)` |

| 文件 | 类型 | 说明 |
|------|------|------|
| `src/llama-hparams.h` | 修改 | 新增 `struct llama_prism_hadamard`（`enabled` / `tied_output` / `block_size` / `signs[width]` / `fwd` / `inv`）；**不放进 `llama_hparams`**（它必须保持 trivially copyable） |
| `src/llama-model.h` / `.cpp` | 修改 | `llama_model::prism` + `llama_load_prism_hadamard()`：用原始 gguf API 解析并校验元数据，不符只告警并禁用 |
| `src/llama-context.cpp` | 修改 | `graph_params()` 传入 `&model.prism` |
| `src/llama-graph.h` / `.cpp` | 修改 | `llm_graph_input_prism`（常量旋转矩阵 + 符号向量）、`build_inp_prism()` / `build_prism_rotate()` / `build_prism_embd()` / `build_prism_output()` / `has_prism_rot()`；`build_lora_mm()` 与 `build_inp_embd()` 的 token 分支接入 |
| `src/models/qwen35.cpp` / `qwen35moe.cpp` | 修改 | 图构造开头 `build_inp_prism()`；tied 头（含 MTP draft 头）前 `build_prism_output()` |
| `CMakeLists.txt` / `tools/rpc/rpc-server.cpp` | 修改 | Build 32 → 33 |

实现复用引擎已有的 FWHT 快速路径（`GGML_HINT_SRC0_IS_HADAMARD` → `ggml_compute_forward_fwht`），
CPU / Vulkan / CUDA / Metal / SYCL 都是 `O(n log n)`；不支持该 hint 的后端退化为真实矩阵乘（结果相同）。
旋转张量是常量图输入，只在第一次 `set_input` 拷贝。**没有该元数据的模型行为完全不变。**

⚠️ 实现细节（两个坑，都踩过）：

1. **图输入张量必须每个 ubatch 重填**。第一版把旋转矩阵/符号当常量、只在一个图对象第一次
   `set_input` 时拷一次 —— 结果**预填充正确、逐 token 生成从第一步就错**（`ggml_backend_sched`
   的分配器会在输入张量的最后一个消费者算完后复用它的内存）。症状：`-ub 512` 首个 token 对、
   第 2 个起乱码；`perplexity -b 1` 直接 `nan`；批处理困惑度却完全正常（19.11 vs 错误配置的 1.8e6）。
   修法：`set_input()` 无条件 memcpy（1 MB/步，可忽略）。
2. **tied 输出头要按张量名判定**（`name ∈ inverse_weight_names`），不能比较
   `model.output == model.tok_embd` —— `-ngl -1` offload 时 `TENSOR_DUPLICATED` 的输出张量是另一个
   `ggml_tensor` 实例（症状：CPU PPL 19.11，Vulkan 1,236,995）。

实测（`wiki/Background.en.md`，`-c 512 --chunks 2`）：本实现 **PPL 19.11**（CPU 与 `-ngl -1` Vulkan 相同）；
逐 token（`-b 1 -ub 1`）**13.11**；符号与 Hadamard 顺序对调 → **1,801,563**；embedding / 输出头方向错误
→ 29,055 ～ 1,236,995。生成侧 `-ub 1 / 2 / 4 / 512` 结果**逐字相同**（`…France is` → ` Paris.`；
CLI `Hello` → 连贯的思考段落）；mmproj 把 768px 图编成 256 个视觉 token 并能正确描述图像内容。
调试开关：`LUMINA_PRISM_DISABLE` / `LUMINA_PRISM_ORDER` / `LUMINA_PRISM_EMBD` / `LUMINA_PRISM_OUT` /
`LUMINA_PRISM_NO_FWHT` / `LUMINA_PRISM_DEBUG` / `LUMINA_NO_FUSED_GDN`。详见 `HANDOFF.md` § Build 33。

---

## 8. 训练进度条去掉 `tok/s`（Build 32）

Build 27 在训练进度条末尾加了实时吞吐 `%5.1f tok/s`，但它是**整趟累计平均值**：开头读盘 / 建缓存会把均值
永久压低；分子还把**全掩码 prompt 微批**（`loss=0`，一次 ubatch 只出 1 行 loss）的 token 算进去；
有后台负载时同一次训练内能从 14.4 漂到 26.4。因此 Build 32 把它删掉，进度条只保留
`loss` / `acc` / `t=` / `ETA=`：

```text
train: [███████▉] data=0000008/0000008 loss=1.94035±0.22760 acc=58.20±2.18%   t=00:01:05 ETA=00:00:00
```

要比较吞吐请用「固定 token 预算 + 外部掐表」（或 `--dataset-limit` 跑等规模短跑），见
`TRAINING_PIPELINE.md` 的吞吐表。

改动只有 `ggml/src/ggml-opt.cpp` 里的打印（不参与算术），因此**训练数值与 Build 30/31 逐位一致**：
同一小样本命令下三版适配器 SHA-256 均为 `04690bf8…69bd72`（详见 `HANDOFF.md` § Build 32）。

---

# 主要代码更改

> 🌐 **中文** | [English](Changes.en.md)

本页列出相对于原始 llama.cpp（b10991）的全部改动。Q1LUT（二值查表）部分涉及 **5 个文件**：2 个新增、3 个修改
（全部位于新增的 `q1t.cpp` 内），只影响 `GGML_TYPE_Q1_0` + AVX2 路径；另有 Q4_K 解码内核的预取优化（Build 31，见 §0）与各版 CLI/训练修复。

---

## 9. CPU Q4_K GEMV 软件预取（Build 31）

纯 CPU 单 token 生成的时间几乎全在 `ggml_gemv_q4_K_8x8_q8_K`（repack 后的 Q4_K 解码内核）上。
本机实测该内核单线程只有 6.0–7.5 GB/s，而同一线程纯流式读上限是 11.6–13.1 GB/s —— 说明瓶颈是
**访存延迟没被填满**，不是带宽。改法：在 block 循环开头把 +2 个 `block_q4_Kx8`（1152 B = 18 条
cache line）整块 `_mm_prefetch` 进 L1。**不要加 `if (b + 2 < nb)` 边界判断**（热循环里的分支比
末尾几次无用预取贵得多，实测 -13%；`PREFETCHh` 对无效地址不会 fault）。

| 文件 | 类型 | 说明 |
|------|------|------|
| `ggml/src/ggml-cpu/arch/x86/repack.cpp` | 修改 | `ggml_gemv_q4_K_8x8_q8_K()`：整块预取 +2 个 block（`sizeof` 驱动、编译期展开） |
| `CMakeLists.txt` / `tools/rpc/rpc-server.cpp` | 修改 | Build 30 → 31 |
| `tests/bench-cpu-kern.cpp` | 新增 | 内核级 A/B 基准：真实内核入口 + 独立标量参考 + 同进程交错测量（仅 `LLAMA_BUILD_TESTS=ON` 时编译，不进交付） |
| `tests/q4k_gemv_body.inc` / `tests/CMakeLists.txt` | 新增/修改 | 从 `repack.cpp` 原文抽取的内核体（基线副本）+ 基准目标 |
| `bench/gen_q4k_body.py` / `bench/build_bench_cpu_kern.bat` | 新增 | 生成基线内核体 / 一键构建独立 `build-bench` 树 |

实测（本机 i5-10400 / 8 GB，后台有训练任务，全部按同进程交错比取中位数）：

| 指标 | 改前 | 改后 |
|---|---:|---:|
| 内核单线程带宽（18 MiB 矩阵，DRAM 驻留） | 6.00–6.47 GB/s | 6.63–6.78 GB/s（**+13.0%**） |
| 端到端解码 `tg32`（Qwen3.5-0.8B Q4_K_M，`-t 4`，Clang） | 13.66 t/s | 15.53 t/s（**+13.7%**） |
| 端到端解码 `tg32`（MSVC 交付变体，逐对中位比） | — | **+13%** |
| 预填充 `pp128` | 79–89 t/s | 87–89 t/s（无变化，GEMM 路径未动） |
| L3 驻留小矩阵（0.56 MiB） | 10.07 GB/s | 10.30 GB/s（噪声内） |

正确性：改后内核输出与改前 **逐位相同**（`memcmp`）；真实引擎贪心解码（`--temp 0`）生成文本与
Build 30 完全一致；7 个实验变体对独立标量参考 `max_abs_err = 4.8e-07`（容差 2.9e-06）。

## 10. CLI 多轮对话修复（Build 30）

MoE 模型对话时第二轮及之后只回 `None`：CLI 每轮无条件把 assistant 消息（content 可能为空串）追加进
历史，一旦某轮没有可见输出，这条空 assistant 轮就永久留在历史里，后续请求变成
`[user, assistant(""), user]`，严格 chat template 的 MoE 模型从这一轮起只输出占位串。
同时修掉 stdin 关闭后的死循环（旧版会无限打印 `> `）。

| 文件 | 类型 | 说明 |
|------|------|------|
| `tools/cli/cli-context.cpp` | 修改 | 空回复 / 生成失败的轮次不再入历史（打印 `[empty response: ...]`，`--output` 不写空段）；空读取视为 EOF 退出；多模型选择空输入返回失败；每轮结束调 `a.finish()` |
| `tools/cli/cli-ui.h` | 修改 | `ui::assistant_turn::finish()`：回合结束时强制闭合 `[End thinking]` 并复位颜色/行尾状态 |
| `CMakeLists.txt` / `tools/rpc/rpc-server.cpp` | 修改 | Build 29 → 30 |

实测：`printf '你好\n1+1=?\n' | cli` 在 Build 29 下会持续输出 `> `（300 s / 1,483,183 行），
Build 30 正常两轮后 `Exiting...`（37 行，exit 0）。

## 11. `--mask-history` 训练路径问题 + 归一化口径（Build 29）

实测：同一 token 流、`-c 4096`，`--mask-history` 的每批 loss ≈ 11.9，`--no-mask-history` ≈ 1.47
（各跑两次逐位一致；标签核对无误；推理侧同文本 PPL 2.03）。**训练请改用 `--no-mask-history`。**

| 文件 | 类型 | 说明 |
|------|------|------|
| `ggml/src/ggml-opt.cpp` / `ggml/include/ggml-opt.h` | 修改 | 新增 `ggml_opt_result_add_rows()`；loss/accuracy 的按标注行归一化改用实际评估行数 `nrows`（原用 `ndata`=数据集点数） |
| `src/llama-context.cpp` | 修改 | 每评估一个 ubatch 上报 `n_ubatch` 行 |
| `tools/lumina-train/lumina-train.cpp` | 修改 | 提示 `--mask-history` 的路径问题与推荐配置 |
| `CMakeLists.txt` / `tools/rpc/rpc-server.cpp` | 修改 | Build 28 → 29 |

## 12. 训练 loss 显示口径说明（Build 28）

进度条 loss 是累计均值；CE 核按全部行求均值，而 `ggml_opt_result_loss()` 的补偿项
`ndata/nlabeled` 用「数据集点数 / 已标注行数」（单位不一致）→ 已标注行很少时读数被放大约 8 倍
（同一文本同位置对照：掩码 11.88 vs 不掩码 1.44）。训练与梯度不受影响。
`--mask-history` 开启时会打印一条说明，建议用 `--dataset-val` 判断进度。

| 文件 | 类型 | 说明 |
|------|------|------|
| `tools/lumina-train/lumina-train.cpp` | 修改 | 删除 `-c > 2048` 告警（结论有误）；新增 `--mask-history` 口径说明 |
| `CMakeLists.txt` / `tools/rpc/rpc-server.cpp` | 修改 | Build 27 → 28 |

## 13. 训练数据集磁盘流式落盘（Build 27）

`Lumina-Engine-train` 加载 `--dataset` 时，旧实现把整份语料追加进两个 `std::vector`
（`int32` token ids + `uint8` 可训练掩码 = **5 B/token**），加载完成后才序列化成临时文件再 mmap。
1.18 B tokens 的语料因此需要约 **5.9 GiB 追加内存**，小内存机器在加载阶段就失败。

| 文件 | 类型 | 说明 |
|------|------|------|
| `tools/lumina-train/lumina-train.cpp` | 修改 | `lumina_token_stream` 增加磁盘 sink（`FILE*` + `sink_n` / `sink_trainable` / `sink_dir`）；`lumina_append()` 直接 `fwrite` ids 与 mask；新增 `lumina_stream_begin()` / `lumina_stream_finish()` / `lumina_stream_discard()` / `lumina_append_padding()`；`lumina_stream_view` 抽出 `map_file()` 并新增 `map_streamed()`，`size()` / `n_trainable()` 统一两种模式 |
| 同上 | 修改 | 临时目录按进程隔离：`%TEMP%\lumina-train\<tag>-<pid>\`（Build 26 两个实例会写同一个 `train.stream.bin`） |
| `ggml/src/ggml-opt.cpp` | 修改 | 进度条追加实时 `tok/s`；`ggml_opt_result_loss()` 在 result 还没有 batch 时返回 `NAN`（显示 `loss=n/a`，此前为 0.0）。验证集首行偶见的 `loss=0.00000` 另有原因：该 micro-batch 只含掩码 prompt、无监督目标，Build 26 相同 |
| 构建脚本（10 个 `.bat`） | 修改 | 去掉硬编码 `C:\Lumina-Engine`，改用 `%~dp0` 相对路径；`build-clang.bat` 传参改为 `--target` |
| `CMakeLists.txt` / `tools/rpc/rpc-server.cpp` | 修改 | Build 26 → 27 |

写出布局不变（`[n×int32][pad 到 64 B][n×uint8]`），训练器读到的字节逐字节一致：

| 版本 | 加载峰值 RSS（300 M tokens） | 数据集统计 |
|---|---|---|
| Build 26 | 2074 MB | 29282 rec / 300,021,789 tok / 278,340 datapoints |
| Build 27 | **645 MB** | 完全相同 |

## 14. 训练梯度累加器修复（Build 26）

`llama-finetune` / `llama_opt_epoch()` 路径（`Lumina-Engine-train`）在
`n_batch / n_ubatch > 1` 时，旧代码的梯度累加器从未清零：每个优化器步实际应用的是
**从训练开始到当前步所有历史梯度之和**，更新步长无界增长、loss 线性攀升。

| 文件 | 类型 | 说明 |
|------|------|------|
| `ggml/src/ggml-opt.cpp` | 修改 | 新增 `ggml_opt_zero_grad_accs()` + `grad_acc_is_loss`：直接清零持久累加器（loss 置 1），不再依赖非静态图路径下已被置空的 `gb_grad`；`ggml_opt_alloc()` 在 `backward && opt_period > 1 && opt_i == 0` 时调用 |
| 同上 | 修改 | `ggml_opt_eval()` 只在计算梯度的图上推进 `opt_i`，仅前向求值（验证 / `--resume` 重建 KV cache）不再打乱累加周期 |
| 同上 | 修改 | `ggml_opt_reset(opt_ctx, false)` 改用 `ggml_opt_zero_grad_accs()` |
| `tests/test-opt.cpp` | 修改 | 新增 `test_gradient_accumulation_nonstatic` 回归测试（非静态图 + `opt_period>1`） |
| `CMakeLists.txt` / `tools/rpc/rpc-server.cpp` | 修改 | Build 25 → 26 |

> Build 26 之前产出的 LoRA 检查点/适配器是在污染梯度下训练的，建议废弃并重新训练。

---

## 15. 控制台统一启动画面（Build 24）

所有控制台工具启动时打印同一套 Lumina-Engine 启动画面（ASCII logo + Build 号 + 项目链接）：

| 文件 | 类型 | 说明 |
|------|------|------|
| `common/build-info.cpp.in` / `.h` | 修改 | 新增 `lumina_ascii_logo()`；`llama_print_lumina_banner()` 输出完整启动画面；Build 号升至 **Build 24** |
| `common/arg.cpp` | 修改 | `common_params_parse()` 成功后统一打印启动画面（`cli` 除外，由 CLI 打印带模型信息与命令列表的横幅） |
| `tools/cli/cli-context.cpp` | 修改 | 删除本地 logo 副本，改用共享 `lumina_ascii_logo()` |
| `tools/server/server.cpp`、`tools/cvector-generator/cvector-generator.cpp` | 修改 | 移除重复的横幅打印 |
| `tools/gguf-split/gguf-split.cpp` | 修改 | 显式打印启动画面，`--version` 复用 `llama_print_build_info()` |
| `tools/rpc/rpc-server.cpp` / `tools/rpc/CMakeLists.txt` | 修改 | 不链接 `llama-common`，用编译期 `LUMINA_RPC_BUILD_NUMBER` + 同一段 ASCII art 打印同一画面 |

---

## 16. `ggml/src/ggml-cpu/q1t.cpp`（新增，约 480 行）

Q1_0 专用推理内核。核心内容：

### 1.1 per-128 激活格式

```c
#define QK8_128 128
typedef struct {
    ggml_half d;        // 每 128 个值一个 fp16 尺度
    int8_t    qs[128];
} block_q8_128;
static_assert(sizeof(block_q8_128) == sizeof(ggml_half) + QK8_128, "...");
```

### 1.2 激活量化（AVX2 向量化 + 跨线程按块分配）

```c
static void q1t_quantize_block(const float * x, block_q8_128 * y) {
    // 4 × 32 个值：andnot+max 求 |amax|，round-to-nearest，packs 成 int8
    ...
}
```

量化在 compute 中按 128 值块跨线程分配：

```c
for (int64_t blk = ith; blk < total_blocks; blk += nth)
    q1t_quantize_block(...);
```

这样单列（tg）时也能被所有线程并行处理。早期按行分配会在 `ne11 == 1` 时只用一个线程，
其余线程在 barrier 上空等，显著拖慢 tg（已在早期版本中修正）。

### 1.3 VNNI 选择

```c
#if defined(__AVX512VNNI__)
#  define Q1T_VNNI 1
#  define Q1T_DPBUSD(acc, a, b) _mm256_dpbusd_epi32(acc, a, b)
#elif defined(__AVXVNNI__)
#  define Q1T_VNNI 1
#  define Q1T_DPBUSD(acc, a, b) _mm256_dpbusd_avx_epi32(acc, a, b)
#endif
```

### 1.4 寄存器分块内核（pp）

```c
#define Q1T_ROWS 2
#define Q1T_COLS 4

template <int R, int T>
Q1T_NOINLINE void q1t_dot(int n, float * out,
                          const block_q1_0 * const * x,
                          const block_q8_128 * const * y) {
    // ... 初始化 acc[R][T]
    for (int ib = 0; ib < nb; ++ib) {
        __m256 d0v[R];                          // 每行权重尺度广播
        for (int r = 0; r < R; ++r)
            d0v[r] = _mm256_set1_ps(GGML_CPU_FP16_TO_FP32(x[r][ib].d));

        __m256i t32[R][T];                      // int32 累加器（跨 4 个子块）
        // ... 清零

        for (int k = 0; k < 4; ++k) {
            __m256i sg[R];
            for (int r = 0; r < R; ++r)         // 符号展开一次
                sg[r] = q1t_expand(((const uint32_t *) x[r][ib].qs)[k]);

            for (int t = 0; t < T; ++t) {       // 复用给 T 列
                const __m256i qy = _mm256_loadu_si256(
                        (const __m256i *) (y[t][ib].qs + k * 32));
                for (int r = 0; r < R; ++r) {
                    const __m256i sy = _mm256_sign_epi8(qy, sg[r]);
#if defined(Q1T_VNNI)
                    t32[r][t] = Q1T_DPBUSD(t32[r][t], ones, sy);       // VNNI
#else
                    t32[r][t] = _mm256_add_epi32(t32[r][t],
                            _mm256_madd_epi16(_mm256_maddubs_epi16(ones, sy), ones16));
#endif
                }
            }
        }

        for (int t = 0; t < T; ++t) {           // 每 128 权重一次浮点转换
            const __m256 d1v = _mm256_set1_ps(GGML_CPU_FP16_TO_FP32(y[t][ib].d));
            for (int r = 0; r < R; ++r) {
                const __m256 dscale = _mm256_mul_ps(d0v[r], d1v);
                acc[r][t] = _mm256_fmadd_ps(dscale, _mm256_cvtepi32_ps(t32[r][t]), acc[r][t]);
            }
        }
    }
    // ... 水平求和输出
}
```

### 1.5 单列 GEMV 内核（tg）

```c
#define Q1T_GEMV_ROWS_DEFAULT 1   // 可用 GGML_Q1_GEMV_ROWS=1|2|4 微调
#define Q1T_GEMV_ROWS_MAX     4

template <int R>
Q1T_NOINLINE void q1t_gemv(int n, float * out,
                           const block_q1_0 * const * x,
                           const block_q8_128 * y) {
    for (int ib = 0; ib < nb; ++ib) {
        __m256i t32[R] = {0};
        for (int k = 0; k < 4; ++k) {
            const __m256i qy = _mm256_loadu_si256((const __m256i *) (y[ib].qs + k * 32));
            for (int r = 0; r < R; ++r) {
                const __m256i sg = q1t_expand(((const uint32_t *) x[r][ib].qs)[k]);
                t32[r] = Q1T_DPBUSD(t32[r], ones, _mm256_sign_epi8(qy, sg));
            }
        }
        // 4 个子块的 int32 先累加，每 128 权重只做 1 次浮点转换
        const __m256 d1v = _mm256_set1_ps(GGML_CPU_FP16_TO_FP32(y[ib].d));
        for (int r = 0; r < R; ++r)
            acc[r] = _mm256_fmadd_ps(_mm256_mul_ps(d0v[r], d1v),
                                     _mm256_cvtepi32_ps(t32[r]), acc[r]);
    }
}
```

判定：`src1->ne[1] == 1` 且未设置 `GGML_NO_Q1_GEMV`。

### 1.6 判定、scratch 与 compute

```c
bool ggml_cpu_q1t_supports_mul_mat(const struct ggml_tensor * dst);  // Q1_0 + AVX2 + ...

// 共享 scratch：所有 src1 行的 per-128 激活
size_t ggml_cpu_q1t_scratch_size(const struct ggml_tensor * dst);

// 量化 src1 → barrier → 分块矩阵乘
void ggml_compute_forward_mul_mat_q1t(const struct ggml_compute_params * params,
                                      struct ggml_tensor * dst);
```

`compute` 关键流程：

```c
// 1. 并行把 F32 激活量化为 Q8_128（按 128 值块分给各线程）
for (int64_t blk = ith; blk < total_blocks; blk += nth)
    q1t_quantize_block(src + bi*QK8_128, scratch + row*qrow_size + bi);

// 2. 同步
ggml_barrier(params->threadpool);

// 3a. ne11 == 1：单列 GEMV（tg）
// 3b. 否则：2 行 × 4 列动态分块 GEMM（pp）
//     行尾 / 列尾回退到通用 vec_dot（Q8_0）
```

---

## 17. `ggml/src/ggml-cpu/q1t.h`（新增）

```c
bool   ggml_cpu_q1t_supports_mul_mat(const struct ggml_tensor * dst);
size_t ggml_cpu_q1t_scratch_size   (const struct ggml_tensor * dst);
void   ggml_compute_forward_mul_mat_q1t(const struct ggml_compute_params * params,
                                        struct ggml_tensor * dst);
```

---

## 18. `ggml/src/ggml-cpu/ggml-cpu.c`（修改）

### 3.1 include

```c
#include "traits.h"
#include "iqp.h"
#include "q1t.h"      // ← 新增
```

### 3.2 mul_mat 中的 hook（在 src1→Q8_0 转换 + barrier 之后）

```c
// IQ panel gemm (iqp.h)
if (ggml_cpu_iqp_supports_mul_mat(dst) && !params->use_ref) {
    ggml_compute_forward_mul_mat_iqp(params, dst);
    return;
}

// 1-bit Q1_0 register-tiled gemm (q1t.h)   ← 新增
if (ggml_cpu_q1t_supports_mul_mat(dst) && !params->use_ref) {
    ggml_compute_forward_mul_mat_q1t(params, dst);
    return;
}
```

### 3.3 work buffer 大小

```c
// the IQ panel path needs one scratch panel per thread past the q8_K rows
if (ggml_cpu_iqp_supports_mul_mat(node)) {
    cur = GGML_PAD(cur, 64) + n_tasks * ggml_cpu_iqp_scratch_size(node);
}

// the Q1_0 register-tiled path needs the q8_128 activation past the q8_0 rows  ← 新增
if (ggml_cpu_q1t_supports_mul_mat(node)) {
    cur = GGML_PAD(cur, 64) + ggml_cpu_q1t_scratch_size(node);
}
```

---

## 19. `ggml/src/ggml-cpu/CMakeLists.txt`（修改）

```cmake
ggml-cpu/iqp.cpp
ggml-cpu/iqp.h
ggml-cpu/q1t.cpp      # ← 新增
ggml-cpu/q1t.h        # ← 新增
```

---

## 20. `ggml/src/ggml-cpu/arch/x86/quants.c`（修改）

### 5.1 VNNI 宏（文件级）

```c
#if defined(__AVX512VNNI__)
#  define GGML_Q1_0_VNNI 1
#  define GGML_Q1_0_DPBUSD(acc, a, b) _mm256_dpbusd_epi32(acc, a, b)
#elif defined(__AVXVNNI__)
#  define GGML_Q1_0_VNNI 1
#  define GGML_Q1_0_DPBUSD(acc, a, b) _mm256_dpbusd_avx_epi32(acc, a, b)
#endif
```

### 5.2 `ggml_vec_dot_q1_0_q8_0` 的 AVX2 分支

**改进前：**

```c
const __m256i sm = _mm256_cmpeq_epi8(
        _mm256_and_si256(_mm256_shuffle_epi8(_mm256_set1_epi32((int) qs32[K]), byte_shuf), bit_masks), zero);
const __m256i sy = _mm256_sub_epi8(_mm256_xor_si256(qy, sm), sm);
const __m256i s32 = _mm256_madd_epi16(_mm256_maddubs_epi16(ones_8, sy), ones_16);
```

**改进后：**

```c
// 0xFF where the bit is 0, 0x01 where it is 1; vpsignb then negates the corresponding lanes
const __m256i sg = _mm256_or_si256(_mm256_cmpeq_epi8(
        _mm256_and_si256(_mm256_shuffle_epi8(_mm256_set1_epi32((int) qs32[K]), byte_shuf), bit_masks), zero), ones_8);
const __m256i sy = _mm256_sign_epi8(qy, sg);
#if defined(GGML_Q1_0_VNNI)
const __m256i s32 = GGML_Q1_0_DPBUSD(_mm256_setzero_si256(), ones_8, sy);
#else
const __m256i s32 = _mm256_madd_epi16(_mm256_maddubs_epi16(ones_8, sy), ones_16);
#endif
```

同一改动应用在首个子块与 `K=1..3` 循环中（共 2 处）。

---

## 21. `q1t.cpp` 内的二值查表（Q1LUT，默认启用）

新增于一文件内（无新文件）：

- `q1lut_get_or_alloc` / `q1lut_fill_group`：把 Q1_0 权重惰性置换为查表码，并收集每 128 权重的
  `d0` 尺度（直接拷贝原 fp16，tg 权重流量与打包格式持平）；按张量缓存于进程内、按行组并行填充。
- `q1lut_build_group`：由激活构建 16 项 `int16` 表（低字节 + 高字节）。利用真二值对称性
  `T[c ^ 0xf] = -T[c]`，只累加 `c = 0..7`，其余直接取负填入，生成量减半。
- `q1lut_acc128` / `q1lut_gemv32`：AVX2 内核，一次处理 32 个输出行，用 `vpshufb` 查表（整表直写，默认）。
- `q1lut_gemv32_add`：实验性 K 分块累加内核，由 `GGML_Q1_LUT_KB` 启用（默认 0=整表）；实测更慢。
- 批处理 pp 路径（默认启用，`GGML_Q1_LUT_PP=0` 关闭）：按 32 列分块构建表，`q1lut_gemv32` 一次算一列。
- `ggml_cpu_q1t_scratch_size` / `ggml_compute_forward_mul_mat_q1t`：`ne11 == 1` 走 tg 查表路径；
  `ne11 >= Q1LUT_PP_MIN(8)` 走 pp 查表（均默认启用，受 `GGML_Q1_LUT` / `GGML_Q1_LUT_PP` 控制）。
- `q1t_env_bool`：布尔环境变量解析（`0/false/off/no` 为假），供上述开关与 `GGML_Q1_LUT_DEBUG` 使用。

由 `GGML_Q1_LUT`（总开关）与 `GGML_Q1_LUT_PP`（仅 pp）控制；关闭时对上游和其它路径零影响。测试工具：`bench/bench_lut2.cpp`。

---

## 22. 模型无损压缩容器（Build 6/7/8，新增）

在**不量化、不剪枝**的前提下减小模型文件。新增/修改：

| 文件 | 类型 | 说明 |
|------|------|------|
| `src/lumina-gguf.cpp` / `.h` | 新增 | 识别 `LGGC` 容器，流式解压到临时 `.gguf`，不量化/不剪枝，逐字节还原 |
| `src/miniz/miniz.{c,h}` | 新增 | 内置单文件 DEFLATE（MIT / 公有领域），无外部依赖 |
| `src/llama.cpp` | 修改 | `llama_model_load_from_file()` 调用 `lumina_gguf_resolve_path()`（非压缩文件原样返回） |
| `src/CMakeLists.txt` | 修改 | 编译 `lumina-gguf.cpp` 与 `miniz.c` |
| `tools/lumina_gguf_pack.py` | 新增 | 打包器：k-quant 字段拆分 + 上下文排序 + DEFLATE（容器 v2） |
| `tools/lumina_gguf_unpack.py` | 新增 | 参考解包器 / `verify` 逐字节校验 |
| `common/build-info.cpp.in` | 修改 | 版本号升至 **Build 8** |
| `common/preset.cpp` | 修改 | 模型目录列表识别 `.gguf.lumina`（名字去掉后缀） |
| `common/arg.cpp` | 修改 | `-m` shell 补全同时匹配 `.gguf` 与 `.gguf.lumina` |

**Build 7（容器 v2）**：在 Build 6 的字段拆分之上，对 Q4_K 的 `d/dmin` 做 fp16 字节平面拆分、
把 6-bit `scale`/`min` 解包为字节流，并把 4-bit 量化值按上下文键 `(scale << 6 | min)` 稳定排序；
Q6_K 的 `d` 同样字节平面拆分、`scales` 奇偶拆分。解码器同时兼容 v1 与 v2。

**Build 8（扩展名约定）**：打包器默认把 `A.gguf` 输出为 `A.gguf.lumina`（原文件保留），
便于区分原模型与压缩容器；引擎按魔数加载，`.gguf` 与 `.gguf.lumina` 均可直接使用，模型目录
列表与命令行补全会把 `.gguf.lumina` 当作模型。

本模型实测：`2,630,213,408 B → 2,479,779,960 B`（**94.28%**，节省 143.5 MiB；容器 v1 为
95.30% / 117.9 MiB），解压后 SHA-256 与原文件一致。原理与格式见
[LosslessCompression](LosslessCompression.md)。

---

## 23. 训练引擎与数据集支持（Build 9/10/11）

新增纯 C++ 训练工具 `tools/lumina-train/`（交付名 `Lumina-Engine-train`），在冻结的量化基座上
训练 LoRA 适配器（QLoRA）。Build 10 补齐 MoE 训练所需的 ggml 反向算子（`MUL_MAT_ID`、
`REGLU`/`SIGMOID`/`TANH`/`CLAMP`/broadcast `DIV`、批量 `GET_ROWS_BACK`）；Build 11 增加数据集与检查点支持。

| 文件 | 类型 | 说明 |
|------|------|------|
| `tools/lumina-train/lumina-train.cpp` | 新增/修改 | QLoRA 训练工具；Build 11 支持 `.jsonl` 数据集（`text`/`messages`/`conversations`）、独立验证集、检查点、`--cpu-cores` |
| `include/llama.h` / `src/llama-adapter.cpp` | 修改 | `llama_adapter_lora_init_trainable()` / `_save()` / Build 11 的 `_copy_weights()` |
| `src/llama-context.cpp` | 修改 | `opt_init()` 注册 LoRA 参数、图节点预算翻倍；Build 11 的负标签 loss 掩码 |
| `common/common.h` / `common/arg.cpp` | 修改 | `-lora-*` 参数；Build 11 的 `--dataset*` / `--mask-history` / `--cpu-cores` / `--save-steps` / `--keep-last` / `--resume` |
| `ggml/include/ggml.h` / `ggml-rpc.h` / `ggml.c` / 后端 | 修改 | MoE 反向算子（Build 10） |
| `common/build-info.cpp.in` / `CMakeLists.txt` | 修改 | 版本号升至 **Build 11** |

---

## 24. Vulkan 后端与默认设备策略（Build 12）

| 文件 | 类型 | 说明 |
|------|------|------|
| `configure-release.bat` | 修改 | 检测 `D:\VulkanSDK\sdk`，存在则 `-DGGML_VULKAN=ON`，否则自动回退 CPU-only |
| `common/common.h` | 修改 | `n_gpu_layers` 默认 `-1`（auto）→ **`0`**（层留 CPU + 允许 Vulkan 算子 offload） |
| `common/arg.cpp` | 修改 | 移除旧的 `GGML_ASSERT(n_gpu_layers < 0)`，修正 `-ngl` 帮助文案 |
| 交付目录 | 修改 | 新增 `ggml-vulkan.dll`（共 55 文件） |

实测（本机 Intel Iris Xe）：默认 `-ngl 0` 下 Qwen3-0.6B pp512 **≈2.4×**、phi-3-mini pp256 **≈1.6×**，tg 不降；
`-ngl auto/99` 整层 offload 时 pp 更高但 tg 变慢；困惑度 CPU vs op-offload 差 **+0.11%**。
完整 A/B 见 `OPTIMIZATION_LOG.md`。

**Build 13**：`tools/lumina-train/` 训练前强制 `n_gpu_layers = 0` 且 `no_op_offload = true`——
否则 Vulkan 算子 offload 会污染训练的准确率指标（acc ≈ 8.25e8%）；修复后恢复正常（~10%）。

**Build 14**：`common/common.cpp` 加入机器+模型感知的自动设备策略（无 GPU/IGPU → 层留 CPU；
dGPU → offload 整层；MoE 模型 → 自动关闭算子 offload）。一套预编译、程序自决。
MoE 走算子 offload 反而慢 ~30%（143 vs 207 t/s），关闭后恢复。

**Build 15**：GPU 训练实验结论——不可行（Vulkan 无反向算子）。保留 `LUMINA_TRAIN_ALLOW_GPU`
环境开关（默认关闭、实验性），默认训练强制纯 CPU。

**Build 16**：修复 GPU 训练下 `acc` 指标损坏 —— 根因是 Vulkan `count_equal` 内核固定写 32 位而
`ggml_count_equal` 输出 I64；改为仅 I32 目标走 Vulkan、I64 回退 CPU。
同时在 `--version` / CLI 横幅 / server 启动显示 Build 号与项目链接。
（另：Vulkan 标准反向算子其实早已实现，dense GPU 训练 loss 与 CPU 一致。）

---

## 改动规模

| 文件 | 类型 | 行数变化（约） |
|------|------|---------------|
| `q1t.cpp` | 新增 | +480（基础）+ ~190（Q1LUT） |
| `q1t.h` | 新增 | +30 |
| `ggml-cpu.c` | 修改 | +10 |
| `CMakeLists.txt` | 修改 | +2 |
| `arch/x86/quants.c` | 修改 | +20 |
| `bench/bench_lut2.cpp` | 新增 | 独立微基准 |
| `lumina-gguf.cpp` / `.h` | 新增 | +约 330（无损压缩容器解码器，兼容 v1/v2） |
| `miniz/miniz.{c,h}` | 新增 | 内置 DEFLATE（vendored，MIT/公有领域） |
| `tools/lumina_gguf_pack.py` / `_unpack.py` | 新增 | 打包 / 校验脚本 |

**总改动 < 620 行**，且几乎全部集中在新文件里，对上游代码的侵入极小。

---

## 构建 / 交付脚本

除内核改动外，仓库根目录与 `bench/` 下新增/更新了构建与交付脚本（不涉及推理代码，
详见 [Delivery](Delivery.md)）：

| 脚本 | 作用 |
|------|------|
| `build-bin.bat` | 一键：MSVC + Clang 编译 + 组装到 `Lumina-Engine-Bin` |
| `bench/build_all_msvc.bat` / `bench/build_all_clang.bat` | 编译两棵构建树 |
| `bench/assemble_bin.bat` | clang 基底 + 9 个 MSVC 变体覆盖 + 运行库 → `Lumina-Engine-Bin` |
| `bench/build_haswell.bat` / `bench/build_x64.bat` | 单变体增量编译（开发用） |
| `bench/bench_lut2.cpp` | Q1LUT 独立内核微基准（含正确性校验） |

**约定**：`Lumina-Engine-Bin` 是唯一的交付目录；旧入口 `D:\Lumina-Engine\llama` 已删除。

---

## 未保留的探索性改动

以下方案经过评估后**未纳入**，仓库中无残留：

| 方案 | 结论 |
|------|------|
| 内存面板（IQP 风格） | 额外 1 字节/权重的读写，抵消收益，实测变慢 |
| AVX-512 512-bit tile | 布局不匹配 + d1 向量构造开销，理论收益 ~1.1×，且无法本机验证 |
| 多行 GEMV + Q8_0 激活（tg） | 激活尺度仍为 per-32，浮点转换次数不变，实测无收益；tg 改用 Q8_128 单列 GEMV |
| 新 GGML 类型 Q8_128 | 需改动 175+ 后端文件，风险过大；改为 q1t 内部局部格式 |
| 软件预取 | 无收益 |
| 2-block 展开 | 收益不稳定，寄存器压力上升 |
