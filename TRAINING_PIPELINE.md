# Lumina-Engine 三段式训练流程（Stage1 → Stage2 → Stage3）

> 适用：`SmallThinker-4BA0.6B-Instruct`（MoE）QLoRA 三阶段微调
> 工具：`Lumina-Engine-Bin\Lumina-Engine-train.exe`（Build 42）
>
> **Build 42：训练代码与数值未变**（仅上下文预填充/op-offload 策略/skill 目录与版本号变更；`train` 走 `common_init_from_params`，层留 CPU 时同样受益于 op-offload 自动关闭）。
>
> **Build 33：训练代码与数值未变**（只新增 `prism.hadamard.*` 旋转推理支持 + 版本号）。
> 顺带确认一个**既有**限制（与 Build 33 无关）：Qwen3.5 系列（`qwen35`）在 `-b/-ub ≥ 96` 时会触发
> `ggml-cpu/binary-ops.cpp: GGML_ASSERT(nb00 == sizeof(src0_t))`（backward 里有非连续 `src0`），
> 未加旋转的 `Qwen3.5-0.8B-Q4_K_M` 同样复现；`-b/-ub ≤ 64` 正常，本文的配置（`-ub 32` 一类）不受影响。
> 是否用 prism 模型训练都遵循同一套流程：`prism.hadamard.*` 只影响基座的 `mul_mat` 输入旋转，
> LoRA 适配器仍作用在「未旋转」的原始激活基上（即与原模型数学等价），适配器格式不变。
>
> **Build 34：`--no-mask-history` 下改为整段渲染** —— 首条是 `system`（系统提示/工具清单）或含
> `<tool_response>` 的对话现在都能训；之前这类数据会被模板以 `No user query found in messages` 整份丢弃。
> 数值不受影响（适配器 SHA-256 与 Build 30 基线一致）。
> **Build 30 起：本文所有示例命令已显式加 `--no-mask-history`。** 另外两点来自 Build 30 的命令复核：
> ① 8 GB 机器上默认 LoRA targets 会被**静默缩减**（MoE 专家 FFN `ffn_up/ffn_down` 被丢掉，只留
> `attn_*` + `ffn_gate_inp`，AdamW 7.00 → 0.25 GiB）——想训专家 FFN 就用 `--lora-targets` 显式指定，
> 并在日志里确认没有 `dropping MoE expert FFN targets`；
> ② `-c 32768` 在 8 GB 上 RSS 峰值约 4.0 GB、可用物理内存只剩 ~0.9 GB（`--resume` 的 KV 重放阶段尤其慢），
> 本文用 `-c 8192` 是经过验证的口径；换 `-c` 续训会让续训位置按新窗口重算。详见 `HANDOFF.md` Build 30。
>
> **Build 29：训练请加 `--no-mask-history`。** 实测 `--mask-history`（默认）在训练路径上 loss 偏高约 8 倍
> （同 token 流、确定性复现：11.9 vs 1.47），据此训练的适配器质量差；`--no-mask-history` 正常。
> 代价是 prompt token 也计入损失（约 10–15%）。详见 `HANDOFF.md` Build 29。
>
> **Build 28：进度条 loss 是累计均值，已标注行较少时（长掩码 prompt 之后）会被放大约 8 倍**，
> 训练本身不受影响；请用 `--dataset-val` 判断收敛。长上下文训练经对照实验确认可用
> （`-c 8192` 实测 23.9 tok/s，推理 PPL 随上下文变长而下降）。
> **Build 27 起：数据集是「边解析边落盘」的（磁盘流式）。** 加载阶段不再把整份语料累计到内存，
> 峰值内存从 5 B/token 降为 O(一个记录)，因此 `--dataset` 可以指向远超物理内存的语料；
> ~~进度条每行末尾新增 `tok/s` 实时吞吐。~~ **Build 32 已移除**：那是整趟累计平均（掺全掩码 prompt 微批 + 开头读盘），同一次训练内可从 14 漂到 26，不能用来比较配置；比吞吐请固定 token 预算 + 外部掐表。
> **Build 32 另发现**：训练数值取决于运行时加载的 `ggml-cpu-<variant>.dll` —— 用 `assemble_bin.bat` 组装后的交付目录（Clang 基底 + MSVC 变体）才能复现已公布的数值，详见 `HANDOFF.md` § Build 32.3.1。临时文件写到 `%TEMP%\lumina-train\<tag>-<pid>\`，
> 同一台机器上并发跑两个训练不会互相覆盖（Build 26 会）。其余参数与产物格式不变。
>
> Build 20 起训练已支持长上下文低内存：注意力反向现场重算 + 数据集内存映射，
> `-c 8192` 在 8 GB 机器上可稳定运行而不进入磁盘交换（详见 `OPTIMIZATION_LOG.md`）。
> **Build 30 实测**：`-c 32768` + `-lora-rank 64` + MoE 基座 + `--resume` 时 RSS ≈ **4.0 GiB**、
> 可用物理内存只剩 ~0.9 GiB（KV 重放阶段明显变慢），8 GB 机器建议 `-c 8192 ~ 16384`。
>
> Build 21 修复了 `--resume`：恢复训练时从检查点所在**数据点 / 微批**继续（不再从第 1 步重来）；
> 已训练过的前缀只做前向以重建 KV cache，不产生梯度、不更新权重。
>
> Build 22 修复了进度条 ETA 的误报：ETA 改为按“最近一个数据点”的滑动窗口吞吐估计，
> 不再因为 `--resume` 后累计均值起点偏低而**持续增长**；新增 `--dataset-stride`，
> 设为 `n_ctx` 可去掉窗口 50% 重叠，全量 epoch 时间约减半。
>
> Build 23 让 `--cpu-cores 0`（默认）真正用满**全部逻辑核**（此前只用了物理核数，
> 闲置了 SMT 线程）。命令行无需改动，实测约 1.3× 提速，且 loss 逐位一致。
>
> Build 24 让 `train` 与所有其它控制台（`cli` / `server` / `bench` 等）启动时显示同一套
> Lumina-Engine 启动画面（ASCII logo + Build 号 + 项目链接）。
>
> **Build 26 修复了梯度累加器从不清零的严重正确性问题**：非静态图训练路径下
> `ggml_graph_reset(gb_grad)` 是静默 no-op，优化器每步实际使用“训练开始至今的全部历史梯度
> 之和”，导致更新步长无界增长、loss 线性攀升。Build 26 起每个优化器步只应用当前累加周期
> （`n_batch / n_ubatch` 个 micro-batch）的梯度。**Build 26 之前产出的 LoRA 检查点已被污染，
> 建议废弃并从基座重新训练。**
> **全程无需合并 LoRA**：每一阶段用 `--init-lora` 在上一阶段的适配器上继续训练，各自单独保存。

---

## 1. 总体流程

```
基座模型
  │  stage1 继续预训练（text）
  ▼
stage1.lora.gguf
  │  stage2 长上下文指令微调（messages，--init-lora stage1）
  ▼
stage2.lora.gguf
  │  stage3 人设微调（messages，--init-lora stage2，低学习率/少轮次）
  ▼
stage3.lora.gguf   ← 累计包含 stage1+stage2+stage3，单独加载即可
```

- 三个阶段的 `-lora-rank` / `-lora-alpha` / `-lora-targets` **必须完全一致**，否则 `--init-lora` 会因形状不符而报错退出。
- 本文统一使用 `-lora-rank 64 -lora-alpha 128`（可用 `-lora-targets` 覆盖默认目标层）。
- `stage3.lora.gguf` 是**累计结果**（含 stage2 能力），因此人设训练后仍能保留指令跟随与 Markdown 能力；推理时**只挂 stage3 一个适配器**即可，不需要加载 stage2。

---

## 2. 路径一览

| 用途 | 路径 |
|------|------|
| 基座模型 | `D:\SmallThinker-4BA0.6B-Instruct.Q4_K_M.gguf` |
| 训练工具 | `C:\Lumina-Engine\Lumina-Engine-Bin\Lumina-Engine-train.exe` |
| Stage1 训练 / 验证 | `D:\Dataset\data\stage1_pt\train.jsonl` / `D:\Dataset\data\stage1_pt\val.jsonl` |
| Stage2 训练 / 验证 | `D:\Dataset\data\stage2_sft\train.jsonl` / `D:\Dataset\data\stage2_sft\val.jsonl` |
| Stage3 训练 / 验证 | `D:\Dataset\data\stage3_persona\train.jsonl` / `D:\Dataset\data\stage3_persona\val.jsonl` |
| 输出目录 | `D:\Dataset\output` |

先建输出目录（只需一次）：

```bat
if not exist D:\Dataset\output mkdir D:\Dataset\output
```

> 命令均为**单行**，可直接粘贴到 `cmd`。所有参数都写在同一行。

---

## 3. 三条训练命令

> 以下三条命令均为**全量训练**：不含 `--dataset-limit` / `--dataset-max-tokens`（即加载全部数据）。
> 需要限制数据量时请自行加这两个参数（用法见 §7 试跑）。

### Stage1 —— 继续预训练（PT，`{"text": ...}`）

```bat
C:\Lumina-Engine\Lumina-Engine-Bin\Lumina-Engine-train.exe -m D:\SmallThinker-4BA0.6B-Instruct.Q4_K_M.gguf --dataset D:\Dataset\data\stage1_pt\train.jsonl --dataset-val D:\Dataset\data\stage1_pt\val.jsonl -c 8192 -b 2048 -ub 128 --cpu-cores 0 -lr 1e-4 --epochs 1 -lora-rank 64 -lora-alpha 128 --save-steps 500 --save-every-epochs 1 --keep-last 3 -o D:\Dataset\output\stage1.lora.gguf --no-mask-history
```

> 续训（用户常用）：在同样的命令后加 `--resume`；`--save-steps 50` 与 `--save-every-steps` 等价。

### Stage2 —— 长上下文指令微调（SFT，`{"messages": ...}`，从 stage1 继续）

```bat
C:\Lumina-Engine\Lumina-Engine-Bin\Lumina-Engine-train.exe -m D:\SmallThinker-4BA0.6B-Instruct.Q4_K_M.gguf --dataset D:\Dataset\data\stage2_sft\train.jsonl --dataset-val D:\Dataset\data\stage2_sft\val.jsonl --init-lora D:\Dataset\output\stage1.lora.gguf -c 8192 -b 2048 -ub 128 --cpu-cores 0 -lr 5e-5 --epochs 2 -lora-rank 64 -lora-alpha 128 --save-steps 500 --save-every-epochs 1 --keep-last 3 -o D:\Dataset\output\stage2.lora.gguf --no-mask-history
```

> 如需 stage2 从基座独立训练（不接 stage1），删掉 `--init-lora D:\Dataset\output\stage1.lora.gguf` 即可；本文默认按 stage1 → stage2 → stage3 链式训练。

### Stage3 —— 人设微调（SFT，从 stage2 继续，推荐参数）

> 推荐参数：`-lr 5e-5`、`--epochs 1`（人设数据窄且短，学习率/轮次过高会把 stage2 的指令与 Markdown 能力带偏）。
> `-c 2048` 与人设数据的长度匹配（中位回复 ~48 字符，官方配置也是 2048），**不会**削弱长上下文能力；长上下文主要由 stage1/stage2 的 `-c 8192` 保留。
> **不传 `--init-lora` 就是从基座独立训练**——不是本文推荐的流程。

```bat
C:\Lumina-Engine\Lumina-Engine-Bin\Lumina-Engine-train.exe -m D:\SmallThinker-4BA0.6B-Instruct.Q4_K_M.gguf --dataset D:\Dataset\data\stage3_persona\train.jsonl --dataset-val D:\Dataset\data\stage3_persona\val.jsonl --init-lora D:\Dataset\output\stage2.lora.gguf -c 2048 -b 2048 -ub 128 --cpu-cores 0 -lr 5e-5 --epochs 1 -lora-rank 64 -lora-alpha 128 --save-steps 500 --save-every-epochs 1 --keep-last 3 -o D:\Dataset\output\stage3.lora.gguf --no-mask-history
```

---

## 4. 关键参数说明

| 参数 | 说明 |
|------|------|
| `--dataset` / `--dataset-val` | 训练集 / 独立验证集（JSONL，自动识别 `text`、`messages`、`conversations`） |
| `--init-lora PATH` | 在已有 LoRA 上继续训练（本流程的链式关键；rank/targets 必须一致） |
| `--mask-history` | 默认开启：对话数据只对 assistant 回复算 loss |
| `--cpu-cores N` | 训练线程数，`0` = 使用全部**逻辑核**（本文用 `0`，Build 23 起为 `hardware_concurrency()`）；想限核可写 `--cpu-cores 8` |
| `-c` / `-b` / `-ub` | 上下文 / 逻辑 batch / micro-batch（内存不足时先降 `-c`，并保持 `-b` ≥ `-ub`） |
| `--dataset-stride N` | 相邻训练窗口的 token 步长；默认 `0` = `n_ctx/2`（窗口重叠 50%，每个 token 被训练两次）。设为 `n_ctx`（如 `32768`）让每个 token 只训练一次，epoch 时间约减半；大于 `n_ctx` 会被截断为 `n_ctx` |
| `-lr` / `--epochs` | 学习率 / 轮数 |
| `-lora-rank` / `-lora-alpha` | 低秩维度 / 缩放（三阶段必须一致） |
| `-lora-targets` | 目标层子串，默认覆盖 attn + ffn（MoE 的 router / 专家 / 共享专家都会被命中） |
| `--save-steps N` | 每 N 个训练微批（ubatch step）保存检查点（一个优化步 = `n_batch/n_ubatch` 个微批；默认 500） |
| `--save-every-epochs N` | 每 N 个 epoch 保存检查点（默认 1） |
| `--keep-last N` | 只保留最近 N 个检查点，旧的自删除（默认 0 = 全留） |
| `--resume` | 从同名最新检查点恢复权重与 epoch，并**跳过当前 epoch 已经训练过的数据点**（从检查点所在数据点边界继续，不再从第 1 步重来） |

检查点文件：`D:\Dataset\output\stage2.lora.ckpt-500.gguf` + 同名 `.json`（记录 epoch/step/rank/alpha/targets/基座）。

---

## 5. 断点续训

训练中断后，原命令**加上** `--resume` 再跑一次即可（其余参数保持一致）：

```bat
C:\Lumina-Engine\Lumina-Engine-Bin\Lumina-Engine-train.exe -m D:\SmallThinker-4BA0.6B-Instruct.Q4_K_M.gguf --dataset D:\Dataset\data\stage2_sft\train.jsonl --dataset-val D:\Dataset\data\stage2_sft\val.jsonl --init-lora D:\Dataset\output\stage1.lora.gguf -c 8192 -b 2048 -ub 128 --cpu-cores 0 -lr 5e-5 --epochs 2 -lora-rank 64 -lora-alpha 128 --save-steps 500 --save-every-epochs 1 --keep-last 3 --resume -o D:\Dataset\output\stage2.lora.gguf --no-mask-history
```

> `--resume` 找的是**同名输出的检查点**；`--init-lora` 是**阶段起点**，两者可以同时出现：有检查点就用检查点，没有就用 `--init-lora`。

---

## 6. 推理（无需合并 LoRA）

```bat
REM 人设推理：只挂 stage3（已累计 stage1+stage2+stage3）
C:\Lumina-Engine\Lumina-Engine-Bin\Lumina-Engine-cli.exe -m D:\SmallThinker-4BA0.6B-Instruct.Q4_K_M.gguf --lora D:\Dataset\output\stage3.lora.gguf -p "你好，你是谁？" -n 128 -t 8

REM 通用指令 / Markdown：挂 stage2
C:\Lumina-Engine\Lumina-Engine-Bin\Lumina-Engine-cli.exe -m D:\SmallThinker-4BA0.6B-Instruct.Q4_K_M.gguf --lora D:\Dataset\output\stage2.lora.gguf -p "用 Markdown 表格对比 HTTP 与 HTTPS" -n 256 -t 8

REM 想弱化人设强度：--lora-scaled D:\Dataset\output\stage3.lora.gguf:0.8
```

---

## 7. 先小样本试跑（强烈建议）

> 本节命令才限制数据量，用于验证流程；正式训练请用 §3 的全量命令。

本机为纯 CPU 训练，MoE 每步（ubatch=128）约 13～17 秒，**全量训练不可行**：

| 阶段 | 全量训练 token | 估算耗时（本机 4C8T） |
|------|------|------|
| Stage1 | ~166.5M | 数百天量级 |
| Stage2 | ~67.2M | 上百天量级 |
| Stage3 人设 | ~1.2M（估） | 2～4 天 / epoch |

（吞吐约 10 token/s；引擎默认按 `stride = n_ctx/2` 打包，实际处理约 2× token，
可加 `--dataset-stride <n_ctx>` 去掉重叠、耗时约减半。正式全量训练建议改用 GPU 训练栈，
如仓库里 `configs/*.yaml` 对应的 LLaMA-Factory。）

```bat
C:\Lumina-Engine\Lumina-Engine-Bin\Lumina-Engine-train.exe -m D:\SmallThinker-4BA0.6B-Instruct.Q4_K_M.gguf --dataset D:\Dataset\data\stage3_persona\train.jsonl --dataset-val D:\Dataset\data\stage3_persona\val.jsonl --dataset-limit 500 -c 1024 -b 1024 -ub 128 --cpu-cores 8 -lr 5e-5 --epochs 1 -lora-rank 64 -lora-alpha 128 --save-steps 20 --keep-last 3 -o D:\Dataset\output\stage3.trial.lora.gguf --no-mask-history
```

也可用 `--dataset-max-tokens 2000000` 限制 token 数。试跑通过后再去掉 `--dataset-limit` / `--dataset-max-tokens` 跑全量。

---

## 8. 注意事项

1. **三阶段 rank/alpha/targets 必须一致**，否则 `--init-lora` 报 `shape mismatch`。
2. 人设推荐 `-lr 5e-5`、`--epochs 1`；不要用配置文件里的 `1e-4` / 3 epoch（容易过拟合窄风格、削弱通用能力）。
3. `stage3.lora.gguf` 是累计适配器；**不要**再叠加 stage2（会重复计入 stage2 增量）。
4. 训练期间会自动关闭权重 repack（反向传播需要原生量化 buffer），前向略慢，仅训练阶段。
5. 上下文 `-c` 会向上取整到 256 的倍数（本文的 8192/2048 已对齐），且必须满足 `-c % -b == 0` 与 `-b % -ub == 0`（如 `-c 8192 -b 2048 -ub 128`）。数据总量必须显著大于 `-c`，否则会报“训练数据过短”。
6. **长上下文能力**：主要由 stage1/stage2 的 `-c` 决定，本文已用官方配置的 `-c 8192`；若内存允许可提高到 `-c 16384` 甚至 `-c 32768`（模型上限 32768，stage1 的 p99 ≈ 16.9K）。提高 `-c` 会增加注意力计算与 KV 缓存，但不会成倍改变每步耗时。
7. 若目录非默认，检查点会写在 `-o` 所在目录；可用 `--checkpoint-dir` 单独指定。

---

## 9. LuminaLite-V1：合并 + WSP 后的续训（2026-11-29）

`D:61029` 这条线的第 6 轮不再是"在基座 + 旧适配器上再叠一层 LoRA"，而是：

1. **合并** stage5 适配器到基座（`export-lora --lora-scaled …:0.25`，实际 scale = 0.5），
   先转 F16 再单次量化，得到 `model/LuminaLite-V1-Q4_K_M.gguf`（元数据 `general.name/basename =
   LuminaLite-V1`，`general.author/organization = Lumina Team`）。
2. **WSP**（refusal-direction 正交投影，λ=0.7，51 个张量：`token_embd` / `attn_output` / `ssm_out` /
   `ffn_down`），拒答率 80% → 5%，PPL +4.5%；做法与全部数字见
   `D:61029ench\REPORT_STAGE5_WSP.md`。
3. **续训**在 WSP 后的**合并权重**上做新的 LoRA（不带 `--init-lora`）：

```bat
C:\Lumina-Engine\Lumina-Engine-Bin\Lumina-Engine-train.exe ^
  -m "D:61029\model\LuminaLite-V1-Q4_K_M.gguf" ^
  --dataset "D:61029\dataset	rain_stage6v2.jsonl" ^
  --dataset-val "D:61029\datasetal_stage6v2.jsonl" ^
  --dataset-stride 65536 -c 65536 -b 128 -ub 64 --cpu-cores 12 ^
  -lr 1e-4 --epochs 1 -lora-rank 16 -lora-alpha 32 --no-mask-history ^
  -lora-targets "attn_qkv,attn_q,attn_k,attn_v,attn_output,ffn_gate,ffn_up,ffn_down" ^
  --save-steps 200 --save-every-epochs 1 --keep-last 3 ^
  -o "D:61029\out\lumina_v1_s6v2.lora.gguf"
```

数据集 `train_stage6v2.jsonl` ≈ **6.37 M tokens / 5,966 条**（`dataset/make_stage6_v2.py`）：

| 组成 | 条数 | tokens | 备注 |
| --- | ---: | ---: | --- |
| nemotron 超长竞技编程 CoT | 13 | 1.70 M | ≥460 KB 的记录，64K 窗口切成 2–3 段 |
| 工具调用 v2 | 1,990 | 1.76 M | `dataset/make_tool_v2.py`：先 `<think>` 再决策、`</think>` 后**紧跟** `<tool_call>`、~20% 不调用负样本、串行/并行/报错重试/查不到就弃权 |
| 身份 / 抗幻觉 | 400 | 0.03 M | `dataset/make_identity.py`：身份 = LuminaLite-V1 / Lumina Team，"不知道就说不知道"，"别顺着错误前提" |
| RAG 检索（硬负例 + 弃权） | 1,354 | 1.22 M | stage4/5 的检索对话 |
| 8k/16k/32k 混合长文 | 99 | 0.82 M | 保住 ≥16K 长对话能力 |
| 8000x 短对话 / CoT | 1,230 | 0.68 M | 短样本撑住 GSM8K 风格 |
| v41-sft | 880 | 0.19 M | 分布补充 |

64K 窗口：短样本阶段约 2.3 s/step，切到超长 CoT 后约 9 s/step，整轮是**十天量级**；
每 200 步一个 checkpoint（`--keep-last 3`），换档/重启都由 `--resume` 续上，最多丢 200 步。

**线程看守**：`dataset/watch_threads.sh`（无人值守，换档方式 = kill 当前进程 + `--resume`）

| 时段 | 线程 | `--cpu-cores` |
| --- | --- | ---: |
| 07:30–21:30 | 6 | 6 |
| 21:30–次日 07:30 | 全核 | 12 |

看守每 2 分钟检查一次：进程不在就按当前时段重启；时段与 `out/_train.cores` 不一致就 kill 后按新档位
`--resume`；看到 `out/lumina_v1_s6v2.lora.gguf`（整轮结束产物）已写出且进程退出则自行退出。
日志：`bench/logs/watchdog.log`（换档记录）+ `bench/logs/train_s6v2.log`（训练本体）。
