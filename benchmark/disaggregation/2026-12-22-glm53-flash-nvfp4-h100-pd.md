# GLM-5.3-Flash-NVFP4 在 8×H100 上的 PD 分离实验

2026-12-22 整理 · 180 单机 · LongCodeBench 原生 200 条 · 并发 2

**复现实验建议从基线五开始。** Prefill 使用 PCP4、W4A8 MegaMoE `fused` 和 24 槽 INT8 KDA checkpoint，Decode 使用 TP4、W4A16 和 DFly2 B6。两轮 Completion 输出分别为 **120.7 和 117.9 tok/s**，总吞吐分别为 102,429 和 101,121 tok/s，goodput 为 91% 和 90%。最大的单项收益来自保留更多可复用的 KDA 状态。

最终配置叠加四项 Prefill 优化和 MegaMoE fork。两轮平均 **Completion 输出 126.1 tok/s，单请求 Decode（HM）260.4 tok/s，Total 105,718 tok/s**。相对基线一，三项分别提高约 65%、19% 和 68%。其中 fork 单独贡献的 Completion 增量仅为 0.7%，小于历史跑间波动。复现最终组还需要 180 上的实验代码。

## 实验口径

| 项目 | 设置 |
|---|---|
| 硬件与拓扑 | NVIDIA H100 SXM 80 GB × 8，单机 1P1D，Prefill GPU 0–3、Decode GPU 4–7，各 TP4，SMG 路由端口 31000 |
| 模型 | `/models/nv-community/GLM-5.3-Flash-NVFP4`，`--language-only` |
| 输入与采样 | LongCodeBench 原生 200 条，平均输入约 145k token、输出约 175 token，`seed=2024`，`per_user_replay`，遇 EOS 停止 |
| 指标 | TTFT 为首 token 延迟，TPOT 为每个输出 token 的平均耗时，E2EL 为端到端延迟。Total tok/s 包含输入和输出。命中率按输入 token 计。goodput 沿用原压测 TOML 的达标口径 |
| 判读 | 跑间波动约 ±8%，TPOT 相对稳定。本记录将耗时差不足 8%、命中率差不足 4.6 个百分点视为证据不足。这是经验阈值，不代表统计置信区间 |

### 吞吐指标怎么读

| 问题 | 压测字段 | 统计方法 |
|---|---|---|
| 单个请求收到首 token 后生成多快？ | `Decode Throughput (HM)` | 单请求解码速度的调和平均，等于 `1000 / mean_TPOT_ms`。沿用压测工具输出，避免用表内已舍入的 TPOT 反推 |
| 整个服务每秒返回多少输出 token？ | `output_throughput`（Completion） | 所有请求的输出 token 总数除以整轮墙钟时间，包含排队和 Prefill 的影响。EOS 停止导致各轮实际输出长度不同 |
| 单个请求从发出到结束平均每秒收到多少 token？ | `mean_output_throughput` | 先逐请求计算 `output_len / E2EL_s`，再取算术平均。基线一至五依次为 65.8、70.6、59.2、67.2、86.3–86.5 tok/s |
| 每秒处理多少输入和输出 token？ | Total | 输入与输出 token 总数除以整轮墙钟时间。平均输入约 145k，Total 主要反映输入处理量 |

本轮不使用 `Decode (AM)` 比较方案。个别请求的 `latency - TTFT` 极短，例如 18 个 token 对应 3.5 ms，导致各组算术平均达到 1,200–7,200 tok/s。比较解码速度用 HM，比较端到端输出能力用 Completion。

## 五组基线

耗时单位为秒，TTFT 和 TPOT 为均值，单位为毫秒。三列吞吐均为 tok/s。斜线分隔两轮结果，破折号表示未记录。每组沿用上一组未注明变更的设置。

| 组别 | 主要变化 | 耗时 | TTFT | TPOT | Decode HM | Completion | 命中率 | Total | Goodput |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 一 | 两端 TP4 W4A16 Marlin，自动显存比例，无投机 | 462.14 | 3,673 | 4.57 | 219.0 | 76.3 | — | 62,943 | 61.0% |
| 二 | P 开 PCP4 interleave | 383.97 | 2,914 | 4.61 | 216.8 | 90.7 | — | 75,757 | 68.5% |
| 三 | P 改 W4A8 MegaMoE EP4，静态显存比例 0.88，D 保留 W4A16 | 390.51 | 2,887 | 4.98 | 200.9 | 91.9 | 61.5% | 74,491 | 86.0% |
| 四（4F） | 两端启用 DFly2，D 加载草稿权重，P 固定 `fused` 并提高到 0.93 | 394.5 | 3,207 | **3.77** | **265.4** | 89.4 | 62.6% | 73,742 | 79.5% |
| **五** | **P 增加 24 槽 INT8 checkpoint** | **284.0 / 287.6** | **2,123 / 2,159** | 3.91 / 3.88 | 255.9 / 257.9 | **120.7 / 117.9** | **75.2% / 75.4%** | **102,429 / 101,121** | **91.0% / 90.0%** |

基线三复跑耗时 423.0 s。基线五两轮耗时由各自的 RPS 按 200 条请求反推。原记录将成功数记为 200/200，未分列两轮计数。基线四采用 4F。早期使用 `split` 的第四组（P/D 静态显存比例 0.88/0.85）耗时 403.79 s，TTFT 3,309 ms，TPOT 3.76 ms，Decode HM 266.1 tok/s，Completion 87.2 tok/s，goodput 81.5%。

### 相对基线一的累计变化

| 指标 | 基线一 | 基线五两轮相对变化 | 最终 fork 均值 | 最终相对变化 |
|---|---:|---:|---:|---:|
| 总耗时 | 462.14 s | −38.5% / −37.8% | 275.15 s | −40.5% |
| Mean TTFT | 3,673 ms | −42.2% / −41.2% | 2,011.4 ms | −45.2% |
| Mean TPOT | 4.57 ms | −14.4% / −15.1% | 3.84 ms | −16.0% |
| 单请求 Decode（HM） | 219.0 tok/s | +16.9% / +17.8% | 260.4 tok/s | +18.9% |
| Completion 输出 | 76.3 tok/s | +58.1% / +54.5% | 126.06 tok/s | +65.1% |
| Mean E2EL | 4,593.37 ms | — | 2,734.1 ms | −40.5% |
| Total tok/s | 62,943 | +62.7% / +60.7% | 105,718 | +68.0% |
| Goodput | 61.0% | +30.0 / +29.0 个百分点 | 91.75% | +30.75 个百分点 |

Decode 和 Completion 的增幅沿用压测汇总。用表中显示值复算会有少量舍入差异，例如按 76.3 和 126.06 计算，Completion 增幅约为 65.2%。总耗时使用 284.0 和 287.6 s 计算。

### 各阶段的收益和代价

1. **一 → 二，Prefill 上下文并行。** 开启 `--enable-prefill-cp --attn-cp-size 4 --cp-strategy interleave` 后，TTFT 降低 20.7%，Total 提高 20.4%，Completion 从 76.3 升至 90.7 tok/s（+18.8%），总耗时缩短 16.9%，goodput 提高 7.5 个百分点。TPOT 从 4.57 变为 4.61 ms。
2. **二 → 三，P、D 分别选择专家计算后端。** P 改用 `--moe-a2a-backend megamoe` 并调整显存比例，D 保留 W4A16。P95 TTFT 和 P95 E2EL 分别下降 29.7% 和 23.1%，goodput 提高 17.5 个百分点。Total 下降 1.7%，Completion 从 90.7 变为 91.9 tok/s，变化均在跑间波动范围内。TPOT 上升 8.0%。
3. **三 → 四，加入 DFly2 并切换 P 端内核。** TPOT 从 4.98 降至 3.77 ms，降低 24.3%，Decode HM 从 200.9 提高到 265.4 tok/s（+32.1%），Completion 从 91.9 变为 89.4 tok/s。每轮产出约 3.23 token。压测报告的接受率约 69%，对比 SGLang 的 `spec_accept_rate` 前需核对分母。TTFT 上升 11.1%，goodput 下降 6.5 个百分点。平均输出较短，Decode 约占 E2EL 的两成。对照两次基线三，无法确认投机给总耗时带来稳定改善。
4. **四 → 五，独立保存 KDA 状态。** 对照表中 4F，两轮 TTFT 降低 33.8% / 32.7%，Total 提高 38.9% / 37.1%，Completion 从 89.4 升至 120.7 / 117.9 tok/s（+35.1% / +31.9%），goodput 提高 11.5 / 10.5 个百分点。TPOT 上升 3.7% / 2.9%。另一次单变量对照见下节。

## INT8 checkpoint 为什么有效

GLM 的混合注意力需要同时复用 DSA KV 和对应前缀位置的 KDA 递归状态。KDA 快照被淘汰后，即使 KV 仍在，也只能从更早的可用状态继续计算。原先运行中的请求和 Radix Cache 共用 12 个状态槽，独立 INT8 池让缓存快照能更久地保留。

**单变量对照**中，命中率从 58.9% 提高到 75.3%（+16.4 个百分点），新算 token 减少 39.8%，TTFT 降低 37.9%，E2EL 降低 30.6%，吞吐提高 43.9%，goodput 提高 10.5 个百分点，TPOT 上升 1.9%。这组实验的对照起点与总表 4F 的 62.6% 不同。

- **容量与显存。** 24 槽和 64 槽命中率相当，分别额外占用约 0.24 和 0.63 GiB/卡。当前[分配实现](../../python/sglang/srt/mem_cache/mamba_checkpoint_pool.py)从显存余量中申请空间，未在初始 `max_total_num_tokens` 预算中扣除。提高静态显存比例时需核对实际剩余 HBM。
- **并发限制。** 在本次 `extra_buffer`、重叠调度和默认锁策略下，[容量规划](../../python/sglang/srt/mem_cache/kv_cache_configurator.py)按每请求 5 槽计算上限，12 槽最多允许 2 个并发，40 槽允许 8 个。[新请求初始分配](../../python/sglang/srt/mem_cache/kv/state_storage.py)通常为 1 个工作槽和 2 个跟踪槽。规划系数包含峰值余量。增加 checkpoint 数量不会直接提高运行请求上限。
- **收益边界。** 两轮命中率已接近按该数据集和回放顺序估算的可复用比例 75.2%。继续扩池、切换 `state_cost` 或增加 level 3 锚点的预期收益有限。更换并发、会话分布或回放顺序后需要重新测量。

## 基线五之后的内核实验

2026-12-15 至 12-17 的实验在 180 的 `/workspace/dfly2-kernel-opt` 工作树中进行。四项 Prefill 改动和 MegaMoE fork 均未覆盖原始工作树或已安装的 FlashInfer、FlashMLA。当前文档所在分支的运行代码版本为 `22e8aae38a`，复现下列实验还需对应的实验分支。

### Prefill 时间花在哪里

Nsight Systems（nsys）单请求记录取 `prof5` 最后 9 s 的有效窗口。单进程 kernel 累计 5.05 s，接近该请求 TTFT 5.04 s。下表为此窗口的 kernel 耗时构成。

| 部分 | 占比 | 观测 |
|---|---:|---|
| MegaMoE | **43.8%** | 2.21 s，42 层 × 24 个 chunk 共 1,008 次，每层每 chunk 约 2.19 ms |
| Dense GEMM | 18.5% | nvjet 256×128 TNT、160×256 TNN、Marlin |
| KDA / Mamba | 15.8% | 34 层 × 24 个 chunk 共 816 次 |
| 通信 | 7.9% | AllGather 214 ms，ReduceScatter 176 ms |
| Epilogue / 逐元素操作 | 7.1% | 输出处理和逐元素计算 |
| DSA attention 与 indexer | 6.9% | 主要包括 FlashAttnFwdSm90 4.5%、mqa_logits 1.6%、TopK 0.5% |

另一次 Nsight Compute（ncu）单 pass 记录中，MegaMoE 占 40.9%，tensor 指标 29.1%，active warps 18.6%。每 SM 驻留 1 个 CTA，grid 132，block 384，每线程 168 个寄存器，共享内存 233.47 KB。对应 trace 跨度 1,240.65 ms，kernel 累计 571.6 ms，GPU 忙碌时间并集 559.5 ms（45.1%），NCCL 与计算几乎没有重叠。全栈多 pass 采样遇到 `LaunchFailed`，尚未在微基准上补采。

### 四项 Prefill 优化

实验分支为 `kernel-perf/glm53-kda-prefill`，基于 `8b4a5ac46b`。下表的三个 KDA 开关在该实验分支默认开启。FlashMLA 使用后端选择。各项稳态耗时来自同一个 rank 0、8 × 8,192 token 的 Prefill trace 对照。

| 改动与文件 | 实现与开关 | 微基准 | 稳态 trace 耗时 |
|---|---|---|---|
| FlashMLA sparse，`dsa_backend.py`、`dfly_worker_v2.py` | `flash_mla_sparse_fwd` 替换 TileLang DSA Prefill，TopK 宽度补齐到 128 的倍数，空位填 `-1`。允许 BF16 KV 配合 `flashmla_sparse` Prefill 和 `tilelang` Decode | 相对 TileLang 约 1.49× | `main_kernel` 169.4 ms + `CatArrayBatchedCopy` 29.0 ms → `FlashAttnFwdSm90` 89.9 ms，减少 108.5 ms |
| KDA H128，`chunk_delta_h.py` | `SGLANG_KDA_H128=1`。H blockdim 64 → 128，新增 `chunk_gated_delta_rule_fwd_kernel_h_blockdim128` 及封装 `chunk_gated_delta_rule_fwd_h_128` | H kernel 279 → 195.5 µs，整条 KDA 链 776.2 → 约 695 µs | 68.2 → 56.9 ms，减少 11.3 ms |
| QKV 与 L2Norm 融合，`l2norm.py`、`kda.py` | `SGLANG_KDA_QKV_FUSED=1`。`kda_prefill_qkv_l2norm_kernel` 一次完成 strided Q/K/V 物化与 Q/K 归一化，替换 3 次 `contiguous()` 和 2 次 `l2norm_fwd` | 180.9 → 72.4 µs | `direct_copy` 与 `l2norm_fwd` 合计约 48.8 → 18.8 ms，减少 30.0 ms |
| 仅清零填充行，`kda_prefill_graph.py` | `SGLANG_KDA_MASKED_FILL_TRITON=1`。`_kda_zero_padded_rows_kernel` 遇到有效行直接返回，替换全量 `masked_fill` | 43.0 → 10.8 µs | 13.0 → 1.6 ms，减少 11.4 ms |

H100 上的 H128 配置为 `K=V=128`、`BT=64`、`BV=16`、`num_warps=4`、`num_stages=3`，使用一个 FP32 的 `[BV, 128]` 分块。四项合测成功 200/200，接受率记录为 69.1% 和 69.0%。QKV 融合与尾部清零的单项数值对照最大差值均为 0.0。

| Rank 0 稳态 trace | 优化前 | 四项开启 | 变化 |
|---|---:|---:|---:|
| 窗口跨度 | 2,038.3 ms | 1,888.4 ms | −7.35% |
| GPU 忙碌时间并集 | 1,983.8 ms | 1,811.3 ms | **−8.7%** |
| Kernel 累计时间 | 2,020.7 ms | 1,853.9 ms | −8.25% |
| Kernel 调用次数 | 20,887 | 19,633 | −6.0% |

**同栈成对 A/B，200 条请求。** 全程 Total 增加 7.7%，稳态增幅为 3.1%。后续 `prof5 base` 已包含四项优化，Total 平均为 104,092 tok/s，接近本轮 `b5all` 的 104,323 tok/s。单轮端到端差异仍受 3%–8% 的跑间波动影响。

| 指标 | 四项关闭 | 四项开启（`b5all`） |
|---|---:|---:|
| 总耗时 | 300.3 s | 278.8 s |
| Mean TTFT / 稳态 TTFT | 2,210 / 2,167 ms | 2,032 / 2,121 ms |
| Mean TPOT / 稳态 TPOT | 4.11 / 3.87 ms | 3.87 / 3.83 ms |
| Decode HM | 243.4 tok/s | 258.3 tok/s |
| Completion | 115.2 tok/s | 127.7 tok/s |
| Total / 稳态 Total | 96,849 / 100,845 tok/s | 104,323 / 103,986 tok/s |

### MegaMoE fork

实验分支 `kernel-perf/megamoe-no-vprintf`，提交 `fe9b0ad7e0`。在该工作树中，`tools/megamoe_fork/builder.py` 通过 `SGLANG_MEGAMOE_FORK=1` 选择本地实现，设为 `0` 使用原路径。头文件目录为 `tools/megamoe_fork/include/flashinfer/megamoe/`。

1. **移除热路径的 device printf。** `detail/common.cuh` 断言默认只保留 trap。`FI_MEGAMOE_ALLOW_DEVICE_PRINTF` 同时控制断言输出和 `scheduler.cuh` 的 gate 超时输出。
2. **让下一阶段的 B 反量化与 WGMMA 重叠。** `sm90_nvfp4_mega_moe_fused_body.inl` 引入 `kPrefetchDecode` 和 `prefetch_next_decode`，将下一阶段的 packed B 提前解码到对应的 `smem_b` 槽位。寄存器从 168 增至 208，无 spill。该优化覆盖 `m > 256` 的 `bm128 bn128 noswap split-M` 计划，未覆盖小批次和落入小档位的尾块。这里的 split-M 是 `fused` 内核内部的分工方式，部署仍使用 `fused` 家族。

使用有限数值权重的微基准中，输出与基线逐位一致。EP1 耗时从 1,636.13 降至 1,584.77 µs（−3.1%），EP4 从 1,795.62 降至 1,715.49 µs（−4.5%）。

**最终配置的端到端对照。** 在 `prof5` PD 栈上交替启停，每组两轮，每轮均 200/200。前两列为两轮均值，变化按均值计算。最后一列单列最佳一轮，便于对照原日志。

| 指标 | 原路径（`base`） | 最终配置（`fork`） | 变化 | 最佳单跑（`fork2`） |
|---|---:|---:|---:|---:|
| Mean TTFT | 2,048.6 ms | 2,011.4 ms | −1.8% | 2,001 ms |
| Mean E2EL | 2,783.2 ms | 2,734.1 ms | −1.8% | 2,723.8 ms |
| Mean TPOT | 3.84 ms | 3.84 ms | 持平 | 3.84 ms |
| Decode HM | 260.2 tok/s | 260.4 tok/s | +0.1% | 260.5 tok/s |
| Completion | 125.19 tok/s | **126.06 tok/s** | +0.7% | 127.7 tok/s |
| Total | 104,092 tok/s | 105,718 tok/s | +1.6% | 106,035 tok/s |
| Goodput | 90.5% | 91.75% | +1.25 个百分点 | 92.0% |
| 总耗时 | 279.47 s | 275.15 s | −1.5% | 274.33 s |

两轮变化方向一致。按 MegaMoE 占 Prefill 时间的 43.8% 和 EP4 微基准耗时降低 4.5% 粗算，若其他部分不变，Prefill 时间可缩短约 2%。这与 TTFT 降幅量级接近，但整轮增量仍小于跑间波动。当前 `bar.sync` 依赖只留出一级预取窗口。

**待定位的差距。** 服务 trace 中 MegaMoE 每层每 chunk 约 2.19 ms，比 EP4 微基准的 1.72 ms 高约 27%。需要对齐输入规模、专家负载分布与采样条件，拆分 dispatch、L1、L2、epilogue 和 barrier 耗时，并在微基准上补采 ncu 多 pass。

### 回滚或未采用的内核方案

| 方案 | 实验记录与决定 |
|---|---|
| MegaMoE 双累加器 | 224 寄存器预算下，三组 64-float 累加器溢出到本地内存（`REG:168 STACK:208`，462 条 LDL/STL）。记录中 ptxas 将 `wait<1>` 收紧到 `wait 0`，运行挂死，回滚至单级预取 |
| 512 线程独立反量化 | 2,309 µs，相对原生 1,816 µs 慢约 27%，相对带阶段计时的 1,849 µs 慢约 25%。已回滚 |
| 其他 MegaMoE 变体 | 同批对照约 1,849 µs。pipe 1,906、single 1,916、compact 1,935、dec2 2,329、diag 3,675、BM64/BN256/st3 2,031.65 µs，均未采用 |
| KDA `FUSE_DIAGONAL` / `FUSE_RECOMPUTE` | 819–876 µs，高于约 695 µs 的对照 |
| KDA 转置 state 为 `[K, BV]` | H kernel 217.9 µs，且有 BF16 舍入差异 |
| KDA `intra_sub` 寄存器替换 | 102 µs，高于原来的 95 µs。另评估了增大 `inter_solve` 和 `chunk_gla_fwd_kernel_o` 的 BK，均未采用 |

## 部署与复现检查

以下为基线五的关键差异项。完整参数、传输环境和压测阈值见 180 容器内的脚本及 TOML。

| 位置 | 关键设置 |
|---|---|
| P、D 共同 | `--model-path /models/nv-community/GLM-5.3-Flash-NVFP4`，`--tp-size 4`，`--language-only`，`--speculative-algorithm DFLY`，同一份 `GLM-5.3-Flash-DFly2-B6` 配置，`--speculative-draft-model-quantization unquant` |
| P | `--disaggregation-mode prefill`，PCP4 interleave，`--moe-a2a-backend megamoe`，EP4，`--mem-fraction-static 0.93`，`--chunked-prefill-size 8192` |
| P 状态池 | `--max-mamba-cache-size 12 --enable-int8-mamba-checkpoint --int8-mamba-ckpt-size 24` |
| P 内核 | 启动脚本显式导出并在 worker 环境中核对 `SGLANG_FLASHINFER_MEGAMOE_SM90_KERNEL_FAMILY=fused` |
| D | `--disaggregation-mode decode`，TP4 W4A16 Marlin，仅 D 加载完整草稿权重。保持 `SGLANG_DFLY_DCUT=0`、`SGLANG_OPT_DFLY_KDA_COMMIT_OVERLAP=0` 和 `SGLANG_OPT_DFLY_SHARDED_GREEDY_LOGITS=0` |

P 端只读取草稿配置并在最后一个 chunk 交接 DFly2 seed，对应 `9c3466047d` 和 `2538ee62ba`。提交 `8b4a5ac46b` 增加 PCP → TP 交接和 P 端 CP 与 MegaMoE EP 的组合支持。

### 稳定性与显存

| 情况 | 观察及处理 |
|---|---|
| MegaMoE `split` | 早期 P 端 0.93 的 4 跑中有 3 跑崩溃。专项记录中 L1 的 CTA 92/93 loader 停在 `empty[2]`，另有 Xid 43 和 L2 活跃时的转储。后续 0.88 也曾复现。现有证据无法确认所有故障共享同一个底层原因 |
| 改用 `fused` | 绕开上述 split 内核。Prefill 内核吞吐约低 6.3%，记录中的两次 200 条运行未见 Xid。基线五的 0.93 仅适用于这一已测组合，仍需复查显存和稳定性 |
| P 端 KV 扩容 | 早期从 0.88 提至 0.93 多约 357k KV token，命中率仅从 61.5% 提至 62.9%。该对照仍受 KDA checkpoint 容量限制 |
| 早期双端 W4A8 + DFly2 | 该配置每卡加载阶段显存占用增加约 8.74 GB，另有约 3.21 GB 对称缓冲。P 端曾出现 `total_rest_memory = −6.67 GB`，D 端 KV 从 1,529,856 降至 100,608 token，放不下一条 143k 请求。后续异构部署避免了这一组合 |
| 只重启 Decode | 该机曾出现 D 端每卡残留 15,882 MiB、重启后 KV 从 1,271,296 降至 54,272 token。切换实验时优雅停止整个 PD 栈，确认专用卡回到 0 MiB，重启后核对各端 `max_total_num_tokens` |

### 其他未采用的方案

| 方案 | 观察及决定 |
|---|---|
| 双端 W4A8 | D 端 EP4 时 TPOT 达 8.52 ms，保留 D 端 W4A16 |
| KDA commit overlap（`c97f712c7b`） | TPOT / ITL 仅 −0.7% / −0.3%。两组命中率为 58.9% / 62.0%，端到端吞吐 +6.9% 无法独立归因 |
| 词表分片 greedy verify（`b824fa12ac`） | 部分测试中 c=2/4/8 的 TPOT 分别降低 1.4% / 2.8% / 3.4%，未观察到稳定端到端收益 |
| D-Cut（`22e8aae38a`） | c=2 时 Auto 的 TPOT 从 3.89 升至 4.89 ms。c=8 时原始、全保留、Auto 分别为 2.98、3.89、4.12 ms。保持关闭 |
| 16k Prefill chunk | 吞吐 +3.3%，Prefill 吞吐持平，显存余量不足 1 GiB。保留 8k |
| HiCache | 当前[参数校验](../../python/sglang/srt/arg_groups/mamba_hook.py)禁止与 INT8 Mamba checkpoint 同开 |
| 并发扫描 | c=4 时 TTFT 6,042 ms、goodput 48%。c=8 时 TTFT 20,879 ms、goodput 3%。本次长输入负载选择 c=2 |

## PD 和混合部署的比较边界

另一次混合部署使用单实例 TP4、4 卡、无投机、输入 2,048、输出 512、并发 8。该组内 W4A8 相对 W4A16 的 TTFT 降低 31.4%，TPOT 增加 34.8%，总吞吐下降 21.5%，KV 容量下降 62%。

PD 允许 P、D 独立选择专家计算后端。上文的 **+68.0% 吞吐** 对比的是两套 8 卡 PD 配置，包含并行策略、缓存、投机和内核等多项变化。评估 PD 相对混合部署的净收益，还需在相同 GPU 预算、相同输入输出分布和并发下补跑混合部署。

## 180 容器内的实验资料

以下路径来自 `gq` 容器的实验记录。相对路径以实验仓库为根，`/tmp` 下的文件可能随环境清理失效。

| 用途 | 路径 |
|---|---|
| 完整基线记录 | `docs/2026-12-11-glm53-flash-nospec-pd-baseline.md` |
| 死锁专项 | `docs/2026-12-12-glm53-split-l1-cluster-deadlock.md` |
| 压测配置与结果 | `/workspace/perf-benchmark/*.toml`、`/workspace/perf-benchmark/results/*_dynamic.{db,csv}` |
| PD 启停 | `/tmp/stack_up_prof5_clean.sh`、`/tmp/stop_pd.sh` |
| 角色脚本 | `/tmp/pd_prefill_prof5.sh`、`/tmp/pd_decode_kda.sh`、`/tmp/pd_router.sh` |
| 基线五及 fork 日志 | `/tmp/bench_prof5_{base1,base2,fork1,fork2}.final.log`、`/tmp/bench_prof5_*.log`、`/tmp/bench_b5prof.log`、`/tmp/bench_b5all.log` |
| 12 月 8 日混合部署 | `/tmp/std_w4a8.log`、`/tmp/std_w4a16.log`、`/tmp/standalone_w4a8.sh`、`/tmp/standalone_w4a16.sh` |
| Nsight Systems | `/tmp/nsys_dsa_prefill.nsys-rep`、`/tmp/nsys_dsa_prefill.sqlite` |
