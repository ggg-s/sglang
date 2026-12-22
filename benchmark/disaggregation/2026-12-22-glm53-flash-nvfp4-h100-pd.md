# GLM-5.3-Flash-NVFP4 在 8×H100 上的 PD 分离实验

2026-12-22 整理 · 180 单机 · LongCodeBench 原生 200 条 · 并发 2

**复现实验建议从基线五开始。** Prefill 使用 PCP4、W4A8 MegaMoE `fused` 和 24 槽 INT8 KDA checkpoint，Decode 使用 TP4、W4A16 和 DFly2 B6。两轮吞吐分别为 102,429 和 101,121 tok/s，goodput 为 91% 和 90%。最大的单项收益来自保留更多可复用的 KDA 状态。

后续实验加入四项 Prefill 优化和 MegaMoE fork，平均达到 **Total 105,718 tok/s、TTFT 2,011.4 ms、TPOT 3.84 ms、goodput 91.75%**。按平均 TPOT 折算，单请求 Decode 速度约为 **260.4 tok/s**。这些改动的端到端增量小于历史跑间波动。复现这一组还需要 180 上的实验代码。

## 实验口径

| 项目 | 设置 |
|---|---|
| 硬件与拓扑 | NVIDIA H100 SXM 80 GB × 8，单机 1P1D，Prefill GPU 0–3、Decode GPU 4–7，各 TP4，SMG 路由端口 31000 |
| 模型 | `/models/nv-community/GLM-5.3-Flash-NVFP4`，`--language-only` |
| 输入与采样 | LongCodeBench 原生 200 条，平均输入约 145k token、输出约 175 token，`seed=2024`，`per_user_replay`，遇 EOS 停止 |
| 指标 | TTFT 为首 token 延迟，TPOT 为每个输出 token 的平均耗时，E2EL 为端到端延迟。Total tok/s 包含输入和输出。命中率按输入 token 计。goodput 沿用原压测 TOML 的达标口径 |
| 判读 | 跑间波动约 ±8%，TPOT 相对稳定。本记录将耗时差不足 8%、命中率差不足 4.6 个百分点视为证据不足。这是经验阈值，不代表统计置信区间 |

表中耗时单位为秒，延迟单位为毫秒。斜线分隔两轮结果，破折号表示未记录。除单独注明外，每组沿用上一组的设置。

## 五组基线

| 组别 | 主要变化 | 总耗时 | Mean TTFT | Mean TPOT | Decode TPS（折算） | 命中率 | Total tok/s | Goodput |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 一 | P、D 均为 TP4 W4A16 Marlin，自动显存比例，无投机 | 462.14 | 3,673 | 4.57 | 218.8 | — | 62,943 | 61.0% |
| 二 | P 开 PCP4 interleave | 383.97 | 2,914 | 4.61 | 216.9 | — | 75,757 | 68.5% |
| 三 | P 改 W4A8 MegaMoE EP4，静态显存比例 0.88，D 保留 W4A16 | 390.51 | 2,887 | 4.98 | 200.8 | 61.5% | 74,491 | 86.0% |
| 四（4F） | 两端启用 DFly2，D 加载草稿权重，P 固定 `fused` 并提高到 0.93 | 394.5 | 3,207 | 3.77 | 265.3 | 62.6% | 73,742 | 79.5% |
| **五** | **P 增加 24 槽 INT8 checkpoint** | **284.0 / 287.6** | **2,123 / 2,159** | 3.91 / 3.88 | 255.8 / 257.7 | **75.2% / 75.4%** | **102,429 / 101,121** | **91.0% / 90.0%** |

**Decode TPS 的口径**为 `1000 / Mean TPOT (ms)`，单位为 tok/s，用于估算单个请求在首 token 之后的生成速度。对平均耗时取倒数与逐请求计算 TPS 再求平均通常有差异。服务端聚合 Decode TPS 需要同一时间窗内 D 端实际生成的 token 数和统计时长。现有汇总未提供该项实测，不能直接将折算值乘以并发数。

基线三复跑耗时 423.0 s。基线五两轮耗时由各自的 RPS 按 200 条请求反推。原记录将成功数记为 200/200，未分列两轮计数。基线四采用 4F。早期使用 `split` 的第四组（P/D 静态显存比例 0.88/0.85）耗时 403.79 s，TTFT 3,309 ms，TPOT 3.76 ms，折算 Decode TPS 为 266.0 tok/s，goodput 81.5%。

### 相对基线一的累计变化

| 指标 | 基线一 | 基线五两轮相对变化 | 最终 fork 均值 | 最终相对变化 |
|---|---:|---:|---:|---:|
| 总耗时 | 462.14 s | −38.5% / −37.8% | 275.15 s | −40.5% |
| Mean TTFT | 3,673 ms | −42.2% / −41.2% | 2,011.4 ms | −45.2% |
| Mean TPOT | 4.57 ms | −14.4% / −15.1% | 3.84 ms | −16.0% |
| 单请求 Decode TPS（折算） | 218.8 tok/s | +16.9% / +17.8% | 260.4 tok/s | +19.0% |
| Mean E2EL | 4,593.37 ms | — | 2,734.1 ms | −40.5% |
| Total tok/s | 62,943 | +62.7% / +60.7% | 105,718 | +68.0% |
| Goodput | 61.0% | +30.0 / +29.0 个百分点 | 91.75% | +30.75 个百分点 |

### 各阶段的收益和代价

1. **一 → 二，Prefill 上下文并行。** 开启 `--enable-prefill-cp --attn-cp-size 4 --cp-strategy interleave` 后，TTFT 降低 20.7%，吞吐提高 20.4%，总耗时缩短 16.9%，goodput 提高 7.5 个百分点。TPOT 从 4.57 变为 4.61 ms。
2. **二 → 三，P、D 分别选择专家计算后端。** P 改用 `--moe-a2a-backend megamoe` 并调整显存比例，D 保留 W4A16。P95 TTFT 和 P95 E2EL 分别下降 29.7% 和 23.1%，goodput 提高 17.5 个百分点。总吞吐下降 1.7%，处于跑间波动范围内，TPOT 上升 8.0%。
3. **三 → 四，加入 DFly2 并切换 P 端内核。** TPOT 从 4.98 降至 3.77 ms，降低 24.3%，折算 Decode TPS 从 200.8 提高到 265.3 tok/s（+32.1%）。每轮产出约 3.23 token。压测报告的接受率约 69%，对比 SGLang 的 `spec_accept_rate` 前需核对分母。TTFT 上升 11.1%，goodput 下降 6.5 个百分点。平均输出较短，Decode 约占 E2EL 的两成。对照两次基线三，无法确认投机给总耗时带来稳定改善。
4. **四 → 五，独立保存 KDA 状态。** 对照表中 4F，两轮 TTFT 降低 33.8% / 32.7%，吞吐提高 38.9% / 37.1%，goodput 提高 11.5 / 10.5 个百分点。TPOT 上升 3.7% / 2.9%。另一次单变量对照见下节。

## INT8 checkpoint 为什么有效

GLM 的混合注意力需要同时复用 DSA KV 和对应前缀位置的 KDA 递归状态。KDA 快照被淘汰后，即使 KV 仍在，也只能从更早的可用状态继续计算。原先运行中的请求和 Radix Cache 共用 12 个状态槽，独立 INT8 池让缓存快照能更久地保留。

**单变量对照**中，命中率从 58.9% 提高到 75.3%（+16.4 个百分点），新算 token 减少 39.8%，TTFT 降低 37.9%，E2EL 降低 30.6%，吞吐提高 43.9%，goodput 提高 10.5 个百分点，TPOT 上升 1.9%。这组实验的对照起点与总表 4F 的 62.6% 不同。

- **容量与显存。** 24 槽和 64 槽命中率相当，分别额外占用约 0.24 和 0.63 GiB/卡。当前[分配实现](../../python/sglang/srt/mem_cache/mamba_checkpoint_pool.py)从显存余量中申请空间，未在初始 `max_total_num_tokens` 预算中扣除。提高静态显存比例时需核对实际剩余 HBM。
- **并发限制。** 在本次 `extra_buffer`、重叠调度和默认锁策略下，[容量规划](../../python/sglang/srt/mem_cache/kv_cache_configurator.py)按每请求 5 槽计算上限，12 槽最多允许 2 个并发，40 槽允许 8 个。[新请求初始分配](../../python/sglang/srt/mem_cache/kv/state_storage.py)通常为 1 个工作槽和 2 个跟踪槽。规划系数包含峰值余量。增加 checkpoint 数量不会直接提高运行请求上限。
- **收益边界。** 两轮命中率已接近按该数据集和回放顺序估算的可复用比例 75.2%。继续扩池、切换 `state_cost` 或增加 level 3 锚点的预期收益有限。更换并发、会话分布或回放顺序后需要重新测量。

## 基线五之后的内核实验

下表记录 12 月 15–17 日的实验。微基准、GPU trace 和端到端结果分别比较。

| 实验 | 实现 | 结果 |
|---|---|---|
| 四项 Prefill 优化 | FlashMLA sparse 替换 TileLang DSA，KDA H blockdim 64 → 128，融合 strided QKV 与 L2Norm，zero-tail 早退 | Trace busy 时间 1,983.8 → 1,811.3 ms（−8.7%）。`b5all` 104,323 与 `prof5 base` 104,092 tok/s 接近 |
| MegaMoE fork | 实验提交 `fe9b0ad7e0`，`SGLANG_MEGAMOE_FORK=1`。移除热路径 device printf，在 fused split-M non-swap 路径重叠解码与预取 | 微基准耗时降低 4.5%。200 条 A/B 中 TTFT 2,048.6 → 2,011.4 ms（−1.8%），E2EL −1.8%，吞吐 +1.6%，goodput 90.5% → 91.75% |
| 最佳单跑 `fork2` | 基线五叠加上述两组改动 | 274.33 s，TTFT 2,001 ms，TPOT 3.84 ms，E2EL 2,723.8 ms，106,035 tok/s，goodput 92.0% |

整理时本地分支的代码版本为 `22e8aae38a`。此处的 fork 提交和四项优化来自 180 的实验环境。仅检出该版本并设置 fork 环境变量无法复现最终组。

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
| MegaMoE 变体 | 224 寄存器 double-accum 出现 spill 和 `wait<1>` 挂死。512 线程解耦反量化慢约 27%。均已回滚 |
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
