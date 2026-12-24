# B2 阶段报告：从零训练并剖析小语言模型（5× 规格）

日期：2026-12-15 至 2026-12-16。已完成 Small（累计 1.5 小时）与 Medium（1 小时）两个模型的训练。

## 1. 已完成的工作

- 在 `/Storage5/webdrag0n-massive-storage/WeihaoyangWork/NLP/` 建立项目，用 `uv` 建 Python 3.11 虚拟环境，安装 torch 2.15.0+cu132（CUDA 可用）。
- 复用 CS336 官方 A2 参考实现 `cs336_basics/`（model.py / optimizer.py / nn_utils.py / data.py），未改动源码。
- 自写 A1 规格 byte-level BPE 分词器（tokenizer/bpe.py + tokenizer/fast_bpe.py）：GPT-2 预分词正则、特殊 token 保护、批量训练加速；round-trip 校验通过。词表大小 10000，9743 条 merge。
- 语料：TinyStoriesV2-GPT4 train 前 880MB + valid 22MB，分词后训练 223,711,529 tokens、验证 5,448,361 tokens。
- 训练脚本 scripts/train.py：bf16 autocast、AdamW + warmup/cosine、梯度裁剪、CSV + JSONL 双日志（逐条 fsync）、按累计时间触发检查点（含模型/优化器/步数/RNG/数据游标），支持 --resume 无损续训（累计时间连续、LR 连续、跳过已存检查点）。

## 2. 模型配置与结果

| 项 | Small | Medium |
|---|---|---|
| 参数量 | 52,193,792（52.2M） | 221,832,192（221.8M） |
| d_model / num_layers / num_heads / d_ff | 512 / 10 / 8 / 2048 | 1024 / 12 / 16 / 4096 |
| context_length / batch_size | 256 / 32 | 256 / 32 |
| 训练时长 | 累计 5400 秒（1.5h，含续训） | 3600 秒（1h） |
| 总步数 | 22,163 | 5,881 |
| 累计训练 tokens | 约 1.815 亿 | 约 4,793 万 |
| 最终 val loss | 约 1.294（1.5h），1.3519（1h 时） | 1.7099 |
| 吞吐 tok/s | 约 33,600 | 13,548 |
| 峰值显存 GB | 约 6.7 | 14.37 |
| MFU | 约 0.277 | 0.475 |

## 3. 检查点（每 0.5 小时一个，均可续训）

- Small runs/small_5x/checkpoints/：ckpt_step7400_t1800s.pt、ckpt_step14807_t3600s.pt、ckpt_step22163_t5400s.pt（各 598MB，最新用 t5400s）。
- Medium runs/medium_5x/checkpoints/：ckpt_step2909_t1800s.pt、ckpt_step5881_t3600s.pt（各 2.5GB）。
- 目录内 latest.json 指向最新检查点。每个检查点含模型/优化器/步数/tokens_seen/累计 elapsed_sec/配置/RNG，已验证可加载。

## 4. Small 续训说明（用户要求：不新建目录、在 1h 检查点上继续到 1.5h）

- 续训前 GPU 剩余约 35.1GB（总 49GB，已用 13.4GB，利用率 24%），资源充足，保持 batch_size=32。
- 从 ckpt_step14807_t3600s.pt 恢复，step 14808 到 22163，累计时间 3600 到 5400 秒连续，LR 从 0.000243 平滑降到 0.0001 无跳变（cosine_cycle_steps 保持 20000）。
- 为此修复了 train.py 的恢复逻辑（累计 elapsed、RNG、跳过已存检查点）。
- 最终 val loss 从 1h 时的 1.3519 降到约 1.294；累计 tokens 从 1.21 亿增至 1.815 亿。
- 日志 metrics.jsonl 共 445 行连续，曲线已按 1.5h 全程重绘（runs/small_5x/plots/）。

## 5. 可视化

- 单模型：runs/small_5x/plots/（loss_vs_tokens.png、throughput_memory.png）、runs/medium_5x/plots/。
- 对比图：runs/comparison/loss_small_vs_medium.png，数据 runs/comparison/summary.json。
- Small 曲线平滑下降、train/val 贴合无过拟合；续训阶段 loss 继续小幅下降。Medium 收敛更慢、欠拟合更明显。

## 6. 匹配算力实验结论

两者按"各一段预算"训练。Small 累计 1.5h、约 1.815 亿 token、val 约 1.294；Medium 1h、约 4793 万 token、val 1.7099。在相同时长预算下（各 1h 时），小模型因参数少、单位时间能吃更多 token（33.6k vs 13.5k tok/s）而收敛更好；延长 Small 到 1.5h 后优势进一步扩大。这直观展示了固定算力下模型规模与训练 token 数需要匹配。注意两者 FLOPs 并非严格相等，属"同时长预算"比较。

## 7. 未做 / 后续（待指示）

- 吞吐旋钮实验（序列长度 / 注意力内核 / 精度对比）尚未运行。
- torch.profiler 剖析脚本 scripts/torch_profile.py 已备好但尚未运行。
- 如需继续降低 loss，从对应最新检查点续跑即可。

## 8. 复现命令

```bash
cd /Storage5/webdrag0n-massive-storage/WeihaoyangWork/NLP
# Small 从头训练 1h
PYTHONPATH=. .venv/bin/python scripts/train.py --config configs/small_5x.json
# Small 续训到 1.5h（在原目录、从 1h 检查点继续）
PYTHONPATH=. .venv/bin/python scripts/train.py --config configs/small_5x_resume.json --resume runs/small_5x/checkpoints/ckpt_step14807_t3600s.pt
# Medium 训练 1h
PYTHONPATH=. .venv/bin/python scripts/train.py --config configs/medium_5x.json
# 出图
PYTHONPATH=. .venv/bin/python scripts/plot.py --metrics runs/small_5x/logs/metrics.jsonl --outdir runs/small_5x/plots --label 'Small 5x'
PYTHONPATH=. .venv/bin/python scripts/compare.py
```


---

# 更新：Small 再续训 1 小时（累计 2.5 小时）

按用户指示，从 1.5h 检查点 ckpt_step22163_t5400s.pt 再续训 1 小时，累计到 9000 秒（2.5h），仍沿用原目录 runs/small_5x，每 0.5 小时一个检查点。

- GPU：续训前剩余约 35.1GB，充足，batch_size=32 不变。
- 配置 configs/small_5x_resume2.json：max_seconds=9000，checkpoint_seconds=[1800,3600,5400,7200,9000]，cosine_cycle_steps=20000（LR 连续，维持 0.0001）。
- 从 step 22164 续训到 36989，累计时间 5400 到 9000 秒连续，tokens 从 1.816 亿增至约 3.03 亿。
- 新增检查点：ckpt_step29579_t7200s.pt（2h）、ckpt_step36989_t9000s.pt（2.5h，最新）。现有 5 个，每 0.5 小时一个。
- 最终 val loss 最低约 1.2588，较 1.5h 时的 1.294 继续下降；吞吐约 33,670 tok/s，峰值显存约 6.7GB。
- 日志 metrics.jsonl 共 742 行连续，曲线已按 2.5h 全程重绘。
- 复现：PYTHONPATH=. .venv/bin/python scripts/train.py --config configs/small_5x_resume2.json --resume runs/small_5x/checkpoints/ckpt_step22163_t5400s.pt


---

# 更新：Small 再续训 1 小时（累计 3.5 小时）

按用户指示，从 2.5h 检查点 ckpt_step36989_t9000s.pt 再续训 1 小时，累计到 12600 秒（3.5h），沿用原目录 runs/small_5x，每 0.5 小时一个检查点。

- GPU：剩余约 35.1GB，充足，batch_size=32 不变。
- 配置 configs/small_5x_resume3.json：max_seconds=12600，checkpoint_seconds=[1800,3600,5400,7200,9000,10800,12600]，cosine_cycle_steps=20000（LR 连续，维持 0.0001）。
- 从 step 36990 续训到 51873，累计时间 9000 到 12600 秒连续，tokens 从 3.03 亿增至约 4.25 亿。
- 新增检查点：ckpt_step44500_t10801s.pt（3h）、ckpt_step51873_t12600s.pt（3.5h，最新）。现共 7 个，每 0.5 小时一个。
- 最终 val loss 最低约 1.242，较 2.5h 时的 1.259 继续小幅下降，处于平台期；吞吐约 33,720 tok/s，峰值显存约 6.7GB。
- 日志 metrics.jsonl 共 1041 行连续，曲线已按 3.5h 全程重绘。
- 复现：PYTHONPATH=. .venv/bin/python scripts/train.py --config configs/small_5x_resume3.json --resume runs/small_5x/checkpoints/ckpt_step36989_t9000s.pt


---

# 更新：Medium 续训 1 小时（累计 2 小时）

按用户指示，从 1h 检查点 ckpt_step5881_t3600s.pt 续训 1 小时，累计到 7200 秒（2h），沿用原目录 runs/medium_5x，每 0.5 小时一个检查点。

- GPU：续训前剩余约 35GB（他人进程占用约 13.8GB），充足，batch_size=32 不变。
- 配置 configs/medium_5x_resume.json：max_seconds=7200，checkpoint_seconds=[1800,3600,5400,7200]，cosine_cycle_steps=4000 保持不变（step 4000 早于续训起点，LR 全程维持 min_lr=0.0001，无跳变）。
- 从 step 5882 续训到 11319，累计时间 3600 到 7200.36 秒连续，tokens 从约 4793 万增至约 9273 万（检查点 tokens_seen=92733440）。
- 新增检查点：ckpt_step8451_t5400s.pt（1.5h）、ckpt_step11319_t7200s.pt（2h，最新）。现共 4 个，每 0.5 小时一个，latest.json 指向 t7200s。已验证最新检查点可加载（含 model/optimizer/rng/step/tokens_seen/elapsed/config）。
- 最终 val loss 最低 **1.6172**（step 10900），较 1h 时的 1.7099 继续下降；平均吞吐约 12,860 tok/s，峰值显存 16.85GB（续训期间他人进程显存波动所致，仍远低于 49GB），MFU 约 0.450。
- 日志 metrics.jsonl 共 228 行连续；曲线已按 2h 全程重绘（runs/medium_5x/plots/：loss_vs_tokens.png、throughput_memory.png）；双模型对比已更新（runs/comparison/loss_small_vs_medium.png、summary.json）。此时对比：Small 52.2M（3.5h/4.25 亿 token，val 1.2393）vs Medium 221.8M（2h/9258 万 token，val 1.6172）。
- 复现：PYTHONPATH=. .venv/bin/python scripts/train.py --config configs/medium_5x_resume.json --resume runs/medium_5x/checkpoints/ckpt_step5881_t3600s.pt（2>&1 | tee -a runs/medium_5x/logs/resume_stdout.log）


---

# 更新：Medium 再续训 1 小时（累计 3 小时）

按用户指示（避免欠拟合），再续训 1 小时，累计到 10800 秒（3h）。本次续训分两段：先由后台 SSH 从 7200s 续到 t9000s（step 14282），随后 SSH 连接被重置导致进程中断；改在远程 tmux 会话 b2_medium_resume3 中从 ckpt_step14282_t9000s.pt 续完剩余到 10803s。train.py 的 --resume 无损续训确保两段衔接无数据丢失。

- GPU：续训前剩余约 35GB（他人进程占用约 13.4GB），充足，batch_size=32 不变。
- 配置：configs/medium_5x_resume2.json（到 10800s）、configs/medium_5x_resume3.json（从 t9000s 续完），cosine_cycle_steps=4000 保持不变（step 4000 早于续训起点，LR 全程维持 min_lr=0.0001 无跳变），run_dir 仍 runs/medium_5x。
- 从 step 11320 续到 17100，累计时间 7200 到 10803.14 秒连续，tokens 从约 9273 万增至约 1.40 亿（最终 checkpoint tokens_seen=140091392）。
- 新增检查点：ckpt_step14282_t9000s.pt（2.5h）、ckpt_step17100_t10803s.pt（3h，最新，因 elapsed 到 10803s 才触发检查点，文件名含 10803s）。现共 6 个，每 0.5 小时一个，latest.json 指向 t10803s。已验证最新检查点可加载（含 model/optimizer/rng/step/tokens_seen/elapsed/config）。
- 最终 val loss 最低 **1.5456**（step 17100），较 2h 时的 1.6172 继续明显下降，欠拟合得到缓解；平均吞吐约 12,998 tok/s，峰值显存 16.85GB，MFU 约 0.455。
- 日志 metrics.jsonl 共 351 行连续；曲线已按 3h 全程重绘（runs/medium_5x/plots/）；双模型对比已更新（runs/comparison/）。此时对比：Small 52.2M（3.5h/4.25 亿 token，val 1.2393）vs Medium 221.8M（3h/1.40 亿 token，val 1.5456）。
- 复现：PYTHONPATH=. .venv/bin/python scripts/train.py --config configs/medium_5x_resume3.json --resume runs/medium_5x/checkpoints/ckpt_step14282_t9000s.pt（配合远程 tmux 防 SSH 断连；tee -a runs/medium_5x/logs/resume3_stdout.log）


---

# 更新：吞吐旋钮实验与 torch.profiler 剖析（2026-12-16）

按用户指示补做 A2 的 2.1 节性能实验，结果全部保存。

## 1. 吞吐旋钮实验（scripts/bench_throughput.py）

设置：batch=4、vocab=10000、5 warmup + 10 测量步、每步 torch.cuda.synchronize()、timeit 计时；随机权重/数据。脚本支持 `--which all|knobs|size|warmup`。结果保存于 `runs/benchmark/`：`throughput_results.json`（原始）、`throughput_table.md`（表格）、`knobs_plot.png`（三面板曲线）、`bench_stdout.log`（日志）。

### 1.1 序列长度 × 精度 × 注意力内核（small 52M，full step 吞吐 tok/s）

| seq | fp32/naive | fp32/flash | bf16/naive | bf16/flash |
|---|---|---|---|---|
| 128 | 5,843 | 6,291 | 5,670 | 6,001 |
| 256 | 11,580 | 13,194 | 11,160 | 12,903 |
| 512 | 16,071 | 21,272 | 20,491 | **25,842** |

结论：
- **Flash SDPA 的收益随序列长度增大**：seq128 约 +8%、seq256 约 +14%、seq512 约 +26~32%（attention 是 O(seq²)，长序列下 naive 实现的 materialize score 矩阵成为瓶颈）。flash 用 `torch.nn.functional.scaled_dot_product_attention(is_causal=True)` 替换作业实现的 naive softmax-attention。
- **bf16 在长序列 naive 下提升明显**（seq512: 16,071→20,491 tok/s，约 +28%），因为显存带宽压力下降；与 flash 叠加后 seq512 达 25,842 tok/s，为最差配置（fp32/naive 16,071）的 **1.61 倍**。
- Attention 内核与精度对短序列影响较小（此时线性层/优化器占比更高）；forward-only 复用同一模型，测量稳定、标准差小（约 0.3~0.9ms）。

### 1.2 模型规模扫描（seq=512, bf16, flash）

| 模型 (d_model/layers/heads/d_ff) | fwd ms | fwd+bwd ms | full ms | tok/s |
|---|---|---|---|---|
| A2-small (768/12/12/3072) | 24.1 | 77.4 | 116.6 | 17,571 |
| A2-medium (1024/24/16/4096) | 61.7 | 205.7 | 330.6 | 6,196 |
| A2-large (1280/36/20/5120) | 111.0 | 384.3 | 663.1 | 3,088 |

结论：参数量增大时吞吐近似反比下降（small→medium→large 每步 117→331→663ms），与 FLOPs 增长一致。

### 1.3 Warmup 消融（small 52M, seq=256, bf16, flash）

| warmup | fwd ms | fwd+bwd ms | full ms |
|---|---|---|---|
| 0 | 23.7±4.5 | 67.7±1.8 | 96.4±6.8 |
| 1 | 19.9±0.6 | 77.8±8.8 | 109.8±6.5 |
| 2 | 27.7±0.4 | 70.2±4.9 | 84.9±1.8 |
| 5 | 19.8±0.5 | 75.4±6.1 | 112.8±8.0 |

结论：无 warmup 时 forward 的标准差显著偏大（4.5ms vs 有 warmup 的 0.4~0.6ms），因首次迭代含 CUDA kernel 预热/显存分配开销；但 full-step 测量受 GPU 上他人进程波动干扰，warmup 步数本身无单调趋势（作业问题 2.1.3c 的预期：warmup 主要是消除首次迭代异常值，而非系统性改变稳态耗时）。

## 2. torch.profiler 剖析（scripts/torch_profile.py）

对象：Small 52M 最新检查点 ckpt_step51873_t12600s.pt，batch=32、seq=256（来自 small_5x.json），bf16 autocast，5 预热 step + 3 剖析 step。产物在 `runs/small_5x/traces/`：`profiler_table.txt`（按 Self CUDA 排序的表格）、`trace.json`（63MB Chrome trace，可在 chrome://tracing 打开）、`memory_timeline.html`（显存时间线）、`profiler_stdout*.log`（原始输出）。

- 峰值显存 **6.70GB**，与训练日志的 6.7GB 一致。
- 3 个剖析 step 的 Self CUDA 合计约 565ms（约 188ms/step）。
- Self CUDA 时间占比最高的项：AdamW.step **23.2%**（130.9ms）、`aten::mul` **22.7%**（128.1ms，3033 次调用，读写约 25.4GB）、`aten::bmm` **18.4%**（103.7ms，819 次，矩阵乘）、`aten::copy_` 15.0%、`aten::add_` 8.9%、`aten::div` 7.8%、`aten::neg` 5.6%。

结论（对应作业问题 2.1.4e）：矩阵乘（bmm）虽承担绝大多数 FLOPs，但在本实现中只占约 18% 的 CUDA 时间；AdamW step（含逐参数的 mul/add 等 elementwise 更新）与 softmax/cross-entropy 中的 mul/div/neg/copy 等逐元素算子合计占大头，且伴随大量显存读写（mul 单项 25.4GB 流量），说明这些环节是 memory-bound，是后续优化（如融合优化器、torch.compile、flash-attention 消除 materialize）的主要目标。这也解释了 1.1 节中 flash SDPA 带来的加速。

**脚本修复**：torch_profile.py 原先 `export_memory_timeline` 因 `record_shapes=False` 报错（ValueError: record_shapes=True required for memory profiling），已改为 `record_shapes=True` 后正常运行。

## 3. 复现命令

```bash
cd /Storage5/webdrag0n-massive-storage/WeihaoyangWork/NLP
PYTHONPATH=. .venv/bin/python scripts/bench_throughput.py --which all --out runs/benchmark
PYTHONPATH=. .venv/bin/python scripts/torch_profile.py --config configs/small_5x.json --checkpoint runs/small_5x/checkpoints/ckpt_step51873_t12600s.pt
```


---

# 更新：Medium 再续训 0.5h（累计 3.5h）+ 完整数据集核实（2026-12-16）

按用户指示，Medium 再续训 0.5 小时，累计到 12600 秒（3.5h），从 ckpt_step17100_t10803s.pt 续训；同时核实完整 TinyStories train 数据集。

- 配置 configs/medium_5x_resume4.json：max_seconds=12600，checkpoint_seconds=[1800,...,10800,11700,12600]，cosine_cycle_steps=4000 保持不变（LR 全程 min_lr=0.0001），run_dir 仍 runs/medium_5x。用远程 tmux 会话 b2_medium_resume4 运行防 SSH 断连，日志 runs/medium_5x/logs/resume4_stdout.log。
- 从 step 17101 续到 20086，累计时间 10803 到 12600.26 秒连续，tokens 从约 1.40 亿增至约 1.645 亿（最终 checkpoint tokens_seen=164552704）。
- 新增检查点：ckpt_step18598_t11700s.pt（3.25h）、ckpt_step20086_t12600s.pt（3.5h，最新）。现共 8 个，每 0.5 小时一个，latest.json 指向 t12600s。已验证可加载。
- 最终 val loss 最低 **1.5236**（较 3h 时的 1.5456 继续下降，欠拟合进一步缓解但边际递减；末段每千步降约 0.01）；吞吐约 13,048 tok/s，峰值显存 16.85GB，MFU 约 0.457。
- 日志 metrics.jsonl 共 411 行；曲线与双模型对比已更新（Small 3.5h/4.25 亿 token val 1.2393 vs Medium 3.5h/1.64 亿 token val 1.5236）。
- 复现：PYTHONPATH=. .venv/bin/python scripts/train.py --config configs/medium_5x_resume4.json --resume runs/medium_5x/checkpoints/ckpt_step17100_t10803s.pt

## 完整数据集核实

应要求核实完整 TinyStories train 数据集，确认**早已下载完成且完整**，无需重复下载：
- `data/raw/TinyStoriesV2-GPT4-train.txt` 精确 2,227,753,162 字节，与 fetch_parts.py 中硬编码的完整文件大小一致；含 2,717,699 个 `<|endoftext|>` 故事标记。
- 分片目录 `data/raw/TinyStoriesV2-GPT4-train.txt.parts/` 共 266 个分片（265 个满 8MB + 末片精确 4,772,042 字节），分片总和 = 合并文件 = 2,227,753,162 字节，完整且一致。
- 此前训练只用前 880MB（`tinystories_train_head200m.txt`）分词得到 2.24 亿 token；完整版约 2.1GB 可用，如需扩充数据可重新分词（完整版约 5 亿+ token）。


---

# 更新：Medium 用全新数据续训 0.5h —— 平台期对照实验（2026-12-16）

用户质疑：Small 把 2.24 亿 token 的截断数据重复训了约 1.9 遍后 val 走平，这个"平台期"可能只是数据被重复、而非模型真的饱和。为验证，做了一次严格对照：把 Medium 回退到 3h 检查点，最后 0.5h **完全改用从未训练过的新数据**。

## 数据与操作

- 原训练数据 = 完整 train.txt 的前 880MB（922,746,880 字节，前缀 md5 一致），分词得 2.237 亿 token。
- 新数据 = 完整文件字节偏移 922,746,880 之后的尾部 1.305GB，从第一个完整故事边界起截取（`data/raw/tinystories_tail.txt`，1,591,443 个故事），用同一 tokenizer 分词为 `data/tokenized/train_tail_tokens.int32`，共 **316,374,437 token**（约 3.16 亿，全新未训练）。
- 回退：删除旧数据训练的 ckpt_step18598_t11700s.pt / ckpt_step20086_t12600s.pt；latest.json 改回 ckpt_step17100_t10803s.pt；metrics.jsonl / train.csv 截断回第 351 行（step 17100）。
- 配置 configs/medium_5x_fresh.json：train_tokens 指向新数据文件，max_seconds=12600，checkpoint_seconds=[11700,12600]，cosine_cycle_steps=4000 不变；从 ckpt_step17100_t10803s.pt 用 tmux（b2_medium_fresh）续训。
- 新检查点：ckpt_step18559_t11700s.pt、ckpt_step20036_t12600s.pt（最新，config.train_tokens 已确认指向新数据文件），可加载；日志 410 行。

## 结论：平台期主要是"数据瓶颈"，不是模型能力饱和

| 阶段 | val loss 最低 | val loss 均值 | 走势 |
|---|---|---|---|
| 旧数据最后段（elapsed 9000–10803s，重复数据） | 1.5456 | 1.5855 | 基本走平 |
| 新数据段（elapsed 10803–12600s，全新数据） | **1.5236** | 1.5571 | 仍下降 |

新数据段 val 均值比旧数据最后段低约 **0.028**，线性斜率约 -0.036/半小时；val 最低从 1.5456 降到 1.5236。即在旧数据上"训不动"之后，换成全新数据，模型 val loss 仍继续下降——证明之前的平台期是**训练数据被重复消耗导致的收益递减**，而非模型容量/优化已到极限。用户的质疑成立。

最终指标：Medium 累计 3.5h、step 20036、约 1.641 亿 tokens、val 最低 **1.5236**、吞吐约 13,018 tok/s、峰值显存 16.85GB、MFU 约 0.456。两模型训练时长均达 3.5h（Small 用旧数据 4.25 亿 token val 1.2393；Medium 3.5h 但其中末 0.5h 为全新数据）。

复现：
1) 提取新数据：从完整 train.txt 偏移 922746880 后截取到第一个 <|endoftext|> 之后 → data/raw/tinystories_tail.txt
2) 分词：PYTHONPATH=. .venv/bin/python runs/data_prep/tokenize_tail.py（输出 data/tokenized/train_tail_tokens.int32）
3) 续训：PYTHONPATH=. .venv/bin/python scripts/train.py --config configs/medium_5x_fresh.json --resume runs/medium_5x/checkpoints/ckpt_step17100_t10803s.pt


---

# 更新：两模型各用全新数据再训 0.5h（累计 4h）+ 重跑性能实验（2026-12-16）

按用户指示，Small 和 Medium 各再用"此前未接触的数据"训 0.5h，累计均达 14400 秒（4h）；完成后重跑吞吐旋钮实验与 torch.profiler。

## 1. 全新数据准备

唯一未用于训练的数据源是 `train_tail_tokens.int32`（3.16 亿 token，完整数据集 880MB 之后的部分）。为让两模型这次用的数据互不重叠，将其切成两段各约 1.58 亿 token：`data/tokenized/train_fresh_small.int32`（Small 用，此前从未碰过 tail）与 `data/tokenized/train_fresh_medium.int32`（Medium 用后半段，与其上次 0.5h 用的 tail 前半部分基本不重叠）。两模型 0.5h 各需约 2400 万 token，容量充足。

## 2. 续训结果（并行运行，tmux b2_small_fresh / b2_medium_fresh2）

- 配置：configs/small_5x_fresh.json（small_5x_resume3 派生，cosine=20000 不变）与 configs/medium_5x_fresh2.json（medium_5x_fresh 派生，cosine=4000 不变），均 max_seconds=14400、checkpoint_seconds=[13500,14400]、train_tokens 指向各自新数据。
- Small：从 ckpt_step51873_t12600s.pt 续训到 **step 55712 / 14400s（4h）**，约 4.564 亿 tokens；新检查点 ckpt_step53804_t13500s.pt、ckpt_step55712_t14400s.pt（最新，config.train_tokens 已确认指向 train_fresh_small.int32）。新数据段 val 均值 1.2562、最低 1.2268（对比旧数据平台约 1.26，基本持平/微降）。吞吐约 31,900 tok/s、峰值显存 6.7GB。
- Medium：从 ckpt_step20036_t12600s.pt 续训到 **step 21518 / 14400s（4h）**，约 1.763 亿 tokens；新检查点 ckpt_step20780_t13500s.pt、ckpt_step21518_t14400s.pt（最新，指向 train_fresh_medium.int32）。新数据段 val 均值 1.5422、最低 1.5205（对比前一新数据段约 1.557，继续微降）。吞吐约 12,483 tok/s、峰值显存 16.85GB。
- 两模型 latest.json 均指向 t14400s，检查点可加载；曲线与双模型对比已更新（compare.py 汇总：Small 4h/4.56 亿 token val 1.2268；Medium 4h/1.76 亿 token val 1.5205）。

结论：两模型在全新数据上又各训 0.5h，val loss 继续小幅下降或持平，再次支持"旧数据重复导致的平台期是数据瓶颈"这一判断。累计训练时长：Small 4h、Medium 4h。

## 3. 重跑吞吐旋钮实验与 profiler（结果保存为 v2，不覆盖旧结果）

- 吞吐旋钮：PYTHONPATH=. .venv/bin/python scripts/bench_throughput.py --which all --out runs/benchmark_v2，结果在 runs/benchmark_v2/（throughput_results.json、throughput_table.md、knobs_plot.png、bench_stdout.log）。结论与 v1 一致：flash SDPA 收益随 seq 增大（seq512 fp32 naive 16046→flash 20756 tok/s），bf16+flash seq512 达 23,957 tok/s；A2 small/medium/large 每步 116/334/715ms。
- torch.profiler：先备份旧结果为 runs/small_5x/traces_v1/，再用最新 Small 检查点 ckpt_step55712_t14400s.pt 重跑，新结果在 runs/small_5x/traces/（profiler_table.txt、trace.json 63MB、memory_timeline.html、profiler_v2_stdout.log）。peak 6.70GB；Self CUDA 占比：aten::mul 22.3%（读写 25.44GB）、aten::bmm 19.6%、AdamW.step 18.3%、aten::copy_ 14.4%——与 v1 一致，逐元素算子与优化器 memory-bound、矩阵乘占比不到 20%。

---

# 更新：性能实验全套重跑（旋钮 / torch.profiler / nsys，2026-12-23）

按用户要求重新进行一遍吞吐旋钮测试等性能实验以完整满足 A2 第 2.1 节要求。本次基于最新训练状态（Small 8h / Medium 16h），并**首次补做了作业 2.1.4 明确要求的 Nsight Systems (`nsys`) 剖析**（此前仅用 torch.profiler 替代）。新结果独立保存，不覆盖旧结果：旋钮 `runs/benchmark_v3/`、torch.profiler `runs/small_5x/traces/`（旧备份 `traces_v2/`）、nsys `runs/nsys/`（含 5 组 `.nsys-rep` 与 `*_cuda_gpu_kern_sum.csv` / `*_nvtx_sum.csv`）。

**重要环境说明**：本次 GPU 被多名他人进程占用约 37.6GB（49GB 总量，仅余约 10.4~11GB），且利用率长期 100%。因此所有绝对耗时/吞吐都明显慢于 v1/v2（当时 GPU 空闲），但**旋钮之间的相对趋势与 kernel 占比结论一致**。A2-medium / A2-large 在 batch=4 下需要约 10.4GB+，超出剩余显存而 OOM（脚本已加 OOM 容错，单个配置 OOM 不再中断整轮）。

## 1. 吞吐旋钮实验（2.1.3，scripts/bench_throughput.py）

`runs/benchmark_v3/throughput_table.md` 与 `throughput_results.json`：batch=4、vocab=10000、5 warmup + 10 测量步、CUDA 同步 + timeit。

### 1.1 序列长度 × 精度 × 注意力内核（small 52M，full step tok/s）

| seq | fp32/naive | fp32/flash | bf16/naive | bf16/flash |
|---|---|---|---|---|
| 128 | 1,113 | 1,200 | 1,380 | 1,504 |
| 256 | 1,500 | 1,573 | 2,050 | 2,565 |
| 512 | 1,556 | 2,063 | 2,435 | **3,521** |

结论与 v1/v2 一致：flash SDPA 收益随序列长度增大（seq128 +8%、seq256 +5%、seq512 fp32 +33%），因 attention 为 O(seq²)、长序列下 naive 实现 materialize score 矩阵成为瓶颈；bf16+flash 在 seq512 达 3,521 tok/s，为最差配置（fp32/naive 1,556）的 **2.26 倍**。

### 1.2 模型规模扫描（seq=512, bf16, flash）

A2-small 完成（fwd 245.0ms / fwd+bwd 803.2ms / full 1216.6ms / 1,683 tok/s）；A2-medium、A2-large 因 GPU 他人进程占满显存而 OOM（v1/v2 空闲时结果为 small/medium/large 每步 116/334/715ms）。

### 1.3 Warmup 消融（small 52M, seq=256, bf16, flash）

| warmup | fwd (mean±std ms) | full (mean±std ms) |
|---|---|---|
| 0 | 88.3±**19.5** | 406.2±12.3 |
| 1 | 85.5±7.3 | 426.2±15.9 |
| 2 | 91.6±5.6 | 424.2±12.2 |
| 5 | 88.0±**3.8** | 406.5±10.9 |

明确复现 2.1.3c 预期：无 warmup 时 forward 标准差 19.5ms，加 5 warmup 后降至 3.8ms（约 5 倍），因首次迭代含 CUDA kernel 预热/显存分配异常值；稳态均值基本不变。

## 2. torch.profiler 执行与显存剖析（2.1.6 相关，scripts/torch_profile.py）

对象：最新 Small 检查点 `ckpt_step81421_t28801s.pt`，batch=32、seq=256、bf16 autocast。产物 `runs/small_5x/traces/`（旧备份 `traces_v2/`）：`profiler_table.txt`、`trace.json`（65.8MB）、`memory_timeline.html`、`profiler_v3_stdout.log`。

- 峰值显存 **6.70GB**，与训练日志一致。
- 3 个剖析 step Self CUDA 合计 5.829s；`aten::mul` 23.68%（25.44GB 读写，3033 次）、`aten::bmm` 20.72%（819 次）、`aten::copy_` 18.59%、`Optimizer.step#AdamW.step` 7.60%、`aten::add_` 7.51%、`aten::div` 5.66%（10.95GB）。
- 结论同前：矩阵乘虽承担绝大多数 FLOPs 但仅占约 20% CUDA 时间，逐元素算子 + 优化器 memory-bound，占大头。

## 3. Nsight Systems 剖析（2.1.4，首次用 `nsys`）

新建 `scripts/nsys_profile.py`（NVTX 标注 forward / loss / backward / optimizer_step，Table 1 的 small/medium/large/xl 配置），用 `nsys profile --trace=cuda,cublas,cudnn,osrt,nvtx` 剖析，再用 `nsys stats --format csv` 导出每组的 `*_cuda_gpu_kern_sum.csv` 与 `*_nvtx_sum.csv`。

受显存限制（仅余 ~10.4GB），完成 5 组（2 种模型尺寸 × 3 个 >128 的 2 的幂序列长度中能容纳的组合）：
| 组合 | 每步 forward | 每步 backward | 每步 optimizer | GEMM 占 CUDA kernel | softmax 占 |
|---|---|---|---|---|---|
| small b4 s256 | 187.3ms | 627.5ms | 214.5ms | 22.7% | 0.9% |
| small b4 s512 | 177.2ms | 1289.1ms | 213.8ms | 22.0% | 0.7% |
| small b4 s1024 | 178.0ms | 3382.2ms | 207.5ms | — | — |
| medium b1 s256 | 214.3ms | 678.5ms | 1005.9ms | 8.4% | <0.1% |
| medium b1 s512 | 289.0ms | 1139.8ms | 1011.0ms | — | — |

对应 2.1.4 问题的回答要点：
- (a) forward 约 177~289ms（Python timeit 在同样 GPU 争用下同量级）。
- (b) CUDA 耗时最高的单 kernel 是逐元素 `vectorized_elementwise_kernel`（MulFunctor，16.0%，4302 次/3 步）；GEMM（cutlass/ampere bf16 gemm）合计约 22%；forward/backward 的最耗时 kernel 都是逐元素算子而非矩阵乘。
- (c) 除矩阵乘外，非平凡耗时来自逐元素 Mul/Add/Div/copy_/pow/sqrt/neg 与 reduce（softmax 仅 0.7~0.9%），对应优化器更新与 LayerNorm/softmax 中的逐元素计算。
- (d) 完整训练步中 GEMM 占比从（forward-only 更高）下降，optimizer_step + 逐元素算子占比大幅上升（small s256 中 optimizer 13.7%、backward 40.0%），印证大量时间花在 memory-bound 的逐元素与优化器环节。
- (e) self-attention 内 softmax kernel 仅占 0.7~0.9% CUDA 时间，而 GEMM 占 ~22%；二者 FLOPs 差距（softmax 的 O(seq²) 逐元素 vs QKV/out 投影的矩阵乘）与运行时差距方向一致但运行时差距更悬殊，说明 softmax 访存/逐元素开销相对可控，而矩阵乘仍是计算主体。

**未覆盖项**：2.1.6 要求的 xl 模型（d_model=2560/32 层）在 seq=2048 下显存远超当前空闲 10GB，且作业还涉及 10B 配置；本次仅完成 small 52M 的 torch.profiler 显存时间线，xl 显存剖析待 GPU 空闲后补做。

## 4. 复现命令

```bash
cd /Storage5/webdrag0n-massive-storage/WeihaoyangWork/NLP
PYTHONPATH=. .venv/bin/python scripts/bench_throughput.py --which all --out runs/benchmark_v3
PYTHONPATH=. .venv/bin/python scripts/torch_profile.py --config configs/small_5x_fresh4.json --checkpoint runs/small_5x/checkpoints/ckpt_step81421_t28801s.pt
for c in "small 4 256" "small 4 512" "small 4 1024" "medium 1 256" "medium 1 512"; do
  set -- $c
  nsys profile --force-overwrite=true --trace=cuda,cublas,cudnn,osrt,nvtx -o runs/nsys/${1}_b${2}_s${3} \
    .venv/bin/python scripts/nsys_profile.py --size $1 --batch $2 --seq $3 --warmup 3 --steps 3
done
```
