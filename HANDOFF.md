# CS336 B2 项目交接报告（用于开新对话框继续工作）

更新时间：2026-12-23（Small 8h / Medium 16h 后更新）

## 一、环境与路径

- 服务器：`ssh -o BatchMode=yes webdrag0n@10.20.4.102`（gpu-server-a6000，RTX A6000 49GB）
- 项目目录：`/Storage5/webdrag0n-massive-storage/WeihaoyangWork/NLP/`（严格只在此目录内操作）
- Python 环境：`NLP/.venv`（uv 创建，Python 3.11），torch 2.15.0+cu132，CUDA 可用
- 运行脚本统一用：`cd NLP && PYTHONPATH=. .venv/bin/python scripts/xxx.py`
- uv 绝对路径：`~/.local/bin/uv`（版本 0.13.7）

## 二、已完成的工作

- 复用 CS336 官方 A2 参考实现 `cs336_basics/`（model/optimizer/nn_utils/data），未改动源码
- 自写 A1 规格 BPE 分词器 `tokenizer/bpe.py` + `tokenizer/fast_bpe.py`，词表 10000，9743 merges，round-trip 通过
- 语料：TinyStoriesV2-GPT4 train 前 880MB + valid 22MB，分词后 train 2.24 亿 tokens / val 545 万 tokens（int32 memmap，在 `data/tokenized/`）
- 训练脚本 `scripts/train.py`：bf16 autocast、AdamW+warmup/cosine、梯度裁剪、CSV+JSONL 双日志（逐条 fsync）、按累计时间触发检查点、支持 `--resume` 无损续训
- 已修复续训逻辑：累计 elapsed_sec 连续、RNG 正确恢复、LR 连续、跳过已保存检查点时间点
- 可视化：`scripts/plot.py`（单模型）、`scripts/compare.py`（双模型对比）
- 性能实验（v3 于 2026-12-23 全套重跑，满足 A2 2.1 节）：`scripts/bench_throughput.py`（吞吐旋钮：序列长度/精度/注意力内核 + 模型规模 + warmup 消融，已加 OOM 容错；结果 `runs/benchmark_v3/`，旧 `runs/benchmark/`）、`scripts/torch_profile.py`（torch.profiler 剖析，最新 Small ckpt 8h，结果 `runs/small_5x/traces/`，旧备份 `traces_v2/`）、`scripts/nsys_profile.py`（**新增**，NVTX 标注的 nsys 剖析目标，产出 5 组 `.nsys-rep` 与 CSV 统计在 `runs/nsys/`，首次真正用 `nsys` 满足 2.1.4）。注：本次 GPU 被他人占 ~37.6GB 仅余 ~10.4GB，绝对吞吐明显偏慢、A2-medium/large 与 xl 显存剖析 OOM，相对趋势与 kernel 占比结论不变；详见 report.md 末尾 v3 章节。

## 三、两个模型当前状态

### Small（52.2M，d_model=512, layers=10, heads=8, d_ff=2048, ctx=256, bs=32）
- 配置：configs/small_5x{,_resume,_resume2,_resume3,_fresh}.json（_fresh 末 0.5h 用 train_fresh_small 到 4h）、`configs/small_5x_fresh2.json`（再 1h 用 train_fresh_medium 到 5h）、`configs/small_5x_fresh3.json`（再 5h 到 10h，因 max_steps=100000 撞顶未存盘，已废弃）、`configs/small_5x_fresh4.json`（max_steps=200000，从 5h 检查点重跑 3h 到 8h）
- 已累计训练 **28801 秒（8h）**，step 81421，约 6.670 亿 tokens
- 有效检查点链 val loss 最低约 **1.2115**（5h→8h train_fresh_medium 段均值 1.2380、最低 1.2115 < 5h 最低 1.2166，val 继续微降），末段吞吐约 23,558 tok/s、MFU 0.194，峰值显存 6.7GB。**注意**：`metrics.jsonl` 含一段已废弃的 5h 运行（step 63401→99950，val 曾达 1.1941，但撞 max_steps 未存检查点、权重丢失），compare.py 全量取 min 会误报 1.1941；有效检查点链的最低是 1.2115
- 检查点：`runs/small_5x/checkpoints/` t1800s...t18000s + t28801s，最新 `ckpt_step81421_t28801s.pt`（config.train_tokens 指向 train_fresh_medium.int32），可加载
- 日志：`runs/small_5x/logs/metrics.jsonl`（2367 行，含废弃段），曲线 `runs/small_5x/plots/`

### Medium（221.8M，d_model=1024, layers=12, heads=16, d_ff=4096, ctx=256, bs=32）
- 配置：`medium_5x{,_resume,_resume2,_resume3}.json`（旧数据到 3h）、`medium_5x_fresh{2,3,4}.json`（4h/6h/7h，从 fresh4 起修复检查点排序 bug）、`medium_5x_fresh5.json`（换 train_fresh_small 到 8h）、`medium_5x_fresh6.json`（再 5h 到 13h，仅终点存盘）、`medium_5x_fresh7.json`（再 3h 到 16h，max_steps=200000，仅终点存盘）
- 已累计训练 **57601 秒（16h）**，step 49257，约 4.035 亿 tokens
- 最终 val loss 最低 **1.3962**（13h→16h 段均值 1.4236、最低 1.3962 < 13h 最低 1.4079，val 持续下降），末段吞吐约 7,137 tok/s（GPU 他人进程争用加剧）、MFU 0.250，峰值显存 16.85GB
- 检查点（共 22 个正式 + 1 个续训前快照 `ckpt_step24239_t21602s_before_1h_cont.pt`）：`runs/medium_5x/checkpoints/` t1800s...t28800s/t46800s/t57601s，最新 `ckpt_step49257_t57601s.pt`（config.train_tokens 指向 train_fresh_small.int32），可加载
- 日志：`runs/medium_5x/logs/metrics.jsonl`（1001 行），曲线 `runs/medium_5x/plots/`
- **平台期对照实验**（结论）：旧数据重复训后 val 走平主要是数据瓶颈。删掉旧数据训的 t11700s/t12600s，回退到 t10803s，末 0.5h 用全新数据（tail 3.16 亿 token 分词）续训，val 均值 1.5571<旧段 1.5855、最低 1.5236<1.5456 → 新数据上 val 继续降，用户质疑成立。之后又各用全新数据再训 0.5h 到 4h。详见 report.md。

## 四、开新对话框继续训练 Medium 的方法（重点）

新对话框只需说明"继续训练 medium 模型 N 小时"，然后按以下步骤：

1. 连服务器并检查资源与最新检查点：
   ssh -o BatchMode=yes webdrag0n@10.20.4.102 "cd /Storage5/webdrag0n-massive-storage/WeihaoyangWork/NLP && nvidia-smi --query-gpu=memory.free --format=csv,noheader && cat runs/medium_5x/checkpoints/latest.json"

2. 新建续训配置（在原目录续训，不新建 run_dir），例如再训 1 小时到 7200 秒：
   cd NLP && .venv/bin/python - <<'PYEOF'
   import json
   c = json.load(open('configs/medium_5x.json'))
   c['max_seconds'] = 7200
   c['checkpoint_seconds'] = [1800, 3600, 5400, 7200]
   c['cosine_cycle_steps'] = 4000
   json.dump(c, open('configs/medium_5x_resume.json','w'), indent=2)
   PYEOF
   （每 0.5 小时一个检查点；cosine_cycle_steps 保持 4000 以维持 LR 连续）

3. 从最新检查点续训：
   PYTHONPATH=. .venv/bin/python scripts/train.py --config configs/medium_5x_fresh4.json --resume runs/medium_5x/checkpoints/ckpt_step25373_t25200s.pt 2>&1 | tee -a runs/medium_5x/logs/fresh5_stdout.log

4. 到点自动停止后：验证检查点、用 scripts/plot.py 重绘曲线、用 scripts/compare.py 更新双模型对比、更新 report.md。

要点：续训脚本已支持累计时间连续（elapsed 从检查点的 elapsed_sec 延续）、RNG 恢复、跳过已保存检查点时间点，直接用即可，无需再改 train.py。

## 五、关键坑与注意事项

1. `scripts/profile.py` 已改名为 `scripts/torch_profile.py` —— 原名会覆盖 Python 标准库 profile 模块，导致 cProfile 报错。profiler 已运行：需 `record_shapes=True` 才能 `export_memory_timeline`（已修复）。
2. 向服务器传含反引号/特殊字符的文件：用本地 Write 写文件 + base64 -w0 编码 + ssh echo | base64 -d 写入；直接 heredoc 会被外层 bash 解析破坏。scp 在 Windows 路径下会失败（退出码 49）。
3. 报告文件用 Python 写入（`open(p,'w').write(...)`）追加，避免 shell 反引号问题。
4. 续训时 cosine_cycle_steps 必须与原训练一致，否则 LR 会跳变。
5. 目录边界：所有操作严格在 /Storage5/webdrag0n-massive-storage/WeihaoyangWork/NLP/ 内。
6. GPU 上还有其他进程占用约 13.4GB，剩余约 35GB，两个模型峰值都远低于此。
7. train.py 中 `ckpt_times` 为 set，原 `nxt = [t for t in ckpt_times if t > elapsed]; next_ckpt = nxt[0]` 未排序会跳过中间检查点——**已于 2026-12-22 修复为 `nxt = sorted(t for t in ckpt_times if t > elapsed)`**，7h 段实测每 0.5h 均正常存盘。后续续训沿用已修复的 train.py 即可。
8. **`max_steps` 是绝对步数上限**：长训/续训必须随累计 step 调大（如 200000），否则吞吐高的 Small 会先撞 max_steps=100000 提前退出；若只配终点检查点则整段权重丢失（Small 5h→10h 已发生过一次，val 降到 1.1941 但无检查点，只能从 5h 重跑）。续训前务必核对 `max_steps > 当前 step + 预计新增步数`。

## 六、常用命令

# Small 从最新检查点续训
PYTHONPATH=. .venv/bin/python scripts/train.py --config configs/small_5x_resume3.json --resume runs/small_5x/checkpoints/ckpt_step51873_t12600s.pt
# 单模型出图
PYTHONPATH=. .venv/bin/python scripts/plot.py --metrics runs/small_5x/logs/metrics.jsonl --outdir runs/small_5x/plots --label 'Small 5x'
# 双模型对比图
PYTHONPATH=. .venv/bin/python scripts/compare.py
# profiler（未运行）
PYTHONPATH=. .venv/bin/python scripts/torch_profile.py --config configs/small_5x.json --checkpoint runs/small_5x/checkpoints/ckpt_step51873_t12600s.pt

完整细节见 `report.md`。
