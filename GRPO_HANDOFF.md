# GRPO 分支交接（Method 2 stage 2）

只记当前状态，每次会话收尾整份替换。最后更新：2026-11-30 18:30 EST（第十五次会话：`t07` 种子 2–5 与换 probe 采样种子 6605 的重测队列 14:41 全部跑完，退出码都是 0、丢弃 0；六个训练种子对 SFT 的差平均 +0.82 pp（T=1.0）、+1.00 pp（eval-sampling），见"`t07` 换训练种子重训"；本机 5080 已空闲；tune probe、dev 评测与 tune 评测的原始输出、日志和计算脚本已进仓库并推送；ICE 两个作业状态仍未知）。

**本机 tune probe 已完成**（`D:\slm-sql-data\local_run\slm-sql-experiment\run_probe_local.ps1`，11:02 启动，13:00 `all probes finished`，6 次退出码都是 0，每次约 19–20 min，峰值显存 3.9 GiB）。每次 tune 354 条 × 8 个样本，`--batch-prompts 2 --cuda-memory-fraction 0.8 --sdpa-repeat-kv`。输出（相对运行目录）：`outputs/sft/grpo/probe_tune_sft_local{,_evalsampling}.jsonl`、`outputs/grpo_default_local/probe_tune{,_evalsampling}.jsonl`、`outputs/grpo_t07_local/probe_tune{,_evalsampling}.jsonl`；日志 `logs/probe_*.{out,err}`、`logs/probe_local.log`。

**结果**（6 次都打分的 348 条 prompt 上算，2784 个样本；执行失败含无 SQL；"有信号无修对"= 奖励不全相同但没有修对）：

| | 每样本修对率 | 执行失败 | 抄原句 | 至少修对一次 | 奖励不全相同 | 有信号无修对 | `wrong_result`（159）／`sql_error`（189）每样本修对率 |
|---|---|---|---|---|---|---|---|
| SFT T=1.0 | 5.21%（145） | 63.0% | 2.95% | 22.1% | 35.6% | 13.5% | 4.95%／5.42% |
| `default_local` T=1.0 | 5.50%（153） | 61.4% | 1.62% | 24.1% | 32.2% | 8.0% | 4.40%／6.42% |
| `t07_local` T=1.0 | 6.65%（185） | 62.6% | 1.44% | 27.0% | 34.2% | 7.2% | 5.03%／8.00% |
| SFT eval-sampling | 7.47%（208） | 54.6% | 3.09% | 25.9% | 37.1% | 11.5% | 7.08%／7.80% |
| `default_local` eval-sampling | 7.83%（218） | 52.4% | 1.29% | 25.3% | 30.2% | 5.5% | 6.21%／9.19% |
| `t07_local` eval-sampling | 8.69%（242） | 52.9% | 1.15% | 28.2% | 32.5% | 4.9% | 8.02%／9.26% |

- 与本机 SFT 的配对差（按 prompt 重抽 5000 次的 bootstrap，95% 区间，未做多重比较校正）：`default_local` T=1.0 +0.29 pp [−0.75, +1.36]，eval +0.36 pp [−0.72, +1.44]；`t07_local` T=1.0 +1.44 pp [+0.36, +2.55]，eval +1.22 pp [+0.14, +2.30]。每组只有一次采样种子；同一 SFT 检查点 ICE 与本机差 0.9 pp。
- 结论：默认组与 SFT 无可分辨差别；`TEMP=0.7` 组两种采样下都高约 1.2–1.4 pp，区间下限贴近 0，算弱证据。两组 GRPO 的抄原句率都降到 SFT 的一半左右，提升主要在 `sql_error` 原句上。
- 计算脚本 `grpo/analysis/analyze.py`，六次 probe 的输出在仓库 `grpo/results/local_5080/`（见下文种子一节的“仓库里的数据与脚本”）。
- SFT 基线在本机重跑是用户 2026-11-29 选的：ICE 的基线（`D:\slm-sql-data\ice\...\outputs\sft\grpo\probe_tune_sft.jsonl` 4.34%、`probe_tune_sft_evalsampling.jsonl` 7.59%）是 H100、每批 4 个 prompt，与本机采样随机数序列不同，只作参照。
- 冒烟输出在 `D:\slm-sql-data\smoke\probe_local\`，可删。

**本机 tune 评测（`sft/jobs/10`、`11` 的本机版，`SKIP_BASELINES=1`）已完成**（用户 2026-11-29 选在本机跑、先不加超参数组）。脚本 `D:\slm-sql-data\local_run\tune_eval_local.sh`，生成经包装 `D:\slm-sql-data\local_run\regen_local.py`（只加 `torch.cuda.set_per_process_memory_fraction(0.8)` 再 `runpy` 调 `generate.run_regenerate`），`--batch-size 16`、T=0.7、top_p=0.95、seed 6604，与 ICE 相同。13:18–13:29 跑完，每组生成约 3 min，峰值显存 3.9 GiB。`y1` 用 ICE 的 `tune_greedy.jsonl`／`tune_greedy_eval.json`（拷进运行目录 `outputs/sft/`，sha256 与 ICE 的 `tune_oracle_sft.metadata.json` 一致）。参考答案 `data/bird/train_sql_generate_omnisql_bird.json` 13:17 用 `utils.download_bird --split train` 下到运行目录，revision `36c191b`，483 条 `reference_sql`、`db_id` 与 ICE 评测逐条一致。输出在运行目录 `outputs/sft/tune_oracle_{sft_local,grpo_default_local,grpo_t07_local}{.jsonl,_eval.json,_comparison.json}`，日志 `logs/tune_eval_local.log`、`logs/tune_gen_*`。

| 组（每条错句采一次） | 修对 | either-correct EX | regression |
|---|---|---|---|
| ICE SFT（参照） | 28／358 = 7.82% | 31.68% | 0 |
| 本机 SFT | 22／358 = 6.15% | 30.43% | 0 |
| `default_local` | 30／358 = 8.38% | 32.09% | 0 |
| `t07_local` | 28／358 = 7.82% | 31.68% | 0 |

- 与本机 SFT 的不一致对：`default_local` 只它修对 16、只 SFT 修对 8（符号检验双侧 p ≈ 0.15）；`t07_local` 15 对 9（p ≈ 0.31）。同一 SFT 检查点 ICE 与本机差 6 题。每条只采一次，噪声比 probe（8 个样本）大；两组谁高与 probe 的排序相反，说明这里分不出两组。
- 冒烟输出在 `D:\slm-sql-data\smoke\regen_local\`（最长 16 条，17 s），可删。

**dev 最终评测已完成**（用户 2026-11-29 决定：本机 5080，检查点 `t07_local`，全套五组；**dev 只跑这一次，不再重跑**）。脚本 `D:\slm-sql-data\local_run\dev_eval_local.sh`，13:50 启动，15:18 `all done`，退出码 0，峰值显存 5.0 GiB。GPU 步骤经包装 `D:\slm-sql-data\local_run\gpu_cap.py`（`set_per_process_memory_fraction(0.8)` 后 `runpy` 调指定模块）。所有组共用同一份本机 greedy `y1`，`--batch-size 16`，修复是 T=0.7、top_p=0.95、seed 6604，每条错句采一次。参考答案与数据库：运行目录 `data/bird/dev_sql_generate_omnisql_bird.json`（从仓库 `data/bird/` 拷来，sha256 一致）、`D:\slm-sql-data\bird\dev_databases`。

`y1`（基座 `cycloneboy/SLM-SQL-0.5B` greedy）：EX 38.45%（589／1532）；错 943 = `wrong_result` 554、`sql_error` 386、`missing_sql` 3。

| 组 | 模型 | 修对／943 | regression | 新查询 EX | either-correct EX | 抄原句（逐字相同） | 修对：`wrong_result`／`sql_error` |
|---|---|---|---|---|---|---|---|
| `fresh` | 基座，全部 1532 题重生成 | 112（11.88%） | 161 | 35.25% | 45.76% | 24 | 72／39（另 `missing_sql` 1） |
| `oracle_base` | 基座 | 58（6.15%） | 0 | 42.23% | 42.23% | 295 | 41／17 |
| `oracle_sft` | `checkpoints/sft_lora/final` | 109（11.56%） | 0 | 45.56% | 45.56% | 14 | 69／40 |
| `oracle_grpo_t07_local` | `checkpoints/grpo_t07_local/final` | 129（13.68%） | 0 | 46.87% | 46.87% | 3 | 83／46 |

- oracle 组只改错句，所以新查询 EX = either-correct EX、regression 恒为 0；`fresh` 是对全部题重生成，新查询 EX 低于 `y1`（净 −3.2 pp），either-correct 只在知道哪句对的前提下成立。按计划的硬规则，oracle 组只能当上界报告（见"已定的事"）。
- 逐题不一致对（只在 943 条错句上数，符号检验双侧）：GRPO 对 SFT 68 对 48（p ≈ 0.077），差 +2.12 pp，按题重抽 5000 次的 bootstrap 95% 区间 [−0.11, +4.35]；SFT 对 base 90 对 39（p < 0.001）；GRPO 对 base 106 对 35（p < 0.001）。
- 结论：SFT 相对基座的提升明确；GRPO 比 SFT 再多修对 20 题，方向与 tune probe 一致，但未达 0.05、区间刚好跨 0，只有一个训练种子、一个采样种子，算弱证据。GRPO 把抄原句压到 3 条（SFT 14、基座 295）。
- dev 有 2 题（id 518 `card_games`、701 `codebase_community`）在 `dev_greedy_eval.json` 的 `skipped_references` 里，原因 `reference_timeout`（参考 SQL 在评测超时内跑不完），所以分母是 1532 而不是 1534；报告时说明。
- 汇总是代理在会话里用一次性 Python 算的，没进仓库；数字都可从下面的 `_comparison.json` 复算。
- 输出（运行目录 `outputs/sft/`）：`dev_greedy.jsonl`、`dev_greedy_eval.json`，各组 `dev_<arm>.jsonl`、`_eval.json`、`_eval.log`、`_comparison.json`；日志 `logs/dev_eval_local.log`、`logs/dev_gen_*.{out,err}`、`logs/dev_compare_*.out`。
- `y1` 是 5080 上的 greedy，和 ICE（H100）上的 greedy 不会逐条相同（见"在 ICE 上的发现"）；dev 五组都基于这一份，彼此可比。

**`t07` 换训练种子重训：已完成**（用户 2026-11-29 决定）。目的是检验 GRPO 对 SFT 的差距是否随训练种子稳定；只在 tune 上用 probe 比，dev 不再碰。种子 1 在 2026-11-29 跑完；种子 2–5 加换采样种子重测的队列 2026-11-30 00:02 由用户启动，14:41 写 `queue finished`，22 个步骤退出码都是 0。
- 六组训练（原 `t07_local` 的种子 6604 与种子 1–5）各 1620 个 micro-batch，`Forward passes dropped for non-finite gradients` 都是 0；种子 1–5 的 `Training took` 是 164.2、164.1、162.4、160.8、161.5 min（没有中途 tune 评估），`All reward functions returned None` 依次 5、4、2、4、1 次；每次 probe 18–21 min。probe 的 `.err` 里没有报错。
- 脚本 `D:\slm-sql-data\local_run\slm-sql-experiment\run_t07_seeds.ps1`（只在运行目录，没进仓库；默认 `-Seeds "2,3,4,5" -ResampleSeed 6605`），日志 `logs/t07_seeds.log`。每个种子：训练参数与 `run_t07_local.ps1` 相同，只加 `--seed N`，没有 `--eval-file`；训完接 T=1.0 与 `--eval-sampling` 两次 probe，probe 采样种子 6604。队列末尾用 probe 采样种子 6605 给 SFT（`checkpoints/sft_lora/final`）和原 `t07_local` 各重测两次。
- 输出：`checkpoints/grpo_t07_s<N>_local/`（每组 1.3 GB）、`outputs/grpo_t07_s<N>_local/probe_tune{,_evalsampling}.jsonl`、`outputs/sft/grpo/probe_tune_sft_local{,_evalsampling}_ps6605.jsonl`、`outputs/grpo_t07_local/probe_tune{,_evalsampling}_ps6605.jsonl`；日志 `logs/t07_s<N>_local.{out,err}`、`logs/probe_t07_s<N>_local_{t10,evalsampling}.{out,err}`、`logs/probe_{sft_local,t07_local}_{t10,evalsampling}_ps6605.*`。
- **仓库里的数据与脚本**（用户 2026-11-30 要求，检查点不进仓库）：`grpo/results/local_5080/` 按运行目录的结构放了 20 次 tune probe 的 `.jsonl` 与 summary（SFT、`default_local`、`t07_local`、种子 1–5，含 `_ps6605`）和种子队列的日志（`logs/t07_seeds.log`、`t07_s<N>_local.*`、各次 probe 的日志），以及 dev 最终评测与本机 tune 评测的全部输出（`outputs/sft/dev_*`、`tune_*`：各组预测 `.jsonl`、`.metadata.json`、`_eval.json`、`_eval.log`、`_comparison.json`，含两份 greedy `y1`；`logs/dev_*`、`logs/tune_*`），共 145 个文件 98 MB，与运行目录逐字节相同（`grpo/results/.gitattributes` 是 `* -text`，不做换行转换）。计算脚本在 `grpo/analysis/`：`seeds_all.py`（下表）、`analyze.py`（文首 probe 表）、`seed1.py`；用法 `python -I grpo/analysis/seeds_all.py grpo/results/local_5080`，在仓库副本上的输出与在运行目录上的相同。dev 与 tune 评测表里的修对数、regression、EX 直接读各组 `_comparison.json` 的 `summary`（2026-11-30 在仓库副本上核对，与文首两张表一致；各组 `.metadata.json` 里的 `predictions_sha256`、`evaluation_sha256` 指的是输入的 `y1` 文件，与仓库里的 `dev_greedy*`、`tune_greedy*` 一致）；逐题不一致对、符号检验、抄原句数是会话里一次性算的，没有脚本。检查点、本机启动脚本、最初六次 probe 与 `default_local`／`t07_local` 的训练日志、从 ICE 取回的结果（`D:\slm-sql-data\ice\`）仍只在本机，没有备份。
- 口径与文首 probe 相同：20 次 probe 都打分的 348 条 prompt（与原来的 348 条是同一批）、每次 2784 个样本，与本机 SFT（probe 采样种子 6604）逐题配对，按 prompt 重抽 5000 次 bootstrap 的 95% 区间，未做多重比较校正。

  | 训练种子 | T=1.0 每样本修对率 | 对 SFT 的差 | eval-sampling 每样本修对率 | 对 SFT 的差 | 抄原句（T=1.0／eval） |
  |---|---|---|---|---|---|
  | SFT | 5.21%（145） | — | 7.47%（208） | — | 2.95%／3.09% |
  | 6604（`t07_local`） | 6.65%（185） | +1.44 pp [+0.36, +2.55] | 8.69%（242） | +1.22 pp [+0.18, +2.33] | 1.44%／1.15% |
  | 1 | 6.07%（169） | +0.86 pp [−0.18, +1.90] | 8.15%（227） | +0.68 pp [−0.32, +1.69] | 1.47%／1.36% |
  | 2 | 6.47%（180） | +1.26 pp [+0.25, +2.30] | 9.23%（257） | +1.76 pp [+0.65, +2.95] | 1.04%／1.01% |
  | 3 | 6.03%（168） | +0.83 pp [−0.32, +2.01] | 8.05%（224） | +0.57 pp [−0.54, +1.72] | 1.22%／1.04% |
  | 4 | 5.39%（150） | +0.18 pp [−0.86, +1.26] | 8.08%（225） | +0.61 pp [−0.47, +1.69] | 1.40%／1.26% |
  | 5 | 5.57%（155） | +0.36 pp [−0.65, +1.40] | 8.62%（240） | +1.15 pp [+0.00, +2.33] | 1.47%／1.01% |
  | 六个种子的差：均值（标准差） | | +0.82 pp（0.49） | | +1.00 pp（0.47） | |
  | 只算种子 1–5 | | +0.70 pp（0.43） | | +0.96 pp（0.51） | |

  - 把各种子的修对数按题取平均再与 SFT 配对（按 prompt 重抽）：六个种子 T=1.0 +0.82 pp [+0.01, +1.65]，eval +1.00 pp [+0.19, +1.84]；只用种子 1–5 是 +0.70 pp [−0.11, +1.51] 与 +0.96 pp [+0.15, +1.80]。
  - **换 probe 采样种子（6605）的重测**：SFT T=1.0 4.63%（129）、eval 7.26%（202）；`t07_local` T=1.0 6.21%（173）、eval 8.62%（240）。同一检查点两个采样种子之差（6605 减 6604）：SFT −0.57 pp [−1.62, +0.43]／−0.22 pp [−1.44, +1.01]，`t07_local` −0.43 pp [−1.58, +0.75]／−0.07 pp [−1.29, +1.15]。采样种子 6605 下 `t07_local` 对 SFT：T=1.0 +1.58 pp [+0.47, +2.73]，eval +1.36 pp [+0.32, +2.37]；两个采样种子合并（每条 16 个样本）：+1.51 pp [+0.72, +2.35] 与 +1.29 pp [+0.56, +2.05]。
  - 结论（代理的解读，2026-11-30 已向用户报告）：六个训练种子在两种采样下对 SFT 的差都是正的，平均约 +0.8 到 +1.0 pp（SFT 的 5.2%／7.5% 上相对多一成多）；六个差共用同一次 SFT 基线，不算六次独立验证。原种子 6604 在 T=1.0 下是六个里最高的、eval 下第二高；新跑的五个种子平均 +0.70／+0.96 pp，T=1.0 的区间跨 0、eval 的不跨 0。训练种子之间的标准差约 0.5 pp，与同一检查点换采样种子的变动（0.1–0.6 pp）同一量级，也小于单次比较的区间半宽（约 1.1 pp），所以分不出训练种子本身的差异和采样噪声。抄原句率在六个种子上都降到 1.0–1.5%（SFT 约 3%）。
  - 写报告时注意：dev 用的检查点 `t07_local` 在 tune 上属于偏高的种子，dev 的 +2.12 pp 不代表各种子的平均水平。
- `train/grpo.py` 用 `save_only_model=True`，检查点里没有 optimizer、调度器与随机数状态，不能续训（种子 2 第一次跑到 241/405 步时因关机被杀，只能从头重跑）。
- 2026-11-30 18:12 的本机状态：队列进程已退出，5080 空闲（显存 1.3／16 GB，`Disp.A On`，显示器已接回 5080）。查各适配器的显存占用用性能计数器 `\GPU Process Memory(*)\Dedicated Usage`、`\GPU Adapter Memory(*)\Dedicated Usage`（`nvidia-smi` 在 WDDM 下每进程显存显示 N/A）。
- 本机起长队列的做法：代理写好 `.ps1`，用户自己运行（`powershell -NoProfile -ExecutionPolicy Bypass -File <脚本>`）；盯进度用 `bash D:/slm-sql-data/local_run/watch_run.sh <run_name> <结束时刻的 epoch 秒>`，**只盯启动后的第一个小时**（用户要求）。代理可以用 `taskkill /T /F` 停掉队列（2026-11-29 实测可行）。

**下个会话的任务：**
1. **和用户定怎么写报告**（用户说不急）：本机实验都已跑完，数字在文首各表与上面的种子表里。
2. **ICE 的两个作业**（7406891 `default_v2`、7406892 `t07_v2`）：用户 2026-11-29 决定先不取消。2026-11-29 15:20 前后连试 3 次、2026-11-30 18:15 试 1 次，都是 `Connection timed out`（可能 VPN 没连），状态仍未知。下次能连上就用 `sacct` 看一眼；如果开始跑了，向用户报告，问要不要取消。

NaN 的根因还没找到，见"NaN 梯度"一节。本机两组各 1620 个 micro-batch，一个都没有丢弃。

## 已定的事

- **协议：沿用 `sft` 分支的 oracle-repair**（用户 2026-11-27 决定）。只有错的原句进第二次调用，prompt 写明"上一句是错的"，输出 `<think>Mistake/Fix</think><answer>```sql```</answer>`。因此 `r(y1)` 恒为 0，奖励只有四个取值：修对 `1+α`、仍错 `0`、抄原句 `−λ`、无 SQL `−1`；计划里的 KEEP 率、50/50 平衡、regression 惩罚在这个协议下不存在。结果按计划的硬规则只能当上界报告，写报告时要说明。
- **greedy 修复在 `grpo` 分支上做，`y1` 在 `grpo` 分支里重跑**（用户 2026-11-27 决定）。还没告诉组里，也没进 `main`。重跑后 GRPO 的训练数据与 Feiyang 现有 SFT 数据（在采样得到的错句上建的）不是同一批原句。
- **实验在 ICE 上跑，GPU 用 H100 或 H200**（用户 2026-11-27 决定）：`-p ice-gpu --gres=gpu:1 -C HX00`。本机 5080 原定只做冒烟；2026-11-28 ICE 停摆后，用户决定默认组在本机也跑一遍作后备（见"本机后备运行"）。
- **选检查点与 dev**（用户 2026-11-29 决定）：tune 评测在本机跑；先不加超参数组；dev 用 `t07_local`（依据 tune probe），全套五组（`y1`、`fresh`、`oracle_base`、`oracle_sft`、`oracle_grpo_t07_local`）在本机跑一次。dev 已跑完，不再重跑。
- **`t07` 换训练种子重训**（用户 2026-11-29 决定）：种子 1–5，只改 `--seed`，只在 tune 上用 probe 比；训练中途不做 tune 评估（代理的选择，用户没有反对）；队列末尾加 SFT 与原 `t07_local` 换 probe 采样种子 6605 的重测。2026-11-30 全部跑完，结果见文首的种子表。
- **这个课程项目不建 `logic-and-troubleshooting.md` 和 `interview-prep.md`**（用户 2026-11-27 决定），不再询问；状态只靠本文件。

## 当前状态

- 代码都在本地 `grpo` 分支，已提交：`c739020`（从 `origin/sft` 取来的文件）、`2ddf8be`（greedy 修复与 GRPO 代码）、`a4c9c37`（`grpo/config.sh` 与 `grpo/jobs/`）、`206a508`（`train/grpo.py` 的 NaN 梯度保护，用户 2026-11-28 同意提交）、`09d6a1c`（`--cuda-memory-fraction`）、`71f5c7c`（`--generation-chunk`、`--sdpa-repeat-kv`）、`6571e5d`（probe 的本机显存选项，用户 2026-11-29 同意提交并推送），其余是只改本文件的提交。2026-11-28 按用户要求首次推送到 `origin/grpo`（新建的远端分支，没有开 PR，没有合进 `main`），2026-11-29 15:2x 推到 `f5d5878`（dev 结果）；2026-11-30 按用户要求把 tune probe、dev 最终评测与本机 tune 评测的输出、日志与计算脚本提交进仓库（`grpo/results/local_5080/`、`grpo/analysis/`）并连同本文件推送；以后推送前仍先问用户。工作区没有未提交的跟踪文件。
- ICE 上的快照是 `206a508`（远端 `.git-commit` 记着提交号，2026-11-28 上传，`train/grpo.py` 等 4 个文件的 md5 与本地提交一致）。7387197–7387496 是在 `3859528` 加工作区脚本的状态下提交的，脚本内容与 `a4c9c37` 逐字相同；7390843–7390845 和 7394631–7394633 是在 `d652b80` 快照下提交的；7406891、7406892 是在 `206a508` 快照下提交的。
- 仓库根目录的 `Final Report Experiment Plan….docx` 未跟踪，不提交。

### 代码

| 文件 | 内容 | 验证 |
|---|---|---|
| `generate/oracle_prompt.py`、`sft/`、`train/sft.py`、`utils/evaluate.py`、`utils/download_bird.py`、`requirements.txt` | 从 `origin/sft`（`59d64c0`）按文件取，未改 | — |
| `generate/run_model.py` | greedy 修复：`model.generate(..., use_model_defaults=False)`；采样时显式沿用模型自带的 top_k、repetition_penalty，temperature、top_p 按传入值；`GENERATION_VERSION = "batched-v2"` | 本机：换 3 个 seed，greedy 输出相同；采样随 seed 变、同 seed 可复现 |
| `generate/run_bird.py`、`run_regenerate.py` | 元数据用 `GENERATION_VERSION`；`run_bird` 补写 `batch_size`、`generation_version` | 本机：续跑成功，换 batch size 被拒绝 |
| `grpo/reward.py` | `R = r(y2) + α(r(y2) − r(y1)) − λ·copied − no_sql`；每条完成写进 `completions.jsonl` | `tests/test_grpo_reward.py` 15 个测试，本机与 ICE 都通过 |
| `grpo/build_dataset.py` | `wrong_drafts.jsonl` → `train.jsonl`／`tune.jsonl`；默认只用 greedy 原句 | 本机在 dev 错句上跑通 |
| `grpo/probe.py` | 每个 prompt 采 8 个并打分，不训练；`--write-mixed` 留下奖励不全相同的 prompt。本机用、默认关闭的 `--cuda-memory-fraction`、`--sdpa-repeat-kv`（同 `train/grpo.py`），结束时打印峰值显存（`6571e5d`）；本机另用 `--batch-prompts 2` 把每次 `generate()` 压到 16 条序列 | 本机跑通；本机长 prompt 冒烟通过（见文首） |
| `train/grpo.py` | TRL `GRPOTrainer`；先把 SFT LoRA 合并进基座存到 `<output-dir>/init_merged`，再训练新的 LoRA。**不支持续训**。本机专用、默认关闭的三个选项：`--cuda-memory-fraction`、`--generation-chunk`、`--sdpa-repeat-kv`（见"本机后备运行"）。每个 micro-batch 反向后检查梯度，非有限就丢掉这一个 micro-batch（恢复之前累积的梯度），前 5 次把输入和 LoRA 权重存到 `<output-dir>/nan_batches/`，结束时打印 `Forward passes dropped for non-finite gradients: N` | 本机 3 步、6 步两次冒烟通过；保护：本机往两个 micro-batch 注入 NaN，训练跑完、两批被丢弃并存盘、最终权重有限 |
| `grpo/config.sh` | GRPO 各步共用：`INIT_ADAPTER`（默认 `checkpoints/sft_lora/final`）、`GRPO_DATA=grpo/data/<TAG>`、`GRPO_OUT=outputs/<TAG>/grpo` | — |
| `grpo/jobs/00_setup_env.sbatch` | CPU：在 `<仓库上级>/conda-envs/sql_dev` 建环境、缓存模型、跑奖励测试 | ICE 作业 7387122 完成 |
| `grpo/jobs/01_collect_and_build.sbatch` | CPU：只用 greedy 的 `sft.collect_wrong_drafts`，再 `grpo.build_dataset` | ICE 作业 7387495 完成 |
| `grpo/jobs/02_smoke.sbatch` | GPU 1 h：奖励测试、CUDA 运算、6 步训练（16 个 prompt）、32 个 prompt 的 probe | ICE 作业 7387496 完成 |
| `grpo/jobs/03_probe.sbatch` | GPU：SFT 检查点先在 tune 上 probe（基线），再在 train 上 probe 并写 `train_mixed.jsonl` | ICE 作业 7390845 完成 |
| `grpo/jobs/04_train.sbatch` | GPU：`train.grpo`，变量 `RUN_NAME`、`LR`、`BETA`、`TEMP`、`ALPHA`、`LAM`、`TRAIN_FILE`、`GRPO_ARGS`；输出 `checkpoints/grpo_<RUN_NAME>`，目录已存在就拒绝 | ICE 作业 7394631、7394632 因 NaN 崩溃；7406891、7406892 已提交 |

`grpo/jobs` 的 GPU 脚本头部已写 `ice-gpu`、`HX00`，直接 `sbatch` 即可；它们自己会把 `CONDA_ENVS_PATH` 指到 `<仓库上级>/conda-envs`。用法另见 `README.md` 的 GRPO 一节（2026-11-29 补了 `grpo/jobs`、tune probe 比较和本机 16 GB 显卡的选项）。

## ICE 现状

先读学期级的 `Fall 2026/_agent/ice-coursework.md` 和 `_agent/ice-reference/ICE_GUIDE.md`。`ssh ice` 需要 VPN（连上 6 小时后断）；等作业用 `_agent/tools/ice_wait.py <作业号>`（后台运行）。

- 项目目录 `~/scratch/cs7650/project/`：
  - `slm-sql-experiment/`：`git archive HEAD` 的快照（提交号在 `.git-commit`）；`checkpoints/sft_lora/final`（SFT LoRA，md5 与本机一致）；`data/bird/`（39 GB：BIRD-train 9428 条 prompt，数据集 revision `36c191b4`；70 个数据库；`train_split.json`）；`train_databases -> data/bird/train_databases` 链接。
  - `conda-envs/sql_dev`：Python 3.12.16、torch 2.11.0+cu128、transformers 4.57.1、trl 0.25.1、peft 0.17.1（与本机 `slm-sql` 相同）；快照 `conda-envs/sql_dev-freeze-2026-11-27.txt`。
- `sft/jobs/*.sbatch` 的 `conda activate sql_dev`：提交时带 `CONDA_ENVS_PATH=$HOME/scratch/cs7650/project/conda-envs` 就能按名字找到，不需要 `~/.condarc`。
- HF 缓存里已有 `cycloneboy/SLM-SQL-0.5B`（revision `17386d1d`）。
- tune 划分：4 个数据库 493 题（`bike_share_1`、`legislator`、`movie`、`professional_basketball`），train 8935 题，seed 6604。

### ICE 作业链（2026-11-27 14:30 起）

这八个作业都是 `COMPLETED`、退出码 0。之后提交的作业见"第一批训练与评测采样 probe"和"接下来的顺序"第 3 步。

| 作业 | 内容 | 卡型 | 排队 | 耗时 |
|---|---|---|---|---|
| 7387197 `sft02` | 全量 greedy `y1`，9428 条，batch 16 | **H100**（`atl1-1-03-013-13-0`） | 1 min 内 | 3 h 03 min（生成 3 h 01 min，平均 1.15 s／条） |
| 7387198 `sft03` | 评测 `y1` | CPU | — | 20 min |
| 7387199 `sft09` | tune 子集 | CPU | — | 1 min |
| 7387495 `grpo01` | 错句收集与建数据集 | CPU | — | 6 min |
| 7387496 `grpo02` | GRPO 冒烟（上限 1 h） | **H200**（`atl1-1-03-017-16-0`） | 约 48 min | 30 min |
| 7390843 `sft10` | tune 基线三组（`fresh`、`oracle_base`、`oracle_sft`），上限 2 h；`SFT_MODEL=checkpoints/sft_lora/final SFT_NAME=sft` | **H100**（`atl1-1-03-012-23-0`） | 35 min | 1 h 24 min |
| 7390844 `sft11` | 给三组打分并与 `y1` 比较 | CPU | — | 1.5 min |
| 7390845 `grpo03` | probe：tune 基线，再 train 并写 `train_mixed.jsonl`，上限 6 h | **H100**（`atl1-1-03-012-28-0`） | 40 min | 2 h 59 min |

`sft/config.sh` 的 `CKPT` 是 `checkpoints/sft_sft`，ICE 上没有这个目录，所以 `sft/jobs/10` 必须显式给 `SFT_MODEL`。

实测吞吐（定 `--time` 用）：

- **probe**：train 3221 条 × 8 个样本用了 2 h 23 min，平均 2.67 s／条；tune 354 条约 30 min。两段都是开头慢：前 36 条用了约 10 min（数据库文件第一次读），之后稳定在约 2 s／条。
- **`sft/jobs/10`**：`fresh` 483 条约 33 min，`oracle_base` 358 条约 29 min，`oracle_sft` 358 条约 13 min。
- **冒烟训练**（H200，每次更新 4 个 prompt × 8 个样本）：6 次更新 10.3 min，逐次 147、143、121、121、17、69 s；峰值显存 8.6 GiB。前 4 次是 16 个 prompt 的第一轮，每个 prompt 的数据库都是第一次读；后 2 次是第二轮。稳态每次更新多少秒，冒烟给不出。
- **正式训练**（H100，默认组 7394631）：第 1–10 次更新平均 91 s，第 11–29 次平均 41.5 s（仍有 78–114 s 的尖峰），第 31–52 次平均 22 s，第 53–84 次平均 19.5 s。也就是开头约半小时在付数据库第一次读的代价，之后约 20 s／次。`TEMP=0.7` 组开头相同（前 8 次用了 11 min 38 s），前 93 次更新共 49 min。
- **训练中的 tune 评估**（354 条 × 8 个样本，默认组第 100 次更新时）：一次 3256 s = 54 min，之前按 probe 速度估的是 16 min。4 次评估共 3.6 h，加上训练本身约 2.6 h，一组全程约 6.2 h。
- 冒烟里打印的采样参数与 `--temperature 1.0` 一致：`temperature 1.0、top_p 1.0、top_k None、repetition_penalty 1.0、max_new_tokens 384`。

更早完成的：7387122（建环境，6 min）、7387123（`sft01` 下载数据，10 min）、7387196（前 64 条 greedy 冒烟，H200，8 min）。

### 已取回的结果（2026-11-27 23:00 EST）

取回到本机 `D:\slm-sql-data\ice\slm-sql-experiment\`，目录结构与远端相同：`outputs/`（`sft/`、`sft/grpo/`、`smoke/`）、`grpo/data/sft/`、`slurm/logs/`、`.git-commit`。58 个文件、209 MB，md5 与远端逐个一致；远端原件没有删。远端 `checkpoints/grpo_smoke/`（冒烟的检查点，1.1 GB）没有取回，2026-11-28 已按用户要求删除。

- **`y1`**：`outputs/sft/train_greedy.jsonl` 9428 行，14 条撞到 token 上限。
- **`y1` 的 EX**：4566／8763 = 52.11%。其余 4197 条：`wrong_result` 2684、`sql_error` 1476、`timeout` 32、`missing_sql` 4、`too_many_rows` 1。
- **评测跳过了 665 条**（参考 SQL 自己跑不出结果，不计入分母）：
  - `reference_sql_error` 350 条（`no such column` 208、`no such table` 142），其中 330 条在 `retail_world`，其余在 `works_cycles` 10、`app_store` 6、`shooting` 4。
  - `reference_timeout` 313 条（30 s），分布在 12 个库，最多的是 `movie_platform` 96、`donor` 65、`menu` 58。
  - `reference_too_many_rows` 2 条。
  - 原因没有查：`retail_world` 像是参考 SQL 与数据库 schema 对不上；超时是在 16 个进程并行、数据库放在 scratch 上测的，换负载可能有出入。
- **tune 上的 `y1`**：125／483 = 25.88%（跳过 10 条），远低于全体的 52%。分库：`bike_share_1` 29／104、`legislator` 36／177、`movie` 31／46、`professional_basketball` 29／157。
- **GRPO 数据**（`grpo/data/sft/`）：
  - `wrong_drafts.jsonl` 4125 条：train 3767（`wrong_result` 2481、`sql_error` 1286），tune 358（168、190）。收集时另丢掉 `preview_timeout` 35。
  - 参考 SQL 在奖励限制（5 s、10 万行）下跑不完的丢 24 条（`reference_timeout` 14、`reference_too_many_rows` 10）。
  - `train.jsonl` 3631 条，65 个库，`wrong_result` 2425、`sql_error` 1206；比可用的 train 错句少 116 条，是 `sft/balance.py` 的每库 250 条上限削掉的。
  - `tune.jsonl` 354 条，4 个库，`wrong_result` 165、`sql_error` 189。

### probe 与 tune 基线的结果（2026-11-27 23:00 EST）

**tune 基线**（`sft/jobs/10`、`11`，第二次调用是 T=0.7 采样，每条采一次；483 题，其中 `y1` 错的 358 条）：

| 组 | 修对 | 新查询自身的 EX | either-correct EX | regression |
|---|---|---|---|---|
| `y1`（greedy） | — | 25.88%（125／483） | — | — |
| `fresh` | 18／358 = 5.03% | 19.67% | 29.61% | 48 |
| `oracle_base` | 13／358 = 3.63% | 28.57% | 28.57% | 0 |
| `oracle_sft` | 28／358 = 7.82% | 31.68% | 31.68% | 0 |

**probe**（SFT 检查点，T=1.0、top_p=1.0，每个 prompt 8 个样本，奖励限制 5 s、10 万行）：

| | train | tune |
|---|---|---|
| 打分的 prompt | 3104（3631 条里 410 条超过 4096 token 被跳过，117 条参考 SQL 没跑出来） | 354 |
| 每样本修对率 | 10.74%（2668／24832） | 4.34%（123／2832） |
| 每样本执行失败率（含没输出 SQL） | 43.2% | 63.5% |
| 每样本抄原句率 | 3.1% | 3.1% |
| 至少修对一次的 prompt | 1257 条 = 40.5% | 70 条 = 19.8% |
| 8 个全修对 | 2 条 | 0 |
| 奖励不全相同、但没有修对的样本 | 366 条 = 11.8% | 43 条 = 12.1% |
| 奖励全相同且没有修对 | 1481 条 = 47.7% | 241 条 = 68.1% |

- train 一列的分母是参考 SQL 跑出来的 3104 条（24832 个样本）。`probe_train.jsonl.summary.json` 里按样本算的三个比率分母含 `reference_failed` 的 936 个样本，所以它写的是 10.35%、41.6%、3.0%；按 prompt 算的比率两边一致。
- **train 上 40.5% 的 prompt 至少修对一次，远高于 10% 的训练阈值。**
- `train_mixed.jsonl` 1621 条 = 1255 条有修对的样本 + 366 条只因为抄原句或没输出 SQL 才奖励不同；8 个全修对的 2 条不在里面。
- 按原句状态分（train）：`wrong_result` 2168 条里 810 条至少修对一次（37.4%，每样本 9.07%）；`sql_error` 936 条里 447 条（47.8%，每样本 14.62%）。tune：`wrong_result` 165 条里 29 条（17.6%），`sql_error` 189 条里 41 条（21.7%）。
- 每个 prompt 修对的样本数（train，0–8 个）：1847、584、308、168、90、57、33、15、2。
- **train 的每样本修对率是 tune 的约 2.5 倍**（10.74% 对 4.34%）。原因没有查。代理的推测有两条：tune 的 4 个库本来就难（`y1` 的 EX 25.9% 对全体 52.1%）；SFT 检查点是在 BIRD-train 的题上训的，train 的题它见过参考 SQL。报告里选检查点和比较都用 tune，不用 train 上的数字。
- T=1.0 下 tune 的每样本修对率 4.34%，评测采样（T=0.7）下每条采一次是 7.82%：训练温度的比较（`TEMP=0.7`）值得放在第一批。
- **评测采样下的 tune 基线 probe**（7394633，SFT 检查点，T=0.7、top_p=0.95，354 条 × 8 个样本）：每样本修对率 7.59%（215／2832），执行失败率 53.6%，抄原句率 3.7%，27.1% 的 prompt 至少修对一次，42.7% 的 prompt 奖励不全相同。文件 `outputs/sft/grpo/probe_tune_sft_evalsampling.jsonl`（已取回）。

### 第一批训练与评测采样 probe（2026-11-27 23:05 EST 提交，快照 `d652b80`）

| 作业 | 内容 | 卡型与排队 | 结果 |
|---|---|---|---|
| 7394631 `grpo04` | 默认超参数，输出 `checkpoints/grpo_default/` | **H100**（`atl1-1-03-012-18-0`），排队 1 min | `FAILED`，2 h 08 min，停在第 155／405 次更新 |
| 7394632 `grpo04` | `RUN_NAME=t07 TEMP=0.7`，输出 `checkpoints/grpo_t07/` | **H100**（`atl1-1-03-013-13-0`），排队 41 min | `FAILED`，51 min，停在第 93／405 次更新 |
| 7394633 `grpo03es` | 评测采样下的 tune 基线 probe，上限 1 h | **H100**（`atl1-1-03-012-28-0`），排队 39 min | `COMPLETED`，36 min |

- `grpo03es` 的脚本是从标准输入交给 `sbatch` 的，内容与 `03_probe.sbatch` 的 tune 那一段相同，只多了 `--eval-sampling` 并改了输出文件名；仓库里没有这个脚本文件。
- 两组崩溃的原因相同，见"NaN 梯度"一节。这两组的数字不进报告。
- 默认组第 100 次更新时的 tune 评估（T=1.0，训练内的评估流程）：每样本修对率 5.12%，执行失败率 62.1%，抄原句率 2.5%，无 SQL 0.07%，奖励全相同的 prompt 67.2%，KL 0.0019。SFT 基线在 T=1.0 下的 probe 是 4.34%，两者打分流程不同，只能粗略对照。
- `All reward functions returned None` 警告：默认组 155 次更新里 35 次，`TEMP=0.7` 组 93 次更新里 18 次（约每 5 次更新一次）。
- 已取回到本机 `D:\slm-sql-data\ice\slm-sql-experiment\`（md5 与远端一致）：三个作业的 `slurm/logs`、`probe_tune_sft_evalsampling.jsonl*`、两组的 `grpo_args.json` 和 `completions.jsonl`、默认组 `checkpoint-100` 的 `trainer_state.json`、`adapter_model.safetensors`、`adapter_config.json`。
- 远端 `checkpoints/grpo_default/`（1.0 GB，含 `checkpoint-100`）和 `checkpoints/grpo_t07/`（0.96 GB，没有检查点）还留着，没有用处了，删除前问用户。

### 接下来的顺序

这个顺序是 2026-11-27 向用户建议并得到同意的；其中的阈值和"先跑哪两组"是代理的建议，不是计划文档的规定。第 1–4 步已完成（第 3、4 步在本机做，见文首和"本机后备运行"），dev 也已跑完；剩第 5 步的回收（只针对 ICE，作业取消或跑完后再说）。

3. **训练先跑两组**：默认超参数和 `TEMP=0.7`；其余几组（见"超参数与消融"）看时间再加。单作业 卡数 × `--time` ≤ 16 GPU-hours，同时在跑合计 ≤ 32。第一批崩溃后，**2026-11-28 16:09 EST 重新提交**（用户同意，带 NaN 保护的快照 `206a508`，`--time` 8 h）：

   | 作业 | 内容 | 输出 | 状态（2026-11-29 10:48 EST） |
   |---|---|---|---|
   | 7406891 `grpo04` | `RUN_NAME=default_v2 sbatch grpo/jobs/04_train.sbatch` | `checkpoints/grpo_default_v2/` | `PENDING`，`Start Unknown`（11-28 22:27 时原因是 `Priority`） |
   | 7406892 `grpo04` | `RUN_NAME=t07_v2 TEMP=0.7 sbatch grpo/jobs/04_train.sbatch` | `checkpoints/grpo_t07_v2/` | `PENDING`，`Start Unknown` |

   - 本机两组已跑完（见"本机后备运行"），这两个作业现在是重复的；用户 2026-11-29 决定先不取消。如果它们开始跑，先向用户报告，再补记卡型、开始时间和采样参数。

   - 两个都是 `ice-gpu`、`--gres=gpu:1`、`-C HX00`。运行名加 `_v2` 是为了不删第一批的目录（脚本见到目录存在会拒绝）。
   - 规模：`train_mixed.jsonl` 1621 条（启动时打印 `dropped 0 longer than 4096`）、1 个 epoch、每次更新 4 个 prompt，共 405 次更新（1620 个 micro-batch）；每 100 次更新在 tune 的 354 条上评一次、存一次检查点。两组打印的采样参数都要与各自的 `--temperature` 一致。
   - **8 h 够不够**：训练本身约 2.6 h，4 次 tune 评估约 3.6 h，全程约 6.2 h，余量约 1.8 h。
   - 如果哪一组被 `TIMEOUT` 杀掉：`checkpoint-100`、`-200`、`-300` 还在，但学习率是余弦衰减，中途的检查点不等于跑完的一组。重提用新的 `RUN_NAME` 或先删 `checkpoints/grpo_<RUN_NAME>`；需要 8–16 h 就用更长的 `--time` 原样重提，或用 `GRPO_ARGS="--eval-steps 200"` 把评估减到 2 次。
   - `TEMP=0.7` 提到第一批的理由：本机 dev 上 T=1.0 的每样本修对率 2.3%、执行失败 59%，评测采样下是 5.5%、39%；ICE 上 tune 的对应数字是 4.34%（T=1.0，probe）和 7.59%（评测采样，probe）。
   - **作业结束后**：
     1. `sacct` 确认两个都是 `COMPLETED`；取回 `slurm/logs/grpo04-740689{1,2}.*`、两组的 `grpo_args.json`、`completions.jsonl`、各检查点的 `trainer_state.json`、`nan_batches/`（如果有）到本机同一个目录，核对 md5。
     2. **先看丢了多少个 micro-batch**：`grep "Forward passes dropped\|Non-finite gradient" slurm/logs/grpo04-740689*.out`。按第一批的频率预计每组 3 个左右（共 1620 个）；明显更多（代理定的线是超过 20 个）就先向用户报告，这一组的结果不能直接用。有 `nan_batches/*.pt` 就按"NaN 梯度"一节继续查根因。
     3. 从日志里记下：全程耗时、峰值显存、`All reward functions returned None` 的总次数、每 100 步的 tune 奖励与修对率（`.out` 里的 `eval_` 项）。
     4. 给两组的 `final`（需要时加 `checkpoint-N`）在 tune 上各做一次 probe，T=1.0 和 `--eval-sampling` 各一遍，与 `probe_tune_sft.jsonl`、`probe_tune_sft_evalsampling.jsonl` 两个基线比。`03_probe.sbatch` 没有这些开关，照 `grpo03es` 的做法从标准输入提交，`--model` 换成 `checkpoints/grpo_<RUN_NAME>/final`。提交 GPU 作业前向用户报告训练结果。
   - 选检查点和超参数用 probe 的每样本修对率（354 × 8 个样本）：tune 只有 354 条错句，`sft/jobs/10` 每条只采一次，1–2 个百分点的差异分不出好坏，那个结果只用于报告。
4. **（2026-11-29 已在本机完成，见文首；ICE 恢复后不必再跑）** 每组跑 `sft/jobs/10`、`11`（`SFT_MODEL=checkpoints/grpo_<RUN_NAME>/final SFT_NAME=grpo_<RUN_NAME> SKIP_BASELINES=1`，提交时带 `CONDA_ENVS_PATH`，并在命令行加 `-p ice-gpu --gres=gpu:1 -C HX00` 覆盖头部写死的 H200）。基线三组已跑完（7390843／7390844）。dev 只在最后跑一次。
   - 卡型：学期级 ICE 指南要求前后对比的作业用同一卡型。这里的 tune 评测是 T=0.7 采样，代理判断卡型不同相当于换一次随机种子，所以基线用了 `HX00`；用户 2026-11-27 知情，没有要求改。基线三组和 probe 实际都落在 H100，要严格对齐就把之后的评测钉 `-C H100`。
5. 回收：各组的 `grpo_args.json`、`trainer_state.json`、`completions.jsonl`、tune 的评测与比较 JSON、probe 的 summary、`y1` 的预测与评测；最终检查点的 adapter。远端留什么写回本文件。

## 本机后备运行（RTX 5080，2026-11-28 准备）

ICE 停摆时的后备：默认组在本机跑一遍（用户 2026-11-28 决定）；ICE 的 7406891 保留排队，哪边先跑完用哪边。超参数与 `default_v2` 相同，**tune 评估改成每 200 步一次**（用户选的），另加 `--cuda-memory-fraction 0.8`、`--generation-chunk 16`、`--sdpa-repeat-kv` 和 `PYTORCH_CUDA_ALLOC_CONF=garbage_collection_threshold:0.8`（都只影响显存与计算方式，不改 loss）。本机和 ICE 卡型不同、评估次数不同（评估会消耗随机数），两边的结果不是逐位复现关系。

- **Windows 上的显存外溢（2026-11-28 查明并解决）**：第一次启动（PID 23976，当时还带 `max_split_size_mb:512`）主进程内存 10 分钟内从 46 GB 涨到 69 GB，用户在第 8 次更新时手动停掉（日志 `logs/attempt1_default_local.*`）。调试包装 `D:\slm-sql-data\smoke\mem_debug\mem_probe.py` 测得：PyTorch 实际分配最多 8.5 GiB，但预留量每次采样多约 10 GB（14 → 25 → 35 GB）。Windows 驱动在显存满了以后把分配挪进系统内存、不报错，缓存分配器就从不回收；采样时 KV cache 逐 token 变长，缓存块用不上。之前本机全量复现在第 9 次更新显存溢出也是这个原因。加 `torch.cuda.set_per_process_memory_fraction(0.8)` 后，6 次更新里预留量稳定在 8.1–11.6 GB，主进程内存约 2.1 GB，每次更新 34–39 s（之前 45–80 s）。`train/grpo.py` 因此加了 `--cuda-memory-fraction`（默认不设，ICE 行为不变），2026-11-28 提交并推送（提交信息 "Add --cuda-memory-fraction to GRPO training"）；运行目录里的 `train/grpo.py`（md5 `32e87e5c`，LF）与这个提交一致，`.git-commit` 里记的 `90c8af7` 是其余文件的快照。
- **运行目录** `D:\slm-sql-data\local_run\slm-sql-experiment\`：`git archive` 的 `90c8af7` 快照（`.git-commit`）加上面提交的 `train/grpo.py`，`checkpoints/sft_lora/final`（从仓库复制），`grpo/data/sft/{train_mixed,tune}.jsonl`（md5 与 ICE 取回的一致）。不在 Google Drive 同步目录里。
- **数据库** `D:\slm-sql-data\bird_train\train_databases\`：从 `bird-bench.oss-cn-beijing.aliyuncs.com/train.zip`（8.9 GB，与 `sft/jobs/01` 同一来源）解压，70 个库、31 GB，训练和 tune 用到的 66 个库都在。`train.zip` 与解出的 `train/` 还在，可删。
- **启动**：用户自己运行 `powershell -NoProfile -ExecutionPolicy Bypass -File run_default_local.ps1`（代理用 `Start-Process` 起脱离会话的进程被自动权限检查拒绝，所以由用户启动）。脚本起一个最小化窗口的独立进程，输出 `logs/default_local.out`／`.err`，PID 与启动时间在 `logs/default_local.pid`，检查点在 `checkpoints/grpo_default_local/`（目录已存在就拒绝）。
- **压力测试**（`train_mixed.jsonl` 里最长的 8 条 prompt，3846–4084 token，2 次更新）：峰值显存 11.4 GiB（PyTorch 分配量），每次更新约 41 s，丢弃 0。completion 最长只有 257 token，到 384 时显存还会高一些；桌面程序另占约 2 GB（含 Wallpaper Engine）。交接里那次本机全量复现在第 9 次更新、采样阶段显存溢出，原因没有查清。
- **第二次启动**（PID 40352，2026-11-28 23:11 EST）：内存稳定在约 2.2 GB，稳态每次更新 22–30 s，没有非有限梯度；**第 63 次更新时在采样的预填充阶段真正显存溢出**（`Tried to allocate 2.35 GiB … 12.72 GiB allowed`：32 条序列一起补齐到约 4000 token）。日志 `logs/attempt2_default_local.*`，输出目录已删。
- **采样拆批与注意力（2026-11-29 查明）**：
  - 不能用 TRL 的 `steps_per_generation` 拆：默认 `loss_type="dapo"` 的分母是生成批里全部 completion 的 token 数，拆了就变成每个 prompt 单独归一化，梯度约放大 4 倍，实验就变了。
  - 改为 `--generation-chunk N`：子类重写 `_generate_single_turn`，分块调 `generate()` 再拼接（TRL 返回不带填充的列表，下游打分、优势和 loss 不变，只有采样随机数序列不同）。
  - 每块 8 条时立刻溢出（`sdpa_attention_forward` 要 6.86 GiB）：批内没有填充时 transformers 传 `enable_gqa=True`，而这台 Windows 的 torch 没有 FlashAttention，efficient 核不支持 GQA（小测试两者都报 `No available kernel`），于是退到 math 核，显存随 prompt 长度平方增长。块里两个 prompt 恰好等长时 16 条也会踩到。
  - 加 `--sdpa-repeat-kv`（先展开 KV 头，再走 efficient 核，数值等价）。最长 8 条 prompt 的压力测试：每块 8 条峰值 7.0 GiB、67 s／次；每块 16 条峰值 6.4 GiB、51 s／次。选 16。
  - 两个选项默认关闭，ICE 行为不变；2026-11-29 提交并推送（`71f5c7c`），运行目录里的 `train/grpo.py`（md5 `888e348b`）与这个提交一致。
- **第三次启动（正式运行）`default_local`**：PID 44784，2026-11-29 00:11 EST 由用户启动，05:33 正常结束。启动脚本加了 `--generation-chunk 16 --sdpa-repeat-kv`（`grpo_args.json` 里有记录），采样参数与 `--temperature 1.0` 一致。主进程内存全程约 2.2 GB。
- **`t07_local`**：由 `queue_t07_local.ps1` 在 05:34 自动启动（PID 44488），10:47 正常结束。队列的检查分支实际跑通了，日志里有 `default_local finished normally; starting t07_local`。采样参数 `temperature 0.7、top_p 1.0`，主进程内存约 2.26 GB。
- **两组结果**（日志 `logs/<RUN_NAME>.out`／`.err`，输出 `checkpoints/grpo_<RUN_NAME>/`，含 `checkpoint-100／200／300／400／405`、`final`、`init_merged`、`completions.jsonl`、`grpo_args.json`，每组约 1.3 GB）：

  | | `default_local`（T=1.0） | `t07_local`（T=0.7） |
  |---|---|---|
  | `Training took`（含 2 次 tune 评估） | 321.8 min | 312.4 min |
  | 丢弃的 micro-batch（共 1620 个） | 0 | 0 |
  | 峰值显存（PyTorch 统计） | 8.0 GiB | 8.0 GiB |
  | `All reward functions returned None` | 22 次（约 5.4%） | 22 次 |
  | 每次 tune 评估用时 | 2877 s、2737 s | 2746 s、2756 s |
  | 第 200 步：修对／执行失败／抄原句 | 6.29%／61.3%／1.73% | 8.86%／53.4%／1.66% |
  | 第 400 步：修对／执行失败／抄原句 | 5.90%／59.4%／1.87% | 8.51%／53.7%／1.38% |
  | 第 200／400 步奖励全相同的 prompt | 66.4%／67.2% | 68.6%／69.5% |
  | 第 200／400 步 KL | 0.0040／0.0048 | 0.0077／0.0079 |

  - 训练内的 tune 评估用的是各组自己的训练温度，两列不能横向比；和 SFT 基线 probe（T=1.0 4.34%，评测采样 7.59%）的打分流程也不同，只能粗略对照。两组都是第 400 步比第 200 步略低。结论要等 `final` 在同一采样设置下做完 probe。
  - 这两组的 tune 评估每 200 步一次（ICE 版是每 100 步一次），卡型也不同，所以不和 ICE 结果逐位对照。
- **本机启动长进程的做法**：代理用 `Start-Process` 起脱离会话的进程，会被自动权限检查拒绝，所以写好 `.ps1` 交给用户运行（`powershell -NoProfile -ExecutionPolicy Bypass -File <脚本>`）。代理同样停不了用户启动的进程，要停时请用户自己停。盯进度用 `D:\slm-sql-data\local_run\watch_default_local.sh`（每 60 s 查进程、内存、报错和进度，给 Monitor 用；进程名和日志名要按新任务改）。
- **盯内存**：`tasklist /FI "PID eq <PID>"` 的内存应稳定在几 GB；涨到几十 GB 就是显存外溢又出现了。真的显存溢出（OOM 报错）时，先关掉占 GPU 的桌面程序，原样重跑；还不行再考虑调小 `--max-prompt-length`，这会改变数据，要先问用户。

## 在 ICE 上的发现

- **greedy 输出随卡型变。** 同一软件环境、同一 batch size，H200（冒烟）与 H100（全量）的前 64 条里，原始输出逐字相同的只有 9 条，提取出的 SQL 相同的 42 条。`y1` 只在同一种卡上可复现：这份 `y1` 以 H100 为准，续跑钉 `-C H100`；以后要与它逐条对齐的 greedy 运行（例如 dev 的 `y1`）也钉同一种卡。报告里写"`y1` 生成一次后固定存档"，不写"可逐位复现"。
- `sft/jobs/01` 的路径问题没有出现：提交前先建好 `train_databases` 链接（悬空链接让脚本照常下载，解压后链接生效）。
- **登录节点的连接会时通时断**：2026-11-28 16:30–17:00 EST `ssh ice` 多次失败（16:56 那几次是在用户确认 VPN 连着之后），有时是 `Connection to 128.61.254.154 port 22 timed out`，有时是 `Connection closed by 128.61.254.154 port 22`，隔几分钟又能连上。`ice_wait.py` 遇到一次 ssh 失败就以 `ICE unreachable` 退出，不一定是 VPN 断了：先手动重试几次再请用户重连。
- **2026-11-28 晚 ICE 全集群停摆**（没有维护通知，`scontrol show reservation` 是 `No reservations in the system`，`sinfo -R` 为空）：22:01 和 22:27 EST 查，9 个分区正在跑的作业都是 0，排队的只有本项目这 2 个；H100／H200 等节点几乎全是 `completing`，不少带 `*`（调度器联系不上节点）；登录节点 ssh 多数被 `Connection closed`，重试 3–6 次才连上一次。作业保持排队、不重提；拖到 11-29 上午仍未恢复就建议用户给 PACE support 发工单。
- CPU 作业不排队。GPU 排队看时段：2026-11-27（周五）下午两个 H100／H200 单卡作业提交后一分钟内就开始；同一天 18:00–18:35 提交的三个单卡作业各排了 35–48 分钟（`Priority`）；23:05 一起提交的三个，一个 1 分钟内开始，另两个排了 39–41 分钟。
- **参考 SQL 在 GPU 作业里会跑不出来。** `build_dataset` 已经丢掉了在奖励限制下跑不完的参考 SQL（24 条），probe 时仍有 117 条 train prompt（3.6%）是 `reference_failed`，集中在大库：`donor` 24、`coinmarketcap` 14、`music_platform_2` 13，`social_media`、`world_development_indicators`、`language_corpus` 各 9。冒烟训练的 16 条里也有 4 条（警告 5 次）。原因没有查；代理的推测是这些参考 SQL 的耗时贴近 5 s 上限，在 GPU 作业里和候选 SQL 并行跑、数据库文件又是第一次读时就超时。影响：这些 prompt 的奖励是 `None`，TRL 打印 `All reward functions returned None`，这一组对梯度没有贡献。`train_mixed.jsonl` 里没有 probe 时失败的这 117 条，但训练时同样的事还会发生在别的 prompt 上：第一批默认组 155 次更新（620 个 prompt）里这条警告出现 35 次，约 5.6%；`TEMP=0.7` 组 93 次更新里 18 次。
- **数据库第一次读很慢**：probe 开头 36–44 条用了约 10 min，冒烟训练里每个 prompt 第一次出现的那次更新要 120–147 s，第二轮降到 17–69 s；正式训练开头约半小时都在付这个代价。短作业的每步耗时不能直接外推到长作业，作业开头的速度也不能直接外推到全程。

## NaN 梯度（第一批两组崩溃的原因，根因未找到）

- **现象**：某一次更新的梯度突然是 NaN，之前没有变大的过程（默认组前 150 次的 `grad_norm` 在 0.18–0.45，第 155 次是 `nan`；`TEMP=0.7` 组前 90 次在 0.24–0.51，出事在第 93 次）。梯度裁剪把 NaN 传给所有参数，权重全部变成 NaN，下一次采样报 `probability tensor contains either inf, nan or element < 0` 后崩溃。
- **前向正常、反向出 NaN**：出事那次更新的 KL、entropy、奖励都是有限值（TRL 的日志平均对 NaN 不做过滤，有 NaN 就会显示 `nan`）。日志里的 `loss` 不能当证据：`Trainer` 默认开着 `logging_nan_inf_filter`，NaN 的 loss 会被上一段的均值替掉。
- **已排除**（2026-11-28）：
  - 奖励为 `None` 的 prompt：默认组在第 93 次更新用同一批 prompt（id 8294、272、3146、5782，其中 5782 是 `reference_failed`）正常通过，`TEMP=0.7` 组在这一批上出事；默认组出事的那一批（id 3924、5262、4638、4665）没有 `reference_failed`。
  - 左填充造成的全遮蔽注意力行：本机 torch 2.11 单测 `scaled_dot_product_attention`（bf16 与 fp32，400 次），这些行的输出是 0，前向与反向都没有非有限值。
  - 合并后的模型权重与词向量：没有非有限值，最大绝对值 211（`layers.8.self_attn.k_proj.bias`）。
  - 出事那两步生成的 SQL：长度与字符都在正常范围。
  - 出事的那 8 个 prompt 本身：本机 5080 上用随机奖励反复跑了 80 次更新（320 个 micro-batch），没有出现 NaN。这只是弱证据：按 ICE 的频率（约每 120 次更新一次）80 次内碰不到的概率约一半，而且随机奖励下权重偏离起点很少（KL 0.0007，ICE 出事时是 0.002–0.003）。
- **本机复现不了完整场景**：完整的 `train_mixed.jsonl` 在 16 GB 的 5080 上第 9 次更新就显存溢出；本机也没有 BIRD-train 数据库，只能用随机奖励。
- **没有查的方向**（代理的推测，都没有证据）：bf16 下带 mask 的注意力核在特定数值上的反向；reentrant 梯度检查点下的重算；采样到词表里极少见的 token。
- **处理**：`train/grpo.py` 的保护（见"代码"表）。它不消除原因，只让一次 NaN 不再毁掉整组，并留下出事的那一批。
- **拿到 `nan_batches/*.pt` 之后怎么查**：文件里有 `inputs`（`prompt_ids`、`prompt_mask`、`completion_ids`、`completion_mask`、`advantages`、`ref_per_token_logps` 等）、`lora`（出事时的 LoRA 权重）、`bad_params`。在 `init_merged` 上加载这份 LoRA，对这一批重算 loss 并反向：先看能不能稳定复现；能复现就依次换成 fp32、关梯度检查点、`attn_implementation="eager"`、开 `torch.autograd.detect_anomaly()`，看哪一项让 NaN 消失、NaN 最先出现在哪一层。长 prompt 在本机可能显存不够，那就在 ICE 上做。
- 本机调试用的脚本和输出在 `D:\slm-sql-data\smoke\nan_debug\`（3.1 GB，不在仓库里）：`repro.py`（随机奖励、抓到 NaN 就存盘停下）、`guard_test.py`（注入 NaN 验证保护）、`sdpa_test.py`、`emb_scan.py`、三个运行目录。可随时删。

## 上 ICE 仍要注意的坑

- `sft/jobs/*.sbatch` 头部写的是 `--gres=gpu:H200:1` 且不写 `-p`：提交时在命令行覆盖 `-p ice-gpu --gres=gpu:1 -C HX00`。提交后立刻看 `squeue` 的分区列和 `REASON`。
- `train/grpo.py` 不支持续训，`--time` 要留够；超时就得从头来。Slurm 不让用户给已经在跑的作业加时间，只能取消后用更长的 `--time` 重提。
- greedy 输出随 batch size 变（本机实测 batch 4 与 batch 1 不同）：`y1` 用 `GEN_BATCH=16` 一次跑完，中途不改。
- 修复前的输出不能续跑（`generation_version` 变了）：不要把 Feiyang 旧的 `train_greedy.jsonl` 拿来接着跑。
- ICE 显存大：可以试 `--no-gradient-checkpointing`，或把 `--batch-size` 调到 16、`--grad-accum` 调到 2（每次更新仍是 4 个 prompt）。用 `SMOKE_ARGS` 在 `02_smoke` 里量一下再定。
- 计算节点上 `import torch, transformers` 约 2 分钟，每个 Python 进程付一次；GPU 作业的第一批另有约 4.5 分钟冷启动。
- 上传用 `git -c core.autocrlf=false -c core.eol=lf archive HEAD | ssh ice 'tar -xf - -C <目录>'`；核对时拿远端 `md5sum` 和本地 `git cat-file blob HEAD:<路径> | md5sum` 比。

## 超参数与消融

都还没调，现在的默认值只是起点；在 tune 上选，不看 dev。

- 主实验：默认（`--learning-rate 1e-5`、`--beta 0.04`、`--temperature 1.0`、`--alpha 1`、`--lam 0.1`）。
- 要比的：`TEMP=0.7`（评测时第二次调用是 T=0.7 采样，训练温度设 0.7 让被优化的分布更接近评测时的分布，但探索更少）；`LR=5e-6`、`LR=2e-5`；`BETA=0`。
- 计划里的消融：SFT only vs SFT+RL；`α = 0`。oracle 协议下 `α` 只改变"修对"与其它取值的间距，组内标准化后影响很小，这一点报告里要说明。
- 报告指标沿用计划：combined accuracy（上界）、新查询自身的 EX、抄袭率、成本；按原句状态（SQL error／wrong result）分表。
- 报告里要写明训练时丢弃了梯度非有限的 micro-batch，并给出每组丢弃的个数。

## 本机冒烟的数字（RTX 5080）

数据是 BIRD **dev** 的错句，只为验证流程，检查点已删。这些数字不能进报告，也不能用来定超参数。

- 默认配置（每次更新 4 个 prompt × 8 个样本，prompt ≤ 4096 token，completion ≤ 384，梯度检查点开）：峰值显存 9.4–9.8 GiB，每次更新 21–50 s（平均约 35 s），折合每个 prompt 约 9 s。
- SFT LoRA 在 43 个 dev 错句上各采 8 个：训练用的采样（T=1.0）下每个样本修对率 2.3%、执行失败 59%，14% 的 prompt 至少修对一次，28% 的 prompt 奖励不全相同；评测用的采样下修对率 5.5%、执行失败 39%、19% 至少修对一次。
- 当时由此推断约七成 prompt 对 GRPO 没有信号。BIRD-train 上的实测是 47.7%（见"probe 与 tune 基线的结果"），tune 上是 68.1%。

## 需要知道的细节

- **奖励与最终评测的差别**：奖励用 5 s 超时、10 万行上限（计划规定），`sft/jobs` 的评测用 30 s、1000 万行。跑 5–30 s 才出结果的 `y2` 在奖励里算错、评测里可能算对。
- **检查点结构**：`<output-dir>/checkpoint-N` 与 `final` 只有 GRPO adapter，`adapter_config.json` 的基座指向 `<output-dir>/init_merged`。`--output-dir` 用相对路径并从仓库根目录运行，换机器才能加载。直接把 GRPO adapter 加到原始基座上会漏掉 SFT 的权重。`--merge-final` 另存一个完整模型（约 1 GB）。
- **采样参数**：TRL 自己构造 `GenerationConfig`，transformers 会把其中等于库默认值的字段换成模型 `generation_config.json` 里的值（SLM-SQL 是 T=0.7、top_p=0.8、惩罚 1.05），而 loss 按 `--temperature` 算 logprob。`train/grpo.py` 训练时把模型的这些默认值清掉，保存前恢复，启动时打印并核对实际采样参数，不一致就退出。
- **LoRA dropout 设为 0**：TRL 采样时模型处于训练模式，dropout 会让采样用的网络和算 logprob 的网络不一致。
- **prompt 长度**：dev 的修复 prompt p50 约 2500 token、p95 约 5000，默认 `--max-prompt-length 4096` 丢掉了约 10%。BIRD-train 上：`train.jsonl` p50=1385、p95=7844、max=9233，超过 4096 的 410 条（11.3%）被丢掉；`train_mixed.jsonl` 来自 probe 过的 prompt，p50=1185、p95=2831、max=4084，没有被丢的；`tune.jsonl` p50=2078、p95=3329、max=3720。调大上限会增加显存。
- **旧的 SFT 检查点**是在采样得到的错句上训的，仍可作为 GRPO 的起点，报告里要写清楚。检查点里没有 `trainer_state.json`、训练日志和 `build_stats.json`，要看 loss 曲线得向 Feiyang 要。
- **合并进 `main` 时**：`sft` 的文件是按文件复制进来的，不是 `git merge`。`generate/run_model.py`、`run_bird.py`、`run_regenerate.py` 两边都有改动，以 `sft` 的版本为底再叠加本分支的修改。
- `sft` 分支遗留、未处理：提交了 `train/__pycache__/sft.cpython-310.pyc`（本分支没取）；`run_r5.py` 的 `parse_critique` 只去掉围栏代码块，行内 SQL 会漏进重写 prompt。
- 计划的时间线：SFT 检查点 12-5 前没好就跳过 GRPO；RL 12-6 前跑不起来就只报 SFT。ICE 期末排队会变长，正式训练尽早提交。

## 项目结束后要删的东西

用户 2026-11-27 要求：项目做完后提醒删除，执行前让用户确认。

- Windows 本机：conda 环境 `slm-sql`（`conda env remove -n slm-sql`）、`D:\slm-sql-data\`。其中 `D:\slm-sql-data\ice\` 是从 ICE 取回的结果，`D:\slm-sql-data\local_run\` 里有本机两组 GRPO 的检查点和日志（目前报告要用的训练结果都在这里），删之前先确认报告要用的已另存。
- ICE：整个 `~/scratch/cs7650/project/`（`conda-envs/sql_dev` 是项目环境，`slm-sql-experiment/` 是代码快照、BIRD-train 数据库、输出、检查点）。先确认结果已回收，再用 CPU 作业删：`sbatch -c 2 --mem=4G --time=01:00:00 -o ~/rm-%j.out --wrap 'rm -rf <完整路径>'`。
- ICE 共用 HF 缓存里的 `cycloneboy/SLM-SQL-0.5B`：用 `hf cache rm`，不用 `rm -rf`。`~/scratch/conda-envs/` 下是研究项目的环境，不动。

## 本机环境（Windows）

- conda 环境 `slm-sql`：Python 3.12.16、torch 2.11.0+cu128、transformers 4.57.1、peft 0.17.1、trl 0.25.1。没有 pytest，测试用 `python -m unittest tests.test_grpo_reward -v`。
- `D:\slm-sql-data\bird\`：BIRD dev 数据库（`dev_databases`，1.4 GB）和 `dev.zip`。`D:\slm-sql-data\smoke\`：冒烟用的 dev 错句、GRPO 数据文件和 probe 输出，以及 `nan_debug\`（见"NaN 梯度"一节）和 `mem_debug\`（`mem_probe.py` 与各次显存测试的日志，见"本机后备运行"），可随时删。`D:\slm-sql-data\local_run\`、`bird_train\` 见"本机后备运行"。本机冒烟命令的数据路径都指向这里，不放进 Google Drive 同步的仓库目录。
- 仓库里的 `data/bird/` 有 dev 的 prompt 文件（`utils/download_bird.py` 下载，已被 `.gitignore` 忽略）。
- 工作区文件是 CRLF（`core.autocrlf=true`），仓库里是 LF；新写的 `grpo/config.sh`、`grpo/jobs/*.sbatch` 在工作区里是 LF。
- 控制台是 GBK，脚本输出含特殊字符时先设 `PYTHONIOENCODING=utf-8`。
