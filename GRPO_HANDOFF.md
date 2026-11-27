# GRPO 分支交接（Method 2 stage 2）

只记当前状态，每次会话收尾整份替换。最后更新：2026-11-27 18:45 EST（第四次会话收尾：作业链前四个已完成，结果已取回本机并核对；冒烟、tune 基线、probe 四个作业在 ICE 上排队，会话已关闭、没有后台等待在盯）。

**下个会话的任务：查四个排队作业跑到哪了，取回并核对结果，按 probe 的数字决定训不训练。** 从"接下来的顺序"一节开始做；第一条命令是 `ssh ice 'sacct -j 7387496,7390843,7390844,7390845 -X -o JobID,JobName%10,State,Start,Elapsed,Timelimit,ExitCode,NodeList'`。

## 已定的事

- **协议：沿用 `sft` 分支的 oracle-repair**（用户 2026-11-27 决定）。只有错的原句进第二次调用，prompt 写明"上一句是错的"，输出 `<think>Mistake/Fix</think><answer>```sql```</answer>`。因此 `r(y1)` 恒为 0，奖励只有四个取值：修对 `1+α`、仍错 `0`、抄原句 `−λ`、无 SQL `−1`；计划里的 KEEP 率、50/50 平衡、regression 惩罚在这个协议下不存在。结果按计划的硬规则只能当上界报告，写报告时要说明。
- **greedy 修复在 `grpo` 分支上做，`y1` 在 `grpo` 分支里重跑**（用户 2026-11-27 决定）。还没告诉组里，也没进 `main`。重跑后 GRPO 的训练数据与 Feiyang 现有 SFT 数据（在采样得到的错句上建的）不是同一批原句。
- **实验在 ICE 上跑，GPU 用 H100 或 H200**（用户 2026-11-27 决定）：`-p ice-gpu --gres=gpu:1 -C HX00`。本机 5080 只做冒烟。
- **这个课程项目不建 `logic-and-troubleshooting.md` 和 `interview-prep.md`**（用户 2026-11-27 决定），不再询问；状态只靠本文件。

## 当前状态

- 代码都在本地 `grpo` 分支，已提交（用户 2026-11-27 同意提交）：`c739020`（从 `origin/sft` 取来的文件）、`2ddf8be`（greedy 修复与 GRPO 代码）、`a4c9c37`（`grpo/config.sh` 与 `grpo/jobs/`），其余是只改本文件的提交。**没有推送过**，推送前先问用户。
- ICE 上的快照是 `d652b80`（远端 `.git-commit` 记着提交号）；本地在它之后的提交只改了本文件，代码与远端一致，不必重传。7387197–7387496 是在 `3859528` 加工作区脚本的状态下提交的，脚本内容与 `a4c9c37` 逐字相同；7390843–7390845 是在 `d652b80` 快照下提交的。
- 仓库根目录的 `Final Report Experiment Plan….docx` 未跟踪，不提交。

### 代码

| 文件 | 内容 | 验证 |
|---|---|---|
| `generate/oracle_prompt.py`、`sft/`、`train/sft.py`、`utils/evaluate.py`、`utils/download_bird.py`、`requirements.txt` | 从 `origin/sft`（`59d64c0`）按文件取，未改 | — |
| `generate/run_model.py` | greedy 修复：`model.generate(..., use_model_defaults=False)`；采样时显式沿用模型自带的 top_k、repetition_penalty，temperature、top_p 按传入值；`GENERATION_VERSION = "batched-v2"` | 本机：换 3 个 seed，greedy 输出相同；采样随 seed 变、同 seed 可复现 |
| `generate/run_bird.py`、`run_regenerate.py` | 元数据用 `GENERATION_VERSION`；`run_bird` 补写 `batch_size`、`generation_version` | 本机：续跑成功，换 batch size 被拒绝 |
| `grpo/reward.py` | `R = r(y2) + α(r(y2) − r(y1)) − λ·copied − no_sql`；每条完成写进 `completions.jsonl` | `tests/test_grpo_reward.py` 15 个测试，本机与 ICE 都通过 |
| `grpo/build_dataset.py` | `wrong_drafts.jsonl` → `train.jsonl`／`tune.jsonl`；默认只用 greedy 原句 | 本机在 dev 错句上跑通 |
| `grpo/probe.py` | 每个 prompt 采 8 个并打分，不训练；`--write-mixed` 留下奖励不全相同的 prompt | 本机跑通 |
| `train/grpo.py` | TRL `GRPOTrainer`；先把 SFT LoRA 合并进基座存到 `<output-dir>/init_merged`，再训练新的 LoRA。**不支持续训** | 本机 3 步、6 步两次冒烟通过 |
| `grpo/config.sh` | GRPO 各步共用：`INIT_ADAPTER`（默认 `checkpoints/sft_lora/final`）、`GRPO_DATA=grpo/data/<TAG>`、`GRPO_OUT=outputs/<TAG>/grpo` | — |
| `grpo/jobs/00_setup_env.sbatch` | CPU：在 `<仓库上级>/conda-envs/sql_dev` 建环境、缓存模型、跑奖励测试 | ICE 作业 7387122 完成 |
| `grpo/jobs/01_collect_and_build.sbatch` | CPU：只用 greedy 的 `sft.collect_wrong_drafts`，再 `grpo.build_dataset` | ICE 作业 7387495 完成 |
| `grpo/jobs/02_smoke.sbatch` | GPU 1 h：奖励测试、CUDA 运算、6 步训练（16 个 prompt）、32 个 prompt 的 probe | 作业 7387496 已提交，还在排队 |
| `grpo/jobs/03_probe.sbatch` | GPU：SFT 检查点先在 tune 上 probe（基线），再在 train 上 probe 并写 `train_mixed.jsonl` | 只过了 `bash -n` |
| `grpo/jobs/04_train.sbatch` | GPU：`train.grpo`，变量 `RUN_NAME`、`LR`、`BETA`、`TEMP`、`ALPHA`、`LAM`、`TRAIN_FILE`、`GRPO_ARGS`；输出 `checkpoints/grpo_<RUN_NAME>`，目录已存在就拒绝 | 只过了 `bash -n` |

`grpo/jobs` 的 GPU 脚本头部已写 `ice-gpu`、`HX00`，直接 `sbatch` 即可；它们自己会把 `CONDA_ENVS_PATH` 指到 `<仓库上级>/conda-envs`。用法另见 `README.md` 的 GRPO 一节（README 还没写 `grpo/jobs`）。

## ICE 现状

先读学期级的 `Fall 2026/_agent/ice-coursework.md` 和 `_agent/ice-reference/ICE_GUIDE.md`。`ssh ice` 需要 VPN（连上 6 小时后断）；等作业用 `_agent/tools/ice_wait.py <作业号>`（后台运行）。

- 项目目录 `~/scratch/cs7650/project/`：
  - `slm-sql-experiment/`：`git archive HEAD` 的快照（提交号在 `.git-commit`）；`checkpoints/sft_lora/final`（SFT LoRA，md5 与本机一致）；`data/bird/`（39 GB：BIRD-train 9428 条 prompt，数据集 revision `36c191b4`；70 个数据库；`train_split.json`）；`train_databases -> data/bird/train_databases` 链接。
  - `conda-envs/sql_dev`：Python 3.12.16、torch 2.11.0+cu128、transformers 4.57.1、trl 0.25.1、peft 0.17.1（与本机 `slm-sql` 相同）；快照 `conda-envs/sql_dev-freeze-2026-11-27.txt`。
- `sft/jobs/*.sbatch` 的 `conda activate sql_dev`：提交时带 `CONDA_ENVS_PATH=$HOME/scratch/cs7650/project/conda-envs` 就能按名字找到，不需要 `~/.condarc`。
- HF 缓存里已有 `cycloneboy/SLM-SQL-0.5B`（revision `17386d1d`）。
- tune 划分：4 个数据库 493 题（`bike_share_1`、`legislator`、`movie`、`professional_basketball`），train 8935 题，seed 6604。

### ICE 作业链（2026-11-27 14:30 起）

| 作业 | 内容 | 状态（18:42 EST） |
|---|---|---|
| 7387197 `sft02` | 全量 greedy `y1`，9428 条，batch 16，**H100**（`atl1-1-03-013-13-0`） | 完成，3 h 03 min（生成 3 h 01 min，平均 1.15 s／条） |
| 7387198 `sft03` | 评测 `y1`（CPU） | 完成，20 min |
| 7387199 `sft09` | tune 子集（CPU） | 完成，1 min |
| 7387495 `grpo01` | 错句收集与建数据集（CPU） | 完成，6 min |
| 7387496 `grpo02` | GRPO 冒烟（GPU 1 h，`ice-gpu`、`HX00`） | **排队中**（约 18:00 起），`REASON=Priority`，没有预计开始时间 |
| 7390843 `sft10` | tune 基线三组（`fresh`、`oracle_base`、`oracle_sft`），GPU 2 h，`ice-gpu`、`HX00`；`SFT_MODEL=checkpoints/sft_lora/final SFT_NAME=sft` | 18:35 提交，排队中，`Priority` |
| 7390844 `sft11` | 给三组打分并与 `y1` 比较（CPU） | 等 `afterok:7390843` |
| 7390845 `grpo03` | probe：tune 基线，再 train 并写 `train_mixed.jsonl`，GPU 6 h，`ice-gpu`、`HX00` | 18:35 提交，排队中，`Priority` |

预计运行时间（都是估计，ICE 上还没有 probe 和训练的实测吞吐）：冒烟 15–25 min；`sft10` 45–60 min（三组各重新生成约 358 条错句，每组另有约 6.5 min 的导入和冷启动）；`sft11` 约 5 min；probe 2.5–4.5 h（3985 条 prompt × 8 个样本，按每条 2–4 s 估，冒烟里 32 条 probe 的耗时出来后修正）。18:39 时 12 个 H100／H200 节点 4 个全满、8 个部分占用。

`sft10`、`grpo03` 没等冒烟就提交了（用户 2026-11-27 同意）：排队是瓶颈，这两个不依赖冒烟，probe 能续跑。`-C HX00` 同时收 H100 和 H200；实际落在哪种卡，作业开始后记到这张表里。`sft/config.sh` 的 `CKPT` 是 `checkpoints/sft_sft`，ICE 上没有这个目录，所以 `sft10` 必须显式给 `SFT_MODEL`。

更早完成的：7387122（建环境，6 min）、7387123（`sft01` 下载数据，10 min）、7387196（前 64 条 greedy 冒烟，H200，8 min）。

### 已取回的结果（2026-11-27 18:30 EST）

取回到本机 `D:\slm-sql-data\ice\slm-sql-experiment\`，目录结构与远端相同：`outputs/`（`sft/`、`smoke/`）、`grpo/data/sft/`、`slurm/logs/`、`.git-commit`。28 个文件、179 MB，md5 与远端逐个一致；远端原件没有删。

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

### 接下来的顺序

这个顺序是 2026-11-27 向用户建议并得到同意的；其中的阈值和"先跑哪两组"是代理的建议，不是计划文档的规定。

1. **查作业、取回结果。** 四个作业的日志和输出取回到同一个本机目录，核对 md5；把各 GPU 作业实际落在 H100 还是 H200 记进上面的表。
   - `grpo02`：`Sampling settings used for generation`、每步耗时、`Peak GPU memory`、probe 32 条的耗时。
   - `sft10`／`sft11`：`outputs/sft/tune_{fresh,oracle_base,oracle_sft}_eval.json` 与 `_comparison.json`，三组的 either-correct EX。
   - `grpo03`：`outputs/sft/grpo/probe_tune_sft.jsonl`、`probe_train.jsonl` 及各自的 `.summary.json`，`grpo/data/sft/train_mixed.jsonl` 的条数。被 `TIMEOUT` 杀掉就原样重提，probe 会续跑。
2. **按 probe 决定训不训练。** 主要看 train 上的 `prompts_with_a_fix`（8 个样本里至少修对一次的 prompt 占比）：10% 以上（约 360 条）就训练；低于 5% 时信号太少，按计划只报 SFT，把 probe 的数字写成负面结果；中间的情况向用户报告后再定。本机 dev 上是 14%，只能当参考。
   - `train_mixed.jsonl` 按"奖励不全相同"筛，其中一部分 prompt 没有任何修对的样本，奖励不同只是因为有的样本抄了原句或没输出 SQL（本机 dev 上 mixed 28%、有修对的 14%）。取回 `probe_train.jsonl` 后把这两类分开数，报告给用户。
   - `03_probe` 只在 T=1.0 下 probe tune。评测采样（`--eval-sampling`）下的 tune 基线还没跑，要另提一个小作业或改脚本；它用来和 GRPO 检查点比，354 条，很便宜。
3. **训练先跑两组**：默认超参数和 `TEMP=0.7`，按冒烟的每步耗时定 `--time`；其余几组（见"超参数与消融"）看时间再加。单作业 卡数 × `--time` ≤ 16 GPU-hours，同时在跑合计 ≤ 32。
   - `TEMP=0.7` 提到第一批的理由：本机 dev 上 T=1.0 的每样本修对率 2.3%、执行失败 59%，评测采样下是 5.5%、39%。
   - 选检查点和超参数用 probe 的每样本修对率（354 × 8 个样本）：tune 只有 354 条错句，`sft/jobs/10` 每条只采一次，1–2 个百分点的差异分不出好坏，那个结果只用于报告。
4. 每组跑 `sft/jobs/10`、`11`（`SFT_MODEL=checkpoints/grpo_<RUN_NAME>/final SFT_NAME=grpo_<RUN_NAME> SKIP_BASELINES=1`，提交时带 `CONDA_ENVS_PATH`，并在命令行加 `-p ice-gpu --gres=gpu:1 -C HX00` 覆盖头部写死的 H200）。基线三组已由 7390843／7390844 在跑。dev 只在最后跑一次。
   - 卡型：学期级 ICE 指南要求前后对比的作业用同一卡型。这里的 tune 评测是 T=0.7 采样，代理判断卡型不同相当于换一次随机种子，所以基线用了 `HX00`；用户 2026-11-27 知情，没有要求改。要严格对齐就看基线落在哪种卡，之后的评测钉同一种。
5. 回收：各组的 `grpo_args.json`、`trainer_state.json`、`completions.jsonl`、tune 的评测与比较 JSON、probe 的 summary、`y1` 的预测与评测；最终检查点的 adapter。远端留什么写回本文件。

## 在 ICE 上的发现

- **greedy 输出随卡型变。** 同一软件环境、同一 batch size，H200（冒烟）与 H100（全量）的前 64 条里，原始输出逐字相同的只有 9 条，提取出的 SQL 相同的 42 条。`y1` 只在同一种卡上可复现：这份 `y1` 以 H100 为准，续跑钉 `-C H100`；以后要与它逐条对齐的 greedy 运行（例如 dev 的 `y1`）也钉同一种卡。报告里写"`y1` 生成一次后固定存档"，不写"可逐位复现"。
- `sft/jobs/01` 的路径问题没有出现：提交前先建好 `train_databases` 链接（悬空链接让脚本照常下载，解压后链接生效）。
- CPU 作业不排队。GPU 排队看时段：2026-11-27（周五）下午两个 H100／H200 单卡作业提交后一分钟内就开始；同一天 18:00 之后提交的单卡作业排了 40 分钟以上还没开始（`Priority`）。

## 上 ICE 仍要注意的坑

- `sft/jobs/*.sbatch` 头部写的是 `--gres=gpu:H200:1` 且不写 `-p`：提交时在命令行覆盖 `-p ice-gpu --gres=gpu:1 -C HX00`。提交后立刻看 `squeue` 的分区列和 `REASON`。
- `train/grpo.py` 不支持续训，`--time` 要留够；超时就得从头来，或者先用 `GRPO_ARGS="--max-steps N"` 设小。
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

## 本机冒烟的数字（RTX 5080）

数据是 BIRD **dev** 的错句，只为验证流程，检查点已删。这些数字不能进报告，也不能用来定超参数。

- 默认配置（每次更新 4 个 prompt × 8 个样本，prompt ≤ 4096 token，completion ≤ 384，梯度检查点开）：峰值显存 9.4–9.8 GiB，每次更新 21–50 s（平均约 35 s），折合每个 prompt 约 9 s。
- SFT LoRA 在 43 个 dev 错句上各采 8 个：训练用的采样（T=1.0）下每个样本修对率 2.3%、执行失败 59%，14% 的 prompt 至少修对一次，28% 的 prompt 奖励不全相同；评测用的采样下修对率 5.5%、执行失败 39%、19% 至少修对一次。
- 由此推断（要在 BIRD-train 上确认）：约七成 prompt 对 GRPO 没有信号，先 probe 再训练能省掉大部分算力。

## 需要知道的细节

- **奖励与最终评测的差别**：奖励用 5 s 超时、10 万行上限（计划规定），`sft/jobs` 的评测用 30 s、1000 万行。跑 5–30 s 才出结果的 `y2` 在奖励里算错、评测里可能算对。
- **检查点结构**：`<output-dir>/checkpoint-N` 与 `final` 只有 GRPO adapter，`adapter_config.json` 的基座指向 `<output-dir>/init_merged`。`--output-dir` 用相对路径并从仓库根目录运行，换机器才能加载。直接把 GRPO adapter 加到原始基座上会漏掉 SFT 的权重。`--merge-final` 另存一个完整模型（约 1 GB）。
- **采样参数**：TRL 自己构造 `GenerationConfig`，transformers 会把其中等于库默认值的字段换成模型 `generation_config.json` 里的值（SLM-SQL 是 T=0.7、top_p=0.8、惩罚 1.05），而 loss 按 `--temperature` 算 logprob。`train/grpo.py` 训练时把模型的这些默认值清掉，保存前恢复，启动时打印并核对实际采样参数，不一致就退出。
- **LoRA dropout 设为 0**：TRL 采样时模型处于训练模式，dropout 会让采样用的网络和算 logprob 的网络不一致。
- **prompt 长度**：dev 的修复 prompt p50 约 2500 token、p95 约 5000，默认 `--max-prompt-length 4096` 丢掉了约 10%。BIRD-train 的分布要另看（训练脚本启动时会打印）；调大会增加显存。
- **旧的 SFT 检查点**是在采样得到的错句上训的，仍可作为 GRPO 的起点，报告里要写清楚。检查点里没有 `trainer_state.json`、训练日志和 `build_stats.json`，要看 loss 曲线得向 Feiyang 要。
- **合并进 `main` 时**：`sft` 的文件是按文件复制进来的，不是 `git merge`。`generate/run_model.py`、`run_bird.py`、`run_regenerate.py` 两边都有改动，以 `sft` 的版本为底再叠加本分支的修改。
- `sft` 分支遗留、未处理：提交了 `train/__pycache__/sft.cpython-310.pyc`（本分支没取）；`run_r5.py` 的 `parse_critique` 只去掉围栏代码块，行内 SQL 会漏进重写 prompt。
- 计划的时间线：SFT 检查点 12-5 前没好就跳过 GRPO；RL 12-6 前跑不起来就只报 SFT。ICE 期末排队会变长，正式训练尽早提交。

## 项目结束后要删的东西

用户 2026-11-27 要求：项目做完后提醒删除，执行前让用户确认。

- Windows 本机：conda 环境 `slm-sql`（`conda env remove -n slm-sql`）、`D:\slm-sql-data\`。其中 `D:\slm-sql-data\ice\` 是从 ICE 取回的结果，删之前先确认报告要用的已另存。
- ICE：整个 `~/scratch/cs7650/project/`（`conda-envs/sql_dev` 是项目环境，`slm-sql-experiment/` 是代码快照、BIRD-train 数据库、输出、检查点）。先确认结果已回收，再用 CPU 作业删：`sbatch -c 2 --mem=4G --time=01:00:00 -o ~/rm-%j.out --wrap 'rm -rf <完整路径>'`。
- ICE 共用 HF 缓存里的 `cycloneboy/SLM-SQL-0.5B`：用 `hf cache rm`，不用 `rm -rf`。`~/scratch/conda-envs/` 下是研究项目的环境，不动。

## 本机环境（Windows）

- conda 环境 `slm-sql`：Python 3.12.16、torch 2.11.0+cu128、transformers 4.57.1、peft 0.17.1、trl 0.25.1。没有 pytest，测试用 `python -m unittest tests.test_grpo_reward -v`。
- `D:\slm-sql-data\bird\`：BIRD dev 数据库（`dev_databases`，1.4 GB）和 `dev.zip`。`D:\slm-sql-data\smoke\`：冒烟用的 dev 错句、GRPO 数据文件和 probe 输出，可随时删。本机冒烟命令的数据路径都指向这里，不放进 Google Drive 同步的仓库目录。
- 仓库里的 `data/bird/` 有 dev 的 prompt 文件（`utils/download_bird.py` 下载，已被 `.gitignore` 忽略）。
- 工作区文件是 CRLF（`core.autocrlf=true`），仓库里是 LF；新写的 `grpo/config.sh`、`grpo/jobs/*.sbatch` 在工作区里是 LF。
- 控制台是 GBK，脚本输出含特殊字符时先设 `PYTHONIOENCODING=utf-8`。
