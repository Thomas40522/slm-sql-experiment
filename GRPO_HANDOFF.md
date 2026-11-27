# GRPO 分支交接（Method 2 stage 2）

只记当前状态，每次会话收尾整份替换。最后更新：2026-11-27（第二次会话收尾）。

**下个会话的任务：在 PACE-ICE 上跑 GRPO 实验**（用户 2026-11-27 决定用 ICE，不在本机下载 BIRD-train）。从"下个会话"一节开始做。

## 已定的事

- **协议：沿用 `sft` 分支的 oracle-repair**（用户 2026-11-27 决定）。只有错的原句进第二次调用，prompt 写明"上一句是错的"，输出 `<think>Mistake/Fix</think><answer>```sql```</answer>`。因此 `r(y1)` 恒为 0，奖励只有四个取值：修对 `1+α`、仍错 `0`、抄原句 `−λ`、无 SQL `−1`；计划里的 KEEP 率、50/50 平衡、regression 惩罚在这个协议下不存在。结果按计划的硬规则只能当上界报告，写报告时要说明。
- **greedy 修复在 `grpo` 分支上做**（用户 2026-11-27 决定），还没告诉组里，也没进 `main`。
- **实验在 ICE 上跑**（用户 2026-11-27 决定）。本机 5080 只做冒烟。
- **这个课程项目不建 `logic-and-troubleshooting.md` 和 `interview-prep.md`**（用户 2026-11-27 决定），不再询问；状态只靠本文件。

## 当前状态

- 代码都在本地 `grpo` 分支，已提交：`c739020`（从 `origin/sft` `59d64c0` 原样取来的文件）、`2ddf8be`（greedy 修复与 GRPO 代码），之后是只改本文件的提交。**没有推送过**，推送前先问用户。仓库根目录的 `Final Report Experiment Plan….docx` 未跟踪，不提交。
- 本机冒烟通过（见"本机冒烟的数字"）。ICE 上还什么都没有：没有项目目录、环境、数据、模型缓存。
- ICE 的 sbatch 脚本还没写。

### 代码

| 文件 | 内容 | 验证（本机） |
|---|---|---|
| `generate/oracle_prompt.py`、`sft/`、`train/sft.py`、`utils/evaluate.py`、`utils/download_bird.py`、`requirements.txt` | 从 `origin/sft`（`59d64c0`）按文件取，未改 | — |
| `generate/run_model.py` | greedy 修复：`model.generate(..., use_model_defaults=False)`；采样时显式沿用模型自带的 top_k、repetition_penalty，temperature、top_p 按传入值；可选参数 `top_k`、`repetition_penalty`；`GENERATION_VERSION = "batched-v2"` | 换 3 个 seed，greedy 输出相同；采样随 seed 变、同 seed 可复现 |
| `generate/run_bird.py`、`run_regenerate.py` | 元数据用 `GENERATION_VERSION`；`run_bird` 补写 `batch_size`、`generation_version`（原来续跑必报错） | 续跑成功，换 batch size 被拒绝 |
| `grpo/reward.py` | `R = r(y2) + α(r(y2) − r(y1)) − λ·copied − no_sql`；执行复用 `utils.evaluate.execute_sql`，SQL 提取用 `run_regenerate.extract_sql`；每个问题一个作业，spawn 进程池；给 TRL 五个函数（`repair_reward` 权重 1，`fixed`、`copied`、`no_sql`、`exec_failed` 权重 0、只进日志）；每条完成写进 `completions.jsonl` | `tests/test_grpo_reward.py` 15 个测试通过 |
| `grpo/build_dataset.py` | `wrong_drafts.jsonl` → `train.jsonl`／`tune.jsonl`；默认只用 greedy 原句；gold 在奖励限制（5 s、10 万行）下跑不出来的丢掉 | 在 dev 错句上跑通 |
| `grpo/probe.py` | 每个 prompt 采 8 个并打分，不训练；`--write-mixed` 留下奖励不全相同的 prompt；也用来在 tune 上比较检查点；`--eval-sampling` 用评测时的采样设置；同一 `--output` 可续跑 | 跑通，能直接加载 GRPO adapter |
| `train/grpo.py` | TRL `GRPOTrainer`；先把 SFT LoRA 合并进基座存到 `<output-dir>/init_merged`，再训练新的 LoRA；清掉模型自带的采样默认值并在训练前核对；超长 prompt 丢弃不截断。**不支持续训**（检查点只存权重） | 3 步、6 步两次冒烟通过 |

用法见 `README.md` 的 GRPO 一节。

## 下个会话：在 ICE 上跑

先读：本文件；学期级的 `Fall 2026/_agent/ice-coursework.md`（硬规则、卡型、传输、故障）和它引用的 `_agent/ice-reference/ICE_GUIDE.md`。通用脚本在 `_agent/tools/slurm/`（`gpu.sbatch`、`cpu.sbatch`、`setup-venv.sbatch`），等作业用 `_agent/tools/ice_wait.py`。

### ICE 现状（2026-11-27 只读探测）

- `ssh ice` 别名可用（需要 VPN，连上 6 小时后断）。账号 `jchen3630`。
- `~/.bashrc` 已设 `HF_HOME=~/scratch/hf_cache`、uv 与 pip 缓存在 scratch，并 source `~/.config/api-keys.env`。
- `~/scratch/_agent/slurm/` 已有通用脚本。`~/scratch/cs7650/` 下只有 HW1、HW2、hw4、pace-demo，没有项目目录。
- `~/scratch/conda-envs/` 里是研究项目的环境，不往里装包、不改版本。没有 `sql_dev`，没有 `~/.condarc`。
- HF 缓存里没有 `cycloneboy/SLM-SQL-0.5B`，要下载（写成作业，不在登录节点下）。

### 开工前要用户定的事（一次问完）

1. **组里是否已知 greedy 的问题、是否同意重跑 `y1`。** 重跑后 GRPO 的训练数据与 Feiyang 现有 SFT 数据（在采样得到的错句上建的）不再是同一批原句。不重跑的话 `y1` 不是确定性的，与计划对 `y1` 的要求不符。我的建议是重跑。
2. **代码怎么上 ICE。** 建议 `git archive HEAD` 打快照经 tar 管道上传，远端记下提交号，不需要推送；另一种是推送 `grpo` 到组的仓库后在 ICE 上 clone（对组员可见，要用户同意）。
3. **环境。** `sft/jobs/*.sbatch` 写死了 `module load anaconda3` 加 `conda activate sql_dev`。建议在 scratch 上建一个 `sql_dev`（Python 3.12，`pip install -r requirements.txt`），并让 GRPO 自己的作业脚本用同一个环境；`conda activate` 在这个账号下能否按名字找到 scratch 上的环境还没验证，可能要建 `~/.condarc` 的 `envs_dirs`（改用户级配置，先问）。
4. **BIRD-train 数据库。** 自己下（`train.zip` 8.9 GB，CPU 作业），或者问 Feiyang 他在 ICE 上的 `train_databases` 路径是否可读、直接指过去。

### 要先写的脚本（本机写，LF 换行，提交后随快照上传）

放 `grpo/jobs/`，仿 `sft/jobs/` 的写法（`source sft/config.sh` 取 `MODEL`、`TAG`、路径）：

| 脚本 | 做什么 | 资源起点 |
|---|---|---|
| `00_smoke.sbatch` | `unittest tests.test_grpo_reward`；一次真实 CUDA 运算；`train.grpo --limit 16 --max-steps 6`，记下每步耗时与峰值显存 | GPU，1 h |
| `01_collect_and_build.sbatch` | 只用 greedy 的 `sft.collect_wrong_drafts`（`sft/jobs/05` 要求三组采样原句，这里不需要），然后 `grpo.build_dataset` | CPU 16 核，2 h |
| `02_probe.sbatch` | `grpo.probe --write-mixed`，SFT 检查点在 train 上；再对 tune 跑一次留作基线 | GPU，时长按冒烟吞吐估 |
| `03_train.sbatch` | `train.grpo`，超参数从环境变量读（`LR`、`BETA`、`TEMP`、`ALPHA`、`LAM`、`RUN_NAME`），输出 `checkpoints/grpo_<RUN_NAME>` | GPU，时长按冒烟吞吐估，单作业 ≤ 16 小时 |

`y1` 重跑与评测直接用 `sft/jobs/01`、`02`、`03`、`09`；GRPO 检查点的 tune 评测用 `sft/jobs/10`、`11`（`SFT_MODEL=checkpoints/grpo_<RUN_NAME>/final SFT_NAME=grpo_<RUN_NAME> SKIP_BASELINES=1`）。

### 运行顺序

1. 上传快照到 `~/scratch/cs7650/project/slm-sql-experiment`；`mkdir -p slurm/logs`（`#SBATCH --output` 指向它，不存在时作业直接失败且没有日志）。SFT 检查点 `checkpoints/sft_lora/final`（不在 git 里）单独 tar 上传。
2. 建环境（CPU 作业）。
3. `sft/jobs/01`：下载 BIRD-train、划分 tune。
4. `00_smoke`。完成标准：`sacct` 为 `COMPLETED`，日志里有 `Sampling settings used for generation` 一行和各步的 `rewards/fixed/mean`。
5. `sft/jobs/02`（greedy `y1`，约 9400 个 prompt）→ `sft/jobs/03`（评测）→ `sft/jobs/09`（tune 子集）。
6. `01_collect_and_build` → `02_probe`。看 `build_stats.json` 和 probe 的 summary：错句数、每样本修对率、奖励不全相同的 prompt 占比。这两个数决定训练要多久、值不值得做。
7. `03_train` 第一组用默认超参数；然后并行提交其余几组（见"超参数与消融"）。
8. 每组跑 `sft/jobs/10`、`11`，与 SFT only 对照。dev 只在最后跑一次。
9. 回收：各组的 `grpo_args.json`、`trainer_state.json`、`completions.jsonl`、tune 的评测与比较 JSON、probe 的 summary；最终检查点的 adapter。远端留什么写回本文件。

### 读脚本时发现、上 ICE 要先核对的坑（都还没在 ICE 上验证）

- `sft/jobs/*.sbatch` 写的是 `--gres=gpu:H200:1` 且不写 `-p`。按 `ice-coursework.md` 规则 4（2026-11-04 起），带 H200 约束不写分区会卡在 `BadConstraints`。0.5B 模型不需要 H200：提交时在命令行覆盖，`sbatch -p coc-gpu,ice-gpu --gres=gpu:1 -C 'HX00|A100-80GB' sft/jobs/02_greedy_drafts.sbatch`（命令行选项优先于 `#SBATCH`）。提交后立刻看 `squeue` 的分区列和 `REASON`。
- `sft/jobs/01` 把数据库解压到 `data/bird/train_databases`，而 `sft/config.sh` 的 `TRAIN_DB` 是仓库根目录下的 `train_databases`，且不能用环境变量覆盖。跑完 01 后看一眼，对不上就 `ln -s data/bird/train_databases train_databases`。
- `sql_dev` 要 Python 3.11 以上（`utils/evaluate.py` 用到 `sqlite3.SQLITE_INTERRUPT` 等常量）。
- 单作业 卡数 × `--time` ≤ 16 GPU-hours，同时在跑合计 ≤ 32 GPU-hours。`sft/jobs/04` 的 16 小时用不着（GRPO 只要 greedy）。
- `train/grpo.py` 不支持续训，`--time` 要留够；超时就得从头来，或者先把 `--epochs`／`--max-steps` 设小。
- greedy 输出随 batch size 变（左填充加 bf16 的数值差异，本机实测 batch 4 与 batch 1 不同）：`y1` 用 `sft/config.sh` 的 `GEN_BATCH=16` 一次跑完，中途不改。
- 修复前的输出不能续跑（`generation_version` 变了）：不要把 Feiyang 旧的 `train_greedy.jsonl` 拿来接着跑。
- ICE 显存大（A100-80GB、H100、H200）：可以试 `--no-gradient-checkpointing`，或把 `--batch-size` 调到 16、`--grad-accum` 调到 2（每次更新仍是 4 个 prompt）。冒烟时量一下再定。
- 计算节点上 `import torch, transformers` 约 2 分钟，每个 Python 进程付一次。

### 超参数与消融

都还没调，现在的默认值只是起点；在 tune 上选，不看 dev。

- 主实验：默认（`--learning-rate 1e-5`、`--beta 0.04`、`--temperature 1.0`、`--alpha 1`、`--lam 0.1`）。
- 要比的：`--temperature 0.7`（评测时第二次调用是 T=0.7 采样，训练温度设 0.7 让被优化的分布更接近评测时的分布，但探索更少）；学习率 5e-6、2e-5；`--beta 0`。
- 计划里的消融：SFT only vs SFT+RL；`α = 0`。oracle 协议下 `α` 只改变"修对"与其它取值的间距，组内标准化后影响很小，这一点报告里要说明。
- 报告指标沿用计划：combined accuracy（上界）、新查询自身的 EX、抄袭率、成本；按原句状态（SQL error／wrong result）分表。

## 本机冒烟的数字（RTX 5080）

数据是 BIRD **dev** 的错句，只为验证流程，检查点已删。这些数字不能进报告，也不能用来定超参数。

- 默认配置（每次更新 4 个 prompt × 8 个样本，prompt ≤ 4096 token，completion ≤ 384，梯度检查点开）：峰值显存 9.4–9.8 GiB，每次更新 21–50 s（两次冒烟平均约 35 s），折合每个 prompt 约 9 s。完成长度约 150–180 token，没有被截断的。
- SFT LoRA 在 43 个 dev 错句上各采 8 个：训练用的采样（T=1.0）下每个样本修对率 2.3%、执行失败 59%（多为 `no such column`），14% 的 prompt 至少修对一次，28% 的 prompt 奖励不全相同；评测用的采样（T=0.7、top_p 0.95、top_k 20、惩罚 1.05）下修对率 5.5%、执行失败 39%、19% 至少修对一次。
- 由此推断（要在 BIRD-train 上确认）：约七成 prompt 对 GRPO 没有信号，先 probe 再训练能省掉大部分算力；筛过之后，训练时仍有一半左右的组因采样噪声而奖励全相同。
- ICE 的速度没测过。"H200 比 5080 快 2–3 倍"只是估计，以 `00_smoke` 的实测为准。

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

## 本机环境（Windows）

- conda 环境 `slm-sql`：Python 3.12.16、torch 2.11.0+cu128、transformers 4.57.1、peft 0.17.1、trl 0.25.1。没有 pytest，测试用 `python -m unittest tests.test_grpo_reward -v`。项目结束后删除：`conda env remove -n slm-sql`。
- `D:\slm-sql-data\bird\`：BIRD dev 数据库（`dev_databases`，1.4 GB）和 `dev.zip`。`D:\slm-sql-data\smoke\`：冒烟用的 dev 错句、GRPO 数据文件和 probe 输出，可随时删。本机冒烟命令的数据路径都指向这里，不放进 Google Drive 同步的仓库目录。
- 仓库里的 `data/bird/` 有 dev 的 prompt 文件（`utils/download_bird.py` 下载，已被 `.gitignore` 忽略）。
- 工作区文件是 CRLF（`core.autocrlf=true`），仓库里是 LF；上传 ICE 用 `git archive`，出来的就是 LF。
- 控制台是 GBK，脚本输出含特殊字符时先设 `PYTHONIOENCODING=utf-8`。
