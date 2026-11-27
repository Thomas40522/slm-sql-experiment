# GRPO 分支交接（Method 2 stage 2）

只记当前状态，每次会话收尾整份替换。最后更新：2026-11-27（第二次会话）。

## 已定的事

- **协议：沿用 `sft` 分支的 oracle-repair**（用户 2026-11-27 决定）。只有错的原句进第二次调用，prompt 写明"上一句是错的"，输出 `<think>Mistake/Fix</think><answer>```sql```</answer>`。因此 `r(y1)` 恒为 0，奖励只有四个取值：修对 `1+α`、仍错 `0`、抄原句 `−λ`、无 SQL `−1`；计划里的 KEEP 率、50/50 平衡、regression 惩罚在这个协议下不存在。结果按计划的硬规则只能当上界报告，这一点写报告时要说明。
- **greedy 修复在 `grpo` 分支上做**（用户 2026-11-27 决定），还没告诉组里，也没进 `main`。
- **这个课程项目不建 `logic-and-troubleshooting.md` 和 `interview-prep.md`**（用户 2026-11-27 决定），不再询问；状态只靠本文件。

## 当前状态

已提交到本地 `grpo` 分支，分两个提交：`c739020`（从 `origin/sft` `59d64c0` 原样取来的文件）和它后面的一个（greedy 修复与 GRPO 代码）。`grpo` 分支**没有推送过**，推送前先问用户。仓库根目录的 `Final Report Experiment Plan….docx` 未跟踪，不提交。

### 代码（都在本机验证过）

| 文件 | 内容 | 验证 |
|---|---|---|
| `generate/oracle_prompt.py`、`sft/`、`train/sft.py`、`utils/evaluate.py`、`utils/download_bird.py`、`requirements.txt` | 从 `origin/sft`（`59d64c0`）按文件取，未改 | — |
| `generate/run_model.py` | 取自 `sft`，再加 greedy 修复：`model.generate(..., use_model_defaults=False)`；采样时显式沿用模型自带的 top_k、repetition_penalty（保持以前采样臂的行为），temperature、top_p 按传入值；新增可选参数 `top_k`、`repetition_penalty`；新增常量 `GENERATION_VERSION = "batched-v2"` | 同一批 prompt 换 3 个 seed，greedy 输出相同；T=1.0 采样 3 个 seed 各不相同，同 seed 可复现 |
| `generate/run_bird.py`、`run_regenerate.py` | 元数据用 `GENERATION_VERSION`；`run_bird` 的 `run_info` 补写 `batch_size`、`generation_version`（原来续跑必报错） | `--limit 2` 后 `--limit 4` 续跑成功，换 batch size 被拒绝 |
| `grpo/reward.py` | 奖励 `R = r(y2) + α(r(y2) − r(y1)) − λ·copied − no_sql`；执行与行集合比较复用 `utils.evaluate.execute_sql`；SQL 提取用 `run_regenerate.extract_sql`（评测第二次调用用的那个）；每个问题一个作业（gold 只跑一次），spawn 进程池；`make_reward_funcs` 给 TRL 五个函数（只有 `repair_reward` 权重为 1，其余权重 0，只为进日志：`fixed`、`copied`、`no_sql`、`exec_failed`），并把每条完成写进 `completions.jsonl` | `tests/test_grpo_reward.py` 15 个测试通过 |
| `grpo/build_dataset.py` | `wrong_drafts.jsonl` → `train.jsonl`／`tune.jsonl`；默认只用 greedy 原句；gold 在奖励限制（5 s、10 万行）下跑不出来的丢掉；train 用 `sft/balance.py` 平衡 | 在 dev 错句上跑通 |
| `grpo/probe.py` | 每个 prompt 采样 8 个并打分，不训练；`--write-mixed` 留下奖励不全相同的 prompt（对应计划的"丢掉奖励全相同的 prompt"）；也用来在 tune 上比较检查点；`--eval-sampling` 改用评测时的采样设置 | 跑通，能直接加载 GRPO adapter |
| `train/grpo.py` | TRL `GRPOTrainer`；先把 SFT LoRA 合并进基座存到 `<output-dir>/init_merged`，再在上面训练新的 LoRA（这样 KL 的参考是 SFT 模型而不是基座）；清掉模型自带的采样默认值并在训练前核对实际采样参数；超长 prompt 丢弃不截断 | 3 步、6 步两次冒烟通过 |
| `README.md` | 末尾加了 GRPO 用法一节 | — |
| `.gitignore` | 以 `sft` 的版本为底，加 `/checkpoints`、`/sft/data`、`/grpo/data` | — |

### 本机冒烟的数字（RTX 5080）

数据是 BIRD **dev** 的错句，只为验证流程，检查点已删，这些数字不能进报告、也不能用来定超参数。

- 默认配置（每次更新 4 个 prompt × 8 个样本，prompt ≤ 4096 token，completion ≤ 384，梯度检查点开）：峰值显存 9.4–9.8 GiB，每次更新 21–50 s（两次冒烟平均约 35 s），折合每个 prompt 约 9 s。完成长度约 150–180 token，没有被截断的。
- SFT LoRA 在 43 个 dev 错句上各采 8 个：训练用的采样（T=1.0）下每个样本修对率 2.3%、执行失败 59%（多为 `no such column`），14% 的 prompt 至少修对一次，28% 的 prompt 奖励不全相同；评测用的采样（T=0.7、top_p 0.95、top_k 20、惩罚 1.05）下修对率 5.5%、执行失败 39%、19% 至少修对一次。
- 由此推断（需在 BIRD-train 上确认）：约七成 prompt 对 GRPO 没有信号，先跑 `grpo.probe --write-mixed` 再训练能省掉大部分算力；即使筛过，训练时仍有一半左右的组因采样噪声而奖励全相同。

## 下一步（按顺序）

1. **合并方式留意。** `sft` 的文件是按文件复制进来的，不是 `git merge`。以后 `sft` 和 `grpo` 都进 `main` 时，`generate/run_model.py`、`run_bird.py`、`run_regenerate.py` 两边都有改动，以 `sft` 的版本为底再叠加本分支的修改。
2. **告诉组里 greedy 的问题和修复**（Feiyang、Teppei）。后果：midterm 的 SLM "greedy originals"、`sft` 的 train/tune 草稿都是 T=0.7 采样；`sft` 第 04 步的 T=1.0 实际是 0.7。修复后旧的半截输出不能续跑（`generation_version` 变了），要换输出文件。另外 greedy 输出会随 batch size 变（左填充加 bf16 的数值差异，本机实测 batch 4 与 batch 1 不同），所以 `y1` 要固定 batch size 一次跑完，`run_bird` 续跑时已检查这一点。
3. **重跑 `y1`。** 修复后在 BIRD-train 上重跑 SFT 第 02、03 步（greedy 原句与评测），再跑第 05 步的 `collect_wrong_drafts`（只要 greedy 的话只传 greedy 那一组）。tune 的 greedy 原句同样要用新的。旧的 SFT 检查点是在采样得到的错句上训的，仍可作为 GRPO 的起点，但报告里要写清楚。
4. **建 GRPO 数据、probe、训练**：命令见 `README.md` 的 GRPO 一节。
5. **在 tune 上定超参数**（都还没调，现在的默认值只是起点）：`--learning-rate`（默认 1e-5，LoRA）、`--beta`（默认 0.04）、`--temperature`（默认 1.0；评测时第二次调用是 T=0.7 采样，训练温度设 0.7 可以让被优化的分布更接近评测时的分布，但探索更少）、`--lam`。`α` 在 oracle 协议下只改变"修对"与其它取值的间距。
6. **评测接入**：`SFT_MODEL=checkpoints/grpo/final SFT_NAME=grpo SKIP_BASELINES=1` 跑 `sft/jobs/10`、`11`，与 SFT only 对照；消融 α = 0。dev 只跑最终一次。
7. **ICE 作业脚本**还没写（本次不在范围内）。仿 `sft/jobs/*.sbatch`；`sql_dev` 要 Python 3.11+（`utils/evaluate.py` 用到 `sqlite3.SQLITE_INTERRUPT` 等常量）。

## 在哪跑

本机 5080 跑得动：0.5B 模型，默认配置峰值不到 10 GiB。按每个 prompt 9 s 估，1000 个 prompt 一个 epoch 约 2.5 小时。本机缺的是 BIRD-train 数据库：`train.zip` 8.9 GB（2026-11-27 查 `Content-Length`），解压后更大，放 `D:\slm-sql-data\bird\`，不要放进 Google Drive 同步的仓库目录。`y1` 重跑（约 9400 个 prompt 的 greedy 生成）和评测也都能在本机做。去 ICE 的理由只剩并行跑多组超参数或消融。

## 需要知道的细节

- **奖励与最终评测的差别**：奖励用 5 s 超时、10 万行上限（计划规定），`sft/jobs` 的评测用 30 s、1000 万行。跑 5–30 s 才出结果的 `y2` 在奖励里算错、评测里可能算对。
- **检查点结构**：`<output-dir>/checkpoint-N` 与 `final` 只有 GRPO adapter，`adapter_config.json` 的基座指向 `<output-dir>/init_merged`。`--output-dir` 用相对路径并从仓库根目录运行，换机器才能加载。直接把 GRPO adapter 加到原始基座上会漏掉 SFT 的权重。`--merge-final` 另存一个完整模型。
- **采样参数**：TRL 自己构造 `GenerationConfig`，transformers 会把其中等于库默认值的字段换成模型 `generation_config.json` 里的值（SLM-SQL 是 T=0.7、top_p=0.8、惩罚 1.05），而 loss 按 `--temperature` 算 logprob。`train/grpo.py` 训练时把模型的这些默认值清掉，保存前恢复（评测的采样要用到模型自带的 top_k 和惩罚），启动时打印并核对实际采样参数，不一致就退出。
- **LoRA dropout 设为 0**：TRL 采样时模型处于训练模式，dropout 会让采样用的网络和算 logprob 的网络不一致。
- **prompt 长度**：dev 的修复 prompt p50 约 2500 token、p95 约 5000，默认 `--max-prompt-length 4096` 丢掉了约 10%。BIRD-train 的分布要另看；调大会增加显存。
- `sft` 分支遗留、未处理：提交了 `train/__pycache__/sft.cpython-310.pyc`（本分支没取）；`run_r5.py` 的 `parse_critique` 只去掉围栏代码块，行内 SQL 会漏进重写 prompt。
- SFT 检查点里没有 `trainer_state.json`、训练日志和 `build_stats.json`，要看 loss 曲线得向 Feiyang 要。

## 本机环境（Windows）

- conda 环境 `slm-sql`：Python 3.12.16、torch 2.11.0+cu128、transformers 4.57.1、peft 0.17.1、trl 0.25.1。没有 pytest，测试用 `python -m unittest tests.test_grpo_reward -v`。项目结束后删除：`conda env remove -n slm-sql`。
- `D:\slm-sql-data\bird\`：BIRD dev 数据库（`dev_databases`，1.4 GB）和 `dev.zip`。`D:\slm-sql-data\smoke\`：冒烟用的 dev 错句、GRPO 数据文件和 probe 输出，可随时删。
- 仓库里的 `data/bird/` 有 dev 的 prompt 文件（`utils/download_bird.py` 下载，已被 `.gitignore` 忽略）。
- 控制台是 GBK，脚本输出含特殊字符时先设 `PYTHONIOENCODING=utf-8`。
