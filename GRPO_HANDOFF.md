# GRPO 分支交接（Method 2 stage 2）

只记当前状态，每次会话收尾整份替换。最后更新：2026-11-27。

## 当前状态

- 分支 `grpo` 从 `origin/main`（`ae3cff5`，含 R5）独立分出，不含 `origin/sft` 的代码；需要 `sft` 的代码或检查点时直接拿来用（见第 4 条）。只提交了本文件和 `.gitignore` 的 `/checkpoints`，尚未推送。
- 计划来源：仓库根目录的 `Final Report Experiment Plan Making Repair Beat Fresh.docx`（11-23，Feiyang），"Method 2 → Stage 2: RL on the repair turn (GRPO)" 一节。该 docx 未被 git 跟踪，也不在 `.gitignore` 里，提交时注意别带上。文档的分工表把 GRPO 写给 Jiaqi Wang、把 Method 1 R1–R3/R5 写给 Jiawen；以组内最新分工为准。
- GRPO 代码还没开始写。

### 计划里的 GRPO 设计（摘要）

- `y1` 固定为 base 模型的原句；policy 写反思和 `y2`。`r = 1` 当且仅当执行结果与 gold 一致。
- 奖励 `R = r(y2) + α·(r(y2) − r(y1)) − λ·1[抄了错的 y1] − 1[无可解析 SQL]`，起点 α = 1、λ = 0.1。另跑一组弱化 regression 惩罚的。
- TRL `GRPOTrainer` + 自定义奖励，每个 prompt 8 个样本，小 KL。约一半训练 prompt 的原句是对的。丢掉 8 个样本奖励全相同的 prompt。gold 结果缓存，SQLite 超时 5 s，进程池执行。
- 训练中跟踪 KEEP 率和抄袭率（KEEP 率升、fix 不升 = 学会了保守）。
- 消融：SFT only vs SFT+RL；α = 0；SFT 里 Fix only vs Fix+Keep。
- 时间：SFT 检查点 12-5 前没好就跳过 GRPO；RL 12-6 前跑不起来就只报 SFT。

### `origin/sft` 的现状（与计划不一致）

- SFT 用的是 oracle-repair 协议：prompt 写死 "Your previous SQL query for this question is incorrect."，只有错句进第二次调用。按计划的硬规则（测试时 gold 不进模型），这是上界，不是方法。
- 输出是 `<think>Mistake/Fix</think><answer>```sql```</answer>`，没有 KEEP/REVISE verdict，也没有 Keep 样本；不是计划里 Method 1 的 JSON 格式。
- 检查点 `checkpoints/sft_lora/final`（LoRA r=16、α=32，基座 `cycloneboy/SLM-SQL-0.5B`）本机已验证能加载、格式学到了，但只在错句上训练过。
- 在 oracle 协议下 `r(y1)` 恒为 0，GRPO 奖励退化成 `2·r(y2) − λ·copy − noparse`，α、regression 惩罚、50/50 平衡、KEEP 率都失去意义。

## 下一步（按重要性排序）

### P0 先定下来，否则后面会返工

1. **和组里确认协议与分工。** 问 Feiyang：最终是按文档的 Method 1 格式（无 oracle、带 KEEP/REVISE、JSON 输出、Fix+Keep 的 SFT），还是沿用 `sft` 分支的 oracle 协议？这决定 GRPO 的 prompt、奖励、初始化检查点，以及结果能不能当方法报告。同时确认 GRPO 由谁负责、SFT 新检查点何时能有。
2. **报告 greedy 其实是采样的问题，并推动修复。** 2026-11-27 本机实测：`generate/run_model.py` 的 `generate_responses` 传入 `GenerationConfig(do_sample=False, temperature=1.0, top_p=1.0)`，transformers 4.57.1 会把等于全局默认值的字段替换成 SLM-SQL 自带的 `do_sample=True, temperature=0.7, top_k=20, top_p=0.8, repetition_penalty=1.05`（源码 `transformers/generation/utils.py` 约 1788 行）。同一 prompt 换 3 个 seed 得到 3 个不同输出；`model.generate(..., use_model_defaults=False)` 后 3 个相同。CodeLlama 不受影响。后果：midterm 的 SLM "greedy originals"、`sft` 分支的 train/tune 草稿都是 T=0.7 采样且没设 seed；`sft` 第 04 步的 T=1.0 实际是 0.7。GRPO 要求 `y1` 是 base 的确定性原句，所以修复后要重跑 `y1`。这是共享代码，先告诉 Feiyang 和 Teppei（Step 0 负责人）再改。
3. **GRPO 本身也会被这个机制影响（由源码推断，需小规模实测确认）。** TRL 0.25.1 的 `GRPOTrainer` 在不用 vLLM 时自己构造 `GenerationConfig(temperature=self.temperature, top_p=self.top_p, ...)` 再调 `generate`（`trl/trainer/grpo_trainer.py` 约 630–645、1375 行）。`temperature=1.0`、`top_p=1.0`、`repetition_penalty=1.0` 都等于全局默认值，会被换成模型的 0.7、0.8、1.05。而 loss 里的 logprob 按 `self.temperature` 计算，于是采样分布和 policy 分布对不上。对策：加载后把 `model.generation_config` 里这几个字段改回全局默认（或换成中性的 `GenerationConfig`），再用 `GRPOConfig` 显式设采样参数；先用几步训练核对实际采样参数。

### P1 和协议无关、可以先写的部分

4. **从 `sft` 取需要的代码（已决定：可直接拿来用，2026-11-27）。** 本分支基于 `main`，缺：`--model` 参数与 LoRA 加载（`generate/run_model.py`）、BIRD-train 下载（`utils/download_bird.py --split train`）、按库划分 tune 集（`sft/make_split.py`）、并行评测且跳过坏参考 SQL 的 `utils/evaluate.py`（`main` 版遇到参考 SQL 报错会直接中止，BIRD-train 里有坏参考）、结果预览与 `normalize_sql`（`generate/oracle_prompt.py`）、`requirements.txt` 里的 trl/peft/datasets/accelerate。用 `git checkout origin/sft -- <文件>` 按文件取，提交信息写明来自 `origin/sft` 的哪个提交（当前 `59d64c0`）。SFT 检查点同样可以直接用。以后 `sft` 和 `grpo` 都合进 `main` 时，这些文件会在两边都有改动，合并时以 `sft` 的版本为基础，再叠加 GRPO 的改动。
5. **GRPO 数据准备脚本。** 输入：base 的确定性原句 `y1` 及其评测（修完第 2 条后在 BIRD-train 上重跑）。输出每条：prompt、`db_id`、`gold_sql`、`y1_sql`、`r(y1)`、split。约 50/50 对错原句（仅非 oracle 协议）。tune 集和训练集按库分开，与 SFT 用同一份 split。
6. **奖励函数与 gold 缓存，带单元测试。** 每个问题的 gold 行集合预先算好缓存；`y2` 在进程池里执行，超时 5 s；行集合比较与 `utils/evaluate.py` 一致。抄袭判定用归一化 SQL（`sft` 分支有 `normalize_sql`）；可解析判定用一个统一的 `extract_sql`。注意 `main` 里 `run_model.extract_sql` 与 `run_regenerate.extract_sql` 规则不同：前者裸 SQL 兜底只取一行。奖励必须只用一个版本，并和最终评测一致。KEEP 时 `y2 = y1`，按协议规定处理。TRL 的奖励函数签名是 `reward_func(prompts=..., completions=..., completion_ids=..., **数据集其他列)`，`gold_sql`、`db_id`、`y1_sql` 等放进数据集列即可传入。用一个小 SQLite 玩具库写测试，本机就能跑。
7. **训练脚本 `train/grpo.py`。** 已从本机安装的 trl 0.25.1 读到的 `GRPOConfig` 默认值，必须显式改的有：
   - `max_prompt_length=512`：BIRD prompt 约 3000 token（本机测得 2970），会被截断，要调大。`sft` 用的是 4096 总长。
   - `max_completion_length=256`：反思 + SQL 可能不够，按 SFT 输出长度定。
   - `beta=0.0`：默认没有 KL，计划要"小 KL"，要显式设。
   - `num_generations=8`（与计划一致）、`learning_rate=1e-6`、`loss_type="dapo"`、`scale_rewards="group"`、`use_vllm=False`、`log_completions=False`（建议打开）。

   初始化：从 SFT 的 LoRA adapter 继续训练（`PeftModel.from_pretrained(..., is_trainable=True)`），或合并后再挂新 LoRA。"丢掉奖励全相同的 prompt"要自己在数据上做，或在训练中记录比例。
8. **ICE 作业脚本。** 仿照 `sft/jobs/*.sbatch` 的写法（H200、conda `sql_dev`）；统一 `sql_dev` 的 Python 版本。`sft` 提交的 `.pyc` 是 3.10，而 `evaluate.py` 用到的 sqlite 错误码常量要 3.11+。

### P2 跑通与评测

9. **本机小规模试跑。** 在 `slm-sql` 环境、RTX 5080 上用十几个 prompt 跑几步 GRPO，核对采样参数（第 3 条）、奖励分布、显存。Windows 上没有 vLLM。
10. **评测接入。** 在 tune 集上选 checkpoint，dev 只跑最终一次。指标沿用计划："combined accuracy（上界）、新查询自身的 EX、抄袭率、KEEP precision/recall、oracle gap closed、成本"。对照组：SFT only、α = 0。按原句状态（SQL error / wrong result）和难度分表。
11. **向 Feiyang 要训练记录。** SFT 检查点里没有 `trainer_state.json`、训练日志和 `build_stats.json`，看不到 loss 曲线。

### P3 顺手清理（不阻塞）

12. `generate/run_bird.py` 续跑必报错：检查 `batch_size`、`generation_version`，但写入的 `run_info` 没有这两个键（`main` 和 `sft` 都有这个问题）。
13. `run_r5.py` 的 `parse_critique` 只去掉了围栏代码块，审查要点里的行内 SQL 会漏进重写 prompt（属于 Method 1 R5）。
14. `sft` 分支提交了 `train/__pycache__/sft.cpython-310.pyc`；`.gitignore` 没有 `sft/data/`。

## 本机环境（Windows）

- conda 环境 `slm-sql`：Python 3.12.16、torch 2.11.0+cu128（RTX 5080 可用）、transformers 4.57.1、peft 0.17.1、trl 0.25.1，依赖按 `origin/sft` 的 `requirements.txt`。项目结束后删除：`conda env remove -n slm-sql`。
- 本机没有 BIRD 数据库，只下载过 dev 的 prompt 文件，所以测不了 EX。
- LoRA 冒烟测试的脚本与输出在 `%TEMP%\slm_smoke\`（`smoke.py`、`greedy_check.py`、`report.json`），`sft` 代码导出在 `%TEMP%\slm_sft_src\`。临时目录可能被清理，需要时重新导出：`git archive origin/sft | tar -x -C <目录>`。
