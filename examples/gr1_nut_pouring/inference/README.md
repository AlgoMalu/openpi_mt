### GR1 nut pouring（left/right arms-only）推理与测试

你现在有两份训练好的 checkpoint（left / right），以及对应的 LeRobot-v2 测试集。这里提供一套 **顺序部署 → 顺序评测** 的脚本，默认只用 **1 张卡**。

## 目录
- `eval_gr1_lerobot_split_arms_only.py`: **数值层面验证**（pred action vs GT action）
- `run_sequential_deploy_and_eval.py`: 顺序启动 policy server（left→right），并调用上面的评测脚本

## 数据/模型约定（与你的数据完全对齐）
- **输入**：`observation.state`（13维）+ `observation.images.ego_view`（mp4 视频帧，256x256 RGB）+ `prompt`
- **输出**：`action`（13维）
- **prompt**：从 `meta/tasks.jsonl` 用 `task_index` 映射得到

> 注意：parquet 里不会直接出现 `observation.images.ego_view` 列，图像是通过 `videos/` 的 mp4 解码得到的。

## 一键顺序执行（推荐）

在仓库根目录或任意位置都可运行（脚本内部会用 `uv run` 启动 server）：

```bash
python /llm_jzm/mt/openpi/examples/gr1_nut_pouring/inference/run_sequential_deploy_and_eval.py \
  --cuda_visible_devices 0 \
  --port 8000 \
  --save_preds
```

## 同时评测 base 模型（pi05_libero）

如果你想在 left/right 微调模型之外，再额外评测 base 模型：

```bash
python /llm_jzm/mt/openpi/examples/gr1_nut_pouring/inference/run_sequential_deploy_and_eval.py \
  --cuda_visible_devices 0 \
  --port 8000 \
  --eval_base \
  --save_preds
```

默认会做维度对齐：
- `observation.state`：按 base checkpoint 的 `norm_stats` 维度（libero 为 8）做截断/补零后再送入推理
- `action` 评测：默认 `--base_action_compare_mode=pad_to_gt`（base 的 7 维动作补到 GT 的 13 维后比较）

每个 job 的输出目录下会新增：
- `dimension_alignment.json`：记录 checkpoint 维度、dataset 维度、是否匹配

## 生成“step0接口对齐checkpoint”（不训练）

如果你希望和 GR1 的 13->13 评测口径严格对齐，同时保持参数不更新（zero-shot init），可以先生成 step0：

```bash
python /llm_jzm/mt/openpi/examples/gr1_nut_pouring/inference/create_step0_interface_aligned_checkpoints.py \
  --step_id 0 \
  --params_mode symlink
```

它会创建：
- `.../pi05_gr1_nut_pouring_left/.../0/`
- `.../pi05_gr1_nut_pouring_right/.../0/`

其中：
- `params` 来自 `pi05_libero` base（不训练、不更新）
- `assets` 来自你已有 GR1 checkpoint 的 `norm_stats`（left/right 各自一份）

生成后你可以在 runner 里按 GR1 模型直接评测 step=0（与其它训练step同一套输入输出接口）。

## Full(左右合并)任务：step0 + 多step评测

如果你要评测 full 数据（`state/action=26`）并把 base 对齐为 step0：

```bash
python /llm_jzm/mt/openpi/examples/gr1_nut_pouring/inference/create_step0_full_interface_aligned_checkpoint.py \
  --step_id 0 \
  --params_mode symlink
```

然后评测 full 的 step0 + 1000~5000：

```bash
python /llm_jzm/mt/openpi/examples/gr1_nut_pouring/inference/run_full_deploy_and_eval.py \
  --cuda_visible_devices 0 \
  --port 8020 \
  --min_step 0 \
  --max_step 5000 \
  --sample_seed 123 \
  --num_episodes 5 \
  --num_steps_per_episode 50 \
  --save_preds \
  --out_root /llm_jzm/mt/openpi/examples/gr1_nut_pouring/inference/outputs_with_left_and_right
```

汇总/画图（已兼容 `full_*` 目录）：

```bash
python /llm_jzm/mt/openpi/examples/gr1_nut_pouring/inference/summarize_checkpoint_metrics.py \
  --out_root /llm_jzm/mt/openpi/examples/gr1_nut_pouring/inference/outputs_with_left_and_right
```

```bash
python /llm_jzm/mt/openpi/examples/gr1_nut_pouring/inference/plot_checkpoint_metrics.py \
  --out_root /llm_jzm/mt/openpi/examples/gr1_nut_pouring/inference/outputs_with_left_and_right
```

输出默认写到：
- `/llm_jzm/mt/openpi/examples/gr1_nut_pouring/inference/outputs/`

每个 job 输出：
- `metrics.json`: overall + 分组（arm/hand）+ per-dim 的 MAE/MSE/RMSE
- `preds.parquet`（若加了 `--save_preds`）：逐帧保存 `action_gt` / `action_pred`
- `server_metadata.json`
- `selection_left_*.json` / `selection_right_*.json`：本次评测固定抽样的 episode/step（用于保证不同checkpoint对比公平）

## 单独评测（server 已经在跑的情况下）

```bash
python /llm_jzm/mt/openpi/examples/gr1_nut_pouring/inference/eval_gr1_lerobot_split_arms_only.py \
  --dataset_dir /llm_jzm/mt/data/gr1_nut_pouring_left_lerobot_test \
  --server_host 127.0.0.1 \
  --server_port 8000 \
  --out_dir /tmp/gr1_left_eval \
  --save_preds
```

## “1 个 episode × 5 个 step”是什么意思？

- **episode**：对应 `data/chunk-000/episode_000123.parquet` 这一整段轨迹（长度=parquet行数）。
- **step**：episode 内的一行数据（包含 `observation.state`、`action`、以及同索引的视频帧）。
- 所以 “1×5” 就是：**随机抽 1 个 parquet(episode)**，然后在这个 episode 里 **随机抽 5 行(step)** 做推理对比。

为了比较不同训练步数的 checkpoint，脚本会先根据 `--sample_seed` 固定生成抽样列表（`selection_*.json`），然后所有 checkpoint 都用同一批 episode/step 来评测。

## 评测所有训练步数（找最优 step）

如果你想把某个实验目录下所有数字 step 子目录（如 1000/2000/.../4999）都跑一遍：

```bash
python /llm_jzm/mt/openpi/examples/gr1_nut_pouring/inference/run_sequential_deploy_and_eval.py \
  --cuda_visible_devices 0 \
  --port 8010 \
  --eval_all_steps \
  --sample_seed 123 \
  --num_episodes 5 \
  --num_steps_per_episode 50 \
  --out_root /llm_jzm/mt/openpi/examples/gr1_nut_pouring/inference/outputs_all_steps
```

## 仿真复现“完整轨迹”的建议（每个episode用全部step）

如果你后续要把预测 action 用在仿真里做从头到尾 roll-out，通常需要每个 episode **连续完整的 step 序列**，否则无法严格复现整段轨迹。可以这样跑（仍然是数值评测，但会导出整段的 `preds.parquet` 供仿真用）：

```bash
python /llm_jzm/mt/openpi/examples/gr1_nut_pouring/inference/run_sequential_deploy_and_eval.py \
  --cuda_visible_devices 0 \
  --port 8010 \
  --eval_all_steps \
  --sample_seed 123 \
  --num_episodes 5 \
  --all_steps_per_episode \
  --save_preds \
  --out_root /llm_jzm/mt/openpi/examples/gr1_nut_pouring/inference/outputs_full_eps
```

## 关于 tsp（task-spooler）

你提到想用 `tsp` 去排队部署/测试：这个环境里目前没有安装 `tsp`。上面的 `run_sequential_deploy_and_eval.py` 不依赖 `tsp`，直接按顺序启动/停止 server，效果等价。

如果你自己的机器装了 `tsp`，也可以把启动 server 的命令用 `tsp` 包起来（示例）：

```bash
tsp uv run scripts/serve_policy.py policy:checkpoint --policy.config=pi05_gr1_nut_pouring_left --policy.dir=... --port=8000
```

但因为评测需要等 server ready，并且评测结束要关 server，所以 **推荐直接用本目录的顺序 runner**，更稳。

## 方案 2：仿真验证（obs→action→sim）

目前这里先把 **pred action 导出**（`preds.parquet`）做完了；后续你把 sim 的接口（如何 reset/step、state/action 对齐）提供出来，我可以在这个目录再补一个 `run_sim_rollout.py`，直接用导出的 action 或实时推理的 action 驱动仿真。


