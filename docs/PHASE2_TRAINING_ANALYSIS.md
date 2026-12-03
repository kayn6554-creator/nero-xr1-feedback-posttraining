# Phase 2 实际训练复盘（2026-12-01）

> 证据包：phase2_audit_20261203-094533.tar.gz（服务器于 2026-12-03 09:45:34 +08 导出）  
> 原始运行目录：/data/hep/panhe/output/project_xr1-4090-posttrain/m5-posttrain-phase2-kto  
> 详细机器可读指标：../evidence/phase2-20261201/metrics.csv  
> resolved config：../evidence/phase2-20261201/config.yaml

## 1. 结论先行

Phase 2 的正式训练已完成 **1000/1000 optimizer steps**。训练日志最后明确记录：

    Trainer.fit stopped: max_steps=1000 reached.
    Training: 100% ... 1000/1000

训练耗时约 1 小时 11 分钟，使用 4 张 RTX 4090。保存了 step 500 与 step 1000 checkpoint，last.ckpt 指向 epoch0-step1000.ckpt。

这证明训练过程完成并有 checkpoint 文件；**不等于负反馈算法有效，也不等于已完成部署/真机评测**。

## 2. 训练启动过程

| 时间（UTC+8） | 事件 | 证据 |
|---|---|---|
| 14:24:01 | 第一次启动失败 | FileNotFoundError: .../m5-posttrain-phase1/merged.ckpt，rank 0–3 |
| 14:31:16 | 第二次启动失败 | 同一缺失路径，rank 0–3 |
| 14:36:01 | 成功启动并加载数据 | 日志记录 705 files |
| 14:36:03 | 完成 finite-epoch 数据准备 | 每个 rank 报告 125,783 samples |
| 14:36:08 | 训练 global step 从 0 开始 | max=1000 |
| 约 15:47 | 训练到达 1000/1000 | Trainer 明确报告 max_steps reached |

因此，之前归档中“Phase 2 因 merged.ckpt 不存在而失败”的状态已经被后续成功运行更新。两次失败启动仍作为实验历史保留，不应误写成最终训练失败。

## 3. 实际训练配置

| 项目 | 本次实际值 |
|---|---|
| GPU | 4 × NVIDIA GeForce RTX 4090 |
| 分布式 | DDP / NCCL，WORLD_SIZE=4 |
| 精度 | BF16 mixed |
| 每卡 batch | 4 |
| 梯度累积 | 4 |
| 名义全局 optimizer batch | 64（4 GPU × 4 samples × 4 accumulation） |
| 训练步数 | 1000 optimizer steps |
| Checkpoint 间隔 | 500 steps |
| 模型内部 training_repeat | 4（每个样本重复 Flow 训练噪声/动作前向，不是 dataloader batch） |
| Stage 2 | true |
| VLM / DiT LoRA | rank 16, alpha 32, dropout 0.05 |
| KTO surrogate weight | 0.2 |
| KTO beta | 2.0 |
| 学习率调度 | warmup 100 steps，cosine，max 1e-5，min 1e-6 |
| 数据文件 | 705 |
| finite-epoch samples | 125,783 |

resolved config 中 optimizer 的初始参数 lr=1.0 与 scheduler 的 max_lr=1e-5 同时出现。metrics.csv 中实际记录的 LR 约从 step 49 的 5.41e-6 上升至 step 149 的 9.93e-6，随后衰减到 step 999 的 1.00e-6。后续配置文档应解释 optimizer 初值与 scheduler 写入顺序，避免只看单个 YAML 字段误读实际 LR。

## 4. 参数统计

训练日志四个 rank 的 Parameter statistics 一致：

| 参数 | 数值 |
|---|---:|
| total | 5,526,361,600 |
| trainable | 24,182,784 |
| VLM LoRA | 11,796,480 |
| AE/DiT LoRA | 12,386,304 |

可训练参数约占总参数 0.437%。本次不是全参数更新。

## 5. 数据量核对

训练日志与已有 evidence/dataset-stats.json 交叉核对：

| 类别 | 文件/原始 chunk | 训练 anchors |
|---|---:|---:|
| 人类示范 | 429 episodes | 99,563 |
| 正向 rollout | 224 chunks | 21,280（重复后） |
| 负向 rollout | 52 chunks | 4,940（重复后） |
| 合计 | 705 JSON | 125,783 |

其中人类 anchors 99,563 由 125,783 - 21,280 - 4,940 得出，并与 Phase 1 的 dwell 过滤统计相符。负样本占 3.9274%。52 个独立负 chunk 重复采样成 4,940 anchors，不应将 4,940 解释为独立失败轨迹数。

## 6. Metrics.csv 观测

CSV 每 50 optimizer steps 记录一次，共 20 行（step 49 至 999）。以下统计只描述这 20 个稀疏观测点，不是逐 step 曲线，也不是验证集指标。

| 指标 | 最小 | 最大 | 20 点均值 | 首点 | 末点 |
|---|---:|---:|---:|---:|---:|
| train/loss | 0.7579 | 2.4452 | 1.3537 | 1.4668 | 1.3228 |
| train/loss_freq | 0.6717 | 1.9080 | 1.0791 | 1.2899 | 1.0653 |
| train/loss_mse | 0.0590 | 0.6629 | 0.3060 | 0.2143 | 0.2520 |
| train/loss_l1 | 0.1019 | 0.5517 | 0.1891 | 0.1299 | 0.2463 |
| train/loss_score | 0.0049 | 0.1792 | 0.0239 | 0.0096 | 0.0166 |
| train/loss_kto | 0 | 0.5083 | 0.0752（含零值） | 0 | 0 |

非零 KTO 观测：

| step | raw loss_kto | 乘以配置系数 0.2 后 |
|---:|---:|---:|
| 299 | 0.496512 | 0.099302 |
| 349 | 0.498383 | 0.099677 |
| 799 | 0.508325 | 0.101665 |

这些非零值接近 sigmoid 的中点 0.5。由 L=sigmoid[-2Δe] 反推，三个观测点的 e_theta-e_ref 约为 +0.00698、+0.00323、-0.01665。它们表示这些被记录的本地 batch 上，两模型 Flow 误差差异很小；step 799 的方向甚至是当前策略误差略低于参考策略。**只有三个稀疏观测，不能据此得出整体负样本已被有效抑制或训练失败的结论。**

### 6.1 为什么 17/20 个 KTO 记录为 0

源码的 BaseRunner.training_step 使用 self.log("train/loss_kto", loss_value.detach())，没有设置 sync_dist=True；模型在某个 rank 的本地 batch 没有负样本时，返回 pred.sum()*0.0。因此 metrics.csv 的零值不能被解释成四卡全局 KTO 为零。

以负样本占比 p=4940/125783≈3.93%、每卡 microbatch=4，并假设近似独立随机采样：

\[
P(\text{单卡 microbatch 至少一个负样本})
=1-(1-p)^4\approx14.81\%
\]

20 个稀疏记录中，rank-zero 本地 batch 约有 3 个非零记录是合理量级；实际观察为 3 个（15%）。这更像是本地 batch 负样本稀疏造成的记录现象，而不是 KTO 分支没有启用。

但它也暴露出更实质的问题：**训练日志没有全局负样本分子/分母、负样本数和跨 rank 聚合指标，无法从当前 CSV 还原全局 KTO 强度。** 同时，各 rank 分别对本地负样本求均值再由 DDP 平均梯度，并不等价于把所有 rank 的负样本合并后求一个全局加权均值。详见 PHASE2_IMPLEMENTATION_AUDIT.md。

## 7. Checkpoint 与训练完成证据

checkpoints.txt 记录：

- epoch0-step500.ckpt
- epoch0-step1000.ckpt
- last.ckpt -> epoch0-step1000.ckpt
- 训练目录约 21 GB

因此本次最终保存步数有直接文件清单支持。当前证据包没有包含 checkpoint 本体或 SHA256，故不能在本地验证权重内容、加载完整性或导出结果。

## 8. 代码来源与可复现性限制

服务器 /data/hep/panhe/xr1_posttrain 的 Git 记录：

- HEAD：54915a968a9fd7d30bdd04919b8a8141da1c2221
- commit message：copy of senior's xr1 code (baseline, unmodified)
- 工作区存在大量未提交改动；其中 mibot/models/VLA/xr1.py、mibot/data/datasets/json_dataset.py、mibot/data/datamodule/base_datamodule.py、mibot/data/collate/custom_collate.py 等训练关键文件处于 modified 状态。
- 状态摘要为 120 files changed，1024 insertions，69198 deletions；其中还包含大量与本次实验无关的删除/未跟踪内容。

因此，**commit SHA 不能单独代表实际训练源码**。本次证据包没有采集完整 git diff，需要后续补充训练关键文件的 diff 或源文件 SHA256，才能完整锁定代码版本。

## 9. 目前能得出的结论

### 已确认

1. Phase 2 正式运行达到 1000/1000 steps。
2. 训练池为 705 文件、125,783 anchors。
3. 模型训练的是约 24.18M LoRA 参数，而不是 5.5B 全参数。
4. KTO 分支在包含负样本的本地 batch 上有非零损失。
5. step 500 和 step 1000 checkpoint 均有文件清单。

### 不能确认

1. 全局 KTO 梯度的实际权重和有效强度。
2. Phase 2 相对 Phase 1 是否在 holdout 负样本上提高 Flow 误差。
3. 正样本/人类示范能力是否遗忘。
4. Step Flag 是否被负反馈误伤。
5. Phase 2 checkpoint 是否已经合并、部署或通过真机评测。
6. 成功率、提前合爪率、对位失败率是否改善。

**当前实验状态应写为：Phase 2 训练完成，离线算法效果与真机效果待验证。**
