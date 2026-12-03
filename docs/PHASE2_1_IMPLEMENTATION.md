# Phase 2.1 实现与运行手册

> 本页记录固定负样本采样方案。113 已验证的 `prefix` 使用独立启动包，实测参数和状态见 [113 实机交接](../handoff/PHASE2_1_PREFIX_20261203.md)。

## 1. 目标与初始化

Phase 2.1 是从 Phase 1 重新开始的修正版后训练，不从旧 Phase 2 checkpoint 继续。

- 初始化：/data/hep/panhe/models/m5-posttrain-phase1/merged.ckpt
- 模型：原 M5 / XR1，VLM + DiT LoRA
- 训练：4 × RTX 4090，GPU 0,3,4,5，BF16，DDP
- 每卡 batch 4，global microbatch 16，gradient accumulation 4，名义 optimizer batch 64
- training_repeat=4
- max_steps=1000，保存间隔500
- normalization mean/std/q01/q99 沿用 Phase 1/旧 Phase 2 的 NERO 统计，不在本轮悄悄重算；先核对新增 teleop 数据是否落在已有归一化范围内，若出现明显越界再单独设计统计更新实验。
- Phase 2.1 KTO 默认权重0.1，beta2.0；先做0.05/0.10/0.20的100步 smoke sweep
- 不覆盖原 Phase 2 checkpoint、Phase 1 merged checkpoint 或原始数据

## 2. 本次代码变化

|文件|改动|
|---|---|
|mibot/utils/phase21_loss.py|DDP 全局加权均值、严格 reference adapter context|
|mibot/data/datamodule/phase21_datamodule.py|每个 global microbatch 固定负样本数、rank 轮转|
|mibot/data/__init__.py|注册 Phase21DataModule|
|mibot/models/VLA/xr1.py|KTO 全局归一化、KTO mask 排除 dim8、失败样本 Step Flag 独立正向监督、Reference adapter fail-fast|
|mibot/models/runner/base_runner.py|日志 sync_dist 正确聚合局部缩放 loss，global denominator 不重复聚合|
|configs/data/posttrain_m5_phase21.yaml|加入 teleop fail positive/negative 数据路径和 balanced sampler|
|configs/model/posttrain_m5_phase21_lora.yaml|Phase1 初始化、KTO/StepFlag 配置|
|tests/test_phase21_*.py|采样器、DDP 梯度、reference adapter、F1–F4 step split 测试|

旧 JsonDataset 不需要再增加新字段：当前训练快照已支持 is_negative、sample_weight、sample_weights、valid_frames 和 sample_repeat。转换脚本只生成这些字段已支持的 trajectory JSON。

## 3. 安装 overlay：只在 113 的独立训练工作区

先在 113 单独 clone 本分支，不要在原训练目录执行 git reset/clean：

~~~bash
cd /data/hep/panhe
git clone -b phase2.1-teleop-failure-feedback-20261203 \
  https://github.com/kayn6554-creator/nero-xr1-feedback-posttraining.git \
  nero-xr1-feedback-posttraining-phase21
cd /data/hep/panhe/nero-xr1-feedback-posttraining-phase21
~~~

应用 overlay：

~~~bash
python3 scripts/apply_phase21_overlay.py \
  --target-root /data/hep/panhe/xr1_posttrain
~~~

安装器会核对三个原始文件的 Git blob hash：
- mibot/models/VLA/xr1.py
- mibot/models/runner/base_runner.py
- mibot/data/__init__.py

若目标源码与仓库审查基线不完全一致，安装器会停止且不改任何文件。**不要删除校验或强制覆盖**；把它报告的文件内容发回，先做安全 rebase。

通过后会：
- 将原文件备份到 target/.phase21_backups/<timestamp>/；
- 只更新三个指定文件；
- 新增 Phase 2.1 loss helper、DataModule、config、tests，以及供测试导入的 teleop fail converter；
- 对 Python 文件运行 py_compile；
- 写入 phase21_overlay_applied.json；
- 不修改 checkpoint、原始数据，也不启动训练。

## 4. 先在 102 转换专门遥操作失败数据

见 PHASE2_1_TELEOP_FAILURE_DATA.md。

先运行只读 inspector，确认实际存在的失败数据集名称、F1–F4 计数和 issues。选定数据集后先 dry-run，再加 --write。不要把所有历史 *_fail* 目录不加区分地全部加入。

传输到 113 后，预期目录：

~~~text
/data/hep/panhe/datasets/xr1_posttrain_phase21_teleop_fail/
├── manifest_teleop_fail.json
├── media/
└── data/
    ├── teleop_fail_positive/
    └── teleop_fail_negative/
~~~

在 113 上可先单独运行 scripts/validate_phase21_teleop_data.py；phase21_preflight.sh 也会自动执行这项校验，确认每个 JSON 的 Fk/Step 标签、动作/状态长度、正负目录归属和 front/wrist 视频路径。

## 5. 单元测试

~~~bash
cd /data/hep/panhe/nero-xr1-feedback-posttraining-phase21
bash scripts/test_phase21.sh
~~~

测试应覆盖：
- 每个 4-rank global microbatch 恰好1个负样本；
- 负样本 rank 轮转；
- negative sample_weight 不一致时 fail-fast；
- DDP global weighted mean 梯度等于单进程 global batch；
- global denominator 为0时返回可微零；
- Reference adapter 缺少 disable_adapter 时 fail-fast；
- F1/F2/F3/F4 只把失败 Step 标负，其前面完成的 Step 标正。

**这些测试目前只写入仓库，尚未在 113 的真实训练环境执行。** 通过后才进入 smoke training。

## 6. Preflight

~~~bash
bash scripts/phase21_preflight.sh
~~~

它检查 Phase1 merged.ckpt、旧正/负数据目录、新 teleop fail 目录、manifest、训练 Python 依赖、CUDA 和四卡选择。它不启动训练。

默认 GPU 选择 0,3,4,5。若 GPU 分配发生变化，用环境变量覆盖：

~~~bash
CUDA_VISIBLE_DEVICES=0,3,4,5 bash scripts/phase21_preflight.sh
~~~

## 7. 100-step KTO weight smoke sweep

~~~bash
bash scripts/run_phase21_weight_sweep.sh
~~~

顺序运行 KTO weight 0.05、0.10、0.20，每次100 optimizer steps，warmup10；设置 XR1_DISABLE_CHECKPOINTS=1，不写大 checkpoint。输出位于：
/data/hep/panhe/output/project_xr1-4090-posttrain-phase21-smoke/

对照以下指标：
- train/loss_kto：DDP 全局归一化后的原始负反馈 surrogate；
- train/loss_kto_weighted：乘以 kto_weight 后实际进入总损失的贡献；
- train/loss_stepflag：失败样本 Step Flag 的正向 Flow loss；
- train/loss_stepflag_weighted：乘以 stepflag_weight 后实际进入总损失的贡献；
- train/loss_mse、train/loss_freq、train/loss_l1、train/loss_score；
- train/loss：各项加权后的总损失；
- kto_weight_denominator、stepflag_weight_denominator：全局权重分母。

这只是数值稳定性与损失尺度探针，不是算法效果评估。不要仅凭训练 loss 最低就选权重；最终仍需固定 holdout 比较 Phase1/2/2.1 的负样本误差、成功样本保持和 Step Flag 指标。

## 8. 正式训练

确认 smoke、数据和输出目录无误后：

~~~bash
KTO_WEIGHT=0.10 bash scripts/run_phase21_formal.sh
~~~

默认：
- 1000 optimizer steps；
- step500/step1000 保存；
- 4×4090，GPU0,3,4,5；
- 输出根目录 /data/hep/panhe/output/project_xr1-4090-posttrain-phase21；
- experiment name m5-posttrain-phase21-kto-w010。

如 smoke 结果决定使用不同权重：

~~~bash
KTO_WEIGHT=0.05 EXP_NAME=m5-posttrain-phase21-kto-w005 bash scripts/run_phase21_formal.sh
~~~

正式训练前确认输出 experiment name 从未使用。脚本不会自动 resume；trainer.ckpt_path 仍为 null。不要通过覆盖 Phase 2 目录来节省空间。

## 9. 训练完成后的验收

1. 训练日志必须到达 1000/1000，且 loss/grad 无 NaN/Inf。
2. 确认 global negative denominator 每个 microbatch 稳定且大于0；StepFlag denominator 有效。
3. 检查 checkpoint step500/step1000、last.ckpt realpath、文件大小和 SHA256。
4. 固定 holdout：分别报告失败 Step 物理动作 delta error、成功样本 Flow MSE、Step Flag 指标、F1–F4 分组。
5. 再做原始 M5 / Phase1 / Phase2 / Phase2.1 真机随机交替 A/B，统计每个任务的成功/尝试分子分母、阶段失败率、人工接管和完成时间。

**没有 holdout 与真机对照之前，只能写“Phase 2.1 训练完成”，不能写“失败率下降”或“模型已经学会纠错”。**
