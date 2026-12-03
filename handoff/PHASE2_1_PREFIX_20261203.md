# Phase 2.1 prefix 实机交接（2026-12-03）

截至 15:48（UTC+8）提供的 113 日志，`prefix` 已完成真实数据导出、加载器预检、双卡两步训练和 checkpoint 写盘。四卡正式训练命令已给出，启动和完成状态待日志确认。

## 数据与版本

| 项目 | 已确认结果 |
| --- | --- |
| 102 源归档 | `/data/panhe/nero_failure_archive/20261203-145722`，793 条、93,957 帧 |
| 从 102 传到 113 | 1,040,249,238 字节，rsync 校验通过 |
| 本轮剔除的数据 | 三个历史 `v1` 集合共 100 条。原 M5 配置已引用其中的成功前缀。含 390 条的 `nero_weigh_fail_nero_button` 集合暂扣，等待复核采集目的 |
| 113 导出 | 298 条 episode 完成划分，2,212 个窗口，5 行待复核 |
| 新增训练样本 | 1,768 个正向 `prefix` JSON 窗口，每个重复 3 次，共 5,304 个采样锚点 |
| 留出窗口 | 444 个，由导出总窗口数减训练窗口数得出 |
| 实际训练池 | 2,473 个 JSON，131,087 个有限 epoch 采样锚点 |

导出按 episode 划分。F3 窗口只使用 Step 1–2 的动作，最晚在 Step 3 第一帧之前结束。这次保留了既有成功示范和模型 rollout 正负样本，新增数据只使用遥操作成功前缀。新增遥操作失败窗口属于后续 `prefix-negative` 对照。水温、风速、称重的原始归档分布见 [102 归档交接](https://github.com/kayn6554-creator/nero-xr1-experiments/blob/d6840b407f03012b58d27506af0a9ae3f255c55b/docs/AI-HANDOFF-2026-12-03-NERO-FAILURE-DATA.md)。

113 使用的 [独立启动包源码](../experiments/phase21-prefix/) 来自 `nero-m5-phase21.zip`，ZIP 的 SHA256 为 `fb11702966f7e2aa1492f8b92b7224297ac9a6d96d791e0e760ce4d905b953b3`。脚本在独立工作区复制并补丁化当前 XR-1 训练源码。补丁基于历史仓库提交 `3c32fd4` 的 `xr1.py`。实机工作区内生成的 `source.sha256` 记录启动时的关键文件哈希。

| 方案 | 本次实机 prefix 启动包 | 分支内固定负样本采样方案 |
| --- | --- | --- |
| 数据 | 旧 rollout 正负池加新成功前缀 | 支持加入成功前缀与失败阶段 |
| 采样 | 沿用原 JsonDataset / DataModule，通过 `sample_repeat` 增加前缀锚点 | 每个全局 microbatch 固定分配负锚点 |
| Flow 负反馈 | 跨 rank 归一化，mask 限定为维度 0–7，权重 0.2、beta 2.0 | 固定负例比例，另有负样本 Step Flag 正向损失与权重扫描 |
| 运行证据 | 双卡 2/2、保存 checkpoint | 本交接尚无实机日志 |

## 113 双卡实机验证

| 项目 | 已确认结果 |
| --- | --- |
| 加载器 | 实际 113 XR-1 loader 读取并 collate 了 3 个真实 JSON 样本 |
| 数据工具环境 | 独立的 Python 3.11.18、PyArrow 26.0.1、NumPy 2.4.6 |
| 初始化 | Phase 1 merged checkpoint，两 rank 均报告 `All keys matched successfully` |
| 算力 | GPU 4、5，2 × RTX 4090，DDP/NCCL，BF16 AMP |
| 模型 | 5,526,361,600 参数，24,182,784 个可训练参数 |
| 配置 | 每卡 batch 4，梯度累积 1，2 optimizer steps |
| 训练与存盘 | `max_steps=2 reached`，进度输出用时 01:07，末尾 train/loss=1.410，`last.ckpt -> epoch0-step2.ckpt` |

工作区为 `/data/hep/panhe/phase21/prefix-smoke-20261203-154630-1395564`，checkpoint 位于其 `out/project_xr1-4090-posttrain/phase21/` 下。两步日志确认了训练链路；其中没有提供全局负样本非零计数。正式日志需要核对 `kto_negative_count`、`kto_active_ranks` 和加权贡献，再评估不同负样本分布下的行为。两步损失不作为效果指标。

## 四卡正式运行

计划用 113 上已确认可用的 GPU 4、5、6、7，BF16 DDP，每卡 batch 4、梯度累积 4、全局有效 batch 64。继续采用 Phase 1 merged 权重初始化，训练 1,000 步，在 step500 和 step1000 保存。正式输出工作区为 `/data/hep/panhe/phase21/prefix`，tmux 会话名为 `nero-phase21-prefix`。

在 113 的已有启动包目录与导出目录就绪后：

```bash
P21="$HOME/nero-m5-phase21"
RUN=/data/hep/panhe/phase21/prefix
EXPORT=/data/hep/panhe/datasets/nero_failure_xr1_phase21_prefix_20261203
BASE=/data/hep/panhe/datasets/xr1_posttrain_202611/data
export XR1_SRC=/data/hep/panhe/xr1_posttrain

bash "$P21/run_113.sh" "$RUN" prepare \
  --variant prefix --base-data "$BASE" --teleop "$EXPORT" --batch-size 4

nvidia-smi -i 4,5,6,7 --query-compute-apps=gpu_uuid,pid --format=csv
```

确认分配与卡上进程后执行：

```bash
CUDA_VISIBLE_DEVICES=4,5,6,7 \
XR1_STEPS=1000 XR1_ACCUMULATE=4 XR1_SAVE_INTERVAL=500 \
bash "$P21/run_113.sh" "$RUN" train
```

以正式日志的四卡注册、`start=0, max=1000` 和实际步数确认起跑。完成后保留 resolved config、关键文件哈希与 checkpoint 清单，按同一留出集比较旧 Phase 2 和 `prefix` 的正向动作与 Step Flag 指标，再用真机统计各阶段通过率。
