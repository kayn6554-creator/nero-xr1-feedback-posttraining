# Phase 2.1：四阶段遥操作失败数据接入设计

> 本页记录固定负样本采样方案。113 已验证的 `prefix` 使用独立启动包，实测参数和状态见 [113 实机交接](../handoff/PHASE2_1_PREFIX_20261203.md)。

## 1. 先回答：原 Phase 1 / Phase 2 有没有使用这批专门遥操作失败数据？

**没有证据表明使用过；按现有训练数据准备源码，可以确认它没有被纳入此前的训练池。**

依据仓库内的实际数据准备脚本：

- data-preparation/prepare_posttrain_data.py 的 HUMAN_DATASETS 只包含 8 个普通任务数据集：nero_weigh_v1、nero_temp_v1、nero_wind_v1、nero_noise_v1、nero_ircup_v1、nero_tds_v1、nero_ph_v1、nero_stemp_v1。
- 该脚本的 build_rollout_data() 只读取 /data/panhe/vla_eval/*.jsonl 与 /data/panhe/vla_runs/<run>/live/chunks.npz，构造模型 rollout 的正/负 chunk。
- HUMAN_DATASETS 不包含 nero_*_fail* 数据集。因此专门遥操作失败集没有进入原来的 human positive 或 rollout negative 路径。
- Phase 2 实际训练池的 52 个 negative chunks 来自 rollout_neg；不能把它们误称为专门遥操作失败数据。

因此，新版本应将专门遥操作失败数据作为一个独立来源加入，而不是声称以前已经用过。

## 2. 这批数据到底记录了什么？

仓库中的 NERO collector 定义了四阶段失败示范。操作者正常推进 Step；在失败发生的那一步按 F 结束；停在第 k 步就标为 Fk。每帧同时记录 step_index，report/summary.json 记录 result、fail_type、steps 和 issues。

F1–F4 的通用含义来自 code/collector/nero_tasks.json：

|标签|通用定义|典型情况|
|---|---|---|
|F1|抓取失败|未夹住、夹偏、提前合爪、提起后滑落|
|F2|转移定位失败|抓持成功，但目标没有被送到作业位置上方；偏位、途中脱落、中途停滞|
|F3|任务执行失败|已到作业位置，但关键操作没有完成|
|F4|复位失败|关键操作完成，但机械臂没有回到原位、夹爪未松开或放偏|

F3 的具体判定随任务变化：
- 称重：放到秤外、秤面边缘或悬空释放；
- 水温：探针未入水或卡在容器外壁；
- 风速：未对准测点或与风扇发生干涉。

数据集名称包括标准集 nero_weigh_fail_v1、nero_temp_fail_v1、nero_wind_fail_v1，以及历史自定义集，例如 nero_weigh_fail_xr、nero_weigh_fail_test、nero_temp_fail_xr_test 等。**不要把所有历史自定义目录自动合并**；先运行 inspector，核对数量、质量和当前实验相关性，再明确选择。

## 3. 为什么不能把整条遥操作失败 episode 都标成负样本？

假设一次称重任务在 F3 失败：

- Step 1 抓取成功；
- Step 2 移至秤上方成功；
- Step 3 放置失败；
- Step 4 没有执行。

如果把整条 episode 都设成 is_negative=True，模型会同时被要求降低对前两步正确动作的拟合。这会污染本来有价值的成功前缀。

Phase 2.1 因此采用**按已记录 Step 边界切分**：

|失败标签|Step 1|Step 2|Step 3|Step 4|
|---|---|---|---|---|
|F1|负样本|未执行|未执行|未执行|
|F2|正样本|负样本|未执行|未执行|
|F3|正样本|正样本|负样本|未执行|
|F4|正样本|正样本|正样本|负样本|

这里的“正样本”只表示 collector 标注中，失败发生前已完成的阶段；“负样本”表示被标注为失败的阶段。F1 没有正向前缀。

**不做帧级错误定位。** 如果 F3 失败，现有标注只能支持“Step 3 失败”，不能证明 Step 3 的第几帧或哪个关节是根因。整段失败 Step 作为一个负向 chunk，是当前证据允许的最细粒度。

## 4. Step Flag 如何处理？

M5 的 nero_joint_sb 布局为 60 维张量，其中：
- 0:7：七个关节动作；
- 7：夹爪；
- 8：Step Flag；
- Step Flag 不是机器人物理执行量。

Phase 2.1 的负向目标拆为两条：

1. **物理动作负反馈**：KTO mask 只覆盖 0:8，不惩罚 Step Flag。
2. **Step Flag 正向保留**：对负样本中的第 8 维单独计算正向 Flow Matching loss，默认 stepflag_weight=0.5。

这样失败阶段的关节/夹爪动作可以受到负反馈，而 collector 明确记录的阶段标签仍然可以被模型学习。成功示范和安全前缀仍按原有正向 MSE/Frequency/Choice/Score 训练。

注意：Step Flag 的单独正向损失只在 action mask 确认该通道有效时生效。若输入数据没有有效 step_index，数据集应先排查，不可伪造边界。
每个生成的 Step chunk 内 step_index 保持常量，因此 chunk 内不包含“进入下一 Step”的边界；它只监督当前 Step 内的 no-boundary 状态。真实 Step 1→2 等转换仍由原有完整成功示范提供。转换器不会在 chunk 末尾合成一个虚假的 Step 转换标记。

## 5. 数据转换结果

新增脚本：
- data-preparation/inspect_teleop_fail_data.py：只读扫描所有 nero_*fail* 目录，统计 F1–F4、issues、fps、step_index 和相机字段。
- data-preparation/prepare_teleop_fail_data.py：将明确选中的失败 LeRobot 集转换成两个独立目录：
  - data/teleop_fail_positive：失败前已经完成的 Step 段，is_negative=false，sample_weight=0.8；
  - data/teleop_fail_negative：失败 Step 段，is_negative=true，sample_weight=1.0。

转换严格要求：
- report 中 result=failure，fail_type 为 1..4；
- step_index 按 1..k 单调、连续，最后一帧属于 Fk；
- observation.state/action 有至少 8 维且数值有限；
- front/wrist 视频存在；
- fps 必须为 10 Hz；
- 默认跳过 report.issues 非空的 episode；只有人工审核后才用 --allow-issues。

输出位于独立目录 /data/panhe/xr1_posttrain_phase21_teleop_fail，视频也复制到独立 media 目录。JSON 内的视频绝对路径指向 113 的 /data/hep/panhe/datasets/xr1_posttrain_phase21_teleop_fail。不会覆盖旧 Phase 1/2 数据。

## 6. Phase 2.1 的全局采样

Phase 2.1 使用 GlobalNegativeBatchSampler：

- 4 GPU，每卡 batch=4，global microbatch=16；
- 每个 global microbatch 固定 1 个 negative anchor + 15 个 positive anchors；
- negative 所在 rank 按 microbatch 轮转；
- gradient accumulation=4 时，每个 rank 在一个 optimizer step 内恰好承担一次 negative microbatch；
- negative sample_weight 必须恒定；旧 rollout_neg 和新 teleop_fail_negative 都设为 1.0；
- training_repeat=4，因此每个 global microbatch 的 KTO denominator 固定为 4。

这会把训练采样中的负样本比例设为 1/16=6.25%，高于旧数据自然占比约 3.93%。这是为降低负样本稀疏导致的空 microbatch 而作出的明确采样设计，不代表真实失败发生率。它必须与 0.05/0.10/0.20 的短程权重试验一起评估。
当前 sampler 在所有 negative anchors 中均匀抽样，**尚未按 F1/F2/F3/F4 分层均衡**；因此每类实际训练频率取决于转换后的有效 anchor 数量。先通过 manifest 和 validator 观察四类分布，再决定是否需要按 fail_type 做分层采样，避免在真实数量未知时人为改变失败分布。

DDP loss 先 all-reduce 全局 denominator，再将每 rank 的 local numerator 乘 world_size；DDP 平均梯度后，得到全局加权均值的梯度。正向 MSE/Frequency/Choice/Score 也使用同一全局加权归一化工具。测试覆盖 2-rank 梯度与单进程 global batch 的等价性。

## 7. 当前仍然没有做的事

- fail_type 仍然只用于数据审计和分组评测；Phase 2.1 不会为 F1/F2/F3/F4 自动学习四套不同损失。
- 没有伪造错误帧、错误关节或 recovery action 标签。
- 遥操作失败示范不是人工纠正轨迹；失败 Step 作为负样本，之前完成的 Step 作为正样本。
- 尚未运行真实数据转换、测试或 GPU 训练；需先在 102 上运行 inspector，把真实统计和所选 dataset 名称确认后再转换。

## 8. 102 上的使用顺序

先 dry-run 查看统计：
~~~bash
python3 data-preparation/inspect_teleop_fail_data.py \
  --root /data/panhe/lerobot_data --json
~~~

根据真实结果选择数据集，例如（仅为命令格式示例，不代表已确认这些目录存在或适合训练）：
~~~bash
python3 data-preparation/prepare_teleop_fail_data.py \
  --root /data/panhe/lerobot_data \
  --datasets nero_weigh_fail_v1 nero_temp_fail_v1 nero_wind_fail_v1 \
  --out /data/panhe/xr1_posttrain_phase21_teleop_fail \
  --target-root /data/hep/panhe/datasets/xr1_posttrain_phase21_teleop_fail
~~~

确认 dry-run manifest 中的 accepted/rejected、F1–F4 数量、safe-prefix/failed-step 段数和视频数后，再添加 --write 执行。转换完成后运行：
~~~bash
bash scripts/transfer_phase21_teleop_fail.sh hep@ubuntugml98:/data/hep/panhe/datasets/xr1_posttrain_phase21_teleop_fail
~~~

传输后在 113 核对文件数、manifest、媒体路径，再进入 Phase 2.1 overlay 与训练流程。
