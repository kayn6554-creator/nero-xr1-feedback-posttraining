# 来源与验证
102: nero_posttrain_102_20261201_142428.tar.gz；113: nero_posttrain_113_20261201_142450.tar.gz。两归档均安全解包，113 原 source_sha256 清单对照未发现不一致。快照不改写训练源文件，4 个 .bak 的 diff 仅对应本地备份。未收集真实模型权重、训练 checkpoint、完整 102 客户端与真实视频；未验证运行时数值等价、KTO训练或恢复。新工具仅进行 AST 与 SHA256 只读检查。原仓库已有源码版权声明；本包不授予额外许可。

## 本次实际执行的离线检查
- `python3 tools/verify_snapshot.py`：PASS，所有收录的 Python 源码通过 AST 解析，160 个源码/参考文件的 SHA256 通过。
- Phase1/Phase2 data YAML 的 `mean`、`std`（30×60）与 `q01`、`q99`（1×60）逐值比较：均与归档的原 M5 resolved config 完全相同。
- `bash -n xr1-posttrain/run_phase1.sh` 与 Phase2 启动脚本：通过。
- 38 条 CSV 记录覆盖 step 49–1899，所有记录的 KTO loss 均为 0，符合 Phase1 配置。未执行 GPU、模型导出、真机或端到端复现。
