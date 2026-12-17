# τ²-bench Retail 参考轨迹上的执行恢复

一次写入成功后，如果本地回执丢失，剩余工具还能按计划运行吗？这里固定参考动作，只测执行、核验和恢复。模型没有看到测试答案或参与决策，结果不能作为官方 τ²-bench 的对话通过率或 pass@k。

## 来源与对照

取 Sierra Research [固定版本的 Retail 测试划分](https://github.com/sierra-research/tau2-bench/blob/c93a1616fa14a7a9fb1a4ff61bb426ba116b4199/data/tau2/domains/retail/split_tasks.json)全部 40 个任务，使用[上游参考动作](https://github.com/sierra-research/tau2-bench/blob/c93a1616fa14a7a9fb1a4ff61bb426ba116b4199/data/tau2/domains/retail/tasks.json)。每条轨迹按顺序直接调用上游模拟商户，记录每个工具结果和最终数据库摘要。随后重新载入相同初始数据，由 EchoRail 按同一计划执行，从独立的商户状态重新算出结果。按任务给工具绑定参数摘要，写操作须经宿主批准。外部工具只接收固定来源的模拟参数。

共 185 步，其中 56 步调用写工具。38、39、55、68 号任务各有一次查找未命中，64 号任务对未交付订单尝试换货被拒，随后改为修改待发货商品。保留这五个错误回执。对 36 项任务内的 55 个成功写操作分别单独注入一次中断。同一任务可能贡献多个中断点，不能当成 55 个独立用户。

| 条件 | 执行数 | 流程完成 | 最终数据库与直接运行一致 | 重复派发或未审批写入 |
|---|---:|---:|---:|---:|
| 无中断 | 40 | 40 | 40 | 0 |
| 写后丢回执，关闭恢复 | 55 | 0 | 36 | 0 |
| 同一中断点，开启恢复 | 55 | 55 | 55 | 0 |

[150 条实测记录](../evaluation/fixtures/echorail/retail-runs.jsonl)中的 `cut_at` 从零计数。任务 32 在第九个动作成功后丢失回执，禁用恢复时只执行了前九步，最终数据库未达到目标。启用恢复后核对该步回执，继续执行剩下四步，动作序号 0 至 12 各出现一次。另有 36 次中断时，写入已经让数据库达到目标，但宿主尚未完成流程。关闭恢复会按设计停机，这组对照用于区分业务状态与执行状态。

## 如何复查

以下命令从根目录运行，分别使用全新的输出位置。默认[离线回放](../evaluation/rail_retail.py)只需标准库和[冻结的结果摘要](../evaluation/fixtures/echorail/retail-test.json)。它会重新执行 Runtime、审批和故障注入，无法独立验证外部数据库，`same_database` 留空。

```sh
python -B -m evaluation.rail_retail --output .echorail/retail-replay-01
```

从上游源码复算时需 Python 3.12、Pydantic 2 和上游检出目录。本次使用 Pydantic 2.10.3。下面的命令只需要获取固定版本和所列目录。

```sh
git clone --no-checkout --filter=blob:none https://github.com/sierra-research/tau2-bench.git ../tau2-retail
git -C ../tau2-retail checkout c93a1616fa14a7a9fb1a4ff61bb426ba116b4199 -- data/tau2/domains/retail src/tau2/domains/retail src/tau2/utils/text_match.py
python -B -m evaluation.rail_retail --checkout ../tau2-retail --output .echorail/retail-source-01
```

[源码加载器](../evaluation/rail_retail_source.py)先核验 6 份上游文件的 SHA-256。只在显式指定检出目录时加载固定版本的零售数据模型、姓名匹配与工具方法。用 Pydantic 基类及本地工具容器替换框架注册、路径配置和展示层，跳过上游 CLI 入口。对完整模拟数据库的 JSON 表示做确定性哈希，未使用上游对话评委。

中断点在模拟商户写入后、宿主保存回执前。测试重新创建本地 Runtime 和 SQLite 日志连接，商户和独立回执表仍在同一进程内。它没有模拟商户宕机、网络分区或丢失商户存储。[Redis 与应用双进程重启](echorail.md)有单独验收。上游数据遵循 [Sierra Research MIT 许可](../evaluation/fixtures/echorail/LICENSE-tau2)。
