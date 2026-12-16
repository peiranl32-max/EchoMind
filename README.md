# EchoRail

An agent harness for reliable, stateful and observable multi-agent execution.

EchoRail 是一个面向多步骤业务流程的智能体运行框架。模型提出下一步动作，框架检查工具权限和审批状态，执行获准的操作并记录结果。

以模拟门诊改期为例，预约已经改到新时段，服务却在保存回执前中断。重启后再次收到同一请求时，EchoRail 会先核对预约记录。确认改期已生效后，框架直接返回结果，避免重复提交。

## 技术路线

**任务输入 → 角色上下文 → 模型决策 → 工具权限和审批 → 执行与回执 → 恢复或结束**

- **预约改期**沿用 EchoMind 的预约事务。页面确认后才能改期，遇到回执丢失先核对预约 ID、修订号和变更记录。新号被抢走时保留原预约。
- **客服核对**由字段角色提取订单和日期，再把必要信息交给只读账单角色。查到多条交易会提示复核，演示中没有退款工具。
- **电商退换货**在隔离实验中查询订单和资格，审批后写入模拟商户账本。并发申请退款和换货时，同一订单只能办理一次。
- **运行时**把决策、审批和回执分步写入 SQLite，按角色限制工具、步数和上下文。可离线检查轨迹、比较版本，全程无须重新执行工具。

原挂号指南继续使用 LangGraph、LangChain、MCP 与 ChromaDB，集成版用 Redis 管理模拟预约。应用入口接入共享运行时的路径为改期和显式选择的模拟账单核对。普通对话、首次确认与取消保留 EchoMind 原有实现。[架构与接入范围](docs/architecture.md)

## 快速开始

在仓库根目录使用 Python 3.12 运行，无需第三方依赖或密钥。每次选择一个新目录。

```sh
python -B -m echorail demo .echorail/run-01 --config docs/examples/rail-policy.json
python -B -m echorail replay .echorail/run-01/tasks.sqlite3 move
```

第一条命令运行两个确定性示例，并模拟一次人工确认。第二条只读回放改期记录。将 `move` 换为 `bill` 可查看客服角色交接。

## 实测结果

同一套 120 个模拟任务，每个模型各跑自主和约束两组。两组均保留权限校验、写入审批和幂等保护。约束组还按回执筛选动作、缓存重复读取，并在中断后核对业务状态。

| 模型 | 自主组达标 | 约束组达标 | 无超时或中断注入的 84 项 | 约束组故障恢复达标 |
| --- | ---: | ---: | ---: | ---: |
| Qwen2.5-1.5B 本地量化 | 7/120 | 72/120 | 7 → 48 | 24/36 |
| DeepSeek Flash API | 74/120 | **114/120** | 74 → 78 | **36/36** |

DeepSeek 约束组净增 40 项，其中 36 项来自故障恢复。自主组按实验设计关闭恢复。其余 84 项里，9 项改善、5 项退步。约束组仍有 6 项因模型主动放弃而失败。达标包括正确拒绝审批，故障恢复列以全部 36 个分配故障的任务为分母。

[实验方法、成本与失败明细](docs/rail-comparison.md) · [Qwen 记录](evaluation/fixtures/echorail/qwen-paired.json) · [DeepSeek 记录](evaluation/fixtures/echorail/deepseek-paired.json)

以下命令用保存的模型输出重建模拟任务并核对四组结果，不访问模型服务。

```sh
python -B -m evaluation.rail_matrix evaluation/fixtures/echorail/qwen-paired.json evaluation/fixtures/echorail/deepseek-paired.json --output comparison.json
```

## 怎么验证

| 关注点 | 入口 |
| --- | --- |
| 轨迹看板与上下文策略 | [离线生成看板](docs/rail-comparison.md#离线复查) · [Qwen 四种上下文策略](docs/rail-comparison.md#长对话对照) |
| 早期开发集 | [旧版 Qwen 实测与离线回放](docs/echorail-llm.md) · ordered 业务场景 8/12，受控异常 12/12，保留全部失败 |
| 持久化与故障恢复 | [Redis 与应用双进程重启](docs/echorail.md#redis-与应用进程重启) · [17 种独立故障组合](docs/echorail-faults.md) |
| 故障注入与消融 | `python -B -m evaluation.echorail --repeat 3 --output rail-report.json` · [实验设计和结果](docs/echorail.md#五组对照) |
| 审批、进程中断与回放 | [运行时契约和重启验收](docs/echorail.md) |
| 预约网页 | [启动示例医院与浏览器验收](docs/README-hospital-demo.md) · [原挂号固定集和留出集](evaluation/hospital_eval.md) |
| 持续集成 | [离线测试和集成浏览器验收配置](.github/workflows/offline-tests.yml) |

快速开始与五组消融使用确定性决策。网页改期仍由按钮确认。模型实验单独运行，使用虚构订单、号源与审批，不能据此估计生产故障率。
