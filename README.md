# EchoRail

An agent harness for reliable, stateful and observable multi-agent execution.

如果用户点了「确认改期」，新号已经扣掉，服务却在保存回执前中断，重启后能否避免再改一次？EchoRail 把这类执行问题从业务代码中分离，用模拟门诊改期和客服账单核对验证同一套运行时。

## 技术路线

**任务输入 → 角色上下文 → 模型决策 → 工具权限和审批 → 执行与回执 → 恢复或结束**

- **预约改期**沿用 EchoMind 的预约事务。页面确认后才能改期，遇到回执丢失先核对预约 ID、修订号和变更记录。新号被抢走时保留原预约。
- **客服核对**由字段角色提取订单和日期，再把必要信息交给只读账单角色。查到多条交易会提示复核，演示中没有退款工具。
- **运行时**把决策、审批和回执分步写入 SQLite，按角色限制工具、步数和上下文。可离线检查轨迹、比较版本，全程无须重新执行工具。

原挂号指南继续使用 LangGraph、LangChain、MCP 与 ChromaDB，集成版用 Redis 管理模拟预约。现阶段接入共享运行时的业务路径为改期和显式选择的模拟账单核对。普通对话、首次确认与取消保留 EchoMind 原有实现。[架构与接入范围](docs/architecture.md)

## 快速开始

在仓库根目录使用 Python 3.12 运行，无需第三方依赖或密钥。每次选择一个新目录。

```sh
python -B -m echorail demo .echorail/run-01 --config docs/examples/rail-policy.json
python -B -m echorail replay .echorail/run-01/tasks.sqlite3 move
```

第一条命令运行两个确定性示例，并模拟一次人工确认。第二条只读回放改期记录。将 `move` 换为 `bill` 可查看客服角色交接。

## 怎么验证

| 关注点 | 入口 |
| --- | --- |
| 真实模型决策 | [Qwen 实测与离线回放](docs/echorail-llm.md) · 最终配置业务场景 8/12，受控异常 12/12，保留全部失败 |
| 持久化与故障恢复 | [Redis 与应用双进程重启](docs/echorail.md#redis-与应用进程重启) · [17 种独立故障组合](docs/echorail-faults.md) |
| 故障注入与消融 | `python -B -m evaluation.echorail --repeat 3 --output rail-report.json` · [实验设计和结果](docs/echorail.md#五组对照) |
| 审批、进程中断与回放 | [运行时契约和重启验收](docs/echorail.md) |
| 预约网页 | [启动示例医院与浏览器验收](docs/README-hospital-demo.md) · [原挂号固定集和留出集](evaluation/hospital_eval.md) |
| 持续集成 | [离线测试和集成浏览器验收配置](.github/workflows/offline-tests.yml) |

快速开始与五组消融使用确定性决策。另有本地 Qwen 在模拟业务上的实测，模型提出动作，宿主核验权限和回执。网页改期仍由按钮确认。这些小样本无法估计生产故障率。
