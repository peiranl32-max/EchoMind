# EchoRail

[![离线测试与浏览器验收](https://github.com/peiranl32-max/echorail/actions/workflows/offline-tests.yml/badge.svg?branch=main)](https://github.com/peiranl32-max/echorail/actions/workflows/offline-tests.yml)
[快速开始](#快速开始) · [系统架构](#系统架构) · [跨模型实验](#跨模型实验) · [源码导读](docs/rail-recovery-walkthrough.md)

**商户已退款 50 元，智能体却在保存回执前中断。重启后，还要再退一次吗？**

EchoRail 是一个面向多步骤业务的智能体运行时（Agent Harness）。它在派发写操作前记录审批、参数和幂等键。重启后先核对业务账本，已生效就复用回执，结果不明则停止并保留现场。

在 120 个模拟任务中，DeepSeek Flash 的基线达标 **74 项**，仅开启故障恢复后达标 **110 项**，三项机制全开后达标 **114 项**。新增的 40 项中，**36 项来自对预设超时或中断的恢复**，候选筛选净增 4 项，读缓存未改变达标数。[查看八组消融](docs/rail-ablation.md)

## 快速开始

在仓库根目录用 Python 3.12 运行。示例使用固定决策和两个独立的 SQLite 数据库，只需标准库，无需密钥。

```sh
python -B -m docs.examples.rail_refund
```

每组都在模拟退款已经入账、本地回执尚未保存时中断一次。观察 `checks`（核对次数）、`dispatches`（退款派发次数）和 `refunds`（账本退款笔数）。

| 条件 | 任务状态 | 核对次数 | 退款派发 / 入账 |
| --- | --- | ---: | ---: |
| 关闭恢复 | `failed`，流程停在中断处 | 0 | 1 / 1 |
| 开启恢复，能查到回执 | `completed`，复用回执并答复 | 1 | 1 / 1 |
| 开启恢复，商户查询不可用 | `uncertain`，留待核查 | 1 | 1 / 1 |

[沿 R35 的 22 个事件读源码](docs/rail-recovery-walkthrough.md) · [查看执行轨迹](docs/assets/trace-r35.png) · [运行门诊与账单示例](docs/echorail.md#可复现入口)

## 系统架构

模型提出动作，宿主校验工具权限、参数范围、预算和审批。业务系统与运行时各自提交数据，二者之间的中断需要由业务适配器核实。

```mermaid
flowchart TD
    A[模型提出操作] --> B{校验通过且满足审批要求？}
    B -->|否| C[等待审批或拒绝]
    B -->|是| D[SQLite 保存待派发操作与幂等键]
    D --> E[调用业务工具]
    E -->|收到回执| F[保存回执并继续任务]
    E -->|重启时仍有未决写入| G{按原幂等键核对业务账本}
    G -->|已生效| F
    G -->|适配器确认可安全重试| H[在预算内用原键重试]
    H --> E
    G -->|无法核实| I[以 uncertain 停止]
```

**适用边界**　运行时支持单机持久化。安全重试依赖外部系统提供幂等语义和可核验回执。集成版已接入门诊改期确认与模拟账单核对，退换货运行在隔离的模拟环境中。[接入范围](docs/architecture.md) · [Redis 与应用重启测试](docs/echorail.md#redis-与应用进程重启)

## 跨模型实验

账单、门诊改期和退换货各 40 题。各组均保留权限、审批和写入幂等校验。达标要求业务状态、任务预期与安全断言均满足，包括正确拒绝。消融回放复用匹配的模型输出，并补采缺失步骤。

| 达标数 / 120 | 基线 | 仅候选筛选 | 仅读缓存 | 仅故障恢复 | 三项全开 |
| --- | ---: | ---: | ---: | ---: | ---: |
| DeepSeek Flash | 74 | 78 | 74 | **110** | **114** |
| Qwen2.5-1.5B 本地量化 | 7 | **48** | 7 | 10 | **72** |

- **DeepSeek** 在未注入超时或中断的 84 题中从 74 题增至 78 题，9 题改善、5 题退步。总增益受预设故障比例影响。
- **Qwen** 仅开启恢复时只有 8 题走到故障点。候选筛选改变了模型能走到哪一步，两个机制的增益不能直接相加。

[实验设计与原始记录](docs/rail-comparison.md) · [消融图](docs/assets/ablation.svg) · [单变量复算与失败分析](docs/rail-ablation.md)

### 外部流程中的回执丢失

在 τ²-bench Retail 的 40 条固定参考轨迹中，对 36 条轨迹里的 **55 个成功写入点**分别注入一次中断。开启恢复后，55 次均完成剩余流程，最终数据库与直接执行一致，重复派发为 0。关闭恢复时流程均停止，其中 36 次的数据库已达到目标。这个实验只衡量固定计划的执行可靠性。[查看故障对照](docs/rail-retail.md)

<details>
<summary>扩展实验 · 中文用户改口、τ² 自主对话与 v2 回归</summary>

| 问题 | 观察 |
| --- | --- |
| 用户改口后还能正确识别意图吗？ | [50 条自编中文请求](docs/rail-natural.md)中，要求四个字段和业务结果都正确时，规则、Qwen 和 DeepSeek 分别通过 35、26、50 条。模型只抽取字段，后续执行策略固定。另有 24 条追问对话。 |
| 模型自主规划时，约束能提高通过率吗？ | [不注入故障的 τ² 对话](docs/rail-tau-e2e.md)中，普通 Agent → v1 的英文成绩为 33 → 35（共 40 题），中文为 36 → 35（共 50 题）。两组差值的置信区间均包含 0。Agent 侧 token 分别减少 16.3% 和 21.3%，请求次数均增加。 |
| 更严格的确认规则有何影响？ | [v2](docs/rail-tau-v2.md)英文通过 26/40，中文通过 26/50。v1 成功而 v2 失败的 23 题中有 15 题触发了自动转人工。默认保留 v1。 |

</details>

## 验证与源码

| 从哪里开始 | 入口 |
| --- | --- |
| 追踪审批、执行与恢复 | [执行循环](echorail/runtime.py) · [事件与检查点](echorail/journal.py) · [退款账本](echorail/returns.py) · [只读回放](echorail/replay.py) |
| 检查故障和并发行为 | [17 种故障组合](docs/echorail-faults.md) · [并发改期验收](tests/test_echorail_web.py) · [门诊网页](docs/README-hospital-demo.md) |
| 复现实验 | [账单核对](docs/rail-billing.md) · [门诊改期](docs/rail-visit.md) · [退换货](docs/rail-returns.md) · [测试工作流](.github/workflows/offline-tests.yml) |
