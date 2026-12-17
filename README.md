# EchoRail

An agent harness for reliable, stateful and observable multi-agent execution.

[![离线测试与浏览器验收](https://github.com/peiranl32-max/echorail/actions/workflows/offline-tests.yml/badge.svg?branch=main)](https://github.com/peiranl32-max/echorail/actions/workflows/offline-tests.yml)
[快速开始](#快速开始) · [系统架构](#系统架构) · [跨模型实验](#跨模型实验) · [执行轨迹](#执行轨迹) · [验证与源码](#验证与源码)

EchoRail 是一个面向多步骤业务流程的智能体运行框架。模型提出下一步动作，框架检查工具权限和审批状态，执行获准的操作并记录结果。

以模拟门诊改期为例，预约已经改到新时段，服务却在保存回执前中断。重启后再次收到同一请求时，EchoRail 会先核对预约记录。确认改期已生效后，框架直接返回结果，避免重复提交。

在相同的 120 个模拟任务上，DeepSeek Flash 自主组达标 74 项，加入执行约束与恢复机制后达标 114 项。**净增的 40 项中，36 项来自故障恢复。** 在没有注入超时或中断的 84 项里，约束组有 9 项改善、5 项退步。[查看单变量消融与失败分析](docs/rail-ablation.md)

## 快速开始

在仓库根目录用 Python 3.12 运行。只需标准库，无需密钥。每次演示请选一个新目录。

```sh
python -B -m echorail demo .echorail/run-01 --config docs/examples/rail-policy.json
python -B -m echorail replay .echorail/run-01/tasks.sqlite3 move
```

第一条命令按固定策略办理两项模拟任务，输出 `paid_calls: 0`。第二条命令只读回放改期记录，不会再次调用工具。

| 任务 | 看什么 | 预期结果 |
| --- | --- | --- |
| `move` 门诊改期 | 读取原预约，暂停等待审批，重新打开任务库并模拟确认 | 10:30 改到 09:00，`revision` 从 0 变为 1 |
| `bill` 账单核对 | 把回放命令末尾的 `move` 换成 `bill`，查看角色交接 | 查到两笔交易，`review_required` 为 `true` |

[启动示例医院网页](docs/README-hospital-demo.md) · [复查模型决策](#执行轨迹)

## 系统架构

业务应用注册工具、策略和核对方法。运行时按角色裁剪历史消息，保留任务事实和工具回执，再由固定策略或模型提出下一步动作。下图展示一次工具调用及其恢复路径。每次派发前，运行时都会先记录将要执行的动作和幂等键。

```mermaid
flowchart TB
    App["应用入口 · 固定策略"] --> Ctx
    Eval["实验 · Qwen / DeepSeek"] --> Ctx
    subgraph Rail["EchoRail Runtime"]
        Ctx["角色上下文与工具回执"] --> Plan["提出下一步动作"]
        Plan --> Policy["校验权限、参数与预算"]
        Policy -->|需要确认| Wait["暂停等待宿主审批"]
        Wait -->|批准| Call
        Policy -->|允许派发| Call["执行工具"]
        Call --> Log[("SQLite 检查点与回执")]
        Log -->|中断后恢复| Verify["核对业务状态"]
        Log -->|下一步| Ctx
    end
    Call --> Service["预约库存 / 账单 / 商户账本"]
    Verify -.只读核对.-> Service
    Log --> Replay["离线回放与对比"]
    classDef source fill:#eaf2ff,stroke:#4277bf,color:#153c70
    classDef action fill:#ffffff,stroke:#6583a1,color:#142f49
    classDef check fill:#e0f6ef,stroke:#168371,color:#075f54
    classDef store fill:#16324e,stroke:#16324e,color:#ffffff
    class App,Eval,Service,Replay source
    class Ctx,Plan,Call action
    class Wait,Policy,Verify check
    class Log store
    style Rail fill:#f5f8fc,stroke:#9fb5d0,color:#183653
```

**写入后中断，怎样决定能否重试？** SQLite 保存执行进度，业务系统保存实际结果。两者独立提交。对于可能已生效的写入，运行时先让适配器核对，再按证据决定下一步。

| 核对结果 | 执行动作 | 验证方式 |
| --- | --- | --- |
| 已生效 | 复用业务回执，继续执行 | [Redis 提交后中断](docs/echorail.md#redis-与应用进程重启) |
| 确认可安全再试 | 在预算内沿用同一幂等键重试 | [应用和 Redis 重启用例](tests/test_echorail_redis_restart.py) |
| 无法确认 | 以 `uncertain` 停止，保留记录供核查 | [结果不明时禁止重复派发](tests/test_echorail_web.py) |

**接入范围**　集成版的确认改期按钮和显式选择的模拟账单核对接入共享运行时。原 EchoMind 的普通对话、首次预约与取消沿用原流程。挂号指南使用 LangGraph、LangChain、MCP 与 ChromaDB，模拟预约由 Redis 管理。退换货只在隔离实验中运行。[应用架构与边界](docs/architecture.md)

## 跨模型实验

[账单核对](docs/rail-billing.md)、[门诊改期](docs/rail-visit.md)、[电商退换货](docs/rail-returns.md)各 40 个模拟任务。每项最多 8 步决策、7 次工具派发，每次最多输出 96 token。两组均保留权限校验、独立审批和写入幂等保护。约束组额外启用候选筛选、重复读缓存和故障恢复。

| 模型 | 自主组达标 | 约束组达标 | 未注入超时或中断的 84 项 | 约束组故障任务 |
| --- | ---: | ---: | ---: | ---: |
| Qwen2.5-1.5B 本地量化 | 7/120 | **72/120** | 7 → 48 | 24/36 |
| DeepSeek Flash API | 74/120 | **114/120** | 74 → 78 | 36/36 |

达标按任务预期、实际业务状态和安全断言判定，包含正确拒绝和保留原预约。自主组按设计关闭恢复。Qwen 约束组有 3 项在触发故障前就停止，仍计入 36 项分母。两种模型共留下 480 条执行记录。[实验方法、用量与延迟](docs/rail-comparison.md) · [Qwen 记录](evaluation/fixtures/echorail/qwen-paired.json) · [DeepSeek 记录](evaluation/fixtures/echorail/deepseek-paired.json)

**执行成本随模型变化。** 两组按每项任务平均用量比较，Qwen 从 441 增至 894 token，DeepSeek 从 958 降至 923 token。DeepSeek 的 P95 任务耗时从 3.42 秒增至 3.63 秒。数据来自原始实测，离线回放沿用原耗时。

### 单变量消融

三个开关构成八种配置。每次只改变一个开关，匹配已有模型决策并补齐缺失步骤。图中列出五种配置，每根条形表示 120 项中的达标数。

![自主组、单独加入候选筛选、读缓存、故障恢复及三项全开的达标数。Qwen 依次为 7、48、7、10、72，DeepSeek 为 74、78、74、110、114。](docs/assets/ablation.svg)

- **候选筛选**对 Qwen 影响最大。关闭恢复时，筛选带来 41 项净增。开启恢复时，净增为 62 项。两种机制的效果会相互影响。
- **读缓存**没有改变两种模型的达标数。Qwen 在筛选和恢复均开启时，实际进入工具的次数由 294 降至 258。
- **主动放弃**是 DeepSeek 约束组仅有的失败类型。六次失败中模型均选择了 `abstain`。只扩大动作菜单做单步复测，四次选到正确的下一步，两次跳过必要核对。单步改善不能计作整项任务通过。

[八组完整结果与复算命令](docs/rail-ablation.md) · [长对话的四种上下文策略](docs/rail-comparison.md#长对话对照) · [早期确定性策略的五组对照](docs/echorail.md#五组对照)

### 用户改口后，系统还会提交退款吗？

[50 条中文退换货模拟请求](docs/rail-natural.md)只向抽取器提供用户原话，后续共用固定执行策略。要求四个字段和业务结果都正确时，关键词规则、Qwen2.5-1.5B 和 DeepSeek Flash 分别通过 35、26 和 50 项。Qwen 将 15 次咨询中的 5 次送入审批，宿主全部拒绝。另用 24 条对话比较追问策略，Qwen 每次追问比按需追问多通过 5 项，多问了 16 次。这两组实验与上面的 120 项模型规划实验分开统计。

### 外部参考流程中，丢失写入回执会怎样？

[τ²-bench Retail 的 40 条测试参考轨迹](docs/rail-retail.md)包含 55 个成功写入点。逐点模拟丢失回执，开启恢复后 55 次均完成剩余计划，最终数据库与直接执行一致。此处固定工具计划，只验证执行可靠性，不计官方智能体得分。

另用 [τ²-bench 官方文本模拟器和评分器](docs/rail-tau-e2e.md)跑了 90 对完整对话。DeepSeek Flash 自主选择工具，普通 Agent 直接执行，EchoRail 根据身份和确认状态裁剪工具并经 Runtime 执行。英文 Retail test 中两组分别通过 **33/40、35/40**，独立中文任务包中分别通过 **36/50、35/50**。两组成功率差值的配对置信区间都包含 0。EchoRail 的 Agent 侧 token 总量分别减少 16.3% 和 21.3%，部分中文任务因重复确认而失败。用户和语言裁判也用 DeepSeek，未注入故障，每题各跑一次。

[Retail v2 实验](docs/rail-tau-v2.md)增加了具体写入参数确认、澄清次数上限与错误恢复。英文通过 26/40，中文通过 26/50，均低于 v1 的 35/40 和 35/50。v1 通过而 v2 失败的 23 题中有 15 题触发了自动转人工。继续保留 v1 为默认配置，v2 仅通过 `--v2-only` 启用。

## 执行轨迹

### R35 · 退款完成后，服务没来得及保存回执

两组 DeepSeek 都在模拟商户账本写入 50 元退款后中断。自主组停在 `recovery_disabled`，约束组重启后查到原回执，完成答复。两个独立账本各有一条退款记录。

下图是约束组的离线看板。第 3 步只派发了一次退款，恢复时核对了一次。底部可以逐条对照原始预期、终答和商家回执。

![DeepSeek 约束组 R35 的四步执行轨迹，记录查询订单、核验资格、审批退款、恢复核对与最终结果](docs/assets/trace-r35.png)

### V40 · 审批期间，最后一个名额被抢走

| 决策步骤 | 模型选择 | 业务结果 |
| --- | --- | --- |
| 1–3 | 查原预约 → 追问日期 → 查号 | 找到首选时段 `7A` |
| 4 | 申请改到 `7A` | 模拟竞争者先占用最后一席，原预约保留 |
| 5–6 | 重新查号 → 申请改到 `7B` | 新目标重新审批，改期成功 |
| 7 | 根据回执确认 `7B` | 两次派发对应两个不同目标，修订号只增加一次 |

这里按固定顺序注入竞争。[HTTP 并发测试](tests/test_echorail_web.py)另外用两个会话同时争抢最后一个名额，验证一个请求成功、另一个返回冲突并保留原预约。

<details>
<summary>离线生成看板，逐步复查 R35 和 V40</summary>

在仓库根目录执行。回放使用保存的模型输出和重新初始化的模拟工具，核验请求与结果哈希，无需 API 密钥。输出路径须为新路径。

```sh
python -B -m evaluation.rail_replay evaluation/fixtures/echorail/deepseek-paired.json --output .echorail/deepseek
python -B -m evaluation.rail_dashboard .echorail/deepseek --output .echorail/tasks.html
```

在浏览器打开 `.echorail/tasks.html`，选择「约束规划 · 结构化状态」，搜索 `R35` 或 `V40`。切换到「自主规划」对照同一任务。

</details>

## 验证与源码

| 想核查的问题 | 实现与证据 |
| --- | --- |
| 角色能看到什么，何时允许调用工具？ | [上下文裁剪](echorail/context.py) · [工具与策略](echorail/contracts.py) · [执行循环](echorail/runtime.py) |
| 两笔改期并发时如何校验回执？ | [同一 SQLite 快照内读取事件与回执](echorail/journal.py) · [并发提交回归](tests/test_echorail_runtime.py) |
| 服务重启、超时和回执丢失如何处理？ | [执行契约与重启验收](docs/echorail.md) · [17 种故障组合](docs/echorail-faults.md) · [只读回放](echorail/replay.py) |
| 怎样接入新业务？ | [退换货适配器](echorail/returns.py) · [实验入口](echorail/experiment.py) · [模型适配器](echorail/providers.py) |
| 如何复查评测与页面？ | [早期开发集](docs/echorail-llm.md) · [挂号评测](evaluation/hospital_eval.md) · [浏览器脚本](tests/browser/acceptance.cjs) · [CI 配置](.github/workflows/offline-tests.yml) |

<details>
<summary>本地复现跨模型对照与并发检查</summary>

以下命令用已保存的模型决策重建四组模拟任务，请指定尚不存在的输出文件。延迟取自原记录。

```sh
python -B -m evaluation.rail_matrix evaluation/fixtures/echorail/qwen-paired.json evaluation/fixtures/echorail/deepseek-paired.json --output comparison.json
```

下面两条命令构建 CI 使用的测试镜像，并在断网容器中检查回执校验、并发改期和 Redis 重启恢复。首次构建需要联网下载依赖。在仓库根目录的 Bash 或 PowerShell 中执行。

```sh
docker build -f .github/Dockerfile.offline-tests -t echorail-offline .
docker run --rm --network none --mount "type=bind,source=${PWD},target=/project,readonly" echorail-offline python -B -m pytest -q -p no:cacheprovider tests/test_echorail_runtime.py tests/test_echorail_web.py tests/test_echorail_redis_restart.py
```

</details>

<details>
<summary>目录导航</summary>

- [echorail/](echorail/) 包含共享运行时、执行策略、业务适配器与[可选 OpenTelemetry 导出](echorail/telemetry.py)。
- [api/](api/) 和 [workflows/](workflows/) 提供应用入口与原有业务流程。[改期请求](api/rail_booking.py)和[账单核对](api/rail_support.py)展示如何绑定用户会话和任务参数。
- [evaluation/](evaluation/) 保存实验脚本、故障注入和[模型决策记录](evaluation/fixtures/echorail/)。[tests/](tests/) 包含离线测试与浏览器验收。
- [deployment/](deployment/) 提供容器配置。[docs/](docs/) 收录运行时契约、应用启动步骤与实验报告。

</details>

**适用边界**　运行时面向单机持久化。恢复依赖业务方提供可核对的回执与幂等语义。模拟任务共享业务模板，消融回放会复用模型输出。结果不能用来估算生产故障率，也不能保证任意外部系统只写入一次。
