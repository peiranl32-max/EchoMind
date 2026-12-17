# 跟着 R35 读懂退款恢复

[返回首页](../README.md) · [打开离线示例](examples/rail_refund.py) · [查看消融实验](rail-ablation.md)

用户说「把 DEMO2001 瑕疵品全额退款。」商户把 50 元退款写进了账本，运行时在保存回执前中断。重启后，客服该告诉用户退款成功、再发一次退款请求，还是先查账？

读完这一条轨迹，你应该能指出**哪条记录证明退款已入账，哪条记录只说明任务准备派发退款**，以及查询失败时程序停在哪里。

## 1. 先看两个数据库

在仓库根目录运行以下命令。示例使用固定决策、本地模拟商户和 Python 标准库，无需调用模型。第一次运行请使用新的输出目录，后续可直接执行 `replay` 查看同一份记录。

```sh
python -B -m docs.examples.rail_refund --output .echorail/r35-lab
python -B -m echorail replay .echorail/r35-lab/on/tasks.sqlite3 R35
```

在[示例的中断处](examples/rail_refund.py#L52)下断点，单步执行到 `last` 赋值后，比较两个值。

| 此时查看什么 | 数据来源 | 你能断定什么 |
| --- | --- | --- |
| `before` | 商户的 `remedies.sqlite3` | 账本已有一笔退款，包含操作键和回执。 |
| `last` | 运行时的 `tasks.sqlite3` | 最后一条事件是第 16 条 `tool_started`。仅凭它，无法判断外部写入是否成功。 |

示例为了验证结果，能直接读到两边的状态。运行时只能通过工具提供的核对接口获取商户的证据。把断点移到 [`reopened.resume(task)`](examples/rail_refund.py#L57)，先预测下一次调用会进入 `apply` 还是 `reconcile`。

## 2. 顺着 22 条事件读代码

下表对应 `on` 组的完整回放。示例的终端摘要只列出带有 `tool=refund` 的事件。

| 事件序号 | 发生了什么 | 在源码里找什么 |
| --- | --- | --- |
| 1–11 | 创建任务，查询订单和售后资格 | [R35 的输入](../echorail/returns.py#L402)与[固定决策函数](../echorail/returns.py#L251)。这里的 `model_started` 也用于本地规则决策。 |
| 12–15 | 提出退款，等待审批，宿主同意 | [构造操作键](../echorail/runtime.py#L225)、[核对退款条款](../echorail/returns.py#L260)、[检查审批键](../echorail/runtime.py#L82)。试想金额变动后原审批还能否沿用。 |
| 16 | 保存 `tool_started`，商户提交退款，示例抛出异常 | 按顺序看[保存待办状态](../echorail/runtime.py#L297)、[账本提交](../echorail/returns.py#L83)、[中断钩子](../echorail/runtime.py#L307)。此时还没执行下一行的回执保存。 |
| 17–19 | `resumed → checking → reconciled` | [主循环](../echorail/runtime.py#L146)先处理 `pending`，[`inflight` 分支](../echorail/runtime.py#L287)转入[恢复逻辑](../echorail/runtime.py#L259)，[商户核对](../echorail/returns.py#L61)返回原回执。 |
| 20–22 | 再做一次决策，生成答复，任务完成 | 看第 22 条 `stopped` 的 `status`。这里是 `completed`，没有第二次退款派发。 |

**为什么有 3 次工具调用，却只有 1 次退款派发？** 前两次是查订单和查资格。退款占第三次。恢复时查询回执单独记入 `checks`。整个任务用了 4 次决策，最后一次决定如何结束。

[`Journal.save`](../echorail/journal.py#L90)在同一事务里保存运行时状态和事件。商户账本有自己的事务，两次提交之间仍可能中断。示例通过异常模拟这个间隙，再重建运行时和适配器。[进程重启测试](../tests/test_echorail_restart.py)单独覆盖进程边界。

## 3. 改一个条件，预测结果

将回放命令路径中的 `on` 换成 `off` 或 `unavailable`，对照最后两个事件。[`replay`](../echorail/replay.py)只读取、校验并展示历史，执行恢复的是 [`resume`](../echorail/runtime.py#L82)。

| 组别 | 恢复时能拿到的证据 | 最终状态 | 账本退款笔数 |
| --- | --- | --- | ---: |
| `off` | 恢复关闭，未查询 | `failed / recovery_disabled` | 1 |
| `on` | 查到与已批条款一致的回执 | `completed` | 1 |
| `unavailable` | 查询接口抛出异常 | `uncertain / unverified_write` | 1 |

**再推演第四种情况。** 如果账本确实没有这一笔，适配器能否返回 `None`？先读 [`ReturnLedger._existing`](../echorail/returns.py#L61) 和 [`recover`](../echorail/runtime.py#L259)，再展开答案。

<details>
<summary>核对自己的判断</summary>

这里的 `None` 表示适配器允许按原键安全重试。运行时仍要检查重试次数、工具预算和时限。如果查询超时、账本身份改变或回执内容不符，适配器应报告异常，让任务以 `uncertain` 停止。接入存在读延迟的外部系统时，不能把一次空查询直接当作安全重试的依据。

操作键绑定应用配置、任务、角色、工具和参数。更改退款金额会改变键，旧审批无法复用。换一个任务也会改变键，因此跨任务的冲突还要靠商户账本按用户和订单做唯一性约束。用[退款与换货竞争测试](../tests/test_rail_returns.py#L126)验证同一订单能否同时执行两项操作。

</details>

## 4. 用测试验证理解

已安装 pytest 的环境可运行以下命令。第一项同时覆盖退款和换货，三项选择器共执行四个用例。

```sh
python -B -m pytest -q -p no:cacheprovider tests/test_rail_returns.py::test_lost_receipt_and_recreated_adapter_only_reconcile tests/test_rail_returns.py::test_bad_receipt_blocks_redispatch tests/test_echorail_runtime.py::test_write_timeout_without_reconciliation_never_retries
```

- [回执丢失](../tests/test_rail_returns.py#L78)后，找出证明只核对、没有再次派发的断言。
- [回执被改动](../tests/test_rail_returns.py#L106)后，指出哪一步发现了不一致。
- [工具缺少核对接口](../tests/test_echorail_runtime.py#L201)时，解释为什么即使有重试预算也要停下。

## 5. 从一笔退款读到 120 题消融

打开[实验驱动](../echorail/experiment.py#L82)，找出包装工具的 `instrument`、模拟回执丢失的 `cut` 和重建运行时的 `host`。再看[消融入口](../evaluation/rail_ablation.py#L70)，对照[八组结果](rail-ablation.md)回答两个问题。

1. **哪一组能单独检验恢复？** 比较 `000 → 001`。DeepSeek 从 74/120 到 110/120，新增的 36 项对应预设的超时或中断。R35 属于其中的写入丢回执，另外还有读取故障。
2. **剩下的增益从哪来？** 比较 `001 → 101 → 111`。候选筛选让 9 项改善、5 项退步，净增 4 项。读缓存没有再提高这组达标数。换成 Qwen 后，能走到故障点的任务数也会随筛选变化。

想看历史模型如何决定下一步，可用仓库中的 DeepSeek 记录生成本地看板，筛选 R35，再与固定决策示例对照。以下命令不请求模型，输出请使用新路径。

```sh
python -B -m evaluation.rail_replay evaluation/fixtures/echorail/deepseek-paired.json --output .echorail/deepseek
python -B -m evaluation.rail_dashboard .echorail/deepseek --output .echorail/tasks.html
```

打开 `.echorail/tasks.html`，搜索 `R35`，在右上角切换「自主规划」和「约束规划」。两边的前三个动作都是 `order → eligibility → refund`。前者停在 `recovery_disabled`，后者多了一步 `done`。看板里的两组同时改了三个开关，若要归因到恢复，仍要看上面只改变一个开关的对照。

最后试着不用看代码解释一个现象。在 [τ² Retail 固定计划实验](rail-retail.md)中，关闭恢复后 55 个中断流程全部停下，其中 36 次数据库却已达到目标。请分别从「商户已经提交了什么」和「运行时还缺什么证据」回答，再用 R35 的第 16、19 条事件验证。
