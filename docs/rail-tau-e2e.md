# τ²-bench Retail 双语端到端对照

**在同一模型上加执行约束，能否提高真实多轮任务的完成率，代价有多大？** 本次观察到 Agent 侧的 token 用量下降，成功率没有稳定优势。英文和中文的任务集合不同，不能用两行分数直接比较语言能力。

| 官方任务集 | 普通 Agent | EchoRail | EchoRail 独赢 / 独负 / 同分 | 成功率差值及配对 95% 区间 | 双侧精确 McNemar p |
|---|---:|---:|---:|---:|---:|
| 英文 Retail test | 33/40 (82.5%) | 35/40 (87.5%) | 4 / 2 / 34 | +5.0 个百分点 [−7.5, +17.5] | 0.6875 |
| 中文 Retail 官方语言包 | 36/50 (72.0%) | 35/50 (70.0%) | 7 / 8 / 35 | −2.0 个百分点 [−16.0, +14.0] | 1.0000 |

每个任务、每组各 1 次。按任务 ID 配对，分语言有放回抽样 10,000 次，取差值的百分位区间，随机种子 42。它只反映当前轨迹在题目间的波动，没有覆盖模型多次采样的变化。普通组和 EchoRail 组共享场景与人设，用户会根据各自收到的答复继续互动，后续输入可能不同。

## 为什么补这两组实验

- [自编的中文退换货任务](rail-natural.md)适合回归测试，但措辞可能贴合开发者设计的规则，且原实验只考察字段抽取。新增上游发布的 50 个中文区域化场景，采用官方语言包的身份、地址、用户指令及会话规则。100 条轨迹中，每条都有用户和助手输出汉字。场景仍由基准设计，用户仍由模型模拟，无法证明真实客服环境中的通过率。
- [固定参考计划的回执恢复测试](rail-retail.md)已经知道要调用哪些工具，无法考察主动追问、选错工具、改主意或提前结束。这里从官方初始状态出发，由模型逐轮决策，参考动作只供上游评分器复验。没有注入超时或中断，分数也不衡量故障恢复能力。

## 对照设计

使用 [Sierra Research τ²-bench 固定版本](https://github.com/sierra-research/tau2-bench/tree/c93a1616fa14a7a9fb1a4ff61bb426ba116b4199) 的文本模式。英文指定 `test`，中文使用官方 `zh` 发布集（`voice-v2-frozen50-name-order-v3`，区域化文本模式），中文没有另一个 test 切分。两组通过相同的 `pin_language_artifacts → select_run_tasks → build_orchestrator → run_simulation` 构造并运行官方 LLMAgent、UserSimulator、Retail 工具、数据库与评分器。

- 普通组使用原始工具集。EchoRail 组在同一 LLMAgent 上接入[执行适配器](../evaluation/rail_tau_gateway.py)。身份查找成功前仅开放查询身份、计算和转接。查到身份后限制用户 ID，按最近一轮明确确认的词法信号开放写工具。模型提出越权动作时返回澄清请求。获准调用经过 Runtime 参数绑定、写审批和回执记录，真实执行仍由上游环境完成。每个工具调用使用独立的 Runtime 任务，日志存在对话级临时 SQLite，未启用跨调用去重或崩溃恢复实验。
- 两组保留相同的上游角色提示和业务政策。用户、Agent 和自然语言断言裁判均请求 `deepseek-flash`，温度 0，关闭思考，用户与 Agent 每次至多 512 个输出 token，裁判 1,536 个。每条会话至多 60 步，框架 seed 42，API 没有可复现的采样保证。组间交替启动顺序。工具列表长度和拒绝后的反馈会改变模型上下文，不能把差异单独归因于 Runtime。
- [上游评分器](https://github.com/sierra-research/tau2-bench/blob/c93a1616fa14a7a9fb1a4ff61bb426ba116b4199/src/tau2/evaluator/evaluator.py)按任务的 `reward_basis` 比较数据库，按需核对自然语言断言。保留上游断言提示与评分逻辑，将默认语言裁判换为 DeepSeek。模型与裁判同源，存在共同偏差。这是基于官方框架的自定义模型实验，不能当作默认配置的排行榜结果。
- 原始 180 条会话有 1 次 HTTP 读取超时，中文第 16 题普通组重用前 9 个响应后继续完成。英文第 55 题 EchoRail 达到 60 步上限按 0 分计。中文第 36 题 EchoRail 有 1 个模型输出触及长度上限，保留最终得分。没有删除失败题或按分数挑选轨迹。

## 资源和失败分析

| 集合与组别 | 数据库通过 | 工具调用 / 报错 | Agent 请求 | 每题 Agent 输入与输出 token 之和 | 含模拟用户与裁判的总 token |
|---|---:|---:|---:|---:|---:|
| 英文普通 | 33 | 304 / 8 | 440 | 76,395 | 3,461,515 |
| 英文 EchoRail | 36 | 307 / 6 | 484 | 63,948 | 3,035,054 |
| 中文普通 | 39 | 369 / 36 | 728 | 116,519 | 7,205,763 |
| 中文 EchoRail | 36 | 363 / 29 | 760 | 91,644 | 6,123,006 |

英文有 35/40 对、中文有 43/50 对的 Agent 侧用量下降，两组总量相比分别下降 16.3%、21.3%。请求次数反而增加，裁剪可见工具会缩短提示，尚未单独消融。总计收到 4,113 个 API 响应，其中 Agent 2,412、模拟用户 1,647、语言裁判 54。用量按响应中的 prompt 和 completion 统计，超时请求的未知消耗未计入。缓存计价有差异，不能直接推算账单节省比例。

- 英文第 5 题中用户中途改变需求。普通组执行换货后转人工，EchoRail 最终执行退货，后者数据库通过。
- 英文第 55 题中 EchoRail 有 19 次提议被拦截。模型反复生成不存在的工具名，固定澄清话术未能打破循环。中文第 40 题中，用户确认改用另一支付方式，词法规则把“改成”当作反悔，随后三次拦截，最终转人工。中文共 7 题触发两次及以上的额外澄清。
- 下一轮可在独立开发集分别测试按动作和参数记录确认、区分工具名错误和缺少授权、连续失败时升级人工。当前规则只能判断文字信号，无法保证每个写参数都获用户同意，订单归属也没有额外的完整校验。保留本次测试结果作为冻结对照。

## 复查

[逐题汇总](../evaluation/fixtures/echorail/tau2-e2e.jsonl)包含任务 ID、输入摘要、工具名序列、结束原因、评分分项、用量及轨迹摘要。没有发布原始对话、工具参数或密钥。运行下列命令只使用标准库，检查分母与配对并重算统计量。

```sh
python -B -m evaluation.rail_tau_report
```

重跑官方模拟需独立 Python 3.12 环境。以下示例使用 POSIX shell，若在 Windows 下使用 PowerShell，请用 `$env:TAU2_DATA_DIR` 设置相同的目录。上游源码及数据按 [上游许可证](../evaluation/fixtures/echorail/LICENSE-tau2)使用。启动前核验上游 Python 文件、Retail 数据与语言包的摘要。

```sh
git clone --filter=blob:none https://github.com/sierra-research/tau2-bench.git ../tau2
git -C ../tau2 checkout --detach c93a1616fa14a7a9fb1a4ff61bb426ba116b4199
python -m pip install -e ../tau2 'litellm==1.82.6'
export TAU2_DATA_DIR="$(cd ../tau2/data && pwd)"
```

默认仅离线回放，需本地私有响应缓存。首次采集需显式添加 `--allow-paid`，由环境变量 `DEEPSEEK_API_KEY` 或 `ECHOMIND_HOSPITAL_DEEPSEEK_SECRET_PATH` 提供凭据，会产生 API 费用。请把缓存保留在忽略目录。每次新实验使用独立目录，已完成的结果会被跳过，部分响应仅当请求摘要与角色一致才会复用。

```sh
python -B -m evaluation.rail_tau_e2e --work .echorail/tau2-01 --limit 50 --workers 12 --allow-paid
python -B -m evaluation.rail_tau_e2e --work .echorail/tau2-01 --limit 50 --workers 8
python -B -m evaluation.rail_tau_report --work .echorail/tau2-01 --export .echorail/tau2-01/rows.jsonl
```

离线重放重新运行官方模拟器、工具及评分逻辑，逐次比对请求摘要，复用本地响应并核对评分和调用序列。公开逐题汇总只支持复算统计，不能替代完整响应缓存。
