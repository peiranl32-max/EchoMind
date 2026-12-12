# Billing 与 Technical 的 LangChain 执行循环

General、Billing、Technical 现在均可选择由真实 LangChain `create_agent`、ToolNode 和 StructuredTool 推进完整模型/工具循环。共用 `agents/langchain_runtime.py`，保留各角色的提示词、Skill、工具白名单、模型参数、共享字段和原生执行路径。

默认仍为 native；本轮不部署、不重启业务服务，不改变路由规则，不新增退款、真实订单查询或其他业务操作。

## 安装与开关

在独立测试环境安装既有可选运行时：

```powershell
python -m pip install -r requirements/requirements-agent-runtime.txt
$env:ECHOMIND_BILLING_EXECUTOR = 'langchain'
$env:ECHOMIND_TECHNICAL_EXECUTOR = 'langchain'
# 如需三类角色全部启用：
$env:ECHOMIND_GENERAL_EXECUTOR = 'langchain'
```

需在启动进程/构造实例之前设置。每个角色独立接受 native/langchain；未配置默认native，非法值和缺依赖明确失败。回退设置相应变量为native并重建实例即可。不会在模型异常后偷偷重跑原生循环。

`ECHOMIND_AGENT_BACKEND` 仍只控制原生循环中的模型接口层，不等于完整执行器开关。某角色executor=langchain时直接经过共用EchoMindChatModel；其他角色按各自开关执行。无需更换模型、基础URL或新增凭据变量。

requirements/requirements-agent-runtime.txt未改变；继续使用已验证的LangChain1.4.10、langchain-core1.7.7、LangGraph1.2.22、Pydantic2.12.5与Anthropic SDK0.40.0。默认Docker镜像安装路径未改，旧镜像不一定包含完整运行时，不能只改环境变量就认为服务已迁移。

## 执行链与职责

```text
原/chat → 原意图识别/主辅路由
  → BillingAgent / TechnicalAgent / GeneralAgent.handle
    → native：保留原BaseAgent循环
    → langchain：共用run_agent → create_agent.ainvoke
      → 主模型 → middleware终止/协议检查
      → ToolNode → 当前角色的StructuredTool → 原handler
      → 保留轨迹、证据、共享字段 → 后续主模型或结束
  → 原AgentResponse / 失败回退 / Composer
```

- Billing继续使用check_billing_fields、compare_amounts及共享RAG；不因迁移获得Technical排障工具。
- Technical继续使用lookup_error_code、build_diagnostic_plan及共享RAG；不因迁移获得账单工具。
- 模型提出的调用仍须通过程序白名单与原参数校验。角色profile、Skill和具体工具handler未修改。
- Billing和Technical的generation_details/tool_traces按实际角色标记，不再依赖General硬编码。
- 专业角色失败后仍由原编排器按原规则尝试General；General是否使用框架取决于其独立开关。没有把专业失败误标为原专业角色成功。
- General旧入口保留为兼容包装，原有调用方可继续使用；它转发共用运行时，不再复制循环。

## 保留的边界

3轮上限指各Agent主模型调用轮数，不是3个工具，也不是一次/chat的全部SDK请求。第三轮提出的工具仍执行，然后拒绝第四轮主模型。意图、RAG改写/重排、Composer等原调用仍独立。总编排现可另外启用 [LangGraph](README-orchestration-graph.md)。

输出截断即结束，不执行截断tool_calls、不续写。最终协议错误不自动修复。无新增模型/工具重试middleware，原SDK自己的重试配置不变。

工具按声明顺序执行，保留完整原记录与共享输入；每次Agent调用独立保存工具锁、证据和轨迹。真实检索原文和类型化业务观察继续按原边界处理，用户或助手文本不会变成已核验业务事实。

Billing四轮字段恢复仍通过真实/chat测试：第三、第四轮保留EM4001、99元、支付宝，工具仅缺date。购买/支付日期类型与事实来源不因框架改变，已提供也不代表真实订单核验或退款批准。

框架路径沿用General已有的失败关闭策略：非对象工具input、缺失/不合法ID、同批重复ID等无效信封在执行前终止，不归一化为空参数；不同轮次重复ID兼容原生。请求开始时固定提示/工具快照，重载在下一次调用生效。

自动LangSmith追踪关闭。图为请求级临时执行图，不保存到业务存储，也不新增人工审批/中断能力。独立LangGraph售后任务及聊天任务分支保持原样。

## 测试与证据

新测试使用实际create_agent/ToolNode/StructuredTool，假SDK与假Redis，不调用模型或业务数据库：

- 禁止原生循环运行，验证两个角色的真实框架工具节点执行。
- 原生/框架实际SDK请求对照：角色契约、Skill、字段视图、原工具schema、多个工具结果和RAG原文一致。
- 参数错误、跨角色工具拒绝、截断、无效协议、异常与三轮主模型预算。
- M01四轮真实/chat函数、X01主Technical辅Billing并行协作及两类专业失败回退General。
- 各角色开关独立、依赖缺失及非法配置。

全部既有测试继续运行。三个旧测试仅调整配置或夹具注入边界以适应可选执行器，原预期和断言保留：

1. 原General-only开关测试现在验证其他角色默认native，而不是断言它们永远没有执行器属性。
2. 原模型接口对照测试明确选择原生循环，避免把模型接口开关与完整执行器开关混为一谈。
3. 历史协议测试将同一份保存的证据目录注入实际选中的native或框架边界，不改变历史文本、来源或预期。

这些验证证明数据流转和程序行为，不证明真实模型质量、政策遵循或性能改善。现有原生对照继续保留；下一阶段的总路由图迁移不在本轮范围内。

后续 MCP 协议接入将基础 Pydantic 升级为 2.12.5，以满足官方 MCP SDK 1.30.0 的最低版本要求。内部工具导入路径统一改为 `echomind_tools`，避免与 SDK 的 `mcp` 包冲突。[离线兼容结果](README-mcp.md#离线验证及限制)
