# GeneralAgent 完整执行循环迁移

本轮为 GeneralAgent 新增实际 LangChain `create_agent` 执行路径。LangChain 的模型节点、ToolNode、StructuredTool 和图路由负责循环推进，EchoMind middleware 保留权限、输入来源、预算、协议和终止检查。不是再包一层 SDK，也没有把原生循环藏在框架节点中重复执行。

本文保留 General 迁移的详细说明。Billing 与 Technical 现已接入[共用执行循环](README-role-runtime.md)。

## 开关和范围

默认仍是原生执行器。仅在独立测试环境安装和启用：

```powershell
python -m pip install -r requirements/requirements-agent-runtime.txt
$env:ECHOMIND_GENERAL_EXECUTOR = 'langchain'
```

必须在构造 Agent / 启动进程之前设置。`native` 回退原生循环；非法值和缺失依赖明确报错。没有调用失败后偷偷重跑原生循环的逻辑。设置回 native 后需重新构造实例或重启隔离进程。

两层配置相互独立：

| 配置 | 作用 |
| --- | --- |
| ECHOMIND_AGENT_BACKEND=native/langchain | 既有原生循环中的模型接口；可作用于普通专业角色 |
| ECHOMIND_GENERAL_EXECUTOR=native/langchain | GeneralAgent的完整执行循环 |

General executor=langchain 时固定经过 EchoMindChatModel，复用注入的原 SDK、模型名与配置；不需要同时开启模型接口开关。Billing、Technical可独立选择共用框架执行器；Escalation、路由和Composer仍按原实现；专业角色失败后回退General时，可以使用该执行器。

原 LangGraph 模拟售后任务和 `/chat` 的显式任务分支不依赖这个开关。新文件不读取 .env、不构造第二个带密钥的客户端；现有凭据加载方式未改。

## 新调用链

```text
/chat → 原意图/路由 → GeneralAgent.handle
  → run_general → create_agent.ainvoke
    → before_model：三轮主模型预算、工具后共享输入
    → model：原SDK客户端（一次handler调用）
    → after_model：截断或最终协议结果直接END
    → ToolNode：受限StructuredTool执行
       → middleware：白名单/参数校验、轨迹、真实检索证据和类型化工具观察
    → 后续model或END
  → 原AgentResponse、统计和Composer
```

- 初始消息提取为共用纯函数，内容与原生路径一致。角色契约、匹配的Skill、共享字段视图和政策边界继续进入模型。
- 原始工具schema保持一致；工具ID、结果顺序和共享回答输入按原生分组回传。框架默认可并发调度工具，这里按单次请求加锁，维持原来的声明顺序。
- 每次调用独立构造状态、图和工具快照，不把用户请求、事实或轨迹保存在共享Agent成员中。下一次调用重新读取当前Skill和工具配置。
- typed BusinessObservation才可成为核验来源，普通字典或模型自称核验不能升级为业务证据。原证据判定与最终来源引用渲染继续复用。
- 最多3轮General主模型调用，第三轮工具仍按原实现执行，随后停止，不发第四次主模型请求。不是最多3个工具，也不是整条/chat所有SDK调用的总上限；意图、RAG改写/重排、Composer等未迁移。
- max_tokens时，即便响应里有完整形状的tool_calls也直接END，不执行截断工具、不续写、不切换模型。最终JSON无效直接返回原协议失败结果，不自动修复。
- 不添加模型/工具重试middleware，不添加模型选择器、压缩或额外LLM。原注入SDK自身的重试配置仍生效，不能称为全系统零重试。
- 自动LangSmith追踪在执行路径关闭；没有启用外部观测上传。

## 兼容性差异

- General框架路径的generation_details增加executor=langchain、backend=langchain；公开返回继续过滤raw_response_text。其他API字段保持兼容。
- 框架路径使用请求开始时的提示和工具快照，运行中的Skill重载应用于下一次调用。原生循环保留原实现。
- 非对象工具input、缺失/不合法调用ID、同一批重复ID等不完整工具信封会在执行前失败关闭；不把它们默认为空参数。跨不同模型轮次重复ID保留原生兼容行为。
- 原生执行器仍保留用于对照。Billing与Technical的可选循环迁移另见角色说明；总路由、RAG、持久化记忆或业务任务图未迁移。
- optional requirements固定LangChain 1.4.10、langchain-core 1.7.7（继承既有文件）和LangGraph 1.2.22，继续兼容当前Pydantic 2.12.5与Anthropic SDK 0.40.0。基础requirements的Pydantic版本已随MCP接入更新，默认Docker安装路径未改；旧镜像不会自动包含完整Agent运行时。

## 离线验证

```powershell
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD = '1'
$env:ECHOMIND_GENERAL_EXECUTOR = 'native'
python -B -m pytest -p no:cacheprovider -q tests
$env:ECHOMIND_GENERAL_EXECUTOR = 'langchain'
python -B -m pytest -p no:cacheprovider -q tests
```

新测试使用实际create_agent、ToolNode和StructuredTool，拦截原生循环确认没有绕回旧实现。模型SDK和业务存储使用假客户端；关键测试不会因缺失依赖被跳过。

验证实际SDK请求载荷、Skill和原文RAG证据一致性；检查白名单、参数错误、工具异常、截断、协议失败、主模型轮数、工具顺序、业务观察来源、同Agent并发隔离、下一请求重载、自动追踪关闭，以及经过真实/chat的监控回退General路径。原生/框架对照会保存general-runtime-parity.json，内容是明确标注的假SDK数据，不是真实模型评测。

这些测试证明程序与接口行为，不能证明真实模型回答更好或一定遵守提示。未调用付费模型、未访问业务数据库、未改baseline。没有性能提升、供应商实测或生产部署结论。

后续 MCP 协议接入将基础 Pydantic 升级为 2.12.5，以满足官方 MCP SDK 1.30.0 的最低版本要求。内部工具导入路径统一改为 `echomind_tools`，避免与 SDK 的 `mcp` 包冲突。[离线兼容结果](README-mcp.md#离线验证及限制)
