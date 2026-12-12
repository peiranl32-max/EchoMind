# 总编排迁入 LangGraph

`AgentOrchestrator.run` / `run_parallel` 支持真正的 StateGraph 控制流。现有意图识别、主辅路由规则、Agent、工具、共享事实、政策依据边界、Composer 与最终输出协议继续复用。

```text
run → recognize（已有意图则跳过） → clarify → 记录 → END
                                 └→ route → Send(主/辅 actor 子图)
actor: select → invoke → 必要时 fallback General → finish
所有 actor 完成 → 按原派发顺序汇合 → Composer/结果装配 → 最终边界与记录 → END
```

专业角色失败回退是图中的显式节点；图路径不调用原生 run、run_parallel 或 _execute。actor 子图整体作为一个分支完成，避免一个分支还在回退时父图提前合成。汇合使用候选索引，不依赖完成先后；Composer 最多调用一次，部分分支异常时继续使用原有的安全合成路径。

## 启用与回退

在仓库根目录的独立环境安装可选依赖 `requirements/requirements-agent-runtime.txt`（LangGraph 1.2.22），然后在创建编排实例或启动服务前设置：

```powershell
$env:ECHOMIND_ORCHESTRATOR_BACKEND = 'langgraph'
# 若同时启用三个 Agent 内部的 LangChain 执行循环：
$env:ECHOMIND_GENERAL_EXECUTOR = 'langchain'
$env:ECHOMIND_BILLING_EXECUTOR = 'langchain'
$env:ECHOMIND_TECHNICAL_EXECUTOR = 'langchain'
python -m uvicorn api.main:app --host 127.0.0.1 --port 8000
```

启动命令会启动正常业务服务，不属于离线测试命令；本轮未执行。无需更换模型或凭据。旧镜像未必包含可选依赖，不能只改变量就声称运行中的服务已经迁移。缺依赖或非法值在构造时明确失败。回退设 `ECHOMIND_ORCHESTRATOR_BACKEND=native` 并重建实例。默认仍为 native，未改本地配置文件、默认镜像或运行中的服务。

这是总编排开关，与角色 executor 和原生模型接口 `ECHOMIND_AGENT_BACKEND` 独立；总编排为 langgraph 时，角色内部仍可 native。显式售后演示任务的已有 checkpointer/workflow 保持独立。

## 兼容性与边界

- `/chat`、OrchestratorResult、路由理由和工具轨迹的返回结构不变，结果装配/最终安全边界由新旧路径共用。每请求记录一次轨迹。
- 不改变路由与模型/工具调用预算，不额外调用路由模型，不新增业务动作、重试、续写或自动输出修复。SDK 自身重试设置保持原状。
- 专业响应截断、输出协议失败不回退 General；普通失败仍按原规则回退。单路未捕获异常仍抛出，多路分支异常仍按原合成语义处理。
- 保留原 latency_ms 口径：单路含意图识别，普通多路从路由后派发开始；本轮未统一该历史差异，也未宣称有性能提升。
- 每次请求独立创建并编译图，不配置持久化 store/checkpointer。短对话记忆继续由原 /chat 链路负责；这不是新增可恢复业务任务。编译开销尚未做基准测试。
- tracing_context(enabled=False) 与空 callbacks 禁止本次框架路径上传追踪。离线测试额外关闭容器网络。
- 规则解析仍有局限，例如“我不申请退款，只查询订单物流”在迁移前后均可能误触发 billing。未改冻结用例或已有规则以掩盖这一点，本轮仅保持行为。

## 离线验证

新增测试实际执行 StateGraph，并禁止图路径调用原生派发方法。覆盖新旧结果/调用序列对照、回退分支汇合、部分/全部异常、截断、协议错误、澄清、升级、监控降级、意图已识别跳过、并发隔离、依赖失败，以及真实 `/chat` 函数 + 假 SDK/存储的字段工具链。

原来两个直接注入 `_execute` 的原生单元测试显式固定 native；图路径对应行为由新增实际 Agent 边界测试覆盖。旧 `__new__` 路由夹具补齐后端初始化。没有跳过关键用例，也没有用假模型来宣称真实回答质量。

实际运行命令、三种配置的完整日志、新旧结果对照保存在工作区 `outputs/orchestration-graph`。未调用真实模型或实际数据库，未覆盖 baseline。
