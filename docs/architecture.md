# EchoRail 与 EchoMind 的执行边界

[共享运行时](../echorail/runtime.py)接收由宿主注册的角色、工具和策略。两个应用都走相同的决策、参数校验、权限、回执和恢复流程。工具的实际效果仍由业务系统判定。[状态机、策略与离线实验](echorail.md)

| 应用入口 | 使用 EchoRail 的部分 | 保留原有实现的部分 |
| --- | --- | --- |
| [门诊预约](../api/rail_booking.py) | 集成版的确认改期请求、参数绑定、丢失回执后核对 | 查号、首次确认、取消、指南回答、Redis 事务 |
| [客服账单](../api/rail_support.py) | 本机显式选择的模拟账单核对、字段角色向查询角色交接 | 普通 `/chat`、原 LangGraph 售后流程、知识库 |

## 原挂号版技术实现

| 主题 | 实现与入口 |
| --- | --- |
| 多 Agent 运行时 | LangGraph 负责分派与并行编排，LangChain 负责角色执行和模型适配，同轮号源与指南任务可合成。 [角色执行](README-role-runtime.md) · [图编排](README-orchestration-graph.md) · [LangChain 后端](README-langchain.md) |
| 知识库与引用 | 标准 MCP stdio 提供只读知识检索，ChromaDB 索引示例指南和版本化运营资料，引用校验后才能展示。 [MCP 接入](README-mcp.md) · [挂号检索实现](../workflows/hospital_navigation.py) |
| 动态 Skills | 挂号 Skills 支持热加载，执行记录可查看本轮命中的 Skill。 [Skills 说明](../skills/README.md) · [挂号 Skills](../skills/hospital/) |
| 监控与排障 | 支持角色降级、调用用量、Prometheus、可选 Webhook，以及持久化路由决策与离线回放。 [监控和回放](#实现细节) |
| 历史与画像 | Redis 保存获授权的行政摘要，ChromaDB 支持相关历史召回。可通过访问码迁移记忆，后续 Agent 按需使用已校验画像。后台画像默认关闭。 [记忆配置](#实现细节) |
| 模型与数据源 | 可选启用 DeepSeek 或公开排班适配器，默认演示使用确定性本地接口和模拟号源。 [DeepSeek](README-hospital-demo.md#deepseek-指南答复) · [公开排班](README-hospital-demo.md#可选启用公开排班) |
| 评测与 Judge | 固定集与留出集按业务断言验收，Judge 可对符合条件的已保存回答单独评分。 [评测、引用预检与 Judge](../evaluation/hospital_eval.md) · [历史真实模型验收](../evaluation/hospital_parity_validation.md) |

## 实现细节

- 集成版直接启用 LangGraph 调度和 LangChain 工具执行，沿用 EchoMind 的角色执行器和结构化引用校验。同轮查号和指南请求可并行分派，由 Composer 合成。启用 DeepSeek 时，模型请求也经 LangChain 适配器发送。
- 标准 MCP stdio 子进程只读检索 ChromaDB 中的示例指南和已发布的模拟运营文档。内置指南使用固定主题与重排，扩展文档使用本地检索和版本化来源校验。预约编号、用户原话和就诊资料留在应用内。
- Booking Skills 存放在 [skills/hospital/](../skills/hospital/)。修改后可调用 `POST /skills/reload` 热加载，`GET /skills` 查看已加载名称。每轮执行记录显示命中的 Skills。
- Redis 按随机会话 ID 存放预约条件，并沿用 EchoMind 的工作记忆格式记录近期办理轮次。模型任务收到的是办理记录和当前条件。工作记忆记录由服务生成，用户自由输入不会写入工作记忆。
- 页面可主动保存常用院区和科室，再用「按常用条件查号，日期是明天」调用。可用「上次查口腔科是什么时候？」回查同一会话中匹配的行政记录。摘要支持本地语义排序，最多保存 32 条，最后一次写入后保留 30 天。页面可清除摘要、常用条件与近期记录。
- Redis 事务一起提交预约状态与余量。确认时再次检查号源，重复确认和取消不会重复扣减或释放。聊天只修改查询条件，确认、改期及取消通过对应按钮执行。改期请求包含原时段与预约修订号，防止旧页面覆盖已更新的预约。
- 跨会话记忆需在浏览器中主动开启。开启后才将模拟查号条件写到该浏览器的匿名记忆，跨会话可查看记录和常用条件统计。统计不自动替用户选院区或科室。可随时清除并关闭，预约状态和本会话历史各自保留。
- 跨设备可另建演示记忆账号。在第二个浏览器连接同一服务，提交访问码即可召回模拟查号和办理摘要。访问码仅存在请求头与当前浏览器，服务端存其散列。清除后旧访问码失效，预约状态继续按原会话隔离。Compose 默认只绑定本机，独立浏览器可用于演示设备隔离。
- 历史语义召回用 ChromaDB 对 Redis 已授权的模拟行政摘要排序。例如先查口腔科和全科，再在新会话问「我上回找过牙科，当时是哪天？」。明确的行政对话会记录咨询主题和可识别的模拟条件，ChromaDB 只索引通用行政模板。后续 Agent 可使用相关摘要和经校验的画像理解对话。搜索、号源与确认单继续以当前条件和预约服务为准。
- 开启跨会话记忆后可主动点击「更新预约偏好画像」。DeepSeek 只接收重复出现的模拟条件和计数，生成结果须与记录一致。本地模式展示统计。部署方可以在 DeepSeek 模式设置 `ECHOMIND_HOSPITAL_BACKGROUND_PROFILE_ENABLED=true`，让已授权的行政记录触发后台更新。默认关闭，后台模型用量在 `/monitor` 的 `background_profile_model_calls` 单列。固定集或其他有硬预算的测试保持关闭。
- `/monitor` 汇总角色、模型用量、降级、截断，以及会话请求的状态码和完整耗时。DeepSeek 连续 3 次失败会转入本地指南 30 秒。单个角色样本持续失败或变慢时，可单独切到本地，其他角色和预约事务继续处理。`/metrics` 导出 Prometheus 指标。
- 可选将 `ECHOMIND_HOSPITAL_ALERT_WEBHOOK` 设为运维接收端 URL。设置后只发送新增告警代码，每次状态变化发送一次。留空时只在本地监控显示告警。
- 每次回答包含请求 ID、协议状态、停止原因和路由信息。可用 `GET /sessions/{session_id}/trace/tools` 及 `GET /sessions/{session_id}/trace/tool/{request_id}` 排查历史记录。记录只对原会话可查，最多保留最近 200 次，进程重启后重新计数。
- 集成 Compose 将脱敏路由决策写入 `booking-routing` 持久卷。仅记录请求随机 ID、意图、角色、分数和执行状态。回放使用线上同一决策函数，可用 `--threshold` 离线比较候选阈值，不改变线上策略。将 `ECHOMIND_HOSPITAL_ROUTING_LOG_DIR` 设为 `off` 可关闭日志。需要归档时只保留必要期间的记录。

```powershell
docker compose --env-file deployment/compose.defaults -f deployment/compose.hospital-demo.yml exec -T app python -m evaluation.routing_policy.hospital /routing/events.jsonl
```

示例中的指南、院区、号源和确认单均属模拟。页面不要求填写就诊人资料。

## 通用 `/chat` 运行时

- [部署与依赖](../deployment/README.md) · [环境变量示例](../.env.example)
- [General 迁移记录](README-general-runtime.md) · [LangGraph 模拟售后](README-langgraph.md) · [聊天工作流接入](README-workflow-chat.md)
- [原客服意图评测与离线复算](../evaluation/README-intent-benchmark.md)
