# EchoMind 可恢复售后核验演示

这是独立、可选的 LangGraph 演示入口，增加跨轮任务状态、持久化暂停恢复、模拟业务查询和模拟人工复核。原 Agent 路由、RAG、LangChain 后端和评测 baseline 保留。本文描述独立演示入口；可选 `/chat` 集成见 [README-workflow-chat.md](README-workflow-chat.md)。**这里的独立 CLI 演示仍不是通过 `/chat` 执行的完整在线记忆测试。**

## 流程和依据边界

```text
用户消息 → 共用 resolve_billing_fields → 缺失或冲突？
  是 → interrupt 等待补充 → Command(resume=用户消息) → 重新解析
  否 → 查询模拟订单 → 查询模拟交易 → 对照用户陈述
         ↓ 失败                       ↓ 差异或多笔交易
      interrupt 等待显式重试        interrupt 等待模拟复核
         ↓ 只重试失败节点              ↓ continue / stop
                                  生成确定性核验说明
```

- 使用真实 LangGraph `StateGraph`、`interrupt`、`Command` 和 SQLite checkpointer，没有模型调用。
- 任务中的用户原话完整保存在专用 checkpoint 中，复用现有用户事实解析器；不从历史助手、画像或政策补交易字段。
- 演示记录对照需要订单号、金额、渠道和明确的支付日期。这是本演示任务的输入约定，**不是公司退款必填政策**。购买日期、未知类型日期不代替支付日期；相对或无效日期要求澄清。
- 用户事实、模拟订单观察和模拟人工复核分别返回。用户字段的 `business_verified` 不会因为模拟查询而变成 true。
- 多笔交易或字段差异进入模拟复核是演示分支，不是实际退款政策；两笔交易可属于同一订单，不自动证明重复扣款。
- `continue` 只表示继续演示，`stop` 停止任务。无订单修改、真实通知、人工工单或退款操作；`refund_executed` 始终 false。
- 订单未找到只表示该用户在模拟夹具中无记录，不代表真实订单不存在。已知政策咨询仍使用原聊天入口；本流程不新增退款政策。

## 模拟夹具 v1

仅 `demo-user` 可查询以下记录：

| 订单 | 金额 | 渠道 | 购买日期 | 支付日期 | 交易 |
| --- | --- | --- | --- | --- | --- |
| DEMO1001 | 99元 | 支付宝 | 2026-10-30 | 2026-11-01 | DEMO-TX-A、DEMO-TX-B，属于同一订单 |
| DEMO2001 | 50元 | 微信 | 2026-11-01 | 2026-11-02 | DEMO-TX-C |

这些是明确标注的测试数据，不是知识库资料或原始评测结果。

## 安装与开关

在项目根目录的独立 Python 环境中安装：

```powershell
python -m pip install -r requirements/requirements-langgraph.txt
```

普通 `api.main:app` 默认不启用此流程；显式设置 `ECHOMIND_CHAT_WORKFLOW_DIR` 后可启用聊天桥接，见新增说明。独立演示无需修改 .env、API Key 或已有 Compose，不要为本演示启动业务数据库。

独立运行演示（存储和结果路径必须全新，已有结果不会覆盖）：

```powershell
python -B -m docs.examples.after_sales_demo --storage-dir ./demo-runs/run-001/store --output ./demo-runs/run-001/results.json
```

这会执行补充字段、关闭并重开存储、模拟查询、模拟复核及重复提交验证。它不经过 `/chat`，不调用模型，也不是原评测集真实复测。

## 本地 API

```powershell
$env:ECHOMIND_WORKFLOW_DEMO_DIR = 'C:/Users/60357/Documents/Codex/demo-runs/after-sales-api-001'
python -m uvicorn api.after_sales_demo:create_app --factory --host 127.0.0.1 --port 8011 --workers 1
```

目录必须是专用新目录、空目录，或者带兼容演示 manifest 的已存在目录。数据库文件固定为目录下的 `workflow.sqlite`，不会复用项目业务 Redis/Chroma。只有显式启动该入口才启用；没有后台常驻演示服务自动启动。

在 `http://127.0.0.1:8011/docs` 操作：

1. `POST /tasks`：提供全新的 UUID `task_id`、`user_id=demo-user`、`conv_id`、`request_id`、`message`。
2. `GET /tasks/{task_id}?user_id=demo-user&conv_id=...`：读取当前状态。
3. `POST /tasks/{task_id}/resume`：带回 `revision` 和 `pause.id`，按 `pause.kind` 选择 `action`。

恢复请求示例：

```json
{
  "user_id": "demo-user",
  "conv_id": "demo-conversation",
  "request_id": "unique-request-2",
  "revision": 1,
  "interrupt_id": "从上次响应的pause.id复制",
  "action": "fields",
  "message": "订单号是 #DEMO1001，支付金额是99元，支付渠道是支付宝，支付日期是2026-11-01。"
}
```

- `fields`：提供用户补充原话。支持明确更正与冲突澄清，不直接写结构化事实。
- `review`：提供 `decision=continue/stop`、`reviewer`，只记录模拟复核；不接受任意退款批准值。
- `retry`：仅在工具错误暂停时使用，显式重试失败节点，不重做已成功查询。

同一请求重发必须沿用原 `request_id`、原版本及原请求正文；响应回执原样返回，不会再次执行。相同 ID 不同正文、过期 revision 或错误 interrupt 返回409。返回的是原响应快照，任务已继续时可 GET 最新状态。

用户、会话及任务必须同时匹配才能读取或恢复。**这是本地未鉴权演示，不是生产权限控制**；reviewer 也是本地演示输入，不证明真实人工身份。入口拒绝非本机来源，不得通过反向代理或公网暴露。

## 持久化、失败与限制

- SQLite checkpoint 与操作回执使用独立连接，WAL 模式；每一步使用同步 checkpoint。
- 工具成功结果和模拟复核记录按任务、工具、参数及夹具版本保存回执，重放复用；仅适用于本演示工具，不承诺任意外部操作恰好执行一次。
- 已测试工具回执写入后、节点 checkpoint 前中断，以及最终 checkpoint 后、请求回执前中断。无法确定输入是否消费的其他中间状态会拒绝猜测，保留现场要求检查，不自动整轮重跑。
- 每个目录仅允许一个服务进程；线程内串行、revision 控制并发恢复。没有实现多进程分布式锁或任务调度。
- Linux 实际子进程退出重启恢复已覆盖；Windows 文件锁和真实 Uvicorn 进程重启需在目标环境进一步验证。
- 不支持在已进入核验/复核后更换订单；此时必须新建任务，避免旧核验结果与新订单混用。
- 用户事实规则解析的省略、复杂引用、否定和多交易归属局限仍存在；未替换为语义模型。
- 演示库原文与 checkpoint 无自动保留期，只用于本地测试，不录入真实敏感数据。工具故障无自动重试。
- 自动 LangSmith tracing 在图执行路径关闭。离线测试证明状态流转和程序行为，不证明真实 LLM 遵守约束；本流程本身不使用 LLM。

## 离线验证

安装 pytest 后，在独立环境执行：

```powershell
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD = '1'
python -B -m pytest -p no:cacheprovider -q tests/test_after_sales_workflow.py
python -B -m pytest -p no:cacheprovider -q tests
```

测试使用真实 LangGraph 和临时 SQLite，外部 HTTP 被阻止；不因缺少可选依赖跳过关键测试。全量测试需同时安装可选依赖。
