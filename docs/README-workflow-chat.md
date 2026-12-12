# 通过聊天使用可恢复模拟售后任务

本轮把已有 LangGraph 演示接入真实 `/chat` 函数，并增加前端显式任务区域。仍然仅使用固定模拟业务数据，不执行真实退款，不自动把普通咨询改为任务，也不把聊天消息当作审批。

## 两条明确路径

```text
POST /chat（没有 workflow）→ 原记忆、识别、Agent、RAG、保存和画像路径
POST /chat（带 workflow）→ 本机/启用检查 → 工作线程 → 独立 LangGraph/SQLite → 任务状态和确定性回复
```

任务消息不写入普通 Redis 聊天记忆，不触发画像提取，也不调用意图模型。任务自己的用户原话与来源由 checkpoint 保留。原字段解析器、主辅路由、政策依据、RAG 和评测实现未修改。普通咨询即使与任务使用相同 user_id/conv_id，也只有显式携带 workflow 才会推进任务。

## 启用与停用

1. 在仓库根目录的独立 Python 环境中安装 `requirements/requirements-langgraph.txt`。
2. 在**已有隔离测试服务**启动前设置 `ECHOMIND_CHAT_WORKFLOW_DIR` 为一个全新、专用目录。
3. 使用当前源码启动原 `api.main:app`，只绑定127.0.0.1、单worker。不要复用业务 Redis/Chroma 或业务 baseline。

```powershell
python -m pip install -r requirements/requirements-langgraph.txt
$env:ECHOMIND_CHAT_WORKFLOW_DIR = 'C:/Users/60357/Documents/Codex/demo-runs/chat-workflow-001'
# 只有完成原聊天服务的隔离配置后，才启动：
python -m uvicorn api.main:app --host 127.0.0.1 --port 8012 --workers 1
```

未设置该变量时默认关闭；普通聊天无需 LangGraph 依赖。显式任务请求返回503，不静默降级为模型请求。退出 lifespan 时关闭专用存储，业务初始化失败时也释放目录锁。本轮未替用户启动该实际服务；离线测试不需要密钥和业务数据库。

原 main 启动过程仍会初始化聊天组件；本轮没有把它改成零依赖服务器。普通聊天的真实请求仍可能调用模型。本轮验证使用假 SDK/Redis 和临时文件，不运行原业务 lifespan。

## 前端使用

前端 Python 聊天页增加“模拟售后任务”区域：

- 新建任务：分配任务 UUID；没有会话 ID 时先分配新会话 ID。点击按钮本身不发模型请求。
- 在任务区域发送首条消息或补充原话；回复展示在聊天消息列表。
- 普通聊天输入框仍用于正常咨询，不会隐式推进任务。
- 显示当前状态、缺失/冲突字段、任务 ID、版本、工具尝试累计和模拟标识。
- 恢复任务：先填写原用户和原会话，再输入任务 UUID并刷新；不同用户或会话不能读取任务。
- 工具失败后提供显式重试按钮；等待模拟复核时禁用任务补充输入，仅提供独立API文档链接和刷新。
- 新订单在等待补充阶段可明确切换；已进入查询/复核时必须新建任务，避免沿用旧结果。

仅 `demo-user` 拥有[固定演示订单](README-langgraph.md#模拟夹具-v1)。前端不自动切换用户身份。Java 后端不发送任务请求。

前端会在每个任务请求前读取 `/workflow-demo/capabilities`，核对协议 `echomind.workflow-chat.v1` 和启用状态，避免旧后端忽略新增字段而意外调用普通模型。404、未启用或协议不匹配时，任务内容不发到 `/chat`。

网络故障或未知服务端错误时，待确认请求仅保存在当前页面内存，使用同一 request_id、原始输入与游标手动重发，不自动生成新 ID。页面关闭会丢失客户端待确认请求；不要在结果不确定时关闭页面或盲目创建重复任务。确定的4xx保留拒绝请求诊断信息，可刷新状态后重新操作；服务端不确定状态仍须保留现场检查。切换用户、会话或后端时清空任务绑定，并抑制旧请求回复进入新身份界面。

本地开发前端须只绑定127.0.0.1。后端本机来源检查不是鉴权，不得把本功能经公开代理暴露。原前端默认 dev 脚本可能监听所有网卡，应显式指定本机 host。

## /chat 请求协议

普通请求不变。任务开始必须显式提供 conv_id，避免首条请求结果不确定时重发创建不同会话。

```json
{
  "user_id": "demo-user",
  "conv_id": "新会话UUID",
  "message": "订单号是 #DEMO1001。支付金额是99元，支付渠道是支付宝。",
  "workflow": {
    "action": "start",
    "task_id": "新任务UUID",
    "request_id": "该操作唯一ID"
  }
}
```

后续 `workflow.action`：

| action | 用途 | 额外字段 |
| --- | --- | --- |
| message | 在等待补充时发送用户原话 | revision、interrupt_id |
| status | 只读取当前状态，不把 message 当事实 | 无 |
| retry | 显式重试失败节点，不以自然语言猜测 | revision、interrupt_id |

revision 和 interrupt_id 从上次 `workflow.revision`、`workflow.pause.id` 获取。不能通过 chat 发送 review、decision 或 reviewer。

任务响应兼容原 ChatResponse，另含 `workflow`。普通聊天该字段为 null。任务响应的 `agent_type=workflow_demo`、`agent_types=[]`，不假装调用 Billing/General；`response_complete=true` 表示本条消息处理完，不表示整个任务完成，任务完成看 `workflow.task_complete`。暂停不是转人工，`escalated=false`。

工具轨迹在 `workflow.tool_attempts` 中，是累计值；不会把累计工具列表伪装成当前 Agent 工具调用。模型调用为0。所有输入完整也不代表订单已真实核验或退款批准。

## 独立模拟复核

同一已启用服务提供 `POST /workflow-demo/tasks/{task_id}/review`，无需再启动另一个进程争用同一存储目录。请求带 user_id、conv_id、request_id、revision、interrupt_id、reviewer 和 `decision=continue/stop`。

此接口只记录模拟复核；没有真实身份认证、审批授权或退款效果。聊天中的“同意”“继续”不能推进 review 节点。复核后通过 chat/status 刷新任务。默认不启用、非本机拒绝；不得作为生产审批接口。

## 离线验证与范围

新增测试经过实际 api.main `/chat` 路由、真实 LangGraph 和临时 SQLite；普通 Agent 分支使用原假 SDK/Redis 集成夹具。覆盖原 M01前三轮＋第四轮、缺字段、状态查询不改事实、模拟复核隔离、重启恢复、换订单、重复请求、身份隔离、工具显式重试、工作线程、关闭状态及生命周期清理。

```powershell
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD = '1'
python -B -m pytest -p no:cacheprovider -q tests/test_workflow_chat.py
python -B -m pytest -p no:cacheprovider -q tests
```

前端状态测试读取上述真实 API 测试保存的 `workflow-api-fixtures.json`，编译实际 Vue 模板；控制器和真实请求封装用假 fetch 验证，不调用网络模型。使用 Node 内置测试器，缺少实际夹具会失败而不是跳过。

未验证真实模型遵循约束、Windows 实机服务重启、多worker部署或公网权限控制。旧聊天记忆压缩/并发问题本轮未修改；任务存储与普通记忆分开，不意味着旧问题已经解决。本轮没有覆盖 baseline、修改固定评测标签或旧结果。
