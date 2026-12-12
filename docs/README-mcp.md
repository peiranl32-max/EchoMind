# EchoMind 标准 MCP 接入（stdio v1）

当前实现使用官方 Python SDK `mcp==1.30.0`，通过独立子进程 stdio 完成协议握手、能力协商、`tools/list` 和 `tools/call`。不是把普通 Python 调用改名为 MCP。采用 SDK v1 API 并固定版本，不跟随已发布的 v2 API 自动升级。

## 运行链路

```text
/chat → native 或 LangGraph 总编排
  → native 或 LangChain Agent 工具白名单/参数校验
  → search_knowledge_base 适配器
  → MCPToolManager：查询改写 → 多查询并行
  → call：缓存/熔断/校验/超时 → KnowledgeMCPClient
  → 官方 ClientSession → stdio JSON-RPC → 独立 knowledge server
  → 已有 ChromaDB collection.query → 原始完整块记录
  → 原管理器稳定身份去重 → 原重排 → Agent/Composer
```

只把底层只读检索跨进程，不改查询改写、去重策略、重排输入或提示词。改写与重排仍可能调用模型；使用 stdio 不等于整条链路免费。本轮测试将这些模型操作替换为固定函数，网络关闭。

## 工具与边界

- MCP server 只公布 `knowledge_search(query: str, top_k: int=5)`；top_k 限 1–20，拒绝未知参数。SDK 服务端按 JSON Schema 再次校验。
- 返回 `structuredContent={"results": [...]}`，SDK 同时生成 text JSON 兼容表示。保留块 ID、来源、正文、score 和元数据；客户端兼容单段 JSON 文本，拒绝坏结果和 isError。空数组是合法的无命中结果。
- 客户端发现并校验固定工具输入契约，分页有上限；不把服务器描述注入提示词，不自动赋予新工具权限。账单字段、用户画像、完整会话历史不作为 MCP 参数。
- General/Billing/Technical 的本地角色工具保持原实现，不通过 MCP 暴露退款、支付或任意命令执行能力。未实现远程 HTTP、resources、prompts、第三方服务器市场或通用插件加载。
- 工具失败仍进入原管理器失败/熔断/降级路径。客户端不会把协议 isError 解析为有效检索。注意原管理器若配置 fallback，仍以 success=True 表示降级处理完成，并在数据中保留 fallback/error；这不代表真实召回成功，本轮未重定义这一历史语义。超时/连接中断后连接标记不可用，不自动重放；进程重建需重启当前服务实例。
- 业务 lifespan 同一任务创建和关闭 ClientSession/子进程，启动失败也执行上下文清理；正常请求共享会话，MCP request ID 关联并发响应。
- 服务器主入口不加载 `.env`、不构造模型客户端。子进程使用 SDK 的基础系统环境和明确允许的 Chroma 主机/端口、Python 模块路径；不透传模型密钥或完整父进程环境。
- stdout 仅作 MCP 消息通道；日志走 stderr。工具执行异常返回通用错误，不输出原始数据库异常。

## 安装与启用

在独立测试环境、项目根目录中：

```powershell
python -m pip install -r requirements/requirements-mcp.txt
# 若还要开启已接入的 Agent/总编排框架，另装原有可选运行时：
python -m pip install -r requirements/requirements-agent-runtime.txt -r requirements/requirements-langgraph.txt

$env:ECHOMIND_KNOWLEDGE_BACKEND = 'mcp-stdio'
$env:ECHOMIND_MCP_TIMEOUT_S = '10'
# 必须明确指向已准备好的隔离 ChromaDB，并事先存在 knowledge_base 集合：
$env:CHROMA_HOST = '127.0.0.1'
$env:CHROMA_PORT = '8000'
python -m uvicorn api.main:app --host 127.0.0.1 --port 8080
```

上述是服务启动示例，不是本轮已执行的命令；完整服务还需要原有模型与记忆配置。密钥仍使用原有安全配置，不放进命令行。子进程由 lifespan 自动启动，不需要手动再起一个 stdio server。

其他兼容 MCP host 也可用相同 Python 环境，以项目根为 cwd，启动 `python -B -m echomind_tools.stdio_server` 并配置 Chroma 主机/端口。不在终端手工输入普通文本充当 JSON-RPC 请求。

MCP 模式必须连接已有远程集合，使用 `get_collection`；没有建库、默认文档导入或本地 fallback。连接失败/集合不存在时明确失败，避免检索到另一套数据。旧 local 模式仍保留原本的启动行为（可能自动初始化本地知识库），不要把它称作只读 MCP。

默认 `ECHOMIND_KNOWLEDGE_BACKEND=local`，不要求安装 SDK、不更改正在运行的服务。回退设 local 并重建实例。未改 `.env`、Docker 默认安装路径或业务数据库。本轮没有部署真实数据库连接。

## 兼容性变更

原本内部 `mcp/tool_manager.py` 和 `mcp/knowledge_base.py` 与官方 `mcp` 包冲突，现迁入 `echomind_tools`，项目调用方和测试均更新。没有用路径注入去伪装 SDK；外部脚本若曾直接导入这两个旧内部路径，需要改成 `echomind_tools.tool_manager` / `echomind_tools.knowledge_base`。冻结历史产物不重写。

官方 SDK 1.30.0 要求 Pydantic >=2.11；基础 requirements 从 2.10.3 升为 2.12.5。可选文件同时固定 anyio 4.11.0、sse-starlette 2.4.1、pydantic-settings 2.8.1，保持现有 FastAPI/Starlette/python-dotenv 版本兼容。测试日志和依赖 dry-run 结果见工作区 `outputs/mcp-protocol`。未原地升级业务 Python 环境。

## 离线验证及限制

使用官方 SDK 启动真实子进程，假检索 handler 代替数据库，假 SDK 代替回答模型；同时经过实际 /chat 函数、Agent 工具适配与管理器。测试覆盖发现、调用、参数错误、未知工具、错误/畸形返回、超时、断连、取消、关闭进程、缓存、真实跨协议去重和字段保留，以及只读连接不得建库或 fallback。

这能验证协议和代码链路，不证明真实模型、真实 Chroma 检索效果或 Windows 子进程运行质量。当前跨进程测试环境为 Linux Docker；Windows 原生部署仍待验证。重连、Streamable HTTP 认证、第三方 MCP 权限管理均未实现。

参考：[官方 SDK](https://github.com/modelcontextprotocol/python-sdk)、[固定版本 v1.30.0](https://github.com/modelcontextprotocol/python-sdk/tree/v1.30.0)。
