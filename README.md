# EchoMind

EchoMind 是带事务一致性与引用校验的多 Agent 预约助手，通用 `/chat` 客服运行时是底层框架。

[![Offline tests](https://github.com/peiranl32-max/EchoMind/actions/workflows/offline-tests.yml/badge.svg?branch=main)](https://github.com/peiranl32-max/EchoMind/actions/workflows/offline-tests.yml)

## 快速开始

安装 Docker 和 Docker Compose 后，在仓库根目录运行：

```sh
docker compose --env-file deployment/compose.defaults -f deployment/compose.hospital-demo.yml up --build -d --wait
```

打开 <http://127.0.0.1:8012/> 进入虚构的「示例医院」。默认使用模拟号源和确定性的本地模型接口，无需模型密钥。Redis 和 ChromaDB 由这套 Compose 单独启动。

### 演示什么

- **多轮与检索**：查号后发「明天下午还有号吗？」。系统按时段筛选，模糊条件会先澄清。混合查询可同时返回号源结果和已核验的指南。
- **预约一致性**：改期成功才交换新旧号源。两个会话争抢最后一个号源时，改期失败的会话保留原预约和操作记录。
- **满号备选**：展示同科室、同日期的其他院区号源，由用户选择并确认。
- **预约恢复**：同一浏览器重新打开页面，可从本设备恢复模拟预约。

[挂号演示及一键浏览器验收](README-hospital-demo.md)

真实医院的公开排班适配器默认关闭，可通过环境变量启用。测试使用固定快照离线回放。[公开排班启用方式](README-hospital-demo.md#可选启用公开排班)

可选启用 DeepSeek 处理候选意图判别和指南答复。[配置说明](README-hospital-demo.md#deepseek-指南答复)

集成挂号演示由 LangGraph 分派角色，LangChain 执行 Agent 工具调用。指南通过标准 MCP stdio 检索 ChromaDB，挂号规则使用可热加载的 Skills。Redis 负责行政会话记忆和模拟预约事务。[运行链路和验收](README-hospital-demo.md#实现)

同一浏览器可主动开启跨会话查号记忆。监控按角色反馈模型表现，出现故障时保留本地指南。评测支持独立口语样本、同版本口径对比和可选 Judge。[评测说明](evaluation/hospital_eval.md)

## 离线验证

通用 `/chat` 意图评测用已保存的 Qwen2.5-1.5B-Instruct 预测离线复算。F01–F33 中，只用 LLM 命中 17/33，三路融合命中 19/33；N01–N27 中两种方案均命中 20/27。全量准确率分别为 61.67% 和 65.00%，各自的 95% Wilson 区间为 49.02%–72.91% 和 52.36%–75.83%。逐样本比较，融合改对 2 条、改错 0 条。这些数字描述当前固定集上的观察结果。[数据与复算方法](evaluation/README-intent-benchmark.md)

GitHub Actions 运行离线 Python 测试，测试容器关闭网络。挂号的 Playwright 验收可按演示文档单独运行。

[挂号固定场景评测](evaluation/hospital_eval.md) 单独验证条件提取、多轮记忆、指南依据、角色协作和预约状态。

[挂号版最新验收摘要](evaluation/hospital_parity_validation.md) 记录固定集、独立留出集、跨版本对照和实际模型用量。[前一版验收](evaluation/hospital_release_validation.md)

## 代码导航

| 路径 | 用途 |
| --- | --- |
| [`api/hospital_demo.py`](api/hospital_demo.py) · [`api/hospital_dashboard.html`](api/hospital_dashboard.html) | 挂号 API 和演示页面 |
| [`workflows/`](workflows/) | 挂号角色、指南检索、号源和 Redis 事务 |
| [`agents/`](agents/) · [`core/`](core/) | 通用多 Agent 编排、结构化引用和意图识别 |
| [`echomind_tools/`](echomind_tools/) · [`memory/`](memory/) | ChromaDB、MCP 工具和会话记忆 |
| [`evaluation/`](evaluation/) · [`tests/`](tests/) · [`scripts/hospital-acceptance/`](scripts/hospital-acceptance/) | 评测、Python 测试和浏览器验收 |
| [`deployment/`](deployment/) | 模拟挂号与通用服务部署配置 |

## 文档索引

| 主题 | 入口 |
| --- | --- |
| 模拟挂号 | [演示、部署与验收](README-hospital-demo.md) |
| 通用 `/chat` 服务 | [部署与外部依赖](deployment/README.md)、[环境变量示例](.env.example)、[动态 Skills](skills/README.md) |
| 角色运行时 | [共用执行循环](docs/README-role-runtime.md)、[General 迁移记录](docs/README-general-runtime.md)、[LangChain 后端](docs/README-langchain.md) |
| 流程编排 | [LangGraph 模拟售后](docs/README-langgraph.md)、[图编排](docs/README-orchestration-graph.md)、[聊天工作流接入](docs/README-workflow-chat.md) |
| MCP | [知识服务与 stdio 接入](docs/README-mcp.md) |

通用 `/chat` 服务使用独立的模型与存储配置。按部署文档接入已有 Redis、ChromaDB 与网络时，可参考 `.env.example` 中的变量名。
