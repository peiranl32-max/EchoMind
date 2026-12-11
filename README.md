# EchoMind

[![Offline tests](https://github.com/peiranl32-max/EchoMind/actions/workflows/offline-tests.yml/badge.svg?branch=main)](https://github.com/peiranl32-max/EchoMind/actions/workflows/offline-tests.yml)

EchoMind 是一个多 Agent 应用框架。当前演示是**模拟门诊挂号助手**，通过 ChromaDB 检索挂号指南并校验引用，通过 Redis 保存多轮预约信息，并用模拟号源完成查号、确认、改期和取消。

## 快速开始

安装 Docker 和 Docker Compose 后，在仓库根目录运行：

```sh
docker compose --env-file deployment/compose.defaults -f deployment/compose.hospital-demo.yml up --build -d --wait
```

打开 <http://127.0.0.1:8012/>。挂号演示使用**确定性的本地模型接口**，无需模型密钥，Redis 和 ChromaDB 由这套 Compose 单独启动。院区、指南和号源均为模拟数据。

### 演示什么

- **多轮与检索**：查号后发「那改到明天」，保留院区和科室，可在页面查看检索引用和运行记录。
- **预约一致性**：改期成功才交换新旧号源。两个会话争抢最后一个号源时，改期失败的会话保留原预约和操作记录。
- **满号备选**：展示同科室、同日期的其他院区号源，由用户选择并确认。

[挂号演示及一键浏览器验收](README-hospital-demo.md)

## 离线验证

60 条固定标注意图样本使用相同的本机 Qwen2.5-1.5B-Instruct 输出。只用 LLM 的准确率为 61.67%（37/60），现有三路融合为 65.00%（39/60）。这组结果检验当前融合规则的效果。数据、逐条预测、Macro-F1 与离线回放命令见[意图评测](evaluation/README-intent-benchmark.md)。

GitHub Actions 运行离线 Python 测试，测试容器关闭网络。挂号的 Playwright 验收可按演示文档单独运行。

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
| 角色运行时 | [共用执行循环](README-role-runtime.md)、[General 迁移记录](README-general-runtime.md)、[LangChain 后端](README-langchain.md) |
| 流程编排 | [LangGraph 模拟售后](README-langgraph.md)、[图编排](README-orchestration-graph.md)、[聊天工作流接入](README-workflow-chat.md) |
| MCP | [知识服务与 stdio 接入](README-mcp.md) |

通用 `/chat` 服务使用独立的模型与存储配置。按部署文档接入已有 Redis、ChromaDB 与网络时，可参考 `.env.example` 中的变量名。
