# EchoMind

[![Offline tests](https://github.com/peiranl32-max/EchoMind/actions/workflows/offline-tests.yml/badge.svg?branch=main)](https://github.com/peiranl32-max/EchoMind/actions/workflows/offline-tests.yml)

EchoMind 是一个多 Agent 门诊预约导航演示。它通过 ChromaDB 检索挂号指南并校验引用，通过 Redis 保存多轮查询和模拟预约状态。

## 快速开始

安装 Docker 和 Docker Compose 后，在仓库根目录运行：

```sh
docker compose --env-file deployment/compose.defaults -f deployment/compose.hospital-demo.yml up --build -d --wait
```

打开 <http://127.0.0.1:8012/> 进入模拟挂号。默认使用确定性的本地模型接口，无需模型密钥，Redis 和 ChromaDB 由这套 Compose 单独启动。

### 演示什么

- **多轮与检索**：查号后发「明天下午还有号吗？」。系统按时段筛选，模糊条件会先澄清。混合查询可同时返回号源结果和已核验的指南。
- **预约一致性**：改期成功才交换新旧号源。两个会话争抢最后一个号源时，改期失败的会话保留原预约和操作记录。
- **满号备选**：展示同科室、同日期的其他院区号源，由用户选择并确认。
- **预约恢复**：同一浏览器重新打开页面，可从本设备恢复模拟预约。

[挂号演示及一键浏览器验收](README-hospital-demo.md)

启动后可打开[公开排班页](http://127.0.0.1:8012/public-schedule)，按科室和医师查询深圳市中医院官网排班，再前往官方渠道挂号。模拟预约仍可在首页演示。

想演示真实模型时，可选用 [DeepSeek 指南答复模式](README-hospital-demo.md#deepseek-指南答复)。支持口语查号、多角色指南合成、可清除的行政摘要和显式常用条件。预约与号源由后端事务处理。

## 离线验证

60 条固定标注意图样本使用相同的本机 Qwen2.5-1.5B-Instruct 输出。只用 LLM 的准确率为 61.67%（37/60），现有三路融合为 65.00%（39/60）。这组结果检验当前融合规则的效果。数据、逐条预测、Macro-F1 与离线回放命令见[意图评测](evaluation/README-intent-benchmark.md)。

GitHub Actions 运行离线 Python 测试，测试容器关闭网络。挂号的 Playwright 验收可按演示文档单独运行。

[挂号固定场景评测](evaluation/hospital_eval.md) 单独验证条件提取、多轮记忆、指南依据、角色协作和预约状态。

[本次发布验收摘要](evaluation/hospital_release_validation.md) 记录测试版本、两种模式的固定集结果和实际模型用量。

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
