# EchoMind

在 EchoMind 的示例医院里，用户可以查模拟号源、确认预约，再试试改期时最后一个号被别人抢走会发生什么。

## 演示什么

- **找到时段。** 选择院区、科室和日期查号，或者接着问「明天下午还有号吗？」。
- **确认并改期。** Redis 在同一个事务中核对原预约修订号和新时段余量。改期成功后占用新号、释放旧号。
- **抢不到，原预约还在。** 让两个独立会话竞争最后一个号。新时段被抢满时，改期失败的会话保留原预约和原号源。
- **看得到依据。** 问「怎么退号？」可打开答复引用的指南原文，查看经过校验的来源。

## 快速开始

在装有 Docker 和 Compose 的环境里，从仓库根目录运行。

```sh
docker compose --env-file deployment/compose.defaults -f deployment/compose.hospital-demo.yml up --build -d --wait
```

打开 [本地演示](http://127.0.0.1:8012/)。默认使用模拟号源和确定性的本地模型接口，无需模型密钥。

## 怎么验证

| 验收 | 怎么复现 |
| --- | --- |
| 回归集 | [20 个固定场景和 8 个留出场景](evaluation/hospital_eval.md)，检查回答、引用和预约状态 |
| 浏览器验收 | [Playwright 命令](docs/README-hospital-demo.md#验证)，复现并发改期、满号保留原预约和取消释放号源 |
| CI | [GitHub Actions](https://github.com/peiranl32-max/EchoMind/actions/workflows/offline-tests.yml)，运行断网测试和隔离浏览器验收 |

[技术架构](docs/architecture.md)
