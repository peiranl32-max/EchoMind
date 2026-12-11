# 挂号助手固定回归

使用 [16 个模拟场景](hospital_cases.json) 访问隔离集成环境的 HTTP 接口。每个场景使用新会话。日期由服务目录中的「今天」推算。样本覆盖时段筛选、澄清后继续查号、同轮查号与指南、口语换院区、协作、记忆、常用条件和预约写入边界。

## 运行

在仓库根目录准备 Python 项目依赖。每次用新的 Compose 项目名，Redis 和 ChromaDB 会获得独立的数据卷。下面是 Windows PowerShell 命令：

```powershell
$env:ECHOMIND_HOSPITAL_PORT = '8015'
$run = Get-Date -Format 'yyyyMMdd-HHmmss'
$project = "echomind-hospital-eval-$run"
$compose = @('--env-file', 'deployment/compose.defaults', '-f', 'deployment/compose.hospital-demo.yml', '-p', $project)
docker compose @compose up --build -d --wait
try {
    if ($LASTEXITCODE -ne 0) { throw 'Hospital evaluation startup failed.' }
    python -m evaluation.hospital_eval --base-url http://127.0.0.1:8015 --output "hospital-local-$run.jsonl"
    if ($LASTEXITCODE -ne 0) { throw 'See the hospital evaluation result file.' }
} finally {
    docker compose @compose stop
}
```

DeepSeek 模式使用已有的私有密钥文件和 [挂号 DeepSeek 配置](../README-hospital-demo.md#deepseek-指南答复)。新开一轮，使用独立项目、端口和结果文件。显式传递 `--live`。

```powershell
$env:ECHOMIND_HOSPITAL_PORT = '8016'
$run = Get-Date -Format 'yyyyMMdd-HHmmss'
$project = "echomind-hospital-live-$run"
$compose = @('--env-file', 'deployment/compose.defaults', '-f', 'deployment/compose.hospital-demo.yml', '-f', 'deployment/compose.hospital-deepseek.yml', '-p', $project)
docker compose @compose up --build -d --wait
try {
    if ($LASTEXITCODE -ne 0) { throw 'Hospital evaluation startup failed.' }
    python -m evaluation.hospital_eval --base-url http://127.0.0.1:8016 --live --output "hospital-deepseek-$run.jsonl"
    if ($LASTEXITCODE -ne 0) { throw 'See the hospital evaluation result file.' }
} finally {
    docker compose @compose stop
}
```

测试结束或中断时，评测器会核对并尝试释放本轮创建的模拟预约，记录清理是否成功。退出命令停止容器并保留隔离数据卷。

## 验收口径

- 本地模式要求零真实模型调用。DeepSeek 模式验证固定集标注的模型响应，H13 还要求模型完成意图消歧。其他场景按可观察的业务结果判定。
- 固定集至多允许 24 次 SDK 尝试和单轮两次尝试。遇到接口连通性、鉴权、限流或服务错误，保留已写入的数据并停止。程序每次只运行一次完整列表，不执行自动重试。失败的语义或状态检查会明确标记，不使用 Judge 打分。
- 输出逐条记录固定输入、预期、实际文字、引用、字段、预约状态、模型状态与用量。会话 ID、预约 ID、密钥和原始上游错误不写入结果。此集衡量选定的模拟流程，不衡量真实医院号源和医学判断。
