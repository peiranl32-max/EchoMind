# 挂号助手固定回归

使用 [20 个模拟场景](hospital_cases.json) 访问隔离集成环境的 HTTP 接口。每个场景使用新会话。日期由服务目录中的「今天」推算。样本覆盖时段筛选、澄清后继续查号、同轮查号与指南、口语换院区、协作、记忆、常用条件和预约写入边界。H01–H16 保留原输入与预期。H17–H20 新增按科室找回历史、口语查询夜间号源、精确时段先澄清及 MCP 的查询改写和重排。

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
    python -m evaluation.hospital_eval --base-url http://127.0.0.1:8015 --require-stack --output "hospital-local-$run.jsonl"
    if ($LASTEXITCODE -ne 0) { throw 'See the hospital evaluation result file.' }
} finally {
    docker compose @compose stop
}
```

DeepSeek 模式使用已有的私有密钥文件和 [挂号 DeepSeek 配置](../docs/README-hospital-demo.md#deepseek-指南答复)。新开一轮，使用独立项目、端口和结果文件。显式传递 `--live`。

```powershell
$env:ECHOMIND_HOSPITAL_PORT = '8016'
$run = Get-Date -Format 'yyyyMMdd-HHmmss'
$project = "echomind-hospital-live-$run"
$compose = @('--env-file', 'deployment/compose.defaults', '-f', 'deployment/compose.hospital-demo.yml', '-f', 'deployment/compose.hospital-deepseek.yml', '-p', $project)
docker compose @compose up --build -d --wait
try {
    if ($LASTEXITCODE -ne 0) { throw 'Hospital evaluation startup failed.' }
    python -m evaluation.hospital_eval --base-url http://127.0.0.1:8016 --live --require-stack --output "hospital-deepseek-$run.jsonl"
    if ($LASTEXITCODE -ne 0) { throw 'See the hospital evaluation result file.' }
} finally {
    docker compose @compose stop
}
```

测试结束或中断时，评测器会核对并尝试释放本轮创建的模拟预约，记录清理是否成功。退出命令停止容器并保留隔离数据卷。

## 验收口径

- 本地模式要求零真实模型调用。DeepSeek 模式验证固定集标注的模型响应，H13 还要求模型完成意图消歧。其他场景按可观察的业务结果判定。
- `--require-stack` 预检四项框架配置和 MCP 握手版本，再用 H06 的双角色回合验收 LangGraph 调度、LangChain 工具执行、动态 Skill 和两路 MCP 的指南检索。H20 检查已校验初诊指南的查询改写和重排。DeepSeek 模式还检查模型阶段是否经过 LangChain。评测同时保留原有回答和预约状态检查。
- 固定集至多允许 24 次 SDK 尝试和单轮两次尝试。遇到接口连通性、鉴权、限流或服务错误，保留已写入的数据并停止。程序每次只运行一次完整列表，不执行自动重试。失败的语义或状态检查会明确标记，不使用 Judge 打分。
- 输出逐条记录固定输入、预期、实际文字、引用、字段、预约状态、模型状态与用量。会话 ID、预约 ID、密钥和原始上游错误不写入结果。此集衡量选定的模拟流程，不衡量真实医院号源和医学判断。

## 独立留出集与版本对照

[8 个独立留出场景](hospital_holdout_cases.json)覆盖口语退号、初诊手续、原约保留、时点澄清和历史院区限定。它与 H01–H20 使用不同的固定标签和 SHA-256，分开报告。默认本地配置调用模型 0 次。显式启用 DeepSeek 时，此集预算最多 6 次。

在已启动的隔离 Compose 实例上运行，从仓库根目录执行。将版本标签换成实际提交号或可追溯的发布标识，每次指定新输出路径。

```powershell
python -m evaluation.hospital_eval --base-url http://127.0.0.1:8015 --suite holdout --require-stack --revision v1 --output holdout-v1.jsonl
python -m evaluation.hospital_review freeze --report holdout-v1.jsonl --output holdout-baseline-v1.json
python -m evaluation.hospital_eval --base-url http://127.0.0.1:8015 --suite holdout --require-stack --revision v2 --output holdout-v2.jsonl
python -m evaluation.hospital_review compare --baseline holdout-baseline-v1.json --report holdout-v2.jsonl --output holdout-v1-v2.json
```

对照逐用例列出改善、退化、稳定通过和稳定失败。两份结果必须相同固定集、模型配置和框架验收口径，并完整记录所有用例。发现退化时对照命令返回非零退出码。旧版报告曾经没有记录源版本时，可为 `freeze` 显式补充 `--revision`，正式归档需保留原始运行证据。基线和报告使用新文件路径，脚本不会覆盖原件。

## 可选质量复核

客观固定规则保持独立。只有显式执行 `hospital_review judge` 才会产生额外的 DeepSeek 调用。Judge 读已完成的固定集或留出集 JSONL，核对其中的合成输入和指南原文，输出相关性、准确性、完整性、可操作性四项评分。内置来源与预审补充指南可离线核对。通用导入文档还需本轮独立保存的 `/guides/{id}` 原文、内容指纹和 MCP 检索记录。未完成答复、协议错误、预算跳过和供应商故障单列。评分不会更改客观结果或更新基线。

```powershell
python -m evaluation.hospital_review judge --report holdout-v2.jsonl --key-file $env:ECHOMIND_HOSPITAL_DEEPSEEK_SECRET_PATH --max-calls 4 --output holdout-v2-judge.jsonl
```

Judge 每次最多 160 输出 tokens，最多 20 次调用，供应商错误即停止新的请求。仅使用本评测产生的虚构医院数据。4 次预算会从合格回合开始按固定顺序评分，其余回合保留跳过记录。

## 质量版本对照和浏览器 CI

对两份已保存的 Judge JSONL 执行离线对照。对照会核验套件和数据指纹、答复模型配置、Judge 模型与评分规范指纹，并要求两版的合格轮次和实际得分轮次一致。相同条数但轮次不同会明确拒绝。预算只覆盖部分轮次时，结果标明实际配对范围。

```powershell
python -m evaluation.hospital_review compare-quality --baseline holdout-v1-judge.jsonl --report holdout-v2-judge.jsonl --output holdout-v1-v2-quality.json
```

新文件记录相关性、准确性、完整性、可操作性的两版均分与差值。某项较基线下降超过 5% 时命令返回非零退出码。旧版缺失比较元数据的 Judge 报告仍可作为历史证据查看。版本对照读取原始报告，并为差异结果创建独立文件。

GitHub Actions 的 `hospital-browser` 作业在临时 Compose 项目中运行锁定版本的 Playwright。Redis、ChromaDB 和 MCP 使用该作业的隔离实例，浏览器核验使用本地模型模式。作业结束时清理本轮测试实例和数据卷。Python 断网测试仍由单独作业执行。
