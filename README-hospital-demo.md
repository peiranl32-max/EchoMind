# EchoMind 门诊预约导航演示

默认页面使用虚构的「示例医院」。用户可以选择院区、科室和日期，查询模拟号源、选择时段、确认预约、改期或取消。查号后输入「那改到明天」，助手沿用院区和科室，更新查询日期和号源。科室由用户选择。

模拟查号也支持按上午、下午或晚上筛选。模糊的时间变化会先请用户澄清，随后可沿用原查询条件继续。包含查号和退号规则的混合请求会同时返回查询结果与指南，用户仍在页面上确认预约操作。

## 启动集成版

在 EchoMind 仓库根目录运行。Compose 会构建挂号服务依赖镜像，启动独立的 Redis 和 ChromaDB，并从当前项目加载挂号源码。首次构建需要访问镜像和 Python 包仓库，无需模型密钥。

```powershell
docker compose --env-file deployment/compose.defaults -f deployment/compose.hospital-demo.yml up --build -d --wait
```

打开 <http://127.0.0.1:8012/>。Redis 和 ChromaDB 仅供本演示的容器网络访问，数据存放在该 Compose 项目的独立卷中。可设置 `ECHOMIND_HOSPITAL_PORT` 更改本地端口。停止时运行 `docker compose --env-file deployment/compose.defaults -f deployment/compose.hospital-demo.yml stop`，保留模拟预约和指南。

需要单独看无依赖服务的本地原型时，可运行 `python -m uvicorn api.hospital_demo:app --host 127.0.0.1 --port 8013`。该模式用进程内数据和关键词查找，和集成版的数据各自独立。

## 可选启用公开排班

默认关闭公开排班适配器，演示无需连接医院官网。在 PowerShell 中设置环境变量并更新挂号容器后，首页会显示公开排班入口。

EchoMind 是独立的非官方演示，与深圳市中医院无关。数据可能过期，请通过官方渠道核对出诊和可约状态。

```powershell
$env:ECHOMIND_HOSPITAL_PUBLIC_SCHEDULE_ENABLED = 'true'
docker compose --env-file deployment/compose.defaults -f deployment/compose.hospital-demo.yml up -d --wait
```

将变量设为 `false` 后重新运行 Compose 即可关闭。已启用 DeepSeek 时，继续使用原来的两份 Compose 配置。直接运行 Python 服务时，设置同名环境变量后重启。

启用后打开 <http://127.0.0.1:8012/public-schedule>，按科室或医师名称查询，可选择单个日期。页面展示医院公开的出诊日期、时段、院区、门诊科室和医师，覆盖院方提供的当天及未来七天。每次结果附官网来源和本次数据获取时间。院方未发布更新时间时，页面将其标为未知。来源不可用时标明缓存或失败状态。

公开排班是出诊安排，挂号由用户在官方渠道完成。页面的「前往官方挂号」打开医院提供的微信公众号挂号说明，真实排班查询独立于模拟预约。公开指南使用独立的 ChromaDB 集合，模拟预约和 DeepSeek 咨询沿用原流程。适配器的自动化测试回放固定快照，无需访问院方系统。深圳市中医院排班与预约链接见[出诊查询](https://www.szszyy.cn/VisitEnquiries/index.aspx)及[预约挂号](https://www.szszyy.cn/HospitalRegister/index.aspx)。

适配器仅在访客主动查询时请求排班，用含项目地址的 `User-Agent` 标识来源。每个服务进程所有科室和医师合计每 10 秒最多发起 1 次请求，3 分钟内优先使用同一查询的缓存。限流时最多显示 20 分钟以内的同一查询缓存，并标明数据较旧。

2026-12-11 核对了官网首页、出诊查询页和公开搜索结果，未找到通用使用条款。[robots.txt](https://www.szszyy.cn/robots.txt) 返回的内容与官网首页相同，为 HTTP 200 HTML。现有公开资料无法确认自动访问授权。部署前请向站点方确认，未确认时保持关闭。

## DeepSeek 指南答复

默认使用确定性的本地模型接口。可通过 Compose 附加配置启用 DeepSeek 的 Anthropic 兼容接口，默认模型为 `deepseek-flash`。候选意图接近时，根据本地规则、字符向量和候选范围内的模型判断融合路由。无固定指南的咨询可以请模型在批准的查询词和指南中选择改写与排序，再通过 MCP 核验。同一角色的多个指南任务会分别检索并合成，例如同时询问取消和改期。

模型输入限于模拟指南、匹配的公开词、模拟院区与科室名称及近期行政主题。聊天原文、预约编号、证件、病历及查询日期留在本地。一轮最多两次模型调用。如果已用模型做意图消歧，检索继续使用本地改写与排序，为最终答复保留调用。接口失败时使用本地路径。查号与预约写入由应用处理，确认、取消和改期仍需要页面确认。执行记录展示模型结果、停止原因、降级和用量。

使用仓库外已有的私有密钥文件，文件只含 DeepSeek API key。下面变量填写文件路径。Compose 将文件只读挂载到挂号应用。

```powershell
$env:ECHOMIND_HOSPITAL_DEEPSEEK_SECRET_PATH = 'C:\path\to\private\deepseek-key.txt'
docker compose --env-file deployment/compose.defaults -f deployment/compose.hospital-demo.yml -f deployment/compose.hospital-deepseek.yml up --build -d --wait
Invoke-RestMethod http://127.0.0.1:8012/health
```

`/health` 返回 `chat_provider: deepseek` 表示配置已启用。发送指南问题才会产生模型用量。直接运行集成版 Python 工厂时也可设置 `ECHOMIND_HOSPITAL_PROVIDER=deepseek` 并通过进程环境提供 `DEEPSEEK_API_KEY`。要切回本地模式，使用原来的单 Compose 文件重新启动。

可选使用 `ECHOMIND_HOSPITAL_MODEL_BASE_URL` 设置兼容 API 地址，`ECHOMIND_HOSPITAL_MODEL` 设置默认模型，再通过 `ECHOMIND_HOSPITAL_INTENT_MODEL`、`ECHOMIND_HOSPITAL_NAVIGATION_MODEL`、`ECHOMIND_HOSPITAL_AVAILABILITY_MODEL`、`ECHOMIND_HOSPITAL_BOOKING_MODEL` 覆盖意图或单个角色的模型。部署方应提供该地址对应的私有凭据。原配置可直接沿用。

## 演示流程

1. 选择东院区和全科医学科，点击「查询号源」。打开「指南依据」查看本次查询的来源和执行记录。
2. 在右侧发送「那改到明天」。确认院区、科室沿用，日期刷新。展开执行记录可以看到 Redis 读到的先前轮次。
3. 也可输入「科室照旧，挪去西院，哪天还是原来那天」或「能不能晚一点？」来体验条件复用和澄清。选择一个有余量的时段并确认，刷新后可在当前会话查看确认单。
4. 点击确认单上的「取消预约」，再查号核对余量已恢复。发送「怎么退号？」可以查看相关指南原文。
5. 演示并发时，两个独立浏览器会话都选择同一个余量为 1 的时段。先确认的会话得到确认单，另一会话得到满号提示，可重新查号改选。

## 已确认预约改期

在确认单点击「改期」，查询并选择不同的时段，再点击「确认改期」。确认单编号沿用原预约。改期在同一个 Redis 事务中核验新时段余量、占用新号源、更新预约，并释放旧号源。

演示满号冲突时，用两个独立浏览器会话选择同一个仅剩一位的新时段。另一会话先完成预约后，再提交改期。改期会提示满号，原确认单仍有效，旧时段继续占用。可重新查号改选，或者退出改期。

确认单下方的「预约操作记录」展示同一笔预约的首次确认、历次成功改期以及取消。改期同时显示原时段和新时段。旧预约仅显示已保存的操作记录。

关闭页面后，可以在同一浏览器通过「恢复预约」找回已确认的模拟预约。新标签页默认开始独立会话，手动选择恢复才会切回原会话。

当前院区该科室当天没有可选时段时，查询页列出其他院区同科室、同日期的可用时段。点选备选后切换院区并重新查询余量，预约或改期仍需在确认单上确认。

## 实现

- 集成版直接启用 LangGraph 调度和 LangChain 工具执行，沿用 EchoMind 的角色执行器和结构化引用校验。同轮查号和指南请求可并行分派，由 Composer 合成。启用 DeepSeek 时，模型请求也经 LangChain 适配器发送。
- 标准 MCP stdio 子进程只读检索 ChromaDB 中的示例指南和已发布的模拟运营文档。内置指南使用固定主题与重排，扩展文档使用本地检索和版本化来源校验。预约编号、用户原话和就诊资料留在应用内。
- Booking Skills 存放在 [skills/hospital/](skills/hospital/)。修改后可调用 `POST /skills/reload` 热加载，`GET /skills` 查看已加载名称。每轮执行记录显示命中的 Skills。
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

## 模拟运营

默认部署保留普通挂号功能。需要演示指南运营和人工复核时，在仓库外准备独立的高熵运营访问令牌，并挂载其文件。令牌只放在私有文件和授权请求头中。

```powershell
$env:ECHOMIND_HOSPITAL_ADMIN_SECRET_PATH = 'C:\path\to\private\hospital-admin-token.txt'
docker compose --env-file deployment/compose.defaults -f deployment/compose.hospital-demo.yml -f deployment/compose.hospital-operations.yml up --build -d --wait
```

- `/docs` 可查看接口与请求结构。使用 `Authorization: Bearer …` 调用 `GET /operations/knowledge/stats` 查看条目、版本和 MCP 状态。使用 `POST /operations/knowledge/batch` 提交原有 `guides`，或提交 `{"documents":[{"title":"丁香走廊便民雨伞归还","content":"示例医院便民雨伞归还点设在丁香走廊。","topic":"navigation"}]}`。`POST /operations/knowledge/upload` 接受 UTF-8 `.txt`、`.md`、`.json` 文件。上传前须确认内容为可公开的模拟行政资料。发布后可在页面查询并查看版本化原文，历史引用保留原版本。
- 启用模拟运营后，可以从页面主动申请复核，也可以在对话说「抢号失败，帮我核对一下号源」。助手会补问缺少的院区、科室和日期。依赖临时失败时记录核对进度，可刷新后重试。操作员通过 `GET /operations/handoffs` 查看队列，以 `POST /operations/handoffs/{task_id}/review` 提交 `revision` 和 `decision`，用户刷新后可继续或查看终止状态。状态存在 Redis 中。复核只处理模拟行政任务，预约事务继续通过原按钮办理。

## 验证

```powershell
python -m pytest -q tests/test_hospital_demo.py tests/test_hospital_memory.py tests/test_hospital_eval.py tests/test_hospital_public_schedule.py tests/test_shenzhen_schedule.py
```

集成版启动后，用 Node.js 20+ 安装一次浏览器验收依赖：

```powershell
npm --prefix scripts/hospital-acceptance ci
npm --prefix scripts/hospital-acceptance exec -- playwright install chromium
```

之后在仓库根目录用一条命令运行验收：

```powershell
npm --prefix scripts/hospital-acceptance run acceptance
```

验收覆盖对话改日期、改期成功、并发冲突保留原预约、关页恢复、取消释放号源及跨院区查号。验收使用独立会话，并清理本次创建的模拟预约。可设置 `ECHOMIND_HOSPITAL_URL` 指向隔离实例，使用 `ECHOMIND_HOSPITAL_EXPECT_PROVIDER=local` 或 `deepseek` 核对目标模式。浏览器流程应保持零模型调用。

[固定挂号场景评测](evaluation/hospital_eval.md) 支持本地回归和显式启用的 DeepSeek 真实回归，并为每个场景记录输入、依据和实际调用。浏览器验收验证模拟预约流程，可在两种模式运行。真实模型答复的验证由固定场景评测完成。
