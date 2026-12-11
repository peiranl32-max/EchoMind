# EchoMind 门诊预约导航演示

用户选择院区、科室和日期，查询模拟号源、选择时段、确认预约、改期或取消。查号后输入「那改到明天」，助手沿用院区和科室，更新查询日期和号源。科室由用户选择。

## 启动集成版

在 EchoMind 仓库根目录运行。Compose 会构建挂号服务依赖镜像，启动独立的 Redis 和 ChromaDB，并从当前项目加载挂号源码。首次构建需要访问镜像和 Python 包仓库，无需模型密钥。

```powershell
docker compose --env-file deployment/compose.defaults -f deployment/compose.hospital-demo.yml up --build -d --wait
```

打开 <http://127.0.0.1:8012/>。Redis 和 ChromaDB 仅供本演示的容器网络访问，数据存放在该 Compose 项目的独立卷中。可设置 `ECHOMIND_HOSPITAL_PORT` 更改本地端口。停止时运行 `docker compose --env-file deployment/compose.defaults -f deployment/compose.hospital-demo.yml stop`，保留模拟预约和指南。

需要单独看无依赖服务的本地原型时，可运行 `python -m uvicorn api.hospital_demo:app --host 127.0.0.1 --port 8013`。该模式用进程内数据和关键词查找，和集成版的数据各自独立。

## 演示流程

1. 选择东院区和全科医学科，点击「查询号源」。打开「指南依据」查看本次查询的来源和执行记录。
2. 在右侧发送「那改到明天」。确认院区、科室沿用，日期刷新。展开执行记录可以看到 Redis 读到的先前轮次。
3. 选择一个有余量的时段并确认。页面显示模拟预约编号和状态。刷新页面后，仍可通过当前会话查看确认单。
4. 点击确认单上的「取消预约」，再查号核对余量已恢复。发送「怎么退号？」可以查看相关指南原文。
5. 演示并发时，两个独立浏览器会话都选择同一个余量为 1 的时段。先确认的会话得到确认单，另一会话得到满号提示，可重新查号改选。

## 已确认预约改期

在确认单点击「改期」，查询并选择不同的时段，再点击「确认改期」。确认单编号沿用原预约。改期在同一个 Redis 事务中核验新时段余量、占用新号源、更新预约，并释放旧号源。

演示满号冲突时，用两个独立浏览器会话选择同一个仅剩一位的新时段。另一会话先完成预约后，再提交改期。改期会提示满号，原确认单仍有效，旧时段继续占用。可重新查号改选，或者退出改期。

确认单下方的「预约操作记录」展示同一笔预约的首次确认、历次成功改期以及取消。改期同时显示原时段和新时段。旧预约仅显示已保存的操作记录。

当前院区该科室当天没有可选时段时，查询页列出其他院区同科室、同日期的可用时段。点选备选后切换院区并重新查询余量，预约或改期仍需在确认单上确认。

## 实现

- 预约领域角色通过 EchoMind 现有 `AgentOrchestrator` 调度。三个角色沿用 `BaseAgent` 工具循环和结构化引用校验。演示使用确定性的本地模型接口，每轮执行真实检索，付费模型调用为零。
- 现有 `KnowledgeBase` 读写独立的 ChromaDB 挂号指南集合。向量由本地字符特征计算。输出中的每条引用都可回查模拟指南原文。预约服务提供实际模拟号源和状态。
- Redis 按随机会话 ID 存放预约条件，并沿用 EchoMind 的工作记忆格式记录近期办理轮次。模型任务收到的是办理记录和当前条件。工作记忆记录由服务生成，用户自由输入不会写入工作记忆。
- Redis 事务一起提交预约状态与余量。确认时再次检查号源，重复确认和取消不会重复扣减或释放。聊天只修改查询条件，确认、改期及取消通过对应按钮执行。改期请求包含原时段与预约修订号，防止旧页面覆盖已更新的预约。

示例中的指南、院区、号源和确认单均属模拟。页面不要求填写就诊人资料。

## 验证

```powershell
python -m pytest -q tests/test_hospital_demo.py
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

验收覆盖对话改日期、改期成功、并发导致改期失败后保留原预约、取消释放号源、操作记录和跨院区查号。验收使用独立会话，并清理本次创建的模拟预约。可用 `ECHOMIND_HOSPITAL_URL` 指定其他本地实例。
