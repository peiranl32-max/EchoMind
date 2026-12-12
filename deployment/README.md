# 统一应用部署

`deployment/docker-compose.yml` 是通用应用的部署定义，固定 MCP stdio，默认使用已安装并验证的 `echomind-mcp:installed-20261117`。只管理 EchoMind 应用，Redis、ChromaDB 和既有 Docker 网络视为外部基础设施，不因应用更新而重建。

## 日常操作

在项目根使用可用的 Python（脚本仅需标准库）运行：

```powershell
python deployment/manage.py plan
python deployment/manage.py up
python deployment/manage.py status
```

此电脑 Windows 的 `python` 命令是占位入口，可使用已确认可用的解释器：

```powershell
& 'D:/anaconda/envs/minimind/python.exe' -B deployment/manage.py up
```

- `plan`：从当前容器生成不含密钥的 `deployment/local.settings.json`，记录镜像、现有网络、端口和四个绑定路径，并执行 Compose `config --quiet`。
- `up`：只运行应用服务，使用 `--no-deps --no-build --pull never --wait`；已由同一 Compose 项目管理时可重复执行。第一次接管手动容器会将它保留为 `echomind-app-pre-compose-20261117`，失败自动恢复该容器。
- `status`：显示镜像、健康状态和 Compose 项目/服务标签，不输出环境变量。
- `rollback`：恢复接管前的 MCP 应用容器，不删除卷、不操作数据库容器。这是部署接管的回退，不是关闭 MCP。原先启用 MCP 前的容器也保留在 Docker 中，本轮不删除。

首次接管后的持久管理项目名为 `echomind-mcp`，服务名为 `echomind`，容器名仍为 `echomind-app`，端口仍为 8000。应用的 restart 策略为 unless-stopped。

## 凭据、路径与配置

脚本从当前容器安全继承现有配置值，只在进程内存和子进程环境中传递，密钥不进入命令行、生成文件或输出；不读取 `.env` 文件。Compose 显式指定只有注释的 `deployment/compose.defaults`，避免隐式载入其他目录的 `.env`。脚本不执行会输出展开密钥的 `docker compose config`，只使用 `config --quiet`。

若当前容器已被删除，脚本需从调用进程获得模型凭据和 Redis URL；它不会把密钥保存下来供未来恢复。不要把密钥粘贴到聊天、脚本或命令行参数中。

local.settings.json 仅保存非敏感部署信息，已在部署目录的 .gitignore 和 .dockerignore 中排除。现有数据/评测/logs 路径从正在运行的容器读取，未迁移到新目录；Skills 维持当前源码目录的只读挂载。所有绑定都禁用自动创建宿主目录，路径错了会失败，避免悄悄出现一套空存储。

MCP 模式由 Compose 固定；模型、API 地址、Redis 连接及已用开关继承当前容器，LangChain/LangGraph 默认 native，不在本轮顺便启用。镜像 tag 可在 local.settings.json 中明确更新；up 不会从互联网拉取或悄悄构建另一版本。

## 构建与基础设施

`deployment/Dockerfile` 默认启用 `ECHOMIND_INSTALL_MCP=true`，安装 `requirements/requirements-mcp.txt` 并运行 `pip check`。从仓库根目录构建时使用 `docker build --file deployment/Dockerfile --target production -t echomind:local .`。可选 `ECHOMIND_INSTALL_AGENT_RUNTIME=true` 才安装三个角色与 LangGraph 的完整运行时；原 `ECHOMIND_INSTALL_LANGCHAIN` 模型接口开关仍保留。部署时启用框架前须确保镜像含对应依赖。

本轮直接复用已经安装、通过测试的镜像，没有重新解析并升级全部业务依赖。Dockerfile 构建分支已更新；未来需要重建时先准备新 tag 并验证，避免覆盖正在使用的安装镜像。镜像构建排除全部 data、日志、工作产物、旧 .bak 和本地部署设置。

`compose.infrastructure.yml` 仅保存原基础服务定义作为参考，不是日常应用启动入口。通用应用配置在本目录的 `docker-compose.yml`，依赖现有外部网络和存储。直接运行 Compose 需要显式提供凭据和挂载变量，缺失时会在配置校验阶段失败；日常使用上述管理脚本，避免裸跑旧命令。

## 验证范围

离线部署测试：`python deployment/test_manage.py`（测试配置解析需 PyYAML）。覆盖路径/凭据分离、显式 env-file、缺配置失败、仅接管一次、幂等入口、失败恢复、不删除卷及 MCP/外部存储配置。

实际部署验证只检查服务健康、MCP 驻留进程/协议发现、Compose 标签、容器 ID 和挂载；不调用模型，不导入文档，不覆盖 baseline，不重建 Redis/ChromaDB。当前应用仍使用既有知识库，不作为冻结评测快照。

可选路由观察：先构建包含本轮源码的新镜像，再在非敏感 local.settings.json 增加 routing_log_dir（空字符串关闭，或 /app/logs/ 下的独立子目录）。此设置仅控制日志，不调整路由或模型配置。默认关闭；本轮未更新运行镜像。
