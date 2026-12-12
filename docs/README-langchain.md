# EchoMind LangChain model integration

This optional integration routes General, Technical and Billing model calls
through the real LangChain `BaseChatModel.ainvoke()` and `bind_tools()` interfaces.
It reuses the injected Anthropic-compatible SDK client, model name, base URL and
credentials. It does not construct a second client or load `.env` itself.

## Scope

```text
/chat -> existing memory and intent recognition -> existing router
      -> existing Agent tool loop
      -> LangChain messages / bound tool schemas / EchoMindChatModel.ainvoke
      -> existing SDK -> provider
      -> AIMessage -> existing completion/protocol checks
      -> existing whitelist and tool handlers -> next model turn
```

The native backend is the default. Intent recognition, query rewriting, reranking,
Composer, Judge and memory model calls retain their existing SDK paths. Escalation
is deterministic and does not gain a model call. This is a model-layer integration,
not by itself a migration to `create_agent`. A separate, optional GeneralAgent
execution-loop migration is documented in [README-general-runtime.md](README-general-runtime.md).
Billing and Technical now support the same shared runtime; see [README-role-runtime.md](README-role-runtime.md).

Existing routing, Skills, shared fields, evidence references, result rendering,
tool permissions and the three-model-turn limit are retained. Both backends use
the same prompt and tool definitions. The integration adds no retries or recovery
calls; the injected SDK's own retry policy still applies. LangChain caching and
automatic LangSmith tracing are disabled for the application bridge.

## Installation and selection

Use a separate environment for testing. From the project root:

```powershell
python -m pip install -r requirements/requirements-langchain.txt
$env:ECHOMIND_AGENT_BACKEND = "langchain"
```

Set this variable **before constructing agents / starting the application** in
your existing isolated environment. No new credential variables are required.
Setting it in a terminal does not change an already-running process. Return to
the native backend with `ECHOMIND_AGENT_BACKEND=native` and restart that test
process. Missing LangChain dependencies or an invalid backend name raise a clear
startup error; there is no silent switch to native after an invocation fails.

Optional Docker image build (builds an image only, does not start services):

```powershell
docker build --file deployment/Dockerfile --build-arg ECHOMIND_INSTALL_LANGCHAIN=true --target production -t echomind:langchain .
```

Pass `ECHOMIND_AGENT_BACKEND=langchain` to a new isolated container using that
image. Existing Compose does not automatically forward arbitrary host variables;
an explicit container environment setting is required. Default Docker builds
continue to install only requirements/requirements.txt. Do not reuse production storage or
overwrite an evaluation baseline for an integration test.

## Offline verification

Install pytest in the test environment as well. Run from the project root:

```powershell
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD = "1"
$env:ECHOMIND_AGENT_BACKEND = "native"
python -B -m pytest -p no:cacheprovider -q tests
$env:ECHOMIND_AGENT_BACKEND = "langchain"
python -B -m pytest -p no:cacheprovider -q tests
```

Full-suite collection requires optional LangChain dependencies because its tests
exercise the actual package; missing dependencies do not silently skip coverage.
The new tests use fake SDK results and the existing fake Redis /chat fixture.
They check payload parity, mixed ToolMessage/text ordering, tool-call IDs,
whitelist/argument validation, truncation, loop budget, exceptions, usage and
shared fields across three actual /chat requests. They prove interface and
program behavior, not the quality or obedience of real model answers.

## Interface limitations

EchoMindChatModel is async-only. bind_tools currently accepts the project's native
`{name, description, input_schema}` dictionaries and LangChain BaseTool instances; arbitrary Python functions and
Pydantic tool classes are not supported by this first version. It preserves
Anthropic-compatible content blocks, stop_reason and provider_usage. It does not
promise cross-provider interchangeability or streaming. Full GeneralAgent execution
is controlled separately by ECHOMIND_GENERAL_EXECUTOR, not this model-interface switch. Unknown provider blocks are retained rather than silently discarded.

No real provider round-trip, performance comparison or production deployment is
validated by offline tests. Existing memory-compression and concurrency issues
are outside this change.
