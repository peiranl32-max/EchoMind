# 客服意图识别离线对照

在同一批本地模型输出上比较仅用 LLM 和 EchoMind 当前的三路融合。标注集包含 60 条中文模拟客服消息，覆盖 16 类意图。F01–F33 沿用固定回归集 v1.0.0 的独立意图样本和标签，N01–N27 是补充标注的近义、否定、多意图和边界样本。含多个请求时按明确优先项标注。与识别器模板逐字匹配的样本数为 0。该实验衡量客服意图分类，门诊演示有自己的导航路由。

| 样本范围 | 仅用 LLM 正确数与准确率 | 仅用 LLM 95% Wilson 区间 | 三路融合正确数与准确率 | 三路融合 95% Wilson 区间 |
| --- | ---: | ---: | ---: | ---: |
| 固定回归 F01–F33 | 17/33（51.52%） | 35.22%–67.50% | 19/33（57.58%） | 40.81%–72.76% |
| 补充标注 N01–N27 | 20/27（74.07%） | 55.32%–86.83% | 20/27（74.07%） | 55.32%–86.83% |
| 合计 | 37/60（61.67%） | 49.02%–72.91% | 39/60（65.00%） | 52.36%–75.83% |

配对后，三路融合独自判对 2 条，仅用 LLM 独自判对 0 条。F08 从宽泛的 `query` 细化到 `logistics`，F11 从 `billing` 细化到 `payment_issue`。两条变化都来自固定回归组，补充组正确数相同。总体准确率相差 3.33 个百分点，Macro-F1 分别为 0.5751 和 0.5942。Wilson 区间描述每种方案的准确率，无法直接用于推断两种方案的配对差异。只有两条样本改变了正确性，结果以描述性对照为限。

仅用 LLM 直接采用模型的标签。融合使用相同的原始标签和置信度，再调用现有识别器的投票、阈值与细粒度规则。权重保持 0.7 / 0.2 / 0.1，阈值保持 0.5。准确率和 Macro-F1 由现有 `IntentEvaluator` 计算，Macro-F1 的类别集合按标注及预测的并集确定。

这里使用 Qwen 2.5 1.5B，60 条输出自报置信度在 0.90 至 1.00 之间，置信度未经校准。样本来自既有合成场景及补充标注，结果仅支持在该数据和模型上继续检验这套融合方案。两条收益都来自细分类规则，无法由这轮对照单独归因给三条权重，也不代表其为最优值。

## 复算与重采集

安装项目依赖后，从仓库根目录执行。复算读取 [标注集](intent_cases.json) 和 [已采集的模型标签及置信度](intent_predictions.json)，本地计算三路融合及报告。无需模型服务或密钥。

```sh
python -m evaluation.intent_benchmark --output intent-report.json
```

如需重新推理，可下载 [Qwen2.5-1.5B-Instruct GGUF Q4_K_M](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/tree/91cad51170dc346986eccefdc2dd33a9da36ead9) 并使用本地 llama.cpp。首次采集用 llama.cpp b13146（ade310008），模型文件和数据指纹已记录在预测夹具中。采集沿用当前 `_llm_recognize` 的提示，通过 JSON schema 约束输出格式，温度设为 0，种子设为 42。两种方案共用每条消息的一次模型输出。

```sh
llama-server -m qwen2.5-1.5b-instruct-q4_k_m.gguf --alias qwen2.5-1.5b-instruct-q4_k_m --host 127.0.0.1 --port 8017 -c 4096 --parallel 1
```

```sh
python -m evaluation.intent_benchmark --capture-url http://127.0.0.1:8017/v1/chat/completions --model qwen2.5-1.5b-instruct-q4_k_m --predictions new-intent-predictions.json --output new-intent-report.json
```
