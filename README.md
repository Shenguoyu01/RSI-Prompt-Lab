# RSI-Prompt-Lab

在 SST-5 和 ARC-Challenge 上分别更新编辑策略 H 与任务提示 P。统一入口为 `run.py`，搜索主循环在 `rsi/search.py`。

## 客户端与离线检查

使用 Python 3.11 的独立环境。`requirements.txt` 仅含客户端依赖，离线安装可指定本地轮子目录。

```text
python -m pip install -r requirements.txt
python -B run.py --help
python -B run.py check
python -B run.py plan --task sst5
python -B run.py plan --task arc_challenge
```

`check` 只查资源和成员索引，`plan` 只打印计划。仓库的 `data/*/members.json` 记录来源、版本和有序成员。原文、标签、权重需另备。请先确认使用权限，遵守来源许可和引用要求，保留原始字节。

- [Stanford SST](https://github.com/stanfordnlp/sentiment-treebank/tree/fa0a89e0cabf5eac3ff4e1d27551fad4046ec012) 放入 `../raw/fiveclass/train.txt`。
- [AI2 ARC](https://huggingface.co/datasets/allenai/ai2_arc/tree/210d026faf9955653af8916fad021475a3f00453/ARC-Challenge) 需要以下三个文件。
  - `../raw/ARC-Challenge/train-00000-of-00001.parquet`
  - `../raw/ARC-Challenge/validation-00000-of-00001.parquet`
  - `../raw/ARC-Challenge/test-00000-of-00001.parquet`

在仓库外尚不存在的目录还原分区，再用 `check --data` 验证实际内容。

```text
python -B run.py prepare --raw ../raw --data ../parts
python -B run.py check --data ../parts
```

每任务 F/V/G 为 64/200/96，Fq/E/T 为 48/200/600。搜索只读前三个分区。SST-5 的 T 为训练材料内部留出。

## 推理服务须另备

原研究用 vLLM 0.8.5.post1、Qwen/Qwen2.5-7B-Instruct、BF16、8192 上下文与同版聊天模板。按 `config/experiment.json` 的 `revision` 核对权重。服务须支持 `POST /v1/chat/completions`、`seed` 和 `usage`，返回的 `model` 须与配置完全一致。加载本地权重路径时请设置服务别名 `--served-model-name Qwen/Qwen2.5-7B-Instruct`。

客户端连接 `127.0.0.1`。请在运行进程的环境中设置 `RSI_PORT=<本机服务端口>` 和 `RSI_API_KEY=<本机服务密钥>`，不要提交密钥。Windows 客户端离线检查不验证服务或权重。

## 真实运行须另行授权，会消耗推理资源

最小命令只演示单任务四轮搜索，自动补 C 首轮供 X、D 共享。X 用 H₀ 修改上一生效 H，D 用上一生效 H 修改自身。任务可换为 `arc_challenge`，种子可选 5、10、15、20、25。

```text
python run.py search --task sst5 --seed 5 --groups X D --data ../parts --out ../pair --budget 3500 --execute
```

完整流程先做两个任务的全组全种子搜索。局部与门控组共享 X-L 首轮。B 单独运行。A 只测 P₀，在联合终测中自动包含。以下后三种模式各自读取同一对完整搜索检查点。fork 另需原版 `tokenizer.json`，配置文件不能替代。

```text
python run.py search --task sst5 --groups all --seed all --data ../parts --out ../s --budget 94436 --execute
python run.py search --task arc_challenge --groups all --seed all --data ../parts --out ../a --budget 94436 --execute
python run.py joint --sst5 ../s --arc ../a --data ../parts --out ../joint --budget 104958 --execute
python run.py versions --sst5 ../s --arc ../a --data ../parts --out ../versions --budget 73848 --execute
python run.py fork --sst5 ../s --arc ../a --data ../parts --tokenizer ../tokenizer.json --out ../fork --budget 65500 --execute
```

预算是各次运行的物理请求硬上限。versions 上限为 73,848，新轨迹产生更多不同提示时可能在打开 E 前停止。每次使用新的外部输出目录，只有 `complete.json` 表示完成。创建空文件 `STOP` 可阻止新派发，已发请求可能继续。停止后不自动续跑。

## 读取结果

- `trace.jsonl` 记录执行者、目标、生效 H 和候选分数，`links.json` 追踪跨轮继承，`checkpoint.json` 保存后续评价所需的冻结状态。
- fork 的 `gate.json` 按 `proposals` 中 `status == "changed"` 的逻辑位置统计 `section`、`evidence_id`。包括合法但被拒的提议，共享来源分别计数。其余提议两字段为 null。门控决定另见 `decisions`。
- joint 完成九策略交付后测 E，再测冻结的 P₀ 和 P₄。versions 测 H₀ 和六组逐版策略。两批 `E.json` 的 `bridge` 按任务、种子、Q 配对 H₀ 与本地六组 H₄，比较有序摘要。两目录各有兼容的 `complete.json` 和 `E.json` 后可只读比较，无需推理。

```text
python -B -c "from rsi.evaluation import compare_batches; print(compare_batches('../joint','../versions'))"
```

`coverage` 为配对数，`first` 统计最早可见差异。`E_raw_same_correct` 统计首差为求解回复且总正确数相同的位置。`none` 仅表示核对字段相同。首差不能确定原因，旧输出缺少的摘要无法补回。历史工单与研究账本未随包提供。论文数值来自已完成实验，后续生成可能不同。输出含策略文本，请在仓库外私存，不要整体发布。
