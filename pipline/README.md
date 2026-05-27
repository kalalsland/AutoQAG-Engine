# QAG 自动出题管线

本目录是项目的唯一出题入口。专家只需要把 PDF 放入 `QAG/extern_data/`，然后通过命令行指定数据来源、读取篇数、跳数、领域和题量，即可端到端生成问题。

## 目录约定

```text
QAG/
├── extern_data/   # 专家提供的外部 PDF
├── intern_data/   # 可选：内部 kb.db 或 kb_mvp/data/kb.db
├── output/        # 生成题目输出目录
└── pipline/       # 出题代码
```

如果 `QAG/intern_data/` 没有 `kb.db`，脚本会自动尝试使用项目中的现有知识库路径。也可以通过 `--kb-db` 或环境变量 `QAG_KB_DB` 指定。

## 对外接口

主入口：

```bash
python QAG/pipline/auto_generate_v3.py [参数]
```

核心参数：

| 参数 | 含义 | 示例 |
|---|---|---|
| `--source` | 数据来源：`internal`、`external`、`mixed` | `--source mixed` |
| `--paper-range` | 每题读取材料数量 | `--paper-range 2-3` |
| `--hops` | 跳数长度 | `--hops 1,2,3` |
| `--domains` | 出题领域 | `--domains FABS,HCFG` |
| `--num-per-domain` | 每个领域、每个 hop 出几题 | `--num-per-domain 2` |
| `--extern-dir` | 外部 PDF 目录 | 默认 `QAG/extern_data` |
| `--output-dir` | 输出目录 | 默认 `QAG/output` |
| `--dry-run` | 只打印选文计划，不调用 LLM | `--dry-run` |

## 常用命令

只用专家 PDF 生成创新发散题：

```bash
python QAG/pipline/auto_generate_v3.py ^
  --source external ^
  --hops 4 ^
  --paper-range 2 ^
  --domains FABS,HCFG,MECH,POPT ^
  --num-per-domain 3
```

只用内部 KB 生成简单事实题：

```bash
python QAG/pipline/auto_generate_v3.py ^
  --source internal ^
  --hops 1 ^
  --paper-range 1 ^
  --domains FABS,HCFG,MECH,POPT ^
  --num-per-domain 2
```

内部 KB + 专家 PDF 混合生成主题概括 / 多跳推理题：

```bash
python QAG/pipline/auto_generate_v3.py ^
  --source mixed ^
  --hops 2,3 ^
  --paper-range 2-3 ^
  --domains FABS,HCFG,MECH,POPT ^
  --num-per-domain 2
```

生成前预览选文计划：

```bash
python QAG/pipline/auto_generate_v3.py --source mixed --hops 1,2,3 --dry-run
```

## 题型映射

| hop | 题型 | 说明 |
|---:|---|---|
| 1 | 简单事实检索 | 单一证据锚点即可回答 |
| 2 | 多跳逻辑推理 | 串联 2 个知识节点或多篇材料 |
| 3 | 主题概括类 | 归纳技术路线、趋势、局限或演化逻辑 |
| 4+ | 创新发散题目 | 开放工程约束、方案设计、悖论识别 |

## PDF 读取说明

当前默认使用 PyMuPDF 读取文本型 PDF。若后续遇到扫描版 PDF、复杂表格或图片公式，可接入 PaddleOCR / PaddleX 做 OCR 和版面解析增强。参考仓库：

```text
https://github.com/PaddlePaddle/PaddleOCR.git
```

## 输出

每道题保存为 JSON，按题型和难度写入 `QAG/output/` 子目录，同时生成 `generation_manifest.json`。

生成后可用 QAG 内置评测入口检查质量：

```bash
python QAG/pipline/evaluation.py
python QAG/pipline/evaluation.py --with-llm-judge --model gpt5.5
```
