# MathSeek

<p align="center">
  <strong>参考 <a href="https://github.com/approach0">Approach0</a> 设计的轻量级数学公式搜索引擎</strong><br/>
  支持 LaTeX 算子树（OPT）结构检索 + 中英双语全文检索（SQLite FTS5）+ 可选向量 RRF 混合排序
</p>

---

## 为什么做 MathSeek？

普通搜索引擎只把 LaTeX 当作普通字符串，导致：
- 搜 `\sum_{n=1}^\infty \frac{1}{n^2}` 匹配不到写着 `\sum_{k=1}^\infty \frac{1}{k^2}` 的回答；
- 搜 `x^2 + y^2 = r^2` 匹配不到 `a^2 + b^2 = c^2` 或 `c^2 = b^2 + a^2`；
- 搜 `\frac{\sin x}{x}` 很难精准定位到它作为子结构出现的狄利克雷积分 `\int_0^\infty \frac{\sin x}{x}\,dx = \frac{\pi}{2}`。

**MathSeek** 参考 Approach0 的核心思想，把 LaTeX 解析为**算子树（Operator Tree, OPT）**，通过归一化与叶到根路径（leaf-root paths）倒排索引，单文件 SQLite 即可运行，无需 ElasticSearch、Docker 或 Node.js。

## 核心特性

- **LaTeX 容错解析 & 算子树（OPT）**：纯 Python 递归下降解析器，支持 `\frac`、`\sqrt`、上下标、`\sum`/`\int`/`\prod`/`\lim`、三角/对数函数、希腊字母、`\mathbb`/`\mathcal`、`\binom`、`\begin{...}` 环境等，遇到未知宏自动降级不崩溃。
- **结构归一化与跨变量匹配**：
  - 结合律扁平化（`+`、`*`）、交换律规范排序（`a + b` = `b + a`、`a >= b` = `b <= a`）。
  - **分式代数归一化**：`a * (b / c) → (a * b) / c` 与嵌套分式化简，因此 `\ln(x)\frac{\ln(1+x)}{1+x^2}` 与 `\frac{\ln x \ln(1+x)}{1+x^2}` 精准等价（相似度 `1.0`）。
  - Alpha 重命名（`x^2 + y^2 = r^2` 命中 `a^2 + b^2 = c^2`）。
  - 子树指纹与叶到根路径（`E:` 精确路径、`A:` 抽象路径、`S:`/`T:` 子树哈希），支持子结构检索与算子加权。
- **中英双语全文检索**：基于 SQLite FTS5，内置 CJK 二元切分（bigram）+ 英文分词，零外部 C 扩展依赖即可检索中文数学内容。
- **可选向量检索 & RRF 混合排序**：
  - 支持 **OpenAI 兼容接口**（OpenAI / SiliconFlow / Ollama / vLLM 等，纯标准库 `urllib.request`，无需额外 SDK）。
  - 支持 **本地 `sentence-transformers`**（如 `BAAI/bge-m3`、`tbs17/MathBERT`）。
  - 支持 **Reciprocal Rank Fusion (RRF)** 融合结构公式、BM25 文本、稠密向量三路召回，并在结果中透明展示各路分项得分。
- **多数据源导入**：
  - **Math Stack Exchange (MSE) / MathOverflow**：官方 Stack Exchange API v2.3 与 Internet Archive `Posts.xml` 流式解析（内存安全）。
  - **知乎（合规本地导入）**：支持导入用户自己导出/保存的 JSON / JSONL / Markdown / HTML（自动将 `<img eeimg="1" alt="...">` 转为 `$...$` LaTeX）。*本项目不绕过任何网站的登录墙、验证码或反爬机制。*
  - **通用 JSON / JSONL & REST API**：方便接入 arXiv、AoPS、ProofWiki 或个人数学笔记。
- **开箱即用的 Web UI & CLI**：FastAPI + KaTeX 实时公式预览 + 浅色/深色主题 + **OPT 算子树在线检查器**。

## 快速开始

### 1. 安装

要求 Python >= 3.9（内置 SQLite FTS5）。

```bash
git clone https://github.com/Gavin-LingMing/mathseek.git
cd mathseek
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install --upgrade pip setuptools wheel
pip install -e .
```

### 2. 初始化示例索引并启动

```bash
# 加载内置的 31 篇 MSE / MathOverflow / 知乎示例问答（157 条公式）
mathseek init --with-sample

# 启动 Web 服务
mathseek serve
```

浏览器打开 **http://127.0.0.1:8000** 即可体验。

### 3. 命令行检索与 OPT 检查

```bash
# 跨变量检索（n 命中 k）
mathseek search '\sum_{n=1}^\infty \frac{1}{n^2}'

# 中英混合检索
mathseek search '高斯积分 $\int_{-\infty}^\infty e^{-x^2} dx$'

# 仅筛选知乎结果
mathseek search '巴塞尔问题' --source zhihu

# 查看公式解析后的算子树与路径特征
mathseek parse '\int_0^\infty \frac{\sin x}{x} dx = \frac{\pi}{2}'
```

## 导入更多真实数据

### Math Stack Exchange / MathOverflow（官方 API）

```bash
# 拉取 MSE 高赞前 100 题（无需 API key 每日限 300 次请求）
mathseek ingest se-api --site math --pages 2 --page-size 50 --sort votes

# 拉取 MathOverflow 高赞前 50 题
mathseek ingest se-api --site mathoverflow --pages 1 --page-size 50 --sort votes
```

### Stack Exchange 官方 XML Dump（全量离线导入）

从 [Internet Archive Stack Exchange Dump](https://archive.org/details/stackexchange) 下载 `math.stackexchange.com.7z` 或 `mathoverflow.net.7z` 并解压出 `Posts.xml`：

```bash
# 流式导入（示例：前 10,000 条且赞数 >= 5 的问题）
mathseek ingest se-xml /path/to/Posts.xml --site math --limit 10000 --min-score 5
```

### 知乎本地导出（JSON / JSONL / Markdown / HTML）

```bash
# 导入单个文件或整个目录（自动识别 .json / .jsonl / .md / .html）
mathseek ingest zhihu /path/to/my-zhihu-exports/
```

Markdown 示例（支持简单 YAML frontmatter）：

```markdown
---
title: 欧拉恒等式笔记
url: https://www.zhihu.com/question/123456
tags: [复变函数, 欧拉]
---
核心公式：$e^{i\pi} + 1 = 0$。
```

保存的知乎 HTML 中的 `<img eeimg="1" alt="...">` 会自动还原为 `$...$` 并进入公式索引。

## 启用可选向量检索（RRF 混合模式）

复制 `.env.example` 为 `.env` 或导出环境变量：

### 方式 A：OpenAI 兼容 API（OpenAI / Ollama / SiliconFlow / vLLM 等）

```bash
export MATHSEEK_EMBED_PROVIDER=openai
export MATHSEEK_EMBED_BASE_URL=https://api.openai.com/v1
export MATHSEEK_EMBED_API_KEY=sk-...
export MATHSEEK_EMBED_MODEL=text-embedding-3-small

mathseek embed
mathseek serve
```

### 方式 B：本地 `sentence-transformers`

```bash
pip install -e ".[dense]"
export MATHSEEK_EMBED_PROVIDER=sentence-transformers
export MATHSEEK_ST_MODEL=BAAI/bge-m3

mathseek embed
mathseek serve
```

## 项目架构

```text
src/mathseek/
├── math/
│   ├── extractor.py     # 从混合文本/HTML/查询中提取 LaTeX 公式（含知乎 eeimg）
│   ├── parser.py        # 容错 LaTeX 分词器与递归下降解析器 -> OPTNode
│   ├── normalize.py     # 结合律扁平化、交换律排序、Alpha 重命名、符号抽象
│   └── paths.py         # Approach0 风格叶到根路径 & 子树指纹提取与加权打分
├── index/
│   ├── tokenizer.py     # 中英双语分词（CJK bigram + 英文标准化）
│   ├── embeddings.py    # 可插拔向量接口（OpenAI 兼容 / sentence-transformers / hashing）
│   └── store.py         # SQLite 索引（FTS5 + 公式路径倒排 + 向量）与 RRF 混合检索
├── ingest/
│   ├── base.py          # 通用 JSON / JSONL 导入
│   ├── stackexchange.py # 官方 Stack Exchange API v2.3 与流式 Posts.xml 导入
│   └── zhihu.py         # 知乎本地导出（JSON/Markdown/HTML）合规导入
├── web/
│   ├── app.py           # FastAPI 服务与 REST API（含联网兜底与导入接口）
│   └── static/          # 前端页面（KaTeX 渲染、实时预览、OPT 树检查、导入弹窗）
├── web_search.py        # 外部搜索 API 适配（SearXNG/Serper/Tavily/Google CSE/Bing）与兜底链接
└── cli.py               # 命令行入口
```

## 启用可选联网检索兜底（知乎 / MSE / MathOverflow）

MathSeek 默认仅检索本地 SQLite 索引。当本地库未收录某道新题或知乎回答时：

- **零配置**：结果页自动提示低匹配，并提供一键跳转 **Approach0 / Google / Bing**（自动附带 `site:zhihu.com`、`site:math.stackexchange.com`、`site:mathoverflow.net` 与清洗后的公式关键词）。
- **配置外部搜索 API（站内实时检索 + OPT 二次重排）**：通过程序专用搜索接口实时拉取结果，用 OPT 算子树重排后直接显示在页面底部，每条支持一键 **「+ 收录到本地库」**。

### 支持的搜索服务

| 服务 | `MATHSEEK_WEB_SEARCH_PROVIDER` | 说明 | 所需变量 |
| --- | --- | --- | --- |
| **Serper**（推荐） | `serper` | 背后为 Google 搜索，注册 [serper.dev](https://serper.dev) 送免费额度，搜 MSE / MathOverflow 效果好 | `MATHSEEK_WEB_SEARCH_API_KEY` |
| **Tavily** | `tavily` | 面向开发者的搜索 API，[tavily.com](https://tavily.com) 提供每月免费额度 | `MATHSEEK_WEB_SEARCH_API_KEY` |
| **Bing** | `bing` | 微软 Bing Web Search API | `MATHSEEK_WEB_SEARCH_API_KEY` |
| **Google CSE** | `google_cse` | Google Programmable Search Engine | `MATHSEEK_WEB_SEARCH_API_KEY`、`MATHSEEK_WEB_SEARCH_CX` |
| **SearXNG** | `searxng` | 开源自建元搜索引擎（可同时聚合多个引擎，无需第三方 Key） | `MATHSEEK_WEB_SEARCH_URL` |

### 使用 `.env` 自动配置（推荐）

`mathseek serve` 启动时会自动读取当前目录下的 `.env` 文件（`.env` 已加入 `.gitignore`，**切勿将包含真实 API Key 的 `.env` 提交到公开仓库**）：

1. 复制模板：
   ```bash
   cp .env.example .env
   ```
2. 编辑 `.env`（以 Serper 为例）：
   ```env
   MATHSEEK_DB_PATH=mathseek.db
   MATHSEEK_WEB_SEARCH_PROVIDER=serper
   MATHSEEK_WEB_SEARCH_API_KEY=你的_SERPER_API_KEY
   ```
   如果使用自建 SearXNG：
   ```env
   MATHSEEK_WEB_SEARCH_PROVIDER=searxng
   MATHSEEK_WEB_SEARCH_URL=http://localhost:8080
   ```
3. 重启服务：
   ```bash
   mathseek serve
   ```
4. 打开 `http://127.0.0.1:8000/`，右上角出现 **`· 联网: serper`** 即配置成功。本地最高匹配度较低（`< 0.35` 或无结果）时会自动触发联网检索，也可手动点击 **「联网实时检索」** 按钮。

> 如果想临时覆盖 `.env`，直接在命令前传环境变量即可，例如：`MATHSEEK_WEB_SEARCH_PROVIDER=tavily MATHSEEK_WEB_SEARCH_API_KEY=你的key mathseek serve`。

## 网页端直接导入数据

点击页面右上角 **「+ 导入数据」**，支持三种方式：
1. **粘贴单篇**：直接输入标题、来源、链接与含 `$...$` 的正文。
2. **上传文件**：在浏览器 `Cmd+S` / `Ctrl+S` 保存知乎回答为 HTML 后直接上传（自动还原 `<img eeimg="1">` 公式），也支持 `.md` / `.json` / `.jsonl`。
3. **在线拉取 MSE / MathOverflow**：一键通过官方 Stack Exchange API 拉取高赞/活跃/热门或指定标签题目入库。

## REST API

- `GET /api/health` — 健康检查
- `GET /api/stats` — 索引统计（文档数、公式数、路径数、向量数、各来源分布）
- `GET /api/search?q=...&mode=hybrid&source=all&limit=20` — 本地检索接口（附带 `low_confidence` 与 `fallback_links`）
- `GET /api/web-search?q=...&source=zhihu&limit=10` — 调用已配置的外部搜索 API 并用 OPT 重排
- `POST /api/parse` — 解析 LaTeX 并返回 OPT 树及路径特征
- `POST /api/ingest` — 批量写入 JSON 文档
- `POST /api/ingest/file` — 上传解析 `.html` / `.md` / `.json` / `.jsonl`
- `POST /api/ingest/se` — 从 Stack Exchange 官方 API 拉取并入库

## 常见问题（FAQ）

### 1. 为什么原版 Approach0 能直接搜到几十万道题？
原版 Approach0 并不是在搜索时实时爬取全网，而是作者在服务器上**提前下载并离线索引**了 MSE、MathOverflow 等平台的公开全量数据包（`Posts.xml` 解压后通常超过 10 GB）。你也可以按上文「Stack Exchange 官方 XML Dump」章节下载全量 dump 并运行 `mathseek ingest se-xml`，再配合 Serper 联网兜底即可获得相近覆盖率。

### 2. 为什么配了 Serper（Google）或用 Bing 还是搜不到某些知乎新回答？
知乎对近年较新的回答（如 19 位 ID 页面）设置了严格的登录墙与反爬策略，**连 Google 和 Bing 本身往往都没有收录这些页面**（用 `"问题ID"` 精确搜索也返回 0 条）。因此任何依赖外部搜索引擎的接口都无法召回未被收录的页面。
- **MSE / MathOverflow**（全网公开）：Serper 联网 + 官方 API / `Posts.xml` 即可稳定覆盖。
- **知乎**（封闭生态）：建议在你自己已登录浏览器浏览到好回答时，按 `Cmd+S` / `Ctrl+S` 保存为 HTML，通过右上角 **「+ 导入数据 → 上传文件」** 或 `mathseek ingest zhihu` 沉淀为你的本地私人数学题库——入库后即可不受反爬和收录限制，支持跨变量 OPT 精准秒搜。

### 3. API Key 会泄露到 GitHub 吗？
不会，只要你把 Key 写在 `.env` 文件中（已在 `.gitignore` 中排除），或仅在本地终端通过环境变量传入即可。推送代码前可用 `git status` 确认 `.env` 和 `*.db` 均未出现在待提交列表中。

## 开发与测试

```bash
pip install -e ".[dev]"
pytest -v
```

## 致谢

- [Approach0 (Approach Zero)](https://github.com/approach0) — 本项目的算子树路径索引与混合数学检索设计灵感来源。
- [KaTeX](https://katex.org/) — 快速的浏览器端 LaTeX 数学渲染。

## License

[MIT](./LICENSE)
