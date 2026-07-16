# Ultra-RAG

> 基于 BM25 的纯本地轻量级 RAG（检索增强生成）知识库服务

[![Python](https://img.shields.io/badge/Python-3.9+-blue.svg)](https://python.org)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Flask](https://img.shields.io/badge/Flask-2.0+-lightgrey.svg)](https://flask.palletsprojects.com/)

**Ultra-RAG** 是一个零外部依赖（除 Flask）的本地知识库检索服务。基于 BM25 算法实现中英文混合检索，提供 REST API 用于文档索引、语义检索和知识问答。适合作为 AI Agent 的记忆模块或私有知识库后端。

---

## 特性

- ⚡ **纯本地运行** — 无需网络、无需 GPU、无需 Embedding 模型
- 🌐 **REST API** — 标准 HTTP 接口，任何语言都能调用
- 🔍 **BM25 检索** — 经典概率检索模型，中英文混合分词
- 📦 **零依赖** — 仅需 Flask，安装包 < 50KB
- 🧩 **增量索引** — 支持单文件/整个目录索引，自动去重
- 🔧 **即插即用** — 已集成到 Friday×Hermes 多 Agent 协作工作站

---

## 架构

```
┌──────────────┐     REST API      ┌──────────────────┐
│   AI Agent   │ ◄───────────────► │   Ultra-RAG      │
│  (Hermes /   │   :8900           │                  │
│   Friday)    │                   │  ┌──────────────┐│
└──────────────┘                   │  │   BM25 引擎   ││
                                   │  │  · 分词       ││
┌──────────────┐                   │  │  · IDF 计算   ││
│  Web 前端    │ ◄───────────────► │  │  · 相关性排序 ││
│  (可选)      │                   │  └──────────────┘│
└──────────────┘                   │  ┌──────────────┐│
                                   │  │  索引存储     ││
                                   │  │  ~/.ultra_rag ││
                                   │  └──────────────┘│
                                   └──────────────────┘
```

---

## 快速开始

### 安装

```bash
git clone https://github.com/Sakuraylove/ultra-rag.git
cd ultra-rag
pip install -r requirements.txt
```

### 启动

```bash
# 方式一: 直接启动
python3 server.py --port 8900

# 方式二: 使用启动脚本
chmod +x start.sh && ./start.sh
```

### 索引文档

```bash
# 索引单个文件
curl -X POST http://localhost:8900/index \
  -H "Content-Type: application/json" \
  -d '{"path": "~/Documents/report.md"}'

# 索引整个目录
curl -X POST http://localhost:8900/index \
  -H "Content-Type: application/json" \
  -d '{"path": "~/my-project/"}'
```

### 检索问答

```bash
curl -X POST http://localhost:8900/query \
  -H "Content-Type: application/json" \
  -d '{"question": "什么是 BM25 算法？", "top_k": 5}'
```

返回示例:

```json
{
  "answer": "📄 来源: /home/user/docs/bm25.md\n\nBM25 是一种...",
  "confidence": 0.8523,
  "elapsed_seconds": 0.0042,
  "sources": ["/home/user/docs/bm25.md", "/home/user/docs/ir.md"],
  "top_score": 8.523,
  "total_hits": 3
}
```

---

## API 文档

| 端点 | 方法 | 说明 |
|------|------|------|
| `/health` | GET | 健康检查 + 文档数 |
| `/stats` | GET | 索引统计信息 |
| `/query` | POST | 语义检索 `{"question": "...", "top_k": 5}` |
| `/index` | POST | 索引文档 `{"path": "/path/to/file/or/dir"}` |
| `/reset` | POST | 清空全部索引 |

---

## 在多 Agent 系统中使用

Ultra-RAG 已作为共享知识库集成到 Friday×Hermes 多 Agent 协作工作站中：

- **Hermes Agent**: 通过飞书 Bot 提供 `@rag` 指令查询知识库
- **Friday Agent**: 在 CLAUDE.md 中配置 `Ultra-RAG: http://localhost:8900`
- **Agent Monitor**: 在 `http://localhost:8077` 实时监控 RAG 服务状态

```python
# 在 Agent 中调用 RAG
import requests

def query_knowledge_base(question: str) -> str:
    resp = requests.post("http://localhost:8900/query",
        json={"question": question, "top_k": 3})
    data = resp.json()
    return data.get("answer", "未找到相关内容")
```

---

## 技术细节

| 组件 | 参数/值 |
|------|---------|
| 检索算法 | BM25 (k1=1.5, b=0.75) |
| 分词策略 | 英文单词级 + 中文字符级混合 |
| 分块大小 | 500 字符 / 重叠 50 字符 |
| 索引存储 | JSON 文件 (`~/.ultra_rag/index.json`) |
| 支持格式 | .md .txt .py .js .ts .json .yaml .html .css .sh .c .h .cpp .java .go .rs |
| 文件大小限制 | < 1MB (跳过超大文件) |
| 排除目录 | venv node_modules .git __pycache__ dist build |

---

## 项目结构

```
ultra-rag/
├── server.py          # Flask REST API 服务 (主程序)
├── requirements.txt   # Python 依赖 (仅 Flask)
├── start.sh           # 一键启动脚本
├── .gitignore
├── LICENSE            # MIT
└── README.md
```

---

## License

MIT © Peng Fan
