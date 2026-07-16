#!/usr/bin/env python3
"""
Ultra-RAG — 本地轻量级 RAG 知识库服务
基于 BM25 算法的纯本地检索增强生成系统，零外部依赖（除 Flask），支持中英文混合检索。
"""

import os
import json
import time
import math
import hashlib
import re
from pathlib import Path
from collections import Counter
from datetime import datetime

from flask import Flask, jsonify, request

app = Flask(__name__)


# ============================================================
#  BM25 检索引擎
# ============================================================

class BM25:
    """BM25 排序算法实现，支持中英文混合分词"""

    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.doc_freqs = Counter()   # 文档频率
        self.doc_lens: list = []     # 各文档长度
        self.docs: list = []         # 分词后的文档
        self.doc_paths: list = []    # 文档来源路径
        self.n_docs = 0
        self.avg_doc_len = 0.0

    def tokenize(self, text: str) -> list[str]:
        """中英文混合分词: 英文按单词, 中文逐字"""
        words = re.findall(r'\b\w+\b', text.lower())
        chinese = re.findall(r'[\u4e00-\u9fff]', text)
        return words + chinese

    def add(self, doc: str, path: str = ""):
        """添加一篇文档到索引"""
        tokens = self.tokenize(doc)
        self.docs.append(tokens)
        self.doc_lens.append(len(tokens))
        self.doc_paths.append(path)
        for t in set(tokens):
            self.doc_freqs[t] += 1
        self.n_docs += 1
        self.avg_doc_len = sum(self.doc_lens) / self.n_docs

    def score(self, query: str, doc_idx: int) -> float:
        """计算查询与文档的 BM25 分数"""
        query_tokens = self.tokenize(query)
        doc_tokens = self.docs[doc_idx]
        doc_len = self.doc_lens[doc_idx]
        tf = Counter(doc_tokens)

        score = 0.0
        for t in set(query_tokens):
            f = tf.get(t, 0)
            if f == 0:
                continue
            df = self.doc_freqs.get(t, 0)
            # 标准 IDF 公式
            idf = math.log((self.n_docs - df + 0.5) / (df + 0.5) + 1)
            # BM25 TF 归一化
            tf_norm = (f * (self.k1 + 1)) / (f + self.k1 * (1 - self.b + self.b * doc_len / self.avg_doc_len))
            score += idf * tf_norm

        return score

    def search(self, query: str, top_k: int = 5) -> list[dict]:
        """检索 top-k 最相关文档"""
        if self.n_docs == 0:
            return []

        scores = [(i, self.score(query, i)) for i in range(self.n_docs)]
        scores.sort(key=lambda x: x[1], reverse=True)

        results = []
        for idx, sc in scores[:top_k]:
            if sc > 0:
                results.append({
                    "score": round(sc, 4),
                    "content": " ".join(self.docs[idx][:300]),
                    "source": self.doc_paths[idx],
                })
        return results


# ============================================================
#  索引持久化
# ============================================================

bm25 = BM25()

INDEX_DIR = Path(os.path.expanduser("~/.ultra_rag"))
INDEX_DIR.mkdir(parents=True, exist_ok=True)
INDEX_FILE = INDEX_DIR / "index.json"


def load_index() -> int:
    """从磁盘加载已保存的索引"""
    if INDEX_FILE.exists():
        data = json.loads(INDEX_FILE.read_text(encoding="utf-8"))
        for item in data:
            bm25.add(item["text"], item.get("path", ""))
        return len(data)
    return 0


def save_index(docs: list[dict]):
    """保存索引到磁盘"""
    INDEX_FILE.write_text(
        json.dumps(docs, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


# ============================================================
#  文档分块
# ============================================================

def chunk_text(text: str, chunk_size: int = 500, overlap: int = 50) -> list[str]:
    """滑动窗口分块"""
    chunks = []
    if len(text) <= chunk_size:
        return [text]
    for i in range(0, len(text), chunk_size - overlap):
        chunks.append(text[i:i + chunk_size])
    return chunks


# ============================================================
#  REST API
# ============================================================

@app.route("/health")
def health():
    return jsonify({
        "status": "ok",
        "docs": bm25.n_docs,
        "pid": os.getpid(),
        "version": "1.0.0",
    })


@app.route("/stats")
def stats():
    return jsonify({
        "total_docs": bm25.n_docs,
        "index_file": str(INDEX_FILE),
        "avg_doc_len": round(bm25.avg_doc_len, 1),
    })


@app.route("/query", methods=["POST"])
def query():
    """检索接口"""
    start = time.time()
    data = request.get_json(silent=True) or {}
    q = (data.get("question") or data.get("q") or "").strip()
    top_k = min(data.get("top_k", 5), 20)

    if not q:
        return jsonify({"answer": "请提供查询内容", "confidence": 0, "elapsed": 0})

    results = bm25.search(q, top_k)

    if not results:
        return jsonify({
            "answer": "知识库中未找到相关内容。",
            "confidence": 0,
            "elapsed_seconds": round(time.time() - start, 4),
            "sources": [],
        })

    top = results[0]
    answer = f"📄 来源: {top['source']}\n\n{top['content'][:1000]}"
    if len(results) > 1:
        answer += f"\n\n---\n还有 {len(results) - 1} 条相关结果"

    return jsonify({
        "answer": answer,
        "confidence": round(min(top["score"] / 10, 1.0), 4),
        "elapsed_seconds": round(time.time() - start, 4),
        "sources": [r["source"] for r in results],
        "top_score": top["score"],
        "total_hits": len(results),
    })


@app.route("/index", methods=["POST"])
def index_docs():
    """索引文档或目录"""
    data = request.get_json(silent=True) or {}
    path_str = data.get("path", "")
    p = Path(path_str).expanduser()

    if not p.exists():
        return jsonify({"error": f"路径不存在: {path_str}", "indexed": 0}), 404

    new_docs = []
    indexed = 0

    EXCLUDE_DIRS = {"venv", "node_modules", ".git", "__pycache__", ".venv", "dist", "build", ".tox"}
    ALLOWED_SUFFIXES = {".md", ".txt", ".py", ".js", ".ts", ".json", ".yaml", ".yml", ".html", ".css", ".sh", ".c", ".h", ".cpp", ".java", ".go", ".rs"}

    def index_file(file_path: Path):
        nonlocal indexed, new_docs
        try:
            text = file_path.read_text(encoding="utf-8", errors="ignore")
        except Exception:
            return
        for chunk in chunk_text(text):
            bm25.add(chunk, str(file_path))
            new_docs.append({
                "text": chunk,
                "path": str(file_path),
                "hash": hashlib.md5(chunk.encode()).hexdigest()[:12],
            })
            indexed += 1

    if p.is_file():
        index_file(p)
    elif p.is_dir():
        for f in p.rglob("*"):
            if any(part in EXCLUDE_DIRS for part in f.parts):
                continue
            if f.suffix not in ALLOWED_SUFFIXES:
                continue
            if f.stat().st_size > 1024 * 1024:  # 跳过 >1MB
                continue
            index_file(f)

    # 合并到已有索引
    existing = []
    if INDEX_FILE.exists():
        existing = json.loads(INDEX_FILE.read_text(encoding="utf-8"))
    existing.extend(new_docs)
    save_index(existing)

    return jsonify({
        "indexed": indexed,
        "total_docs": bm25.n_docs,
        "path": str(p),
    })


@app.route("/reset", methods=["POST"])
def reset_index():
    """清空索引"""
    global bm25
    bm25 = BM25()
    if INDEX_FILE.exists():
        INDEX_FILE.unlink()
    return jsonify({"status": "ok", "message": "索引已清空"})


# ============================================================
#  启动
# ============================================================

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Ultra-RAG 知识库服务")
    parser.add_argument("--port", type=int, default=8900, help="服务端口 (默认 8900)")
    parser.add_argument("--host", default="0.0.0.0", help="绑定地址")
    parser.add_argument("--no-load", action="store_true", help="启动时不加载已有索引")
    args = parser.parse_args()

    if not args.no_load:
        count = load_index()
        print(f"[Ultra-RAG] 已加载 {count} 篇文档")
    else:
        print("[Ultra-RAG] 跳过索引加载")

    print(f"[Ultra-RAG] 服务启动 → http://{args.host}:{args.port}")
    app.run(host=args.host, port=args.port, debug=False)
