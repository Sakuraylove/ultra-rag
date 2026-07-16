#!/bin/bash
# Ultra-RAG 一键启动脚本

PORT=${1:-8900}
DIR="$(cd "$(dirname "$0")" && pwd)"

echo "========================================="
echo "  Ultra-RAG 本地知识库服务"
echo "  端口: $PORT"
echo "========================================="

# 检查依赖
python3 -c "import flask" 2>/dev/null || {
    echo "[!] 缺少依赖, 正在安装..."
    pip install flask -q
}

# 启动
cd "$DIR"
python3 server.py --port "$PORT"
