#!/usr/bin/env bash
set -euo pipefail

# Prefer the runtime libraries bundled with the fim environment (required by vLLM).
export LD_LIBRARY_PATH="/mnt/data/LRJ/fim/lib:${LD_LIBRARY_PATH:-}"

# Start one local OpenAI-compatible server per GPU.
# GPU 0: Qwen2-VL LLM, GPU 1: BGE-M3 embeddings.
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV="${VENV:-/mnt/data/LRJ/fim/bin/activate}"
LLM_MODEL_PATH="${LLM_MODEL_PATH:-/mnt/data/LRJ/Knowledge-Bridger-main/Qwen2-VL-2B-Instruct}"
EMBED_MODEL_PATH="${EMBED_MODEL_PATH:-/mnt/data/LRJ/AgenticRAG-RL/models/bge-m3}"
LOG_DIR="${PROJECT_ROOT}/output/local_models"
mkdir -p "$LOG_DIR"

[[ -f "$VENV" ]] && source "$VENV"
command -v vllm >/dev/null || { echo "找不到 vllm，请先安装。" >&2; exit 1; }

echo "启动 Qwen2-VL (GPU 0, port 8100)"
CUDA_VISIBLE_DEVICES=0 nohup vllm serve "$LLM_MODEL_PATH" \
  --served-model-name qwen2-vl-2b --host 0.0.0.0 --port 8100 \
  --trust-remote-code >"$LOG_DIR/llm.log" 2>&1 &
echo $! > "$LOG_DIR/llm.pid"

echo "启动 BGE-M3 (GPU 1, port 8001)"
CUDA_VISIBLE_DEVICES=1 nohup vllm serve "$EMBED_MODEL_PATH" \
  --served-model-name bge-m3 --host 0.0.0.0 --port 8001 \
  --runner pooling --trust-remote-code >"$LOG_DIR/embedding.log" 2>&1 &
echo $! > "$LOG_DIR/embedding.pid"

cat <<EOF
服务已启动。日志：$LOG_DIR/llm.log 和 $LOG_DIR/embedding.log
.env 配置：
LLM_MODEL=qwen2-vl-2b
LLM_BINDING_HOST=http://127.0.0.1:8100/v1
LLM_BINDING_API_KEY=local
EMBEDDING_MODEL=bge-m3
EMBEDDING_BINDING_HOST=http://127.0.0.1:8001/v1
EMBEDDING_BINDING_API_KEY=local
EOF
