#!/bin/sh
# Space entrypoint: start llama.cpp (LLAMA_GGUF) or vLLM (AUDIO_VLLM), wait for health, then supervise it alongside rmr.server.
set -e
bg_pid=""
if [ -n "$LLAMA_GGUF" ]; then
  gguf=$(python3 -c "import os; from huggingface_hub import hf_hub_download as d; r, p = os.environ['LLAMA_GGUF'].split(':', 1); print(d(r, p))")
  LD_LIBRARY_PATH=/app:${LD_LIBRARY_PATH:-} /app/llama-server -m "$gguf" --host 127.0.0.1 --port 8080 -ngl 99 -c 4096 --no-webui &
  bg_pid=$!
  until python3 -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8080/health')" 2>/dev/null; do
    kill -0 "$bg_pid" 2>/dev/null || { echo "llama-server exited"; exit 1; }; sleep 1
  done
  echo "llama-server ready: $LLAMA_GGUF"
  export VOICE_MODEL="http://127.0.0.1:8080/v1"
fi
if [ -n "$AUDIO_VLLM" ]; then
  model=$(python3 -c "import os; from rmr.planner.finetune import resolve; print(resolve(os.environ['AUDIO_VLLM']))")
  vllm serve "$model" --served-model-name reachy-audio --quantization fp8 --max-model-len 4096 \
      --gpu-memory-utilization ${VLLM_GPU_UTIL:-0.6} --limit-mm-per-prompt '{"audio": 1}' --host 127.0.0.1 --port 8000 &
  bg_pid=$!
  until python3 -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')" 2>/dev/null; do
    kill -0 "$bg_pid" 2>/dev/null || { echo "vllm exited"; exit 1; }; sleep 2
  done
  echo "vllm ready: $AUDIO_VLLM"
  export AUDIO_MODEL="http://127.0.0.1:8000/v1#reachy-audio"
fi
if [ -z "$bg_pid" ]; then
  exec python3 -m rmr.server --port 7860
fi
python3 -m rmr.server --port 7860 &
srv_pid=$!
cleanup() { kill "$srv_pid" "$bg_pid" 2>/dev/null || true; }
trap cleanup INT TERM EXIT
while kill -0 "$srv_pid" 2>/dev/null && kill -0 "$bg_pid" 2>/dev/null; do
  sleep 3
done
echo "a server process exited; restarting Space"
exit 1
