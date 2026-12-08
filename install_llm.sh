#!/usr/bin/env bash
# resumable, no sudo: Ollama + Qwen into ~/ollama
mkdir -p ~/ollama && cd ~/ollama
pip3 install --user -q zstandard 2>/dev/null
until curl -fL -C - -o o.tzst https://ollama.com/download/ollama-linux-amd64.tar.zst; do sleep 5; done
python3 - <<'PY'
import zstandard, tarfile, os
with open(os.path.expanduser('~/ollama/o.tzst'), 'rb') as f:
    with zstandard.ZstdDecompressor().stream_reader(f) as r:
        tarfile.open(fileobj=r, mode='r|').extractall(os.path.expanduser('~/ollama'))
PY
export OLLAMA_HOST=127.0.0.1:11434
(~/ollama/bin/ollama serve > ~/ollama/serve.log 2>&1 &) ; sleep 6
until ~/ollama/bin/ollama pull ${LLM_MODEL:-qwen2.5:3b}; do sleep 5; done
echo LLM_INSTALL_DONE > ~/ollama/DONE
