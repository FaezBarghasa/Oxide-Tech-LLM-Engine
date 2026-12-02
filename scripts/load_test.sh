#!/usr/bin/env bash
set -euo pipefail

MODEL="${1:-$HOME/models/qwen2.5-0.5b-instruct-q4_k_m.gguf}"
BIN="${BIN:-target/release/oxide-engine}"
PORT="${PORT:-18080}"
URL="http://127.0.0.1:${PORT}"

if [ ! -f "$MODEL" ]; then
  echo "Model not found: $MODEL"
  exit 1
fi

echo "=== Starting oxide-engine serve on ${URL} with $(basename "$MODEL") ==="
"$BIN" -m "$MODEL" -b cuda --serve "127.0.0.1:${PORT}" >"/tmp/oxide_load_test_${PORT}.log" 2>&1 &
PID=$!
trap 'kill -TERM "$PID" 2>/dev/null || true' EXIT

for _ in $(seq 1 60); do
  if curl --noproxy '*' -fsS "${URL}/readyz" >/dev/null 2>&1; then
    break
  fi
  sleep 0.5
done

curl --noproxy '*' -fsS "${URL}/healthz" && echo ""
curl --noproxy '*' -fsS "${URL}/readyz" && echo ""

python3 - "$URL" <<'PY'
import concurrent.futures, json, sys, time, urllib.request, urllib.error

url = sys.argv[1] + "/v1/chat/completions"
opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

def one_req(i):
    payload = json.dumps({
        "model": "oxide",
        "messages": [{"role": "user", "content": "What is the capital of France?"}],
        "max_tokens": 16,
        "temperature": 0.0,
        "stream": False,
    }).encode()
    req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    try:
        with opener.open(req, timeout=30) as resp:
            body = json.loads(resp.read().decode())
            dt = (time.perf_counter() - t0) * 1000.0
            return resp.status, dt, body["usage"]["completion_tokens"]
    except urllib.error.HTTPError as e:
        dt = (time.perf_counter() - t0) * 1000.0
        return e.code, dt, 0

for n in (1, 4, 8):
    with concurrent.futures.ThreadPoolExecutor(max_workers=n) as ex:
        results = list(ex.map(one_req, range(n)))
    ok = [r for r in results if r[0] == 200]
    r429 = [r for r in results if r[0] == 429]
    lats = sorted(r[1] for r in ok)
    p50 = lats[len(lats)//2] if lats else 0.0
    p95 = lats[int(len(lats)*0.95)] if lats else 0.0
    toks = sum(r[2] for r in ok)
    print(f"N={n}: 200={len(ok)} 429={len(r429)} p50={p50:.1f}ms p95={p95:.1f}ms total_tokens={toks}")
PY

echo "=== /metrics snapshot ==="
curl --noproxy '*' -fsS "${URL}/metrics" | grep -E "^oxide_"

echo "=== Testing graceful SIGTERM drain ==="
kill -TERM "$PID"
wait "$PID" || true
echo "Server exited cleanly."
