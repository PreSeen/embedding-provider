#!/usr/bin/env bash
# Release a commit to the A100 host: two instances (cards 4 and 7) behind one proxy. The host is never edited by hand; its
# units, settings and proxy rules come from deployments/a100. To go back, run this again with an earlier commit that has them.
#   scripts/deploy_a100.sh [commit]     (default: origin/main)
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

HOST="${A100_HOST:-a100-1}"
REVISION="$(git rev-parse --verify "${1:-origin/main}^{commit}")"
git merge-base --is-ancestor "$REVISION" origin/main || { echo "$REVISION is not on origin/main" >&2; exit 1; }
git cat-file -e "$REVISION:deployments/a100" || { echo "$REVISION is older than deployments/a100" >&2; exit 1; }
RELEASE="/opt/embedding-provider/${REVISION:0:7}"

STAGE="$(mktemp -d)"
trap 'rm -rf "$STAGE"' EXIT
git archive "$REVISION" provider pyproject.toml deployments/a100 | tar -x -C "$STAGE"
echo "$REVISION" > "$STAGE/REVISION"
python3 -m pip install --quiet --no-deps --target "$STAGE/lib" "nvidia-ml-py>=12.535.77"

# Unpacked beside the target and moved, so that a broken transfer leaves no half release.
tar -C "$STAGE" -c . | ssh "$HOST" "sudo rm -rf $RELEASE.new && sudo mkdir -p $RELEASE.new && sudo tar -x --no-same-owner -C $RELEASE.new && sudo chmod -R a+rX $RELEASE.new && { [ -e $RELEASE ] && sudo rm -rf $RELEASE.new || sudo mv $RELEASE.new $RELEASE; }"

ssh "$HOST" "RELEASE=$RELEASE bash -s" <<'REMOTE'
set -euo pipefail
UNITS=/etc/systemd/system

unit() {  # name template port card
  sudo rm -rf "$UNITS/$1.service.d"
  sed "s|@RELEASE@|$RELEASE|g; s|@PORT@|$3|g; s|@CARD@|$4|g" "$RELEASE/deployments/a100/$2" | sudo tee "$UNITS/$1.service" >/dev/null
}

ready() {  # port: both queues answer, and the bulk one from the card. A short text alone would leave the bulk
  # model unloaded, and a repeated text is answered from the cache.
  local long; long="$(printf 'ready %.0s' $(seq 2000))"
  for try in $(seq 180); do
    if curl -fsS -m 20 "127.0.0.1:$1/v1/embeddings" -H 'Content-Type: application/json' -d '{"input":["ready '"$try $$"'"]}' -o /dev/null 2>/dev/null \
      && curl -fsS -m 60 "127.0.0.1:$1/v1/embeddings" -H 'Content-Type: application/json' -d "{\"input\":[\"$try $$ $long\"]}" -o /dev/null 2>/dev/null \
      && curl -fsS -m 5 "127.0.0.1:$1/healthz" | grep -q '"device":"cuda"'; then
      echo "port $1 is ready"; return 0
    fi
    sleep 1
  done
  echo "port $1 did not become ready" >&2; return 1
}

unit llm-embedding-provider-2 embedding-provider.service 17996 7
unit llm-embedding-provider embedding-provider.service 17997 4
# Restarting the proxy closes its ports for about a second, so it keeps running when its rules are the same.
RULES="$(systemctl show llm-embedding-proxy -p ExecStart | grep -oE -- '--config [^ ;]+' | head -1 | cut -d' ' -f2)"
PROXY=keep
if ! cmp -s "$RULES" "$RELEASE/deployments/a100/embedding.Caddyfile" || ! systemctl is-active --quiet llm-embedding-proxy; then
  PROXY=restart
  /data/derek/bin/caddy validate --adapter caddyfile --config "$RELEASE/deployments/a100/embedding.Caddyfile" >/dev/null 2>&1
  unit llm-embedding-proxy embedding-proxy.service - -
fi
sudo systemctl daemon-reload
sudo systemctl enable --quiet llm-embedding-provider llm-embedding-provider-2 llm-embedding-proxy

# One after the other: the proxy always has an instance to send to.
sudo systemctl restart llm-embedding-provider-2
ready 17996
[ "$PROXY" = keep ] || { sudo systemctl restart llm-embedding-proxy; sleep 2; }
ready 18120
sudo systemctl restart llm-embedding-provider
ready 17997
REMOTE
echo "released $REVISION to $HOST"
