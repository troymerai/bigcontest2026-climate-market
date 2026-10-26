#!/usr/bin/env bash
# 맥(Apple Silicon)에서 처음부터 끝까지: 분석 환경을 이 폴더 안에 만들고 run_clear.py를 돌린다.
#   bash run_clear.sh            (뒤에 붙인 인자는 run_all.py에 넘김. 예: bash run_clear.sh --no-check)
# - micromamba(설치 없이 쓰는 파일 하나짜리 conda)를 받아 tools/micromamba/에 두고, environment_lock/osx-arm64.txt대로 runtime_env/에 환경을 만든다.
#   관리자 권한이 필요 없고, 이 폴더 밖에는 아무것도 깔지 않는다. 환경은 처음 한 번만 만든다 (잠금 파일이 바뀌면 다시).
# - 처음에는 인터넷이 필요하다 (micromamba와 Anaconda 패키지를 받음). macOS 12.1 이상, Apple Silicon만 된다.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
MICROMAMBA_VERSION="2.9.0-0"
MICROMAMBA_SHA256="ec2a072f028e1a7cf20f3e2e74d5a8127cf5a5f27636375b5359811565f4e5be"
if [ "$(uname -s)" != "Darwin" ] || [ "$(uname -m)" != "arm64" ]; then
  echo "이 스크립트는 Apple Silicon 맥용입니다. Windows는 run_clear.ps1을 쓰세요. (인텔 맥은 패키지가 없어 지원하지 않습니다)"
  exit 1
fi
BIN_DIR="$ROOT/tools/micromamba"
BIN="$BIN_DIR/micromamba"
export MAMBA_ROOT_PREFIX="$ROOT/tools/mamba_root"
ENV_DIR="$ROOT/runtime_env"
LOCK="$ROOT/environment_lock/osx-arm64.txt"
STAMP="$ENV_DIR/lock.sha256"
if [ ! -x "$BIN" ]; then
  echo "micromamba $MICROMAMBA_VERSION 받는 중"
  mkdir -p "$BIN_DIR"
  curl -fL --retry 3 -o "$BIN.download" "https://github.com/mamba-org/micromamba-releases/releases/download/$MICROMAMBA_VERSION/micromamba-osx-arm64"
  if [ "$(shasum -a 256 "$BIN.download" | cut -d' ' -f1)" != "$MICROMAMBA_SHA256" ]; then
    echo "받은 micromamba의 확인값이 다릅니다. 지우고 다시 실행하세요: $BIN.download"
    exit 1
  fi
  mv "$BIN.download" "$BIN"
  chmod +x "$BIN"
fi
LOCK_HASH="$(shasum -a 256 "$LOCK" | cut -d' ' -f1)"
if [ ! -f "$STAMP" ] || [ "$(cat "$STAMP")" != "$LOCK_HASH" ]; then
  echo "분석 환경 만드는 중 (처음 한 번, 패키지를 받느라 시간이 걸립니다): $ENV_DIR"
  rm -rf "$ENV_DIR"
  "$BIN" create -y -p "$ENV_DIR" -f "$LOCK"
  echo "$LOCK_HASH" > "$STAMP"
fi
exec "$BIN" run -p "$ENV_DIR" python -X utf8 "$ROOT/run_clear.py" "$@"
