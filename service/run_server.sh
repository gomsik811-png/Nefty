#!/usr/bin/env bash
# 서버에서 소개 페이지(home.py)와 관제 대시보드를 띄운다.
# 기존 서비스 코드는 그대로 두고 실행 환경(모델 프로필, 경로, libgomp)만 맞춘다.
#   PORT=8520 HOST=127.0.0.1 NEFTY_MODEL_PROFILE=split_v3 ./run_server.sh
# 외부 공개는 ngrok 등 터널에서 localhost:$PORT를 대상으로 지정한다 (WebSocket /_stcore/stream 사용).
set -euo pipefail
cd "$(dirname "$0")"

PY=.venv/bin/python
PORT="${PORT:-8520}"
HOST="${HOST:-127.0.0.1}"
export NEFTY_MODEL_PROFILE="${NEFTY_MODEL_PROFILE:-split_v3}"
export PYTHONPATH="$PWD/../src${PYTHONPATH:+:$PYTHONPATH}"

if [[ ! -x $PY ]]; then
  echo "가상환경(service/.venv)이 없습니다. README의 '서버에서 실행' 1단계를 먼저 해 주세요." >&2
  exit 1
fi

case "$NEFTY_MODEL_PROFILE" in
  split_v3) model_dir=artifacts/split_v3 ;;
  split_v2) model_dir=artifacts ;;
  *) echo "NEFTY_MODEL_PROFILE은 split_v3 또는 split_v2로 설정해 주세요. 현재 값: $NEFTY_MODEL_PROFILE" >&2; exit 1 ;;
esac
missing=()
for name in model.joblib preprocess.json run_info.json; do
  [[ -f $model_dir/$name ]] || missing+=("service/$model_dir/$name")
done
if (( ${#missing[@]} )); then
  echo "모델 파일이 없습니다: ${missing[*]}" >&2
  echo "README의 '서버에서 실행' 2단계를 보고 같은 실행 폴더의 세 파일을 넣어 주세요." >&2
  exit 1
fi

# LightGBM이 쓰는 libgomp가 시스템에 없으면 scikit-learn에 들어 있는 사본을 쓴다 (sudo 불필요).
if ! /sbin/ldconfig -p 2>/dev/null | grep -q 'libgomp\.so\.1'; then
  gomp=$(ls .venv/lib/python3*/site-packages/scikit_learn.libs/libgomp*.so* 2>/dev/null | head -n 1 || true)
  if [[ -n $gomp ]]; then
    mkdir -p .venv/libs
    ln -sf "$PWD/$gomp" .venv/libs/libgomp.so.1
    export LD_LIBRARY_PATH="$PWD/.venv/libs${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
  fi
fi

echo "모델 프로필 $NEFTY_MODEL_PROFILE · http://$HOST:$PORT"
exec "$PY" -m streamlit run home.py --server.address "$HOST" --server.port "$PORT" \
  --server.headless true --browser.gatherUsageStats false
