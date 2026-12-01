#!/usr/bin/env bash
set -euo pipefail

readonly WORKSPACE=/home/user/grasp_ws
readonly CONFIG="$WORKSPACE/scripts/grasp_terminator.conf"
export GRASP_UR5_EXECUTION_ENABLED="${1:-false}"

if [[ "$GRASP_UR5_EXECUTION_ENABLED" != false && "$GRASP_UR5_EXECUTION_ENABLED" != true ]]; then
    echo '사용법: grasp [false|true] (기본값: 계획만 수행)' >&2
    exit 2
fi
if ! command -v terminator >/dev/null 2>&1; then
    echo 'terminator가 설치되어 있지 않습니다.' >&2
    exit 1
fi
if [[ -z "${DISPLAY:-}" && -z "${WAYLAND_DISPLAY:-}" ]]; then
    echo '그래픽 세션에서 실행하세요.' >&2
    exit 1
fi

exec terminator --no-dbus --maximise --title='Grasp Integration' \
    --config="$CONFIG" --layout=grasp
