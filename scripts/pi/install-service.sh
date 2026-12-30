#!/bin/sh
# 走行サーバーを systemd のサービスにする。モデルのフォルダは読み取りだけになる。
#
#   sudo sh install-service.sh [picarx.service のパス]
#
# 設置するだけで、起動も、Pi の電源を入れた時の自動起動もしない。
#   自動起動する: sudo systemctl enable picarx
#   取り消し:     sudo systemctl disable --now picarx
#                 sudo rm /etc/systemd/system/picarx.service /etc/sudoers.d/picarx-service
# PC の Control Center から起動と停止ができるよう、このサービスの start と stop だけ、
# パスワードなしの sudo を許可する。
set -eu

SRC=${1:-$(dirname "$0")/picarx.service}
UNIT=/etc/systemd/system/picarx.service
RULE=/etc/sudoers.d/picarx-service
SYSTEMCTL=$(command -v systemctl)

if [ "$(id -u)" -ne 0 ]; then
    echo "sudo で実行してください" >&2
    exit 1
fi
USER_NAME=${SUDO_USER:-}
if [ -z "$USER_NAME" ] || [ "$USER_NAME" = root ]; then
    echo "一般の利用者から sudo で実行してください" >&2
    exit 1
fi
HOME_DIR=$(getent passwd "$USER_NAME" | cut -d: -f6)
if [ ! -x "$HOME_DIR/picar-x-rust" ]; then
    echo "走行サーバーがありません: $HOME_DIR/picar-x-rust" >&2
    exit 1
fi

TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT
# Windows から送ると改行が CRLF のことがある
tr -d '\r' <"$SRC" | sed -e "s|@USER@|$USER_NAME|g" -e "s|@HOME@|$HOME_DIR|g" >"$TMP/picarx.service"
systemd-analyze verify "$TMP/picarx.service"
{
    echo "$USER_NAME ALL=(root) NOPASSWD: $SYSTEMCTL start picarx.service"
    echo "$USER_NAME ALL=(root) NOPASSWD: $SYSTEMCTL stop picarx.service"
} >"$TMP/rule"
visudo -cf "$TMP/rule"

# ReadWritePaths のフォルダがないと、サービスは起動しない
for dir in "$HOME_DIR/picarx" "$HOME_DIR/picarx/runs" "$HOME_DIR/picarx/clips" \
    "$HOME_DIR/picarx/surveys"; do
    [ -d "$dir" ] || install -d -o "$USER_NAME" -g "$(id -gn "$USER_NAME")" -m 755 "$dir"
done
install -o root -g root -m 644 "$TMP/picarx.service" "$UNIT"
install -o root -g root -m 440 "$TMP/rule" "$RULE"
systemctl daemon-reload
echo "installed: $UNIT (start: sudo systemctl start picarx.service)"
