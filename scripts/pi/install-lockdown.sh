#!/bin/sh
# Pi への入口を絞る（ROADMAP の保守）。SSH は鍵だけにし、家の LAN の外からの接続を断つ。
#
#   sudo sh install-lockdown.sh         入れる。PC の src.e2e.deploy.pi_setup から使う
#   sudo sh install-lockdown.sh undo    元に戻す
#
# 入れた後、PC から新しい接続で入り直せる（setup/ok ができる）まで待ち、60秒でできなければ
# 元に戻す。鍵や規則の誤りで、Pi に入れなくなるのを防ぐ。
set -eu

HERE=$(cd "$(dirname "$0")" && pwd)
# 設定は名前の順に読まれ、先に書いた値が効く。50-cloud-init.conf より前に置く
SSHD=/etc/ssh/sshd_config.d/10-picarx.conf
RULES=/etc/picarx/lan-only.nft
UNIT=/etc/systemd/system/picarx-firewall.service
WAIT_SEC=60

if [ "$(id -u)" -ne 0 ]; then
    echo "sudo で実行してください" >&2
    exit 1
fi

undo() {
    systemctl disable --now picarx-firewall.service 2>/dev/null || true
    rm -f "$SSHD" "$RULES" "$UNIT"
    systemctl daemon-reload
    systemctl reload ssh.service
}
if [ "${1:-}" = undo ]; then
    undo
    echo "元に戻しました（パスワードでの SSH と、LAN の外からの接続の扱いは、入れる前と同じ）"
    exit 0
fi

USER_NAME=${SUDO_USER:-}
if [ -z "$USER_NAME" ] || [ "$USER_NAME" = root ]; then
    echo "一般の利用者から sudo で実行してください" >&2
    exit 1
fi
HOME_DIR=$(getent passwd "$USER_NAME" | cut -d: -f6)
if ! grep -qE '^(ssh-|ecdsa-|sk-)' "$HOME_DIR/.ssh/authorized_keys" 2>/dev/null; then
    echo "SSH の鍵がまだ登録されていません。パスワードを止めると入れなくなるので、中止します" >&2
    exit 1
fi

rm -f "$HERE/ok" "$HERE/waiting"
finished=
finish() {
    [ -n "$finished" ] && return
    undo
    echo "入れる前の状態に戻しました" >&2
}
trap finish EXIT
trap 'exit 1' HUP INT TERM
fail() {
    echo "$1" >&2
    exit 1
}

install -d -o root -g root -m 755 /etc/picarx
tr -d '\r' <"$HERE/lan-only.nft" >"$RULES"
cat >"$UNIT" <<UNIT_END
[Unit]
Description=PiCar-X: accept connections only from the home LAN
DefaultDependencies=no
Wants=network-pre.target
Before=network-pre.target shutdown.target
Conflicts=shutdown.target

[Service]
Type=oneshot
RemainAfterExit=yes
ExecStart=/usr/sbin/nft -f $RULES
ExecStop=/usr/sbin/nft delete table inet picarx_lan

[Install]
WantedBy=sysinit.target
UNIT_END
cat >"$SSHD" <<SSHD_END
# PiCar-X: 鍵でだけ入れる（install-lockdown.sh）
PasswordAuthentication no
KbdInteractiveAuthentication no
PermitRootLogin no
SSHD_END
chmod 644 "$RULES" "$UNIT" "$SSHD"

/usr/sbin/nft -c -f "$RULES" || fail "ファイアウォールの規則に誤りがあります。"
/usr/sbin/sshd -t || fail "SSH の設定に誤りがあります。"
/usr/sbin/sshd -T | grep -qx 'passwordauthentication no' ||
    fail "ほかの設定が優先され、パスワードを止められませんでした。"
systemctl daemon-reload
systemctl reload ssh.service || fail "SSH の設定を読み直せませんでした。"
systemctl start picarx-firewall.service || fail "ファイアウォールを始められませんでした。"

echo "PC から入り直せるか確かめています（最長${WAIT_SEC}秒）"
touch "$HERE/waiting"
i=0
while [ ! -e "$HERE/ok" ]; do
    i=$((i + 1))
    [ "$i" -le "$WAIT_SEC" ] || fail "PC から入り直せたと確かめられませんでした。"
    sleep 1
done
systemctl enable picarx-firewall.service 2>/dev/null
finished=1
echo "SSH は鍵だけ、接続は家の LAN からだけになりました"
