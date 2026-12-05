#!/bin/bash
# usage: tools/sweet-usbraw.sh [file] -- baca log mentah (ethertype 0x88b5) dari USB Ethernet HP
MAC=02:00:5e:77:ee:01
OUT=${1:-/dev/null}
echo "waiting for the phone's USB Ethernet ($MAC)..."
IF=
while [ -z "$IF" ]; do
  for d in /sys/class/net/*; do
    [ "$(cat $d/address 2>/dev/null)" = "$MAC" ] && IF=$(basename $d)
  done
  sleep 0.5
done
echo "found $IF"
sudo ip link set "$IF" up
sudo python3 "$(dirname "$0")/sweet-usbraw.py" "$IF" | tee "$OUT"
