#!/bin/bash
# Usage (inside privileged container): run.sh <engine> <seconds>
# Runs link A and link B loopback benches concurrently and captures counters.
set -u
E=$1; S=${2:-30}; O=/cfg/run-$E-$(date -u +%H%M%S); mkdir -p $O
NICS="enp1s0f0np0 enP2p1s0f0np0 enp1s0f1np1 enP2p1s0f1np1"
for n in $NICS; do ip link set $n mtu 9000; done
for n in $NICS; do echo "$n mtu=$(cat /sys/class/net/$n/mtu)"; ethtool -a $n | grep -E "^(RX|TX):" | tr "\n" " "; echo; done > $O/link_state.txt
for n in $NICS; do ethtool -S $n | grep -E " (tx|rx)_(packets|bytes)_phy:|rx_discards_phy|rx_out_of_buffer|rx_prio0_buf_discard|tx_pause_ctrl_phy|rx_pause_ctrl_phy" | sed "s/^/$n /"; done > $O/phy_before.txt
for n in $NICS; do mlnx_perf -i $n -c $((S+8)) > $O/mlnx_perf_$n.txt 2>&1 & done
sleep 1
/opt/daqiri/bin/daqiri_bench_raw_gpudirect /cfg/linkA-$E.yaml --seconds $S > $O/linkA.log 2>&1 & PA=$!
/opt/daqiri/bin/daqiri_bench_raw_gpudirect /cfg/linkB-$E.yaml --seconds $S > $O/linkB.log 2>&1 & PB=$!
wait $PA; echo "linkA exit=$?" >> $O/exit.txt
wait $PB; echo "linkB exit=$?" >> $O/exit.txt
for n in $NICS; do ethtool -S $n | grep -E " (tx|rx)_(packets|bytes)_phy:|rx_discards_phy|rx_out_of_buffer|rx_prio0_buf_discard|tx_pause_ctrl_phy|rx_pause_ctrl_phy" | sed "s/^/$n /"; done > $O/phy_after.txt
wait
echo DONE > $O/DONE
