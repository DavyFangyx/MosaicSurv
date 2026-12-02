#!/bin/bash
cd /data/fangyuxuan/projects/medical_dl/SurvPGC_github_init
start=$(date +%s)
low=0
while :; do
    n_q=$(ls configs/queue/*.conf 2>/dev/null | wc -l)
    n_run=$(ls configs/running/*.conf 2>/dev/null | wc -l)
    n_fail=$(ls configs/failed/*.conf 2>/dev/null | wc -l)
    n_proc=$(pgrep -fc "main.py --study" 2>/dev/null || echo 0)
    idxs=$(nvidia-smi --query-compute-apps=pid,gpu_uuid --format=csv,noheader 2>/dev/null | while IFS=, read pid uuid; do u=$(ps -o user= -p $pid 2>/dev/null | tr -d ' '); [ "$u" = "fangyuxuan" ] && echo "$uuid"; done | sort -u)
    n_idx=$(echo "$idxs" | grep -c GPU || echo 0)
    logs=$(ls -t GPU0_worker3.log GPU1_worker3.log GPU2_worker3.log GPU3_worker3.log 2>/dev/null | head -1)
    log_age=$(( ($(date +%s) - $(stat -c %Y "$logs" 2>/dev/null || date +%s)) / 60 ))
    mem=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader | awk -F', ' '$1==0||$1==1||$1==2||$1==3{printf "g%d=%dMB ",$1,$2+0}')
    el=$(( ($(date +%s) - start) / 60 ))
    echo "[$(date +%H:%M:%S) +${el}m] q=$n_q run=$n_run fail=$n_fail proc=$n_proc idx=${n_idx} logage=${log_age}m | $mem"
    if [ "$n_q" -eq 0 ] && [ "$n_run" -eq 0 ]; then echo "[monitor] 全部完成！"; exit 0; fi
    if [ "$n_idx" -ge 5 ]; then
        echo "[monitor] 警报：idx=$n_idx（≥5）gpu-watch 即将击杀！"
        nvidia-smi --query-compute-apps=pid,gpu_uuid --format=csv,noheader 2>/dev/null | while IFS=, read pid uuid; do u=$(ps -o user= -p $pid 2>/dev/null | tr -d ' '); [ "$u" = "fangyuxuan" ] && echo "  $pid ${uuid:0:10} $(ps -o args= -p $pid 2>/dev/null | cut -c1-50)"; done
        exit 1
    fi
    if [ "$el" -gt 15 ] && [ "$n_proc" -lt "$n_run" ]; then low=$((low+1)); [ "$low" -ge 2 ] && { echo "[monitor] 警报：进程数 < running 数连续 2 次"; exit 1; }; else low=0; fi
    if [ "$n_run" -gt 0 ] && [ "$log_age" -ge 8 ]; then echo "[monitor] 警报：日志 ${log_age} 分钟没增长"; exit 1; fi
    if [ "$n_fail" -gt 0 ]; then echo "[monitor] 警报：出现失败 conf"; exit 1; fi
    for m in $(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader | awk -F', ' '($1==0||$1==1||$1==2||$1==3) && ($2+0)>45000 {print $1}'); do
        echo "[monitor] 警报：GPU$m 显存超 45GB！"
    done
    sleep 60
done
