#!/usr/bin/env bash
# Backstop: delete this pod after $1 seconds whatever happens (results are pulled every 10 min from outside).
sleep "${1:?seconds}"
export RUNPOD_API_KEY=$(tr '\0' '\n' < /proc/1/environ | sed -n 's/^RUNPOD_API_KEY=//p')
ID=$(tr '\0' '\n' < /proc/1/environ | sed -n 's/^RUNPOD_POD_ID=//p')
echo "$(date) watchdog: removing pod $ID" >> /workspace/watchdog.log
runpodctl remove pod "$ID" >> /workspace/watchdog.log 2>&1
