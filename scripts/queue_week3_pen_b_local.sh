#!/bin/bash
# wait for the job started by the first pen queue (exact PID $1), then run the reordered pen job list
while kill -0 "$1" 2>/dev/null; do sleep 30; done
exec /home/owen/courses/csc2626/project/scripts/queue_week3_pen_local.sh
