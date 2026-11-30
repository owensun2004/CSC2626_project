#!/bin/bash
# wait for the job started by the first door/hammer queue (exact PID $1), then run the reordered job list
while kill -0 "$1" 2>/dev/null; do sleep 30; done
exec bash /home/owen/courses/csc2626/project/scripts/queue_week3_dh_local.sh
