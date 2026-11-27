#!/bin/bash
# week 3d: sparse-autoencoder runs; waits for the running week-3c queue (pid $1) to exit, then runs every unclaimed job
while kill -0 "$1" 2>/dev/null; do sleep 60; done
exec /home/owen/courses/csc2626/project/scripts/queue_week3_local.sh
