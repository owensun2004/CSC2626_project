#!/bin/bash
# runs after the first week-3 queue (pid given as $1) exits; picks up the high-sigma latent runs (others are DONE/CLAIMed)
while kill -0 "$1" 2>/dev/null; do sleep 60; done
exec /home/owen/courses/csc2626/project/scripts/queue_week3_local.sh
