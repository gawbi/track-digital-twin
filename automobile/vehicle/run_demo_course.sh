#!/bin/sh
exec "$(dirname "$0")/run_mission.sh" --direction cw --controller hyb2m-direct-v2 --south-demo-route --west-early-pivot --stop-on-return --vision --horn-pin 12 --vision-view 5000 "$@"
