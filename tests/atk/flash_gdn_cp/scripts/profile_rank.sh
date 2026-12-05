#!/usr/bin/env bash
set -e
py=$1
script=$2
output=$3
shift 3
exec msprof --output="$output/rank_${RANK}" --application="$py $script $*"
