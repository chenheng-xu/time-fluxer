#!/bin/bash
# Give a waiting training job the GPUs that are free, while no other one is running.
#
#     scripts/fit.sh [plan]
#
# Runs every minute from cron on the login node, with Slurm commands and awk only; "plan" only
# prints. A running job sizes its successor itself (experiments/job.py), so this covers the time in
# which it only waits, for example when somebody took the GPUs during the hand-over. The request is
# changed in place, which keeps the place in the queue:
#   - all GPUs if the cluster has them, on as few nodes as possible;
#   - after 3 minutes what is free;
#   - if nothing is free one GPU, so that it starts as soon as one is. Once it runs it takes more.
# To turn it off: touch $TIF_DDN/FIT_OFF

export PATH=${FIT_PATH:-/cm/shared/apps/slurm/current/bin:/usr/bin:/bin}
export SLURM_CONF=${SLURM_CONF:-/cm/shared/apps/slurm/var/etc/beida_h100/slurm.conf}
T=${TIF_DDN:-/mnt/ddn/chenheng/tif}
NAME=${FIT_NAME:-ftft}
REASONS=${FIT_REASONS:-Priority|Resources|None|ReqNodeNotAvail.*|Nodes_required.*}
CPUS=8
PATIENCE=180
since=$T/$NAME.waiting

[ -d "$T" ] && [ ! -e "$T/FIT_OFF" ] || exit 0
exec 9> "$T/fit.lock"
flock -n 9 || exit 0
jobs=$(squeue -h -u "$(id -un)" -n "$NAME" -o '%T|%A|%Q|%k|%r') || exit 0
waiting=$(grep -m 1 -E "^PENDING\|.*\|($REASONS)$" <<< "$jobs") || {
    rm -f "$since"
    exit 0
}
if grep -qvE '^(PENDING|COMPLETING)\|' <<< "$jobs"; then # one is running
    rm -f "$since"
    exit 0
fi
IFS='|' read -r _ job priority comment _ <<< "$waiting"
most=4
[[ $comment =~ ^max=([1-4])$ ]] && most=${BASH_REMATCH[1]} # fewer runs than that are left

now=$(date +%s)
read -r seen start 2> /dev/null < "$since"
if [ "$seen" != "$job" ]; then
    start=$now
    echo "$job $now" > "$since"
fi
age=$((now - start))
if grep -q '^COMPLETING' <<< "$jobs" && [ $age -lt $PATIENCE ]; then # its GPUs come back first
    exit 0
fi

# GPUs with enough free cores on usable nodes, less what the jobs before this one ask for.
gpus='function gpus(s) {
    gsub(/[(][^)]*[)]/, "", s)
    if (!match(s, /gpu[:=]([^:,=]*:)?[0-9]+/)) return 0
    s = substr(s, RSTART, RLENGTH)
    sub(/.*[:=]/, "", s)
    return s + 0
}'
nodes=$(sinfo -h -p h100 -N -O NodeList:30,StateLong:30,CPUsState:30,Gres:40,GresUsed:80) &&
    [ -n "$nodes" ] || exit 0
queue=$(squeue -h -p h100 -t PD -O PriorityLong:30,Reason:40,tres-alloc:120) || exit 0
free=$(awk -v per=$CPUS "$gpus"'
    $2 ~ /^(idle|mixed|allocated)$/ {
        split($3, c, "/")
        g = gpus($4) - gpus($5)
        n = int(c[2] / per)
        t += (g < n ? g : n)
    }
    END { print t + 0 }' <<< "$nodes")
ahead=$(awk -v mine="$priority" "$gpus"'
    $2 ~ /^(Priority|Resources|None)$/ && $1 + 0 > mine + 0 { t += gpus($NF) }
    END { print t + 0 }' <<< "$queue")
could=$((free - ahead))

if [ $could -ge "$most" ]; then
    want=$most
elif [ $age -lt $PATIENCE ]; then
    exit 0
elif [ $could -ge 1 ]; then
    want=$could
else
    want=1
fi
has=$(scontrol -o show job "$job" | grep -oE 'TresPerJob=gres:gpu:[0-9]+' | grep -oE '[0-9]+$') ||
    exit 0
[ "$has" != "$want" ] || exit 0
message="$(date +%m-%dT%H:%M:%S) $job waits ${age}s for $has GPUs, $free free, "
message+="$ahead asked for before it: now $want"
if [ "$1" = plan ]; then
    echo "$message (plan)"
    exit 0
fi
shape=("NumNodes=1-$want" "TresPerJob=gres:gpu:$want" "NumCPUs=$((CPUS * want))")
if error=$(scontrol update "JobId=$job" "${shape[@]}" 2>&1); then
    echo "$message"
else
    echo "$message failed: $error"
fi
