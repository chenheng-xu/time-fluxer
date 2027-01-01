#!/bin/bash
# Submit jobs for a shared pool (scripts/pool.py) while GPUs are free and runs are open.
#
#     setsid nohup bash pool_watch.sh <shared folder> <account> <folder of the scripts> \
#         <offset in s> <job name> >> <log> 2>&1 < /dev/null &
#
# Runs on the login node under the account until the time in <shared folder>/until-<account>, or
# else in <shared folder>/until. Once a minute it
#   - starts a job on the GPUs that are free, up to 8 GPUs and 5 jobs of the account and one GPU per
#     open run;
#   - queues one successor for all GPUs if the running jobs reach their time limit before the end
#     (users cannot extend a job), and stops them together just before that, so that the successor
#     can take over;
#   - withdraws a job that could start but does not within three minutes.
# At the end it stops all pool jobs of the account.
#
# To pause it: touch <shared folder>/WATCH_OFF
# To test it: POOL_BIN=<folder with fake squeue, sbatch, scancel, sinfo> POOL_TICK=<seconds>

s=$1 me=$2 here=$3 name=$5
tick=${POOL_TICK:-60}
export PATH=${POOL_BIN:-/cm/shared/apps/slurm/current/bin}:$PATH
export SLURM_CONF=/cm/shared/apps/slurm/var/etc/beida_h100/slurm.conf
[ -n "$POOL_BIN" ] || [ "$(id -un)" = "$me" ] || exit 1
sleep "$4"
declare -A since

say() {
    echo "$(date) $*"
}

# GPUs of usable nodes that have 8 free cores each.
free_gpus() {
    sinfo -h -p h100 -N -O NodeList:30,StateLong:30,CPUsState:30,Gres:40,GresUsed:80 | awk '
        function n(t) {
            if (!match(t, /gpu:([^:,(]*(\(null\))?:)?[0-9]+/)) return "gpu:0"
            return substr(t, RSTART, RLENGTH)
        }
        function last(t, a, k) {
            k = split(t, a, ":")
            return a[k] + 0
        }
        $2 ~ /^(idle|mixed|allocated)$/ {
            split($3, c, "/")
            g = last(n($4)) - last(n($5))
            k = int(c[2] / 8)
            t += g < k ? g : k
        }
        END { print t + 0 }'
}

# start <GPUs> <minutes>: submit a job. The cluster allows a job three days at most.
start() {
    sbatch --parsable --job-name="$name" --gpus="$1" --nodes="1-$1" \
        --time=$(($2 < 4320 ? $2 : 4320)) --output="$s/$me/logs/%x-%j.out" \
        "$here/pool.sbatch" "$s" "$me" "$here" 2>&1
}

# open_runs <most>: runs that nobody works on, at most so many.
open_runs() {
    local n
    n=$(bash "$here/pool_open.sh" "$s")
    echo $((n < $1 ? n : $1))
}

while :; do
    now=$(date +%s)
    end=$(cat "$s/until-$me" 2> /dev/null || cat "$s/until")
    left=$((end - now))
    if [ $left -le 0 ]; then
        for c in "$s/$me"/control-*[0-9]; do
            [ -e "$c" ] && echo stop > "$c"
        done
        for j in $(squeue -h -u "$me" -n "$name" -t PD -o %i); do
            scancel "$j"
        done
        break
    fi

    # One line per job of the account: id, state, reason, GPUs, time limit, name.
    all=$(squeue -h -u "$me" \
        -O 'JobID:20,StateCompact:10,Reason:50,tres-alloc:200,EndTime:30,Name:40') || {
        sleep "$tick"
        continue
    }
    jobs=0 used=0 waits=0 first=999999999
    runs=$(awk '$2 != "PD"' <<< "$all" | grep -oE 'gres/gpu=[0-9]+' |
        awk -F= '{ s += $2 } END { print s + 0 }')
    while read -r j state reason tres limit n; do
        [ -n "$j" ] || continue
        g=$(grep -oE 'gres/gpu=[0-9]+' <<< "$tres" | head -1 | cut -d= -f2)
        g=${g:-0}
        jobs=$((jobs + 1))
        # It waits for GPUs of this account.
        if [ "$state" = PD ] && { [[ $reason = QOS* ]] || [ $((runs + g)) -gt 8 ]; }; then
            waits=1
            unset "since[$j]"
            continue
        fi
        used=$((used + g))
        [ "$n" = "$name" ] || continue
        if [ "$state" = PD ]; then
            since[$j]=${since[$j]:-$now}
            if [ $((now - since[$j])) -ge 180 ]; then
                scancel "$j"
                say "withdrew $j"
            fi
        elif [ "$state" = R ]; then
            l=$(($(date -d "$limit" +%s) - now))
            [ $l -ge $first ] || first=$l
        fi
    done <<< "$all"

    # The first job ends now anyway: stop those that end with it at once, for the successor.
    if [ $first -lt 150 ]; then
        while read -r j state _ _ limit n; do
            [ "$state $n" = "R $name" ] && [ $(($(date -d "$limit" +%s) - now)) -lt 300 ] &&
                [ -e "$s/$me/control-$j" ] && echo stop > "$s/$me/control-$j" &&
                say "stopped $j at its limit"
        done <<< "$all"
    fi

    if [ $left -gt 1200 ] && [ ! -e "$s/WATCH_OFF" ] && [ $jobs -lt 5 ]; then
        free=$(free_gpus)
        free=${free:-0}
        if [ "$free" -gt 0 ] && [ $used -lt 8 ]; then
            n=$(open_runs $((free < 8 - used ? free : 8 - used)))
            [ "$n" -gt 0 ] && say "free $free, in use here $used GPUs in $jobs jobs," \
                "start $n: $(start "$n" $((left / 60 + 5)))"
        elif [ $used -ge 8 ] && [ $waits = 0 ] && [ $((first + 1200)) -lt $left ]; then
            n=$(open_runs 8)
            [ "$n" -gt 0 ] && say "limit in $((first / 60)) min, end in $((left / 60)) min," \
                "successor with $n GPUs: $(start "$n" $(((left - first) / 60 + 15)))"
        fi
    fi
    sleep $((left < tick ? left : tick))
done
say end
