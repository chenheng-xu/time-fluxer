#!/bin/bash
# State of a shared pool (scripts/pool.py).
#
#     scripts/pool_open.sh <shared folder> [list]
#
# Prints the number of runs that nobody works on or, with "list", one line per run: open, running,
# done or failed.

s=$1
now=$(mktemp "$s/claims/.clock-XXXXXX" 2> /dev/null || mktemp)
clock=$(stat -c %Y "$now") # the clock of the file server
rm -f "$now"

ended=$(while read -r account folder; do
    ls "$folder" 2> /dev/null | grep -E '\.(json|failed)$' | sed "s#^#$account #"
done < "$s/folders.txt")
last=$(ls "$s/claims" |
    awk -F@ 'NF == 2 && $2 > m[$1] { m[$1] = $2 } END { for (r in m) print r "@" m[r] }')

while read -r name; do
    state=open
    if grep -qF " $name.json" <<< "$ended"; then
        state="done $(grep -F " $name.json" <<< "$ended" | head -1 | cut -d' ' -f1)"
    elif grep -qF " $name.failed" <<< "$ended"; then
        state=failed
    elif claim=$(grep -F "$name@" <<< "$last"); then
        read -r word rest < "$s/claims/$claim" || true
        age=$((clock - $(stat -c %Y "$s/claims/$claim")))
        [ "$word" != free ] && [ $age -lt 600 ] && state="running $rest"
    fi
    echo "$name $state"
done < "$s/names.txt" | if [ "$2" = list ]; then cat; else grep -c ' open$'; fi
