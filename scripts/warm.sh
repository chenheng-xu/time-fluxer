#!/bin/bash
# Keep the Python environment, the code and the data of the runs in the page cache of this node.
#
#     scripts/warm.sh <training code> <minutes>
#
# A new run then starts within the idle limit although another job keeps the file server busy. The
# environment is read every 40 s, because file attributes expire after 60 s.

code=$1
end=$(($(date +%s) + $2 * 60))
n=0
cd "$code" && source scripts/env.sh || exit 1
env=$(dirname "$(dirname "$PYTHON")")

read_data() {
    find "$code" "$TIMEHD_ROOT/cache" -type f -not -path "*/.git/*" -print0 2> /dev/null |
        xargs -0 -r -P 8 -n 1 cat > /dev/null 2>&1
}

read_environment() {
    find "$env"/lib/python3*/ "$env/bin" -type f \
        \( -name "*.pyc" -o -name "*.so*" -o -name "python3*" -o -name "*.py" \) \
        -print0 2> /dev/null | xargs -0 -r -P 32 -n 40 cat > /dev/null 2>&1
}

echo "$(date) $(hostname) $env, data $TIMEHD_ROOT"
while [ "$(date +%s)" -lt $end ]; do
    start=$(date +%s)
    if [ $((n % 30)) = 0 ]; then
        read_data &
    fi
    read_environment
    t=$(($(date +%s) - start))
    if [ $t -ge 15 ] || [ $((n % 90)) = 0 ]; then
        echo "$(date +%T) environment read in $t s"
    fi
    n=$((n + 1))
    sleep "${WARM_PAUSE:-40}"
done
