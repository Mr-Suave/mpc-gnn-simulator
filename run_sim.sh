#!/bin/bash
set -e

CSV_FILE="${1:-formatted_transactions.csv}"
MAX_EDGES="${2:-20000}"
EPOCHS="${3:-10}"
LR="${4:-0.05}"
MOMENTUM="${5:-0.9}"
POS_RATE="${6:-0.05}"

make

HIDDEN="${HIDDEN:-32}" LAYERS="${LAYERS:-2}" EDGE_UPDATES="${EDGE_UPDATES:-1}" \
    ./split_shares "$CSV_FILE" shares_data "$MAX_EDGES" "$POS_RATE"

DIR="$(pwd)"

if [[ "$OSTYPE" == "darwin"* ]]; then
    osascript -e "tell application \"Terminal\" to do script \"cd '$DIR' && ./party 0 shares_data $EPOCHS $LR $MOMENTUM\""
    osascript -e "tell application \"Terminal\" to do script \"cd '$DIR' && ./party 1 shares_data $EPOCHS $LR $MOMENTUM\""
    osascript -e "tell application \"Terminal\" to do script \"cd '$DIR' && ./party 2 shares_data $EPOCHS $LR $MOMENTUM\""
    echo "Launched 3 independent party processes in separate macOS Terminal windows."
else
    ./party 0 shares_data "$EPOCHS" "$LR" "$MOMENTUM" > party0.log 2>&1 &
    PID0=$!
    ./party 1 shares_data "$EPOCHS" "$LR" "$MOMENTUM" > party1.log 2>&1 &
    PID1=$!
    ./party 2 shares_data "$EPOCHS" "$LR" "$MOMENTUM" > party2.log 2>&1 &
    PID2=$!
    echo "Started Party 0 (PID: $PID0), Party 1 (PID: $PID1), Party 2 (PID: $PID2)"
    echo "Track logs with: tail -f party0.log party1.log party2.log"
    wait $PID0 $PID1 $PID2
fi
