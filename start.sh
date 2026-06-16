#!/bin/bash
# start.sh  –  Build and run Opstan miner on vast.ai
# Usage: ./start.sh <host> <port> <account>
# Or set env vars: POOL_HOST, POOL_PORT, ACCOUNT

set -e

POOL_HOST="${1:-${POOL_HOST:-188.137.225.141}}"
POOL_PORT="${2:-${POOL_PORT:-4444}}"
ACCOUNT="${3:-${ACCOUNT:?'Set ACCOUNT env var or pass as 3rd argument'}}"

echo "=== Opstan Miner Setup ==="
echo "Pool:    $POOL_HOST:$POOL_PORT"
echo "Account: ${ACCOUNT:0:20}..."
echo ""

# Build
make -j$(nproc)

echo ""
echo "=== Starting miner ==="
exec ./opstan_miner "$POOL_HOST" "$POOL_PORT" "$ACCOUNT"
