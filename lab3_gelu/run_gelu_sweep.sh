#!/bin/bash
set -euo pipefail

SRC="$HOME/cann-samples/gelu_lab/erf_test/erf_test.asc"
BUILD="$HOME/cann-samples/build-sim/gelu"
LOGDIR="$HOME/gelu_results"

mkdir -p "$LOGDIR"

if [ ! -f "$SRC" ]; then
    echo "ERROR: source file not found: $SRC"
    exit 1
fi

if [ ! -d "$BUILD" ]; then
    echo "ERROR: build directory not found: $BUILD"
    exit 1
fi

source /usr/local/Ascend/cann-9.2.0/set_env.sh

BACKUP=$(mktemp)
cp "$SRC" "$BACKUP"

restore() {
    cp "$BACKUP" "$SRC"
    rm -f "$BACKUP"
    echo "Original source restored."
}

trap restore EXIT INT TERM

run_case() {
    local N=$1
    local TILE=$2
    local NAME=$3

    echo
    echo "=========================================="
    echo "Running: N=$N TILE_SIZE=$TILE"
    echo "=========================================="

    sed -E -i \
        "s/^constexpr uint32_t ELEMENTS = [0-9]+;/constexpr uint32_t ELEMENTS = $N;/" \
        "$SRC"

    sed -E -i \
        "s/^constexpr uint32_t TILE_SIZE = [0-9]+;/constexpr uint32_t TILE_SIZE = $TILE;/" \
        "$SRC"

    echo "Building..."

    cmake --build "$BUILD" -j"$(nproc)" \
        > "$LOGDIR/${NAME}_build.log" 2>&1 || {
            cat "$LOGDIR/${NAME}_build.log"
            exit 1
        }

    echo "Running..."

    (
        cd "$BUILD"
        ./demo
    ) 2>&1 | tee "$LOGDIR/${NAME}.log"
}

# Основные размеры массива
run_case 4096  1024  n4096
run_case 8192  1024  n8192
run_case 12288 1024  n12288
run_case 16384 1024  n16384

# Исследование размера тайла при N=16385
run_case 16385 256  n16385_tile256
run_case 16385 512  n16385_tile512
run_case 16385 1024 n16385_tile1024
run_case 16385 2048 n16385_tile2048
run_case 16385 4096 n16385_tile4096

echo
echo "=========================================="
echo "ALL EXPERIMENTS FINISHED"
echo "=========================================="

echo "Logs saved in: $LOGDIR"

echo
echo "========== SUMMARY =========="

grep -EH \
    "Elements:|Tile size:|Naive median:|Tiled median:|Max absolute error:|Max relative error:|RMSE:|Naive / Tiled time ratio:" \
    "$LOGDIR"/*.log \
    > "$LOGDIR/summary.txt"

cat "$LOGDIR/summary.txt"

