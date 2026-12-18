import csv
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = ROOT / "plots"

OUT.mkdir(exist_ok=True)

with open(DATA / "benchmark_results.csv") as f:
    rows = list(csv.DictReader(f))

n = np.array([int(r["N"]) for r in rows])
tiled = np.array([float(r["tiled_ms"]) for r in rows])

naive_rows = [r for r in rows if r["naive_ms"]]
n_naive = np.array([int(r["N"]) for r in naive_rows])
naive = np.array([float(r["naive_ms"]) for r in naive_rows])

# 1. Execution time
fig, ax = plt.subplots(figsize=(8, 5))
ax.plot(n_naive, naive, marker="o", label="Naive")
ax.plot(n, tiled, marker="s", label="Tiled")
ax.set_xlabel("Array size N")
ax.set_ylabel("Time, ms")
ax.set_title("GELU execution time")
ax.grid()
ax.legend()
fig.tight_layout()
fig.savefig(OUT / "execution_time.png", dpi=180)
plt.close(fig)

# 2. GFLOPS
fig, ax = plt.subplots(figsize=(8, 5))
ax.plot(n_naive, 4*n_naive/(naive/1000)/1e9,
        marker="o", label="Naive")
ax.plot(n, 4*n/(tiled/1000)/1e9,
        marker="s", label="Tiled")
ax.set_xlabel("Array size N")
ax.set_ylabel("GFLOPS")
ax.set_title("GELU GFLOPS")
ax.grid()
ax.legend()
fig.tight_layout()
fig.savefig(OUT / "gflops.png", dpi=180)
plt.close(fig)

# 3. Bandwidth
fig, ax = plt.subplots(figsize=(8, 5))
ax.plot(n_naive, 8*n_naive/(naive/1000)/1e9,
        marker="o", label="Naive")
ax.plot(n, 8*n/(tiled/1000)/1e9,
        marker="s", label="Tiled")
ax.set_xlabel("Array size N")
ax.set_ylabel("GB/s")
ax.set_title("GELU memory bandwidth")
ax.grid()
ax.legend()
fig.tight_layout()
fig.savefig(OUT / "bandwidth.png", dpi=180)
plt.close(fig)

# 4. Tile sweep
with open(DATA / "tile_sweep.csv") as f:
    sweep = list(csv.DictReader(f))

tiles = [int(r["tile_size"]) for r in sweep]
times = [float(r["median_ms"]) for r in sweep]

fig, ax = plt.subplots(figsize=(8, 5))
ax.plot(tiles, times, marker="o")
ax.set_xlabel("TILE_SIZE")
ax.set_ylabel("Time, ms")
ax.set_title("GELU tile size sweep (N=16385)")
ax.grid()
fig.tight_layout()
fig.savefig(OUT / "tile_sweep.png", dpi=180)
plt.close(fig)

print("Graphs saved to:", OUT)
