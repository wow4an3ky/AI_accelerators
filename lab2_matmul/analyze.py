import sys
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

lab, path = sys.argv[1], sys.argv[2]
df = pd.read_csv(path)
df["ver"] = [f"{r.version}_t{r.threads}" if r.version in ("omp", "omp_simd") else r.version
             for r in df.itertuples()]

main = df[df.kind == "main"].copy()
base = main[main.version == "naive"].set_index(["M", "K", "N"])["t_ms"]
main["speedup"] = [base[(r.M, r.K, r.N)] / r.t_ms for r in main.itertuples()]
main["size"] = [f"{r.M}x{r.N}" if lab == "softmax" else f"{r.N}" for r in main.itertuples()]
vers = list(pd.unique(main.ver))
order = list(pd.unique(main["size"]))

titles = {"t_ms": "Таблица 1. Время t (мс)", "gflops": "Таблица 2. GFLOPS",
          "gbs": "Таблица 3. GB/s", "speedup": "Таблица 4. Ускорение S"}
with open(f"{lab}_tables.md", "w") as out:
    for m, title in titles.items():
        p = main.pivot_table(index="size", columns="ver", values=m).reindex(index=order, columns=vers)
        out.write(f"### {title}\n\n{p.round(3).to_markdown()}\n\n")
        p.to_csv(f"{lab}_table_{m}.csv")
    e = main.pivot_table(index="size", columns="ver", values="max_abs").reindex(index=order, columns=vers)
    r = main.pivot_table(index="size", columns="ver", values="max_rel").reindex(index=order, columns=vers)
    out.write(f"### Максимальная абсолютная ошибка\n\n{e.to_markdown(floatfmt='.2e')}\n\n")
    out.write(f"### Максимальная относительная ошибка\n\n{r.to_markdown(floatfmt='.2e')}\n\n")

def plot(sub, xcol, ycol, ylabel, xlabel, fname, logy=False):
    plt.figure(figsize=(10, 5))
    for v in vers:
        s = sub[sub.ver == v].sort_values(xcol)
        if len(s):
            plt.plot(s[xcol], s[ycol], marker="o", label=v)
    plt.xscale("log", base=2)
    if logy:
        plt.yscale("log")
    plt.xlabel(xlabel); plt.ylabel(ylabel); plt.grid(True, which="both", alpha=.3)
    plt.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1)); plt.tight_layout()
    plt.savefig(fname, dpi=150, bbox_inches="tight"); plt.close()

metrics = [("gflops", "GFLOPS", True, "g1_gflops"),
           ("gbs", "GB/s", True, "g2_gbs"),
           ("t_ms", "Время, мс", True, "g3_time")]
if lab == "softmax":
    A = main[main.M == 1024]; B = main[main.N == 1024]
    for y, yl, lg, nm in metrics:
        plot(A, "N", y, yl, "N (длина строки), M=1024", f"{nm}_fixedM.png", lg)
        plot(B, "M", y, yl, "M (число строк), N=1024", f"{nm}_fixedN.png", lg)
    names = {(1024, 128): "small (1024x128)", (1024, 1024): "medium (1024x1024)", (1024, 8192): "large (1024x8192)"}
else:
    for y, yl, lg, nm in metrics:
        plot(main, "N", y, yl, "N (матрицы N x N x N)", f"{nm}.png", lg)
    names = {(128, 128): "small (128)", (1024, 1024): "medium (1024)", (4096, 4096): "large (4096)"}

sc = df[df.kind == "scaling"]
for version in ("omp", "omp_simd"):
    plt.figure(figsize=(7, 5))
    maxth = 1
    for (m, n), label in names.items():
        s = sc[(sc.version == version) & (sc.M == m) & (sc.N == n)].sort_values("threads")
        if s.empty:
            continue
        t1 = s[s.threads == 1].t_ms.iloc[0]
        plt.plot(s.threads, t1 / s.t_ms, marker="o", label=label)
        maxth = max(maxth, s.threads.max())
    plt.plot(range(1, maxth + 1), range(1, maxth + 1), "k--", label="идеал")
    plt.xlabel("Число потоков"); plt.ylabel("Ускорение относительно 1 потока")
    plt.title(f"Масштабируемость OpenMP ({version})"); plt.grid(True, alpha=.3); plt.legend()
    plt.tight_layout(); plt.savefig(f"g4_scaling_{version}.png", dpi=150); plt.close()
print("OK")
