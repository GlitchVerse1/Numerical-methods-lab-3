from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.datasets import load_iris

BASE = Path(__file__).parent
DATA, FIGS, HTML = BASE / "data", BASE / "figs", BASE / "interactive"
for p in (DATA, FIGS, HTML):
    p.mkdir(exist_ok=True)

SEED, BOOT_B, BOOT_SP = 67, 1000, "versicolor"
FEATS = ["sepal_length", "sepal_width", "petal_length", "petal_width"]
SPECIES = ["setosa", "versicolor", "virginica"]
COL = {"setosa": "blue", "versicolor": "orange", "virginica": "green"}

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10.5,
                     "axes.grid": True, "grid.alpha": 0.3, "figure.dpi": 150})

# Подготовка данных
rng = np.random.default_rng(SEED)
A = rng.normal(0, 1, 1000)
B = rng.uniform(-3, 3, 1000)
C = np.concatenate([rng.normal(-2, 0.5, 500), rng.normal(2, 0.5, 500)])
rng.shuffle(C)
syn = pd.DataFrame({"A": A, "B": B, "C": C})
syn.to_csv(DATA / "synthetic.csv", index=False)

iris = load_iris(as_frame=True)
df = iris.data.rename(columns={"sepal length (cm)": "sepal_length", "sepal width (cm)": "sepal_width",
                               "petal length (cm)": "petal_length", "petal width (cm)": "petal_width"})
df["species"] = [iris.target_names[t] for t in iris.target]
df.to_csv(DATA / "iris.csv", index=False)

print(df.head(), "\nРазмер:", df.shape)
print(df.dtypes, "\nПропуски:\n", df.isna().sum())
print(df.species.value_counts().reindex(SPECIES))

# Числовые характеристики
def describe(x):
    x = np.asarray(x, float)
    q25, q75 = np.quantile(x, [0.25, 0.75])
    return dict(n=int(x.size), min=float(x.min()), max=float(x.max()),
                mean=float(x.mean()), median=float(np.median(x)),
                std=float(x.std(ddof=1)), q25=float(q25), q75=float(q75),
                R=float(x.max() - x.min()), IQR=float(q75 - q25))

descr = {k: describe(syn[k]) for k in "ABC"}
descr.update({f: describe(df[f]) for f in FEATS})
tab = pd.DataFrame(descr).T
print(tab.loc[list("ABC")].round(3), "\n", tab.loc[FEATS].round(3))

pet = {}
for s in SPECIES:
    x = df.loc[df.species == s, "petal_length"].values
    d = describe(x)
    lo_f, hi_f = d["q25"] - 1.5 * d["IQR"], d["q75"] + 1.5 * d["IQR"]
    d["outliers"] = sorted(x[(x < lo_f) | (x > hi_f)].tolist())
    pet[s] = d
print(pd.DataFrame(pet).T[["n", "mean", "median", "std", "IQR"]].round(3))

sa = np.sort(A)
print("A первые 5:", sa[:5].round(3), "последние 5:", sa[-5:].round(3))

ms = max("ABC", key=lambda k: descr[k]["std"])
mi = max(FEATS, key=lambda f: descr[f]["IQR"])
print("Максимальное std:", ms, "| Максимальный IQR:", mi)

corr = df[FEATS].corr(method="pearson")
print(corr.round(2))
best = None
for i in range(4):
    for j in range(i + 1, 4):
        r = float(corr.values[i, j])
        if best is None or abs(r) > abs(best["r"]):
            best = {"f1": FEATS[i], "f2": FEATS[j], "r": r}
print("Наибольшая |r|:", best["f1"], best["f2"], round(best["r"], 4))

for s in SPECIES:
    x = df.loc[df.species == s, "petal_length"].values
    print(s, "доля petal_length <= 4 см:", (x <= 4).mean())

# Графики
def save_png(fig, name):
    fig.savefig(FIGS / name, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("figs/" + name)

def save_html(pf, name, title):
    pf.update_layout(title=title, template="plotly_white",
                     font=dict(family="DejaVu Sans, Arial", size=13))
    pf.write_html(HTML / name, include_plotlyjs=True, full_html=True)
    print("interactive/" + name)

def ecdf(ax, x, left, right, label, color):
    xs = np.sort(np.asarray(x))
    ys = np.arange(1, xs.size + 1) / xs.size
    ax.step(np.r_[left, xs, right], np.r_[0.0, ys, 1.0], where="post",
            label=label, color=color, lw=1.6)

lo, hi = float(syn.values.min()), float(syn.values.max())
bins20 = np.linspace(lo, hi, 21)
petals = {s: df.loc[df.species == s, "petal_length"].values for s in SPECIES}

# гистограммы A, B, C
fig, axes = plt.subplots(1, 3, figsize=(11, 3.6), sharey=True, constrained_layout=True)
for ax, name, x in zip(axes, "ABC", (A, B, C)):
    ax.hist(x, bins=bins20, color="lightblue", edgecolor="white")
    ax.axvline(x.mean(), color="crimson", lw=1.6, label="среднее")
    ax.axvline(np.median(x), color="darkorange", ls="--", lw=1.6, label="медиана")
    ax.set_title(f"Выборка {name}")
    ax.set_xlabel("Значение")
    ax.legend(fontsize=8)
axes[0].set_ylabel("Число наблюдений")
fig.suptitle("Гистограммы A, B, C: 20 общих интервалов на диапазоне трёх выборок")
save_png(fig, "fig01_hist_ABC.png")

pf = make_subplots(rows=1, cols=3, subplot_titles=[f"Выборка {s}" for s in "ABC"], shared_yaxes=True)
for j, (name, x) in enumerate(zip("ABC", (A, B, C)), start=1):
    pf.add_trace(go.Histogram(x=x, xbins=dict(start=lo, end=hi, size=(hi - lo) / 20), marker_color="lightblue", showlegend=False), 1, j)
    pf.add_vline(x=float(x.mean()), line_color="crimson", line_width=2, row=1, col=j)
    pf.add_vline(x=float(np.median(x)), line_color="darkorange", line_width=2, line_dash="dash", row=1, col=j)
    pf.update_xaxes(title_text="Значение", row=1, col=j)
pf.add_trace(go.Scatter(x=[None], y=[None], mode="lines", name="среднее", line=dict(color="crimson", width=2)))
pf.add_trace(go.Scatter(x=[None], y=[None], mode="lines", name="медиана", line=dict(color="darkorange", width=2, dash="dash")))
pf.update_yaxes(title_text="Число наблюдений", row=1, col=1)
save_html(pf, "hist_ABC.html", "Гистограммы A, B, C (20 общих интервалов)")

# выборка C при 5 / 15 / 40 интервалах
fig, axes = plt.subplots(1, 3, figsize=(11, 3.4), sharey=True, constrained_layout=True)
for ax, k in zip(axes, (5, 15, 40)):
    ax.hist(C, bins=np.linspace(C.min(), C.max(), k + 1), color="lightgreen", edgecolor="white")
    ax.set_title(f"{k} интервалов")
    ax.set_xlabel("Значение")
axes[0].set_ylabel("Число наблюдений")
fig.suptitle("Выборка C: число интервалов меняет видимость скоплений")
save_png(fig, "fig02_hist_C_bins.png")

# столбчатая диаграмма видов
counts = df.species.value_counts().reindex(SPECIES)
fig, ax = plt.subplots(figsize=(6.4, 4), constrained_layout=True)
bars = ax.bar(SPECIES, counts.values, color=[COL[s] for s in SPECIES], width=0.55)
for b, cnt in zip(bars, counts.values):
    ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1,
            f"{cnt}\n({cnt / len(df):.1%})", ha="center", va="bottom")
ax.set_ylim(0, 62)
ax.set_ylabel("Число растений")
ax.set_xlabel("Вид ириса")
ax.set_title("Iris: количество растений каждого вида (n = 150)")
save_png(fig, "fig03_species_bar.png")

# ящик с усами petal_length по видам
fig, ax = plt.subplots(figsize=(6.8, 4.4), constrained_layout=True)
bp = ax.boxplot([petals[s] for s in SPECIES], whis=1.5, widths=0.5,
                patch_artist=True, medianprops=dict(color="black", lw=1.6))
for patch, s in zip(bp["boxes"], SPECIES):
    patch.set_facecolor(COL[s]); patch.set_alpha(0.55)
ax.set_xticks([1, 2, 3]); ax.set_xticklabels(SPECIES)
ax.set_ylabel("Длина лепестка, см")
ax.set_xlabel("Вид ириса")
ax.set_title("petal_length по видам: ящик = Q0.25–Q0.75, усы по правилу 1.5·IQR")
save_png(fig, "fig04_boxplot_petal_length.png")

# рассеяние petal_length - petal_width
fig, ax = plt.subplots(figsize=(6.8, 4.6), constrained_layout=True)
for s in SPECIES:
    d = df[df.species == s]
    ax.scatter(d.petal_length, d.petal_width, s=26, alpha=0.85,
               color=COL[s], label=s, edgecolors="white", linewidths=0.4)
ax.set_xlabel("Длина лепестка, см")
ax.set_ylabel("Ширина лепестка, см")
ax.set_title("Iris: длина и ширина лепестка по видам")
ax.legend(title="Вид")
save_png(fig, "fig05_scatter_petal.png")

pf = go.Figure()
for s in SPECIES:
    d = df[df.species == s]
    pf.add_trace(go.Scatter(x=d.petal_length, y=d.petal_width, mode="markers", name=s,
                            marker=dict(color=COL[s], size=8, opacity=0.85),
                            hovertemplate="длина %{x:.1f} см<br>ширина %{y:.1f} см"
                                          "<extra>" + s + "</extra>"))
pf.update_xaxes(title_text="Длина лепестка, см")
pf.update_yaxes(title_text="Ширина лепестка, см")
save_html(pf, "scatter_petal.html", "Iris: длина и ширина лепестка по видам")

# корреляционная матрица
fig, ax = plt.subplots(figsize=(6.6, 5.4), constrained_layout=True)
im = ax.imshow(corr.values, vmin=-1, vmax=1, cmap="RdBu_r")
ax.set_xticks(range(4)); ax.set_xticklabels(FEATS, rotation=25, ha="right")
ax.set_yticks(range(4)); ax.set_yticklabels(FEATS)
for i in range(4):
    for j in range(4):
        ax.text(j, i, f"{corr.values[i, j]:.2f}", ha="center", va="center",
                color="white" if abs(corr.values[i, j]) > 0.55 else "black")
ax.grid(False)
fig.colorbar(im, ax=ax, shrink=0.85, label="Коэффициент корреляции Пирсона")
ax.set_title("Корреляции Пирсона четырёх измеряемых признаков Iris")
save_png(fig, "fig06_corr_heatmap.png")

# ЭФР выборок A, B, C
fig, ax = plt.subplots(figsize=(7.2, 4.6), constrained_layout=True)
for name, x, c in zip("ABC", (A, B, C), ("blue", "green", "red")):
    ecdf(ax, x, lo - 0.2, hi + 0.2, name, c)
ax.set_xlabel("Значение")
ax.set_ylabel("Накопленная доля наблюдений")
ax.set_ylim(0, 1.02)
ax.set_title("ЭФР выборок A, B, C (ступенчатые линии)")
ax.legend(title="Выборка")
save_png(fig, "fig07_ecdf_ABC.png")

# ЭФР petal_length по видам, медианы и линия x = 4
fig, ax = plt.subplots(figsize=(7.2, 4.6), constrained_layout=True)
for s in SPECIES:
    ecdf(ax, petals[s], 0.7, 7.2, s, COL[s])
    ax.plot(np.median(petals[s]), 0.5, "o", color=COL[s], ms=7, zorder=5)
ax.axhline(0.5, color="gray", ls="--", lw=1)
ax.text(7.15, 0.52, "уровень 0.5", ha="right", fontsize=8, color="gray")
ax.axvline(4.0, color="gray", ls=":", lw=1.2)
ax.text(4.05, 0.03, "x = 4 см", fontsize=8, color="gray")
ax.set_xlabel("Длина лепестка, см")
ax.set_ylabel("Накопленная доля наблюдений вида")
ax.set_ylim(0, 1.02)
ax.set_title("ЭФР petal_length по видам (каждая кривая на своё n = 50); точки - медианы")
ax.legend(title="Вид", loc="upper left")
save_png(fig, "fig08_ecdf_petal_by_species.png")

# Бутстреп
x = df.loc[df.species == BOOT_SP, "petal_length"].values
n = x.size
brng = np.random.default_rng(SEED)
idx = brng.integers(0, n, size=(BOOT_B, n))
means, medians = x[idx].mean(axis=1), np.median(x[idx], axis=1)
pd.DataFrame({"mean": means, "median": medians}).to_csv(
    DATA / f"bootstrap_{BOOT_SP}.csv", index=False)

print("Исходные среднее/медиана:", x.mean(), np.median(x))
print("std бутстрепа: средние", round(means.std(ddof=1), 4),
      "| медианы", round(medians.std(ddof=1), 4),
      "| отношение", round(medians.std(ddof=1) / means.std(ddof=1), 2))

# распределения бутстреп-средних и бутстреп-медиан
fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), constrained_layout=True)
axes[0].hist(means, bins=np.linspace(means.min(), means.max(), 26),
             color="lightblue", edgecolor="white")
axes[0].set_title("Бутстреп-средние")
axes[0].set_xlabel("Среднее petal_length, см")
axes[1].hist(medians, bins=np.arange(medians.min() - 0.025, medians.max() + 0.075, 0.05),
             color="lightgreen", edgecolor="white")
axes[1].set_title("Бутстреп-медианы")
axes[1].set_xlabel("Медиана petal_length, см")
for ax, v, orig in zip(axes, (means, medians), (x.mean(), np.median(x))):
    ax.axvline(orig, color="crimson", lw=1.8, label=f"исходное = {orig:.2f}")
    ax.set_ylabel("Число бутстреп-выборок")
    ax.text(0.98, 0.95, f"std = {v.std(ddof=1):.3f} см", transform=ax.transAxes,
            ha="right", va="top", fontsize=9, bbox=dict(fc="white", ec="gray", alpha=0.8))
    ax.legend(fontsize=8, loc="upper left")
fig.suptitle("Versicolor: 1000 бутстреп-выборок (n = 50, с возвращением)")
save_png(fig, "fig09_bootstrap.png")

print("Готово.")