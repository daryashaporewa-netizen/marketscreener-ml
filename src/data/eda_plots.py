from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd
from src.data.loader import load_all_raw

OUT_DIR = Path("reports/figures")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def build_eda_charts(sample_instrument: str = "ASTR", window_bars: int = 360) -> None:
    raw_df = load_all_raw(keep_forbidden_for_audit=False)
    labels_df = pd.read_parquet("data/processed/labels_direction_1m.parquet")

    # 1. График цены и разметки для одного инструмента (отрезок 6 часов = 360 минут)
    inst_raw = raw_df[raw_df["instrument"] == sample_instrument].sort_values("timestamp")
    inst_lbl = labels_df[labels_df["instrument"] == sample_instrument].sort_values("timestamp")
    merged = pd.merge(inst_raw, inst_lbl, on=["instrument", "timestamp"], how="inner").iloc[
        :window_bars
    ]
    merged["dt"] = pd.to_datetime(merged["timestamp"], unit="ms", utc=True)

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(14, 8), sharex=True, gridspec_kw={"height_ratios": [2, 1]}
    )
    ax1.plot(merged["dt"], merged["close"], color="#333333", linewidth=1.2, label="Close price")

    colors = {1: "#16a34a", 0: "#9ca3af", -1: "#dc2626"}
    names = {1: "BUY_HOLD (1)", 0: "NEUTRAL (0)", -1: "SELL_HOLD (-1)"}
    for cls in [-1, 0, 1]:
        sub = merged[merged["target"] == cls]
        ax1.scatter(sub["dt"], sub["close"], color=colors[cls], s=18, label=names[cls], zorder=3)

    ax1.set_title(
        f"{sample_instrument}: цена закрытия и разметка direction-state (первые {window_bars} мин)"
    )
    ax1.set_ylabel("Цена (close)")
    ax1.legend(loc="best")
    ax1.grid(True, alpha=0.3)

    ax2.plot(merged["dt"], merged["rd_value"], color="#2563eb", linewidth=1.2, label="rd_value")
    ax2.axhline(0, color="#6b7280", linestyle="--", linewidth=0.8)
    ax2.set_ylabel("rd_value")
    ax2.set_xlabel("Время (UTC)")
    ax2.legend(loc="best")
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(OUT_DIR / f"price_and_labels_{sample_instrument}.png", dpi=150)
    plt.close()

    # 2. Распределение классов (общая диаграмма)
    counts = labels_df["target"].value_counts().reindex([-1, 0, 1])
    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(
        ["SELL_HOLD (-1)", "NEUTRAL (0)", "BUY_HOLD (1)"],
        counts.values,
        color=["#dc2626", "#9ca3af", "#16a34a"],
    )
    ax.set_title("Распределение классов разметки direction-state (1m)")
    ax.set_ylabel("Количество баров")
    ax.grid(axis="y", alpha=0.3)
    for bar, val in zip(bars, counts.values):
        pct = val / counts.sum() * 100
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            val,
            f"{val:,}\n({pct:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    plt.tight_layout()
    plt.savefig(OUT_DIR / "class_distribution.png", dpi=150)
    plt.close()

    # 3. Распределение индикатора rd_value по классам (boxplot без выбросов)
    sample_all = pd.merge(
        raw_df[["instrument", "timestamp", "rd_value"]].sample(
            n=min(300_000, len(raw_df)), random_state=42
        ),
        labels_df[["instrument", "timestamp", "target"]],
        on=["instrument", "timestamp"],
    )
    fig, ax = plt.subplots(figsize=(8, 5))
    data_by_cls = [sample_all[sample_all["target"] == c]["rd_value"].dropna() for c in [-1, 0, 1]]
    ax.boxplot(
        data_by_cls, labels=["SELL_HOLD (-1)", "NEUTRAL (0)", "BUY_HOLD (1)"], showfliers=False
    )
    ax.set_title("Распределение значений индикатора rd_value по классам")
    ax.set_ylabel("rd_value")
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(OUT_DIR / "rd_value_by_class.png", dpi=150)
    plt.close()
    print(f"Графики успешно сохранены в папку: {OUT_DIR}")


if __name__ == "__main__":
    build_eda_charts(sample_instrument="ASTR", window_bars=360)
