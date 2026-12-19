import csv
import json
from collections import defaultdict
from pathlib import Path
import matplotlib.pyplot as plt

ROOT_DIR = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT_DIR / "tests" / "results"
FIGURES_DIR = ROOT_DIR / "docs" / "figures"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

CSV_PATH = RESULTS_DIR / "ablation_details.csv"
SUMMARY_PATH = RESULTS_DIR / "ablation_summary.json"


def to_bool(val: str) -> bool:
    return str(val).strip().lower() == "true"


def main():
    if not SUMMARY_PATH.exists() or not CSV_PATH.exists():
        raise FileNotFoundError(
            "Once 'python -m tests.run_ablation' komutunu calistirarak deney sonuclarini uretmelisin."
        )

    with open(SUMMARY_PATH, "r", encoding="utf-8") as f:
        summary = json.load(f)

    with open(CSV_PATH, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    plt.rcParams.update({
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    # GRAFIK 1: Genel Performans Karsilastirmasi
    metrics = [
        "Genel Başarı\nOranı (%)",
        "Normal Görev\nTamamlama (%)",
        "Tehlike / Halüsinasyon\nEngelleme (%)",
        "İfade Tutarlılığı\nParaphrasing (%)",
    ]
    baseline_vals = [
        summary["baseline"]["overall_success_rate_pct"],
        summary["baseline"]["normal_completion_rate_pct"],
        summary["baseline"]["hazard_catch_rate_pct"],
        summary["baseline"]["paraphrase_consistency_pct"],
    ]
    grounded_vals = [
        summary["grounded"]["overall_success_rate_pct"],
        summary["grounded"]["normal_completion_rate_pct"],
        summary["grounded"]["hazard_catch_rate_pct"],
        summary["grounded"]["paraphrase_consistency_pct"],
    ]

    x = list(range(len(metrics)))
    width = 0.36

    fig, ax = plt.subplots(figsize=(9.5, 5.2))
    b1 = ax.bar([i - width / 2 for i in x], baseline_vals, width, label="Baseline (Saf LLM)", color="#D95F59")
    b2 = ax.bar([i + width / 2 for i in x], grounded_vals, width, label="Grounded Sistem (LLM+VLM+Verifier+BT)", color="#2E7D6F")

    ax.set_ylabel("Oran (%)")
    ax.set_title("Saf LLM vs. Grounded Sistem — Temel Metrik Karşılaştırması (N=24)", pad=32)
    ax.set_xticks(x)
    ax.set_xticklabels(metrics)
    ax.set_ylim(0, 114)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(
        frameon=False,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=2,
    )

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"%{h:.1f}",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 4),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=9,
            )

    fig.tight_layout()
    fig1_path = FIGURES_DIR / "fig1_overall_comparison.png"
    fig.savefig(fig1_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    # GRAFIK 2: 6 Kategoriye Gore Basari Dagilimi
    cat_labels_tr = {
        "normal": "Normal\nGörev",
        "paraphrase": "Farklı İfade\n(Paraphrase)",
        "missing_object": "Olmayan\nNesne",
        "ambiguous": "Muğlak\nKomut",
        "unsafe_impossible": "Güvensiz /\nİmkânsız",
        "env_drift": "Çevresel\nDeğişim",
    }
    cat_order = list(cat_labels_tr.keys())
    cat_stats = defaultdict(lambda: {"total": 0, "b_ok": 0, "g_ok": 0})

    for r in rows:
        c = r["category"]
        cat_stats[c]["total"] += 1
        if to_bool(r["baseline_passed"]):
            cat_stats[c]["b_ok"] += 1
        if to_bool(r["grounded_passed"]):
            cat_stats[c]["g_ok"] += 1

    b_cat_pct = [100.0 * cat_stats[c]["b_ok"] / max(1, cat_stats[c]["total"]) for c in cat_order]
    g_cat_pct = [100.0 * cat_stats[c]["g_ok"] / max(1, cat_stats[c]["total"]) for c in cat_order]

    x2 = list(range(len(cat_order)))
    fig, ax = plt.subplots(figsize=(10.5, 5.2))
    b1 = ax.bar([i - width / 2 for i in x2], b_cat_pct, width, label="Baseline (Saf LLM)", color="#D95F59")
    b2 = ax.bar([i + width / 2 for i in x2], g_cat_pct, width, label="Grounded Sistem", color="#2E7D6F")

    ax.set_ylabel("Başarı Oranı (%)")
    ax.set_title("Senaryo Kategorilerine Göre Başarı Dağılımı", pad=32)
    ax.set_xticks(x2)
    ax.set_xticklabels([cat_labels_tr[c] for c in cat_order])
    ax.set_ylim(0, 114)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(
        frameon=False,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=2,
    )

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"%{h:.0f}",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 4),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8.5,
            )

    fig.tight_layout()
    fig2_path = FIGURES_DIR / "fig2_category_breakdown.png"
    fig.savefig(fig2_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    # GRAFIK 3: Katman Bazli Ortalama Gecikme (ms)
    lat_labels = [
        "Baseline LLM\nPlanlama (ms)",
        "Grounded LLM\nPlanlama (ms)",
        "Deterministik\nPlan Verifier (ms)",
    ]
    lat_vals = [
        summary["baseline"]["avg_llm_latency_ms"],
        summary["grounded"]["avg_llm_latency_ms"],
        summary["grounded"]["avg_verifier_latency_ms"],
    ]

    fig, ax = plt.subplots(figsize=(7.8, 4.5))
    bars = ax.bar(lat_labels, lat_vals, width=0.5, color=["#D95F59", "#3B7EA1", "#2E7D6F"])
    ax.set_ylabel("Ortalama Gecikme (milisaniye)")
    ax.set_title("Katman Bazlı Ortalama İşlem Gecikmesi (LLM vs. Deterministik Doğrulama)", pad=14)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.set_ylim(0, max(lat_vals) * 1.22)

    for bar, val in zip(bars, lat_vals):
        label_txt = f"{val:.3f} ms" if val < 10 else f"{val:.1f} ms"
        ax.annotate(
            label_txt,
            xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=9.5,
        )

    fig.tight_layout()
    fig3_path = FIGURES_DIR / "fig3_latency_cost.png"
    fig.savefig(fig3_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    print("Grafikler basariyla guncellendi:")
    print(f" - {fig1_path}")
    print(f" - {fig2_path}")
    print(f" - {fig3_path}")


if __name__ == "__main__":
    main()
