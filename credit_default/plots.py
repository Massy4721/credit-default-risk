"""Courbes ROC et comparaison des modèles, à partir des fichiers de reports/.

    python -m credit_default.plots
"""
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from credit_default.config import FIGURES, REPORTS  # noqa: E402


def read(path):
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def main():
    results = read(REPORTS / "resultats.csv")

    plt.figure(figsize=(7, 6))
    for r in results[1:]:
        pts = read(REPORTS / f"roc_{r['modele'].lower().replace(' ', '_')}.csv")
        plt.plot([float(p["fpr"]) for p in pts], [float(p["tpr"]) for p in pts],
                 label=f"{r['modele']} (AUC = {float(r['auc_roc']):.3f})")
    plt.plot([0, 1], [0, 1], "k--", label="Hasard (AUC = 0.5)")
    plt.xlabel("Taux de faux positifs (bons clients refusés)")
    plt.ylabel("Taux de vrais positifs (défauts repérés)")
    plt.title("Courbes ROC sur le jeu de test")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(FIGURES / "courbes_roc.png", dpi=200)
    plt.close()

    names = [r["modele"] for r in results]
    plt.figure(figsize=(9, 4))
    for i, metric in enumerate(["auc_roc", "auc_pr", "recall"]):
        plt.bar([x + (i - 1) * 0.27 for x in range(len(names))],
                [float(r[metric]) for r in results], 0.27, label=metric)
    plt.xticks(range(len(names)), names, rotation=10)
    plt.legend()
    plt.tight_layout()
    plt.savefig(FIGURES / "comparaison.png", dpi=200)
    plt.close()
    print(f"Figures enregistrées dans {FIGURES}")


if __name__ == "__main__":
    main()
