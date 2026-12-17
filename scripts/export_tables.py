"""Export the paper's compact tables and auxiliary tables to CSV."""
from pathlib import Path
import csv
import json

ROOT = Path(__file__).resolve().parents[1]
T = ROOT / "results/tables"

main = [
    ("TV", 27.325, 0.849, 27.341, 0.849, 33.685, 0.942),
    ("DIP", 24.679, 0.683, 23.056, 0.683, 29.492, 0.814),
    ("aSeqDIP", 24.279, 0.692, 23.498, 0.655, 29.181, 0.850),
    ("CDL", 26.284, 0.815, 26.473, 0.822, 30.773, 0.900),
    ("Wavelets", 24.781, 0.716, 24.805, 0.721, 29.014, 0.850),
    ("SOD", 27.187, 0.854, 27.280, 0.856, 32.448, 0.930),
    ("LSOD", 27.609, 0.865, 27.379, 0.864, 32.048, 0.926),
]
with open(T / "main_results.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["method", "gray_psnr", "gray_ssim", "color_psnr", "color_ssim",
                "set5_psnr", "set5_ssim"])
    w.writerows(main)

ablation = [
    ("Single-scale 10x10", 28.757, 0.892),
    ("Independent multi-scale", 29.176, 0.904),
    ("SOD", 29.372, 0.906),
    ("SOD, Adam 500", 28.317, 0.878),
    ("LSOD", 29.824, 0.920),
]
with open(T / "ablation_flowers.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["method", "psnr", "ssim"])
    w.writerows(ablation)

controls = [
    ("flowers", "SOD-Adam", 28.317), ("flowers", "LSOD", 29.824),
    ("flowers", "SOD-line-search", 29.372),
    ("other3_mean", "SOD-Adam", 25.667), ("other3_mean", "LSOD", 26.870),
    ("other3_mean", "SOD-line-search", 26.459),
    ("set5", "SOD-Adam", 30.605), ("set5", "LSOD", 32.048),
    ("set5", "SOD-line-search", 32.448),
]
with open(T / "optimizer_controls.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["dataset", "method", "psnr"])
    w.writerows(controls)

# Leakage and Jacobian summaries.
d = json.loads((ROOT / "results/lowfreq_leakage.json").read_text())
with open(T / "leakage_summary.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["model", "mean", "median", "min", "max", "frac_gt_0.2"])
    for kind, v in d["models"].items():
        w.writerow([kind, v["mean"], v["median"], v["min"], v["max"], v["frac_gt_0.2"]])

ranks = [
    ("Single-scale 10x10", 127, 426),
    ("SOD", 122, 584),
    ("LSOD", 215, 829),
]
with open(T / "jacobian_ranks.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f); w.writerow(["model", "rank_1e-2", "rank_1e-3"]); w.writerows(ranks)
print("wrote tables")
