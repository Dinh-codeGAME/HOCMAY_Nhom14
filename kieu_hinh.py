"""Kiểu vẽ chung cho các hình trong báo cáo."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

MAU = ["#257de0", "#f47230", "#00b894", "#f2a600"]
XAM = "#666666"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": "#e6e6e6",
                     "axes.edgecolor": "#999999", "axes.axisbelow": True, "legend.frameon": False,
                     "lines.linewidth": 2, "savefig.dpi": 200, "savefig.bbox": "tight"})
