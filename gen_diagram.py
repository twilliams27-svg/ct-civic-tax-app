from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

out_dir = Path("reports/figures")
out_dir.mkdir(parents=True, exist_ok=True)

steps = [
    ("1. Data Sources", "IRS SOI (2021)\nCensus ACS 5-Yr\nCT ZCTA GeoJSON"),
    ("2. Cleaning & Joins", "01_data_intake.py\nfeature_engineering.py\nZIP padding & merges"),
    ("3. Analysis & Metrics", "econometric_modeling.py\ngenerate_visualizations.py\nLeakage & OLS models"),
    ("4. Interactive App", "streamlit_app.py\nKPIs, filters & map\nCARTO basemap"),
]

fig, ax = plt.subplots(figsize=(11, 3.2), dpi=300)
ax.set_xlim(0, 11)
ax.set_ylim(0, 3.2)
ax.axis("off")

box_w = 2.15
box_h = 2.0
y0 = 0.6
x_positions = [0.35, 3.0, 5.65, 8.3]

for i, ((title, body), x) in enumerate(zip(steps, x_positions)):
    box = FancyBboxPatch(
        (x, y0),
        box_w,
        box_h,
        boxstyle="round,pad=0.08,rounding_size=0.15",
        linewidth=1.5,
        edgecolor="#102748",
        facecolor="#F4F8FC",
    )
    ax.add_patch(box)
    ax.text(
        x + box_w / 2,
        y0 + box_h - 0.35,
        title,
        ha="center",
        va="center",
        fontsize=10.5,
        fontweight="bold",
        color="#25436D",
    )
    ax.text(
        x + box_w / 2,
        y0 + 0.8,
        body,
        ha="center",
        va="center",
        fontsize=9,
        color="#222222",
        linespacing=1.35,
    )
    if i < len(steps) - 1:
        ax.annotate(
            "",
            xy=(x_positions[i + 1] - 0.12, y0 + box_h / 2),
            xytext=(x + box_w + 0.12, y0 + box_h / 2),
            arrowprops=dict(arrowstyle="->", lw=2, color="#2D3442"),
        )

plt.tight_layout()
save_path = out_dir / "diagram.png"
plt.savefig(save_path, bbox_inches="tight", dpi=300)
print(f"Saved {save_path}")