import pandas as pd
import numpy as np
from pathlib import Path
import seaborn as sns
import matplotlib.pyplot as plt

target = 1625 # 1625 or 26
path = Path("D:/#jsy/260522-꿀벌과제/DATA/revision2/lolo/")
models = ["1", "2_lat", "2_tmin", "3"]

dfs = []

for model in models:

    files = sorted(
        path.glob(f"bias_{target}_{model}_*.csv")
    )

    for file in files:

        # Extract location name from files
        prefix = f"bias_{target}_{model}_"
        location = file.stem[len(prefix):]

        df = pd.read_csv(file)

        df["model"] = model
        df["Location"] = location

        dfs.append(df)

df_all = pd.concat(
    dfs,
    ignore_index=True,
)

# Use identical location and year data by each model
df_bias = df_all.pivot(
    index=["Location", "Year"],
    columns="model",
    values=["Bias_10","Bias_80"]
).dropna()

# total RMSE by each model
rmse = np.sqrt((df_bias**2).mean())

print(rmse)

#==================================================
# Plot RMSE bar graph
#==================================================
df_rmse = rmse.rename("RMSE").reset_index()
df_rmse.columns = ["Stage", "Model", "RMSE"]
df_rmse["Stage"] = df_rmse["Stage"].replace({
    "Bias_10": "Flowering",
    "Bias_80": "Full Bloom",
})

df_rmse["Model"] = df_rmse["Model"].astype(str).replace({
    "1": "1 (Base)",
    "2_lat": "2 (Latitude)",
    "2_tmin": "2 (Tmin)",
    "3": "3 (Combined)",
})

model_order = [
    "1 (Base)",
    "2 (Latitude)",
    "2 (Tmin)",
    "3 (Combined)",
]

stage_order = [
    "Flowering",
    "Full Bloom",
]

sns.set_theme(style="whitegrid")

fig, ax = plt.subplots(figsize=(6, 4))

sns.barplot(
    data=df_rmse,
    x="Stage",
    y="RMSE",
    hue="Model",
    order=stage_order,
    hue_order=model_order,
    palette={
        "1 (Base)": "#609DFF",
        "2 (Latitude)": "#65E483",
        "2 (Tmin)": "#E93C42",
        "3 (Combined)": "#9273F8",
    },
    errorbar=None,
    ax=ax,
)

ax.set_xlabel("")
ax.set_ylabel("RMSE (days)",fontsize=10)
ax.tick_params(axis="x", labelsize=8)
ax.tick_params(axis="y", labelsize=8)

for container in ax.containers:
    ax.bar_label(
        container,
        fmt="%.2f",
        padding=3,
        fontsize=9,
    )

ax.legend(
    title="Model",
    loc="center left",
    bbox_to_anchor=(1.02, 0.5),
    frameon=False,
)

sns.despine(ax=ax)
fig.tight_layout()

rmse_ofile = f"D:/#jsy/260522-꿀벌과제/RESULTS/revision2/Bar_RMSE_lolo_{target}.png"

fig.savefig(
    rmse_ofile,
    dpi=330,
    bbox_inches="tight",
    pad_inches=0.05,
)
print(f"💾 Saved: {rmse_ofile}")
plt.close(fig)