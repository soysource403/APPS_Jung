# ==========================================================
# Plot regional train/test bias for all calibration experiments
# ==========================================================
from matplotlib.patches import Patch
from matplotlib.ticker import MultipleLocator

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


if __name__ == "__main__":
    ifilepath = "D:/#jsy/260522-꿀벌과제/DATA/revision2/result/"
    ofilepath = "D:/#jsy/260522-꿀벌과제/RESULTS/revision2/"

    # Output switches
    printbias = True
    plotbias = False

    experiments = {
        "Base": {
            "Train": "bias_1625_after_1.csv",
            "Test": "bias_26_after_1.csv",
        },
        "Lat": {
            "Train": "bias_1625_after_2_lat.csv",
            "Test": "bias_26_after_2_lat.csv",
        },
        "Tmin": {
            "Train": "bias_1625_after_2_tmin.csv",
            "Test": "bias_26_after_2_tmin.csv",
        },
        "Combined": {
            "Train": "bias_1625_after_3.csv",
            "Test": "bias_26_after_3.csv",
        },
    }
    stage_columns = {
        "Bias_10": "Flowering",
        "Bias_80": "Full Bloom",
    }

    train_color = "#609DFF"
    test_color = "#FF8C4A"
    offset = 0.19
    sns.set_theme(style="whitegrid")

    for experiment, dataset_files in experiments.items():
        frames = []
        for dataset, filename in dataset_files.items():
            df = pd.read_csv(f"{ifilepath}{filename}")
            for bias_column, stage in stage_columns.items():
                frames.append(
                    df[["Year", "Location", bias_column]]
                    .rename(columns={bias_column: "Bias"})
                    .assign(Dataset=dataset, Stage=stage)
                )

        df_bias = pd.concat(frames, ignore_index=True)
        df_bias["Bias"] = pd.to_numeric(df_bias["Bias"], errors="coerce")

        # Calculate and optionally print each stage separately.
        for stage in stage_columns.values():
            stage_df = df_bias[df_bias["Stage"] == stage]
            train_df = stage_df[stage_df["Dataset"] == "Train"].copy()
            test_df = stage_df[stage_df["Dataset"] == "Test"].copy()

            if printbias:
                print("\n" + "=" * 70)
                print(f"Experiment: {experiment}")
                print(f"Stage: {stage}")
                print("=" * 70)

                train_mean = (
                    train_df.groupby("Location")["Bias"].mean().round(2)
                )
                print("\nTrain regional mean bias:")
                print(train_mean.to_string())

                max_abs_index = train_df["Bias"].abs().idxmax()
                max_abs_row = train_df.loc[max_abs_index]
                print("\nTrain largest absolute bias:")
                print(f"Location : {max_abs_row['Location']}")
                print(f"Year     : {int(max_abs_row['Year'])}")
                print(f"Bias     : {max_abs_row['Bias']:.2f} days")

                test_bias = (
                    test_df.groupby("Location")["Bias"].mean().round(2)
                )
                print("\nTest regional bias:")
                print(test_bias.to_string())

        # Plot regional bias boxplots for each stage.
        if plotbias:
            location_order = list(
                dict.fromkeys(
                    df_bias.loc[df_bias["Dataset"] == "Train", "Location"]
                )
            )
            x = np.arange(len(location_order), dtype=float)

            for stage in stage_columns.values():
                stage_df = df_bias[df_bias["Stage"] == stage]
                train_df = stage_df[stage_df["Dataset"] == "Train"]
                test_df = stage_df[stage_df["Dataset"] == "Test"]

                train_values = [
                    train_df.loc[train_df["Location"] == location, "Bias"]
                    .dropna()
                    .to_numpy()
                    for location in location_order
                ]
                test_values = (
                    test_df.groupby("Location")["Bias"]
                    .mean()
                    .reindex(location_order)
                    .to_numpy()
                )

                fig, ax = plt.subplots(figsize=(13, 5.5))
                ax.boxplot(
                    train_values,
                    positions=x - offset,
                    widths=0.32,
                    patch_artist=True,
                    whis=1.5,
                    showfliers=True,
                    manage_ticks=False,
                    medianprops={"color": "black", "linewidth": 1.3},
                    boxprops={
                        "facecolor": train_color,
                        "edgecolor": train_color,
                    },
                    whiskerprops={"color": train_color, "linewidth": 1.2},
                    capprops={"color": train_color, "linewidth": 1.2},
                    flierprops={
                        "marker": "o",
                        "markerfacecolor": train_color,
                        "markeredgecolor": train_color,
                        "markersize": 3,
                        "alpha": 0.7,
                    },
                )
                ax.bar(
                    x + offset,
                    test_values,
                    width=0.32,
                    color=test_color,
                    edgecolor=test_color,
                    zorder=3,
                )

                ax.axhline(0, color="black", linewidth=1)
                ax.yaxis.set_major_locator(MultipleLocator(2.5))
                ax.set_xticks(x)
                ax.set_xticklabels(location_order, rotation=35, ha="right")
                ax.set_xlabel("Location")
                ax.set_ylabel("Bias (days: Model - Obs)")
                ax.set_title(f"Regional Bias: {stage} - {experiment}")
                ax.legend(
                    handles=[
                        Patch(
                            facecolor=train_color,
                            label="Train (2016-2025)",
                        ),
                        Patch(facecolor=test_color, label="Test (2026)"),
                    ],
                    frameon=False,
                    loc="best",
                )
                sns.despine(ax=ax)
                fig.tight_layout()

                stage_suffix = stage.replace(" ", "_")
                output_file = (
                    f"{ofilepath}Regional_Bias_{experiment}_{stage_suffix}.png"
                )
                fig.savefig(
                    output_file,
                    dpi=330,
                    bbox_inches="tight",
                    pad_inches=0.05,
                )
                plt.close(fig)
                print(f"Saved: {output_file}")
