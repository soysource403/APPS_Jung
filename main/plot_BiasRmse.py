#================================================
# Draw Box plot representing Bias by Python
#================================================
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import math

def calculate_rmse(error_df):
    return np.sqrt(np.mean(error_df ** 2))

if __name__ == '__main__':
    #-----------------
    # Read files
    #-----------------
    ifilepath = "D:/#jsy/260522-꿀벌과제/DATA/revision2/result/"
    ofilepath = "D:/#jsy/260522-꿀벌과제/RESULTS/revision2/"

    after_1625_files = {
        "Train 1 (Base)": "bias_1625_after_1.csv",
        "Train 2 (Latitude)": "bias_1625_after_2_lat.csv",
        "Train 2 (Tmin)": "bias_1625_after_2_tmin.csv",
        "Train 3 (Combined)": "bias_1625_after_3.csv",
    }
    df_aft_1625 = {
        model: pd.read_csv(f"{ifilepath}{filename}")
        for model, filename in after_1625_files.items()
    }
    after_26_files = {
        "Test 1 (Base)": "bias_26_after_1.csv",
        "Test 2 (Latitude)": "bias_26_after_2_lat.csv",
        "Test 2 (Tmin)": "bias_26_after_2_tmin.csv",
        "Test 3 (Combined)": "bias_26_after_3.csv",
    }
    df_aft_26 = {
        model: pd.read_csv(f"{ifilepath}{filename}")
        for model, filename in after_26_files.items()
    }

    # Make dictionary
    plot_data = []

    stage_columns = {
        "Bias_10": "Flowering",
        "Bias_80": "Full Bloom",
        "period": "Period",
    }

    def append_bias_data(df, model_name):
        for row in df.itertuples(index=False):
            for column, stage in stage_columns.items():
                plot_data.append({
                    "Year": row.Year,
                    "Location": row.Location,
                    "Bias": getattr(row, column),
                    "Model": model_name,
                    "Stage": stage,
                })

    # For training data (target = 1625)
    for model_name, df in df_aft_1625.items():
        append_bias_data(df, model_name)

    # For testing data (target = 26)
    for model_name, df in df_aft_26.items():
        append_bias_data(df, model_name)

    #--------------------------------------------------
    # Print mean bias and RMSE from each Stage
    #--------------------------------------------------
    df_bias = pd.DataFrame(plot_data)

    result = (
        df_bias
        .groupby(["Model", "Stage"], sort=False)["Bias"]
        .agg(
            Mean="mean",
            RMSE=calculate_rmse,
        )
        .round(3)
    )

    print("=" * 60)
    print(result.to_string())
    print("=" * 60)

    #==================================================
    # Plot RMSE bar graph
    #==================================================
    df_rmse = result.reset_index()

    # Model display order
    # Period is not included in the graph.
    df_rmse = df_rmse[
        df_rmse["Stage"].isin(["Flowering", "Full Bloom"])
    ].copy()

    # Split "Train 1 (Base)" into Dataset="Train" and Calibration="1 (Base)".
    df_rmse["Dataset"] = df_rmse["Model"].str.extract(r"^(Train|Test)")
    df_rmse["Calibration"] = df_rmse["Model"].str.replace(
        r"^(Train|Test)\s+", "", regex=True
    )

    calibration_order = [
        "1 (Base)",
        "2 (Latitude)",
        "2 (Tmin)",
        "3 (Combined)",
    ]

    # Stage display order
    stage_order = [
        "Flowering",
        "Full Bloom",
    ]

    sns.set_theme(style="whitegrid")

    fig, axes = plt.subplots(1, 2, figsize=(10, 6), sharey=True)

    for ax, stage in zip(axes, stage_order):
        stage_df = df_rmse[df_rmse["Stage"] == stage]

        sns.barplot(
            data=stage_df,
            x="Calibration",
            y="RMSE",
            hue="Dataset",
            order=calibration_order,
            hue_order=["Train", "Test"],
            palette={"Train": "#0047B9", "Test": "#FF8C4A"},
            errorbar=None,
            ax=ax,
        )

        ax.set_title(stage, fontsize=14)
        ax.set_xlabel("")
        ax.set_ylabel("RMSE (days)" if ax is axes[0] else "")
        ax.tick_params(axis="x", rotation=25)
        for label in ax.get_xticklabels():
            label.set_horizontalalignment("right")

    # Display RMSE values above the bars
        for container in ax.containers:
            ax.bar_label(container, fmt="%.2f", padding=3, fontsize=12)

        # Legend settings
        if ax is axes[0]:
            ax.legend(
                frameon=False,
                loc="upper right",
                bbox_to_anchor=(1.2, 1.0),
            )
        else:
            legend = ax.get_legend()
            if legend is not None:
                legend.remove()

        sns.despine(ax=ax)

    fig.tight_layout()

    rmse_ofile = f"{ofilepath}Bar_RMSE.png"
    plt.savefig(
        rmse_ofile,
        dpi=330,
        bbox_inches="tight",
        pad_inches=0.05,
    )

    # plt.show()
    plt.close(fig)

    print(f"Saved: {rmse_ofile}")
