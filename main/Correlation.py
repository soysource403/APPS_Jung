#=============================================
# Pearson Correlation Analysis by Python
#=============================================
import pandas as pd
from scipy.stats import pearsonr

def merge_ASOS(df_left,df_right,variables):
    return df_left.merge(
        df_right[['location','date']+ variables],
        left_on=['location','flowering'],
        right_on=['location','date'],
        how='left'
)

def merge_META(df_left,df_right,variables):
    return df_left.merge(
        df_right[['location']+ variables],
        on=['location'],
        how='left'
)

if __name__ == '__main__':
    #----------------
    # Read data
    #----------------
    filepath = r"D:/#jsy/260522-꿀벌과제/"
    ifil     = "DATA/revision2/refined/OBS_ASOS_1625_refined"
    df       = pd.read_csv(f"{filepath}{ifil}.csv", encoding='cp949')

    ifil2    = "DATA/revision2/refined/OBS_flowering_refined"
    df2      = pd.read_csv(f"{filepath}{ifil2}.csv", encoding='cp949')

    ifil3    = "DATA/revision2/refined/META_refined"
    df3      = pd.read_csv(f"{filepath}{ifil3}.csv", encoding='cp949')

    # Extract variables of specific blooming day
    var_list = [
        'GDD',
        'solar_mean',
        'solar_std',
        'tavg_mean',
        'tavg_std',
        'tmax_mean',
        'tmax_std',
        'tmin_mean',
        'tmin_std',
        'diu_mean',
        'diu_std',
        'rain_mean',
        'rain_std',
        'rh_mean',
        'rh_std'
    ]
    df_merged = merge_ASOS(df2,df,var_list)
    df_merged = df_merged.dropna().copy()

    var_list2 = ['lat','hgt']
    df_merged = merge_META(df_merged,df3,var_list2).copy()
    df_merged = df_merged.dropna().copy()

    #--------------------------
    # Compute Correlation
    #--------------------------
    cols = [
        'DOY_flowering',
        'period',
        'GDD',
        'solar_mean',
        'solar_std',
        'tavg_mean',
        'tavg_std',
        'tmax_mean',
        'tmax_std',
        'tmin_mean',
        'tmin_std',
        'diu_mean',
        'diu_std',
        'rain_mean',
        'rain_std',
        'rh_mean',
        'rh_std',
        'lat',
        'hgt'
    ]

    corr_p = df_merged[cols].corr(method='pearson')  # Pearson correlation
    corr_s = df_merged[cols].corr(method='spearman') # Spearman correlation

    # Select specific rows to show
    corr_p = corr_p.loc[
        ["DOY_flowering", "period", "GDD"],
        :
    ].copy()

    corr_s = corr_s.loc[
        ["DOY_flowering", "period", "GDD"],
        :
    ].copy()

    corr_show = [corr_p, corr_s]

    import seaborn as sns
    import matplotlib.pyplot as plt

    for i, corr in enumerate(corr_show):
        #----------------------------------
        # Heatmap
        #----------------------------------
        fig, ax = plt.subplots(figsize=(9.5,3))
        sns.heatmap(
            corr, 
            annot=True, 
            annot_kws={
                "color": "black",
                "fontsize": 10,
                "fontweight": "bold",
            },
            cmap='coolwarm', 
            vmin=-1, 
            vmax=1, 
            fmt=".2f",
            cbar_kws={
                "orientation": "horizontal",
                "pad": 0.3,
                "shrink": 1.0
            },
            ax=ax
        )

        ax.tick_params(axis='both', colors='black')
        plt.setp(ax.get_xticklabels(), rotation=30, ha='right')
        plt.title(f"Correlation Heatmap ({'Pearson' if i == 0 else 'Spearman'})")
        # plt.show()

        # Save Figure
        ofile = f"{filepath}RESULTS/revision2/Correlation_{'Pearson' if i == 0 else 'Spearman'}.png"
        fig.savefig(
            ofile,
            dpi=660,
            bbox_inches='tight',
            pad_inches=0.02
        )
        plt.close(fig)

        print(f"💾 Successfully file saved: {ofile}")


    r,p = pearsonr(df_merged['lat'], df_merged['DOY_flowering'])
    print(r)
    print(p)

    r,p = pearsonr(df_merged['tmin_mean'], df_merged['GDD'])
    print(r)
    print(p)

    #----------------------------------
    # Scatter Plot
    #----------------------------------
    # import matplotlib.pyplot as plt

    # for loc in df_merged['location'].unique():
    #     subset = df_merged[df_merged['location'] == loc]

    #     plt.scatter(
    #         subset['GDD'],
    #         subset['UHI_mean'],
    #         label=loc,
    #         alpha=0.7
    #     )

    # plt.legend()
    # plt.show()