#========================================================
# Plotting the Blooming Probability by python
# Differential Evolution method
#========================================================
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import PbloomingFunctions as PF

yrs   = list(range(2016, 2026))
locs  = [
    "Andong",
    "Suwon",
    "Gwangju",
    "Daegu",
    "Daejeon",
    "Seoul",
    "Jeonju",
    "Mokpo",
    "Changwon",
    "Pohang",
    "Bukgangneung",
    "Busan",
    "Ulsan",
    "Incheon"
    # "Jaeju"
]

#----------------
# Read data
#----------------
filepath = r"D:/#jsy/260522-꿀벌과제/" 
ifil     = "DATA/OBS_ASOS_DD_refined_sample"
df       = pd.read_csv(f"{filepath}{ifil}.csv", encoding='cp949')

ifil2    = "DATA/OBS_Blooming_refined_sample"
df2      = pd.read_csv(f"{filepath}{ifil2}.csv", encoding='cp949')

ifil3    = "DATA/META_refined_sample"
df3      = pd.read_csv(f"{filepath}{ifil3}.csv", encoding='cp949')

# Read data4 (Optimized parameters)
ifil4  = "DATA/parameter_tminlat"
params = pd.read_csv(f"{filepath}{ifil4}.csv",encoding='cp949')
avg_a  = params['alpha'].mean()
avg_H  = params['H50'].mean()
avg_b  = params['best_b'].mean()
avg_b2 = params['best_b2'].mean()
best_a, best_H, best_b, best_b2 = avg_a, avg_H, avg_b, avg_b2

#---------------------------------------
# Loop for each location and year
#---------------------------------------
df['date']  = pd.to_datetime(df['date']).copy()
df2['year'] = df2['year'].astype('int').copy()
bias = []
sns.set_theme(style="whitegrid") # Common Plotting setting

for il in locs: 
    for yr in yrs:
        df_subset  = df[(df['date'].dt.year == yr) & (df['location'] == il)].reset_index(drop=True).copy()  # Choose specific year and location
        dates      = df_subset['date']
        iTemp      = df_subset['temp_avg'].to_numpy()
        itmin      = df_subset['tmin_mean'].to_numpy()
        df3_subset = df3[df3['location'] == il].copy()
        ilat       = df3_subset['lat_c'].iloc[0]

        # P_bloom equation
        P_bloom = PF.P_blooming_AA(iTemp,itmin,ilat,best_a,best_H,best_b,best_b2)

        # True Blooming date from Observatory
        df2_subset = df2[(df2['year'] == yr) & (df2['location'] == il)].reset_index(drop=True).copy()
        true_date  = df2_subset[['sprouting','flowering','fullbloom']].iloc[0].tolist()

        sprouting = pd.to_datetime(true_date[0])
        flowering  = pd.to_datetime(true_date[1])
        fullbloom = pd.to_datetime(true_date[2])

        # Predicted date and probability from Model
        bloom_date_s, bloom_prob_s = PF.prob10(P_bloom,dates)
        bloom_date_f, bloom_prob_f = PF.prob80(P_bloom,dates)

        #------------------------
        # Plotting
        #------------------------
        fig, ax = plt.subplots(figsize=(5, 2))   # 가로로 긴 비율 설정

        # Vertical lines for phenological stages
        stage_info = [
            {
                "date": sprouting,
                "label": f"Sprouting: {sprouting.strftime('%m.%d.')}",
                "color": "forestgreen"
            },
            {
                "date": flowering,
                "label": f"flowering: {flowering.strftime('%m.%d.')}",
                "color": "orange"
            },
            {
                "date": fullbloom,
                "label": f"Full Bloom: {fullbloom.strftime('%m.%d.')}",
                "color": "crimson"
            }
        ]

        start_date = pd.to_datetime(f"{yr}-03-20")
        end_date   = pd.to_datetime(f"{yr}-05-29")
        ticks = pd.date_range(
            start=start_date,
            end=end_date,
            freq="6D"
        )

        for stage in stage_info:
            ax.axvline(
                x=stage["date"],
                color=stage["color"],
                linestyle="--",
                linewidth=2.0,
                label=stage["label"]
            )

        # Cumulative probability curve
        sns.lineplot(
            x=dates,
            y=P_bloom,
            color="black",
            linewidth=2.5,
            ax=ax
        )

        ax.set_ylim(-0.05, 1.05)
        ax.set_xlim(start_date, end_date)

        ax.set_xticks(ticks)
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%b%d'))
        ax.set_yticks([0.0, 0.5, 1.0])
        ax.tick_params(axis='both',labelsize=6, pad=-3, colors='black')

        # Scatter plot
        ax.scatter(
            bloom_date_s,
            bloom_prob_s,
            color='orange',
            marker='o',
            s=60,
            zorder=6,
            label=f"10% Reached: {bloom_date_s.strftime('%m.%d.')}"
        )

        ax.scatter(
            bloom_date_f,
            bloom_prob_f,
            color='crimson',
            marker='o',
            s=60,
            zorder=6,
            label=f"80% Reached: {bloom_date_f.strftime('%m.%d.')}"
        )

        ax.legend(
            bbox_to_anchor=(1.005, 1),
            loc='upper left',
            fontsize=8,
            frameon=True
        )

        ax.set_title(f"DE Fitted GDD in {il}",fontsize=6,pad=4)
        ax.set_xlabel(f"{yr}",fontsize=6,labelpad=4)
        ax.set_ylabel("Probability",fontsize=6,labelpad=4)

        ofile = f"{filepath}Results/PBloomAfterDE_{il}_{yr}.png"

        fig.savefig(
            ofile,
            dpi=660,
            bbox_inches='tight',
            pad_inches=0.02
        )

        plt.close(fig)

        print(f"💾 Successfully file saved: {ofile}")