#========================================================
# Plotting the BAI by python
#========================================================
#import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from itertools import product
#from datetime import datetime
import PbloomingFunctions as PF

locs = ["Changwon"]

targets = ["26-04-12", "26-04-15", "26-04-19", "26-04-22", "26-04-26"]
dd1s    = ["26-04-13", "26-04-16", "26-04-20", "26-04-23", "26-04-27"]
dd2s    = ["26-04-23", "26-04-26", "26-04-30", "26-05-03", "26-05-07"]

if not (len(targets) == len(dd1s) == len(dd2s)):
    raise ValueError("targets, dd1s, and dd2s must have the same length.")

date_configs = list(zip(targets, dd1s, dd2s))
yr = 2026

#----------------
# Read data
#----------------
filepath = r"D:/#jsy/260522-꿀벌과제/" 
ifil     = "DATA/revision2/refined/OBS_ASOS_26_refined"
df       = pd.read_csv(f"{filepath}{ifil}.csv")

ifil2    = "DATA/revision2/refined/OBS_flowering_refined"
df2      = pd.read_csv(f"{filepath}{ifil2}.csv")

ifil3    = "DATA/revision2/refined/META_refined"
df3      = pd.read_csv(f"{filepath}{ifil3}.csv")

# Read data4 (Optimized parameters)
ifil4  = "DATA/revision2/result/parameter_3"
params = pd.read_csv(f"{filepath}{ifil4}.csv")
avg_a  = params['alpha'].mean()
avg_H  = params['H50'].mean()
avg_b  = params['best_b'].mean()
best_a, best_H, best_b = avg_a, avg_H, avg_b

# Read each LAMP file once and reuse it for every plot.
lamp_data = {}
for target in targets:
    ifil5 = f"DATA/revision2/refined/OBS_LAMP_{target}"
    df5 = pd.read_csv(f"{filepath}{ifil5}.csv")
    df5['date'] = pd.to_datetime(df5['date'])
    lamp_data[target] = df5

ifil6      = "DATA/Changwon_BAI_KST_refined"
df6        = pd.read_csv(f"{filepath}{ifil6}.csv", encoding='cp949')
df6['KST'] = pd.to_datetime(df6['KST'],format="%Y-%m-%d_%H:%M:%S")
hourly_3h  = df6['KST']
bai        = df6['BAI']

#---------------------------
# Loop for each location
#---------------------------
df['date']  = pd.to_datetime(df['date']).copy()
df2['year'] = df2['year'].astype('int').copy()
sns.set_theme(style="whitegrid") # Common Plotting setting

for (target, dd1, dd2), il in product(date_configs, locs):
    split_date1 = pd.to_datetime(dd1, format='%y-%m-%d')
    split_date2 = pd.to_datetime(dd2, format='%y-%m-%d')
    df5 = lamp_data[target]

    df_asos    = df[(df['date'].dt.year == yr) & (df['location'] == il)].reset_index(drop=True).copy()  # Choose specific year and location
    dates      = df_asos['date']
    iTemp_asos = df_asos['temp_avg'].to_numpy()
    itmin_asos = df_asos['tmin_mean'].to_numpy()

    df_lamp    = df5[(df5['date'].dt.year == yr) & (df5['location'] == il)].reset_index(drop=True).copy()
    iTemp_lamp = df_lamp['temp_avg'].to_numpy()
    itmin_lamp = df_lamp['tmin_mean'].to_numpy()

    df3_subset = df3[df3['location'] == il].copy()
    ilat       = df3_subset['lat_c'].iloc[0]

    # P_bloom equation
    P_bloom_asos = PF.P_blooming_A(iTemp_asos,itmin_asos,best_a,best_H,best_b)
    P_bloom_lamp = PF.P_blooming_A(iTemp_lamp,itmin_lamp,best_a,best_H,best_b)

    # True Blooming date from Observatory
    df2_subset = df2[(df2['year'] == yr) & (df2['location'] == il)].reset_index(drop=True).copy()
    true_date  = df2_subset[['sprouting','flowering','fullbloom']].iloc[0].tolist()

    sprouting = pd.to_datetime(true_date[0])
    flowering  = pd.to_datetime(true_date[1])
    fullbloom = pd.to_datetime(true_date[2])

    # Predicted date and probability from Model
    asos_date_s, asos_prob_s = PF.prob10(P_bloom_asos,dates)
    asos_date_f, asos_prob_f = PF.prob80(P_bloom_asos,dates)

    lamp_date_s, lamp_prob_s = PF.prob10(P_bloom_lamp,dates)
    lamp_date_f, lamp_prob_f = PF.prob80(P_bloom_lamp,dates)

    #------------------------
    # Plotting
    #------------------------
    fig, ax = plt.subplots(figsize=(5, 3))

    # Vertical lines for phenological stages
    stage_info = [
        {
            "date": sprouting,
            "label": f"Sprouting: {sprouting.strftime('%m.%d.')}",
            "color": "forestgreen"
        },
        {
            "date": flowering,
            "label": f"Flowering: {flowering.strftime('%m.%d.')}",
            "color": "orange"
        },
        {
            "date": fullbloom,
            "label": f"Full Bloom: {fullbloom.strftime('%m.%d.')}",
            "color": "crimson"
        }
    ]

    start_date = pd.to_datetime(f"{yr}-04-17")
    end_date   = pd.to_datetime(f"{yr}-05-03")
    ticks = pd.date_range(
        start=start_date,
        end=end_date,
        freq="3D"
    )

    for stage in stage_info:
        ax.axvline(
            x=stage["date"],
            color=stage["color"],
            linestyle="--",
            linewidth=2.0,
            label=stage["label"]
        )

    P_bloom_series_asos = pd.Series(P_bloom_asos)
    P_bloom_series_lamp = pd.Series(P_bloom_lamp)

    # 1. ASOS: solid line, left part of split_date1
    ax.plot(
        dates[dates <= split_date1], 
        P_bloom_series_asos[dates <= split_date1],
        color="black", 
        linestyle="-", 
        linewidth=2.5, 
        label="ASOS"
    )
    
    # 2. ASOS: solid line, middle part between two split_dates
    ax.plot(
        dates[(dates >= split_date1) & (dates <= split_date2)], 
        P_bloom_series_asos[(dates >= split_date1) & (dates <= split_date2)],
        color="black", 
        linestyle="-", 
        linewidth=2.5
    )

    # 3. ASOS: solid line, right part of split_date2
    ax.plot(
        dates[dates >= split_date2], 
        P_bloom_series_asos[dates >= split_date2],
        color="black", 
        linestyle="-", 
        linewidth=2.5
    )

    # 4. LAMP: solid line, left part of split_date1
    ax.plot(
        dates[dates <= split_date1], 
        P_bloom_series_lamp[dates <= split_date1],
        color="black", 
        linestyle="-", 
        linewidth=2.5
    )

    # 5. LAMP: dashed line, middle part between two split_dates
    ax.plot(
        dates[(dates >= split_date1) & (dates <= split_date2)], 
        P_bloom_series_lamp[(dates >= split_date1) & (dates <= split_date2)],
        color="grey", 
        dash_capstyle="round",
        linestyle="--", 
        linewidth=2.5, 
        label="LAMP"
    )

    ax.set_ylim(0.0, 1.0)
    ax.set_xlim(start_date, end_date)

    ax.set_xticks(ticks)
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%b%d'))
    ax.set_yticks([0.0, 0.5, 1.0])
    ax.tick_params(axis='both',labelsize=6.5, pad=3, colors='black', length=0)

    # Mark when the Lamp data starts
    idx          = dates.values.tolist().index(split_date1)
    lampstart    = P_bloom_lamp[idx]

    ax.scatter(
        split_date1, lampstart, 
        color='grey',
        marker='x',           # marker shape
        linewidths=2,
        s=60,                 # marker size
        zorder=6,             # 세로선이나 그래프 선보다 무조건 가장 위에 보이도록 설정
        label=f"LAMP start: {split_date1.strftime('%m.%d.')}"
    )

    # P_bloom에서 중요한 포인트에 마커 표시하기
    ax.scatter(
        asos_date_s, 
        asos_prob_s, 
        color='orange',
        marker='o',
        s=60,
        zorder=6,
        label=f"10% ASOS: {asos_date_s.strftime('%m.%d.')}"
    )

    ax.scatter(
        asos_date_f, 
        asos_prob_f, 
        color='crimson',
        marker='o',
        s=60,
        zorder=6,
        label=f"80% ASOS: {asos_date_f.strftime('%m.%d.')}"
    )

    if lamp_date_s <= split_date2:
        ax.scatter(
            lamp_date_s, 
            lamp_prob_s,
            color='chocolate',
            marker='o',
            facecolors='none',
            linewidths=2,
            s=70,
            zorder=10,
            label=f"10% MOD: {lamp_date_s.strftime('%m.%d.')}"
        )

    if lamp_date_f <= split_date2:
        ax.scatter(
            lamp_date_f, 
            lamp_prob_f,
            color='darkred',
            marker='o',
            facecolors='none',
            linewidths=2,
            s=70,
            zorder=10,
            label=f"80% MOD: {lamp_date_f.strftime('%m.%d.')}"
        )

    ax.legend(
        bbox_to_anchor=(1.08, 1),
        loc='upper left',
        fontsize=8,
        frameon=True
    )

    ax.set_title(f"BAI {il} {target}",fontsize=6.5,pad=6)
    ax.set_xlabel(f"{yr}",fontsize=6.5,labelpad=4)
    ax.set_ylabel("Probability",fontsize=6.5,labelpad=4)

    # Plotting BAI scatter plot
    ax2 = ax.twinx()
    ax2.grid(False)
    ax2.scatter(
        hourly_3h,
        bai,
        color='blue',
        linewidth=0.8,
        s=5,
        zorder=2,
        label='BAI'
    )
    ax2.plot(
        hourly_3h,
        bai,
        color='blue',
        linewidth=0.8,
        zorder=2,
        label='_nolegend_'
    )
    ax2.fill_between(
        hourly_3h,
        bai,
        color='blue',
        alpha=0.2,
        zorder=1
    )
    ax2.set_ylabel("BAI",fontsize=6.5,labelpad=0)
    ax2.set_ylim(0,100)
    ax2.set_yticks([0,25,50,75,100])
    ax.axhline(y=0.25, color='lightgrey', linestyle='-', linewidth=1, zorder=0)
    ax.axhline(y=0.75, color='lightgrey', linestyle='-', linewidth=1, zorder=0)
    ax2.tick_params(axis='y', labelsize=6.5, pad=3, colors='black', length=0)

    ax2.legend(
        bbox_to_anchor=(1.08, 0.2),
        loc='upper left',
        fontsize=8,
        frameon=True
    )

    ofile = f"{filepath}Results/revision2/BAI_{il}_{target}.png"
    fig.savefig(
        ofile,
        dpi=660,
        bbox_inches='tight',
        pad_inches=0.02
    )

    plt.close(fig)

    print(f"Successfully file saved: {ofile}")
