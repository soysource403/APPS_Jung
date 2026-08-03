#========================================================
# Plotting the Blooming Probability with LAMP by python
#========================================================
#import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
#from datetime import datetime
import PbloomingFunctions as PF

yr    = 2026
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

dd1='26-04-19'
dd2='26-04-29'

split_date1 = pd.to_datetime(dd1, format='%y-%m-%d')
split_date2 = pd.to_datetime(dd2, format='%y-%m-%d')

#----------------
# Read data
#----------------
filepath = r"D:/#jsy/260522-꿀벌과제/" 
ifil     = f"DATA/OBS_ASOS_{yr}_refined_sample"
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

ifil5    = f"DATA/OBS_LAMP_{yr}_refined_sample"
df5      = pd.read_csv(f"{filepath}{ifil5}.csv", encoding='cp949')

#---------------------------
# Loop for each location
#---------------------------
df['date']  = pd.to_datetime(df['date']).copy()
df5['date'] = pd.to_datetime(df5['date']).copy()
df2['year'] = df2['year'].astype('int').copy()
sns.set_theme(style="whitegrid") # Common Plotting setting

for il in locs: 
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
    P_bloom_asos = PF.P_blooming_AA(iTemp_asos,itmin_asos,ilat,best_a,best_H,best_b,best_b2)
    P_bloom_lamp = PF.P_blooming_AA(iTemp_lamp,itmin_lamp,ilat,best_a,best_H,best_b,best_b2)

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

    P_bloom_series_asos = pd.Series(P_bloom_asos)
    P_bloom_series_lamp = pd.Series(P_bloom_lamp)

    # 1. ASOS (solid line, left part of split_date1)
    ax.plot(
        dates[dates <= split_date1], 
        P_bloom_series_asos[dates <= split_date1],
        color="black", 
        linestyle="-", 
        linewidth=2.5, 
        label="ASOS"
    )
    
    # 2. ASOS (solid line, middle part between two split_dates)
    ax.plot(
        dates[(dates >= split_date1) & (dates <= split_date2)], 
        P_bloom_series_asos[(dates >= split_date1) & (dates <= split_date2)],
        color="black", 
        linestyle="-", 
        linewidth=2.5
    )

    # 3. ASOS (solid line, right part of split_date2)
    ax.plot(
        dates[dates >= split_date2], 
        P_bloom_series_asos[dates >= split_date2],
        color="black", 
        linestyle="-", 
        linewidth=2.5
    )

    # 1. LAMP (solid line, left part of split_date1)
    ax.plot(
        dates[dates <= split_date1], 
        P_bloom_series_lamp[dates <= split_date1],
        color="black", 
        linestyle="-", 
        linewidth=2.5
    )

    # 2. LAMP (dashed line, middle part between two split_dates)
    ax.plot(
        dates[(dates >= split_date1) & (dates <= split_date2)], 
        P_bloom_series_lamp[(dates >= split_date1) & (dates <= split_date2)],
        color="grey", 
        dash_capstyle="round",
        linestyle="--", 
        linewidth=2.5, 
        label="LAMP"
    )

    # 확률누적분포 그리기
    ax.set_ylim(-0.05, 1.05)
    ax.set_xlim(start_date, end_date)

    ax.set_xticks(ticks)
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%b%d'))
    ax.set_yticks([0.0, 0.5, 1.0])
    ax.tick_params(axis='both',labelsize=6, pad=-3, colors='black')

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
            zorder=6,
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
            zorder=6,
            label=f"80% MOD: {lamp_date_f.strftime('%m.%d.')}"
        )

    ax.legend(
        bbox_to_anchor=(1.005, 1),
        loc='upper left',
        fontsize=8,
        frameon=True
    )

    ax.set_title(f"ASOS and LAMP {il}",fontsize=6,pad=4)
    ax.set_xlabel(f"{yr}",fontsize=6,labelpad=4)
    ax.set_ylabel("Probability",fontsize=6,labelpad=4)

    ofile = f"{filepath}Results/PbloomLamp_{il}_{yr}({dd1})_sample.png"
    fig.savefig(
        ofile,
        dpi=660,
        bbox_inches='tight',
        pad_inches=0.02
    )

    plt.close(fig)

    print(f"Successfully file saved: {ofile}")