#==================================================================
# Write Bias After DE Calibration by python
#==================================================================
import pandas as pd
import seaborn as sns
import PbloomingFunctions as PF

def main(locs, target, excluded_loc=None):

    if target == 26:
        yrs = [2026]
    else:
        yrs = list(range(2016, 2026))
    
    
    #----------------
    # Read data
    #----------------
    filepath = r"D:/#jsy/260522-꿀벌과제/DATA/revision2/" 
    ifil     = f"refined/OBS_ASOS_{target}_refined"
    df       = pd.read_csv(f"{filepath}{ifil}.csv", encoding='cp949')
    
    ifil2    = "refined/OBS_flowering_refined"
    df2      = pd.read_csv(f"{filepath}{ifil2}.csv", encoding='cp949')
    
    ifil3    = "refined/META_refined"
    df3      = pd.read_csv(f"{filepath}{ifil3}.csv", encoding='cp949')
    
    # Read data4 (Optimized parameters)
    if excluded_loc is None:
        ifil4 = f"{filepath}result/parameter_3.csv"
    else:
        ifil4 = f"{filepath}lolo/parameter_3_{excluded_loc}.csv"
    params = pd.read_csv(ifil4, encoding='cp949')
    avg_a  = params['alpha'].mean()
    avg_H  = params['H50'].mean()
    avg_b  = params['best_b'].mean()
    avg_b2 = params['best_b2'].mean()
    best_a, best_H, best_b, best_b2 = avg_a, avg_H, avg_b, avg_b2
    print(f"Best parameters: alpha = {best_a}, H50 = {best_H}, b = {best_b}, b2 = {best_b2}")
          
    #---------------------------------------
    # Loop for each location and year
    #---------------------------------------
    df['date']  = pd.to_datetime(df['date']).copy()
    df2['year'] = df2['year'].astype('int').copy()
    bias = []
    sns.set_theme(style="whitegrid") # Common Plotting setting
    
    for il in locs: 
        for yr in yrs:
    
            # Check if the location and year exist in the observation data
            df2_subset = df2[
                (df2['year'] == yr) & (df2['location'] == il)
                ].reset_index(drop=True).copy()
            if df2_subset.empty:
                continue
    
            df_subset  = df[
                (df['date'].dt.year == yr) & (df['location'] == il)
                ].reset_index(drop=True).copy()  # Choose specific year and location
            
            dates      = df_subset['date']
            iTemp      = df_subset['temp_avg'].to_numpy()
            itmin      = df_subset['tmin_mean'].to_numpy()
            df3_subset = df3[df3['location'] == il].copy()
            ilat       = df3_subset['lat_c'].iloc[0]        
    
            # P_bloom equation
            P_bloom = PF.P_blooming_AA(iTemp,itmin,ilat,best_a,best_H,best_b,best_b2)
    
            # True Blooming date from Observatory
            true_date  = df2_subset[['sprouting','flowering','fullbloom']].iloc[0].tolist()
    
            sprouting = pd.to_datetime(true_date[0])
            flowering = pd.to_datetime(true_date[1])
            fullbloom = pd.to_datetime(true_date[2])
    
            # Predicted date and probability from Model
            bloom_date_s, bloom_prob_s = PF.prob10(P_bloom,dates)
            bloom_date_f, bloom_prob_f = PF.prob80(P_bloom,dates)
    
            #----------------------
            # Calculating Bias
            #----------------------
            bias10 = (bloom_date_s - flowering).days
            bias80 = (bloom_date_f - fullbloom).days
            rmse   = ((bias10**2 + bias80**2)/2)**0.5
    
            # period bias
            period_true = fullbloom - flowering
            period_pred = bloom_date_f - bloom_date_s
            period_bias = (period_pred - period_true).days
    
            # Write Bias Dictionary
            bias.append({
                'Year': yr,
                'Location': il,
                'True_10': flowering.strftime('%Y-%m-%d'), 
                'True_80': fullbloom.strftime('%Y-%m-%d'),
                'Pred_10': bloom_date_s.strftime('%Y-%m-%d'), 
                'Pred_80': bloom_date_f.strftime('%Y-%m-%d'),
                'Bias_10': bias10, 
                'Bias_80': bias80, 
                'RMSE': rmse,
                'period' : period_bias
            })
    
    df_bias = pd.DataFrame(bias)
    if excluded_loc is None:
        csv_ofile = f"{filepath}lolo/bias_{target}_after_3.csv"
    else:
        csv_ofile = f"{filepath}lolo/bias_{target}_3_{excluded_loc}.csv"
    
    # Use UTF-8-SIG for Excel compatibility and correct weather-symbol display
    df_bias.to_csv(csv_ofile, index=False, encoding='utf-8-sig')
    
    print(f"📂 Successfully file saved:  {csv_ofile}")

if __name__ == "__main__":
    default_locs = [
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
        "Incheon",
        "Jeju",
    ]

    main(
        locs=default_locs,
        target=26,
    )
