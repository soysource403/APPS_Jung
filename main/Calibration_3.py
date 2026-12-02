#====================================================================
# Calibration with Differential Evolution Algorithm by python
# Saving each parameters in an independent csv file
#====================================================================
import numpy as np
import pandas as pd
import time
import warnings
from scipy.optimize import differential_evolution
import PbloomingFunctions as PF
import multiprocessing as mp
warnings.filterwarnings('ignore', category=RuntimeWarning, message='overflow encountered in exp')

def cost_function(params,records):

    alpha, H50, b, b2 = params
    total_cost    = 0.0
    n_error       = 0

    for dates, temp, tmin, lat, true10, true80 in records:
        P_bloom = PF.P_blooming_AA(
            temp,tmin,lat,alpha,H50,b,b2
        )

        date10, _ = PF.prob10(P_bloom, dates)
        date80, _ = PF.prob80(P_bloom, dates)

        if date10 is None or date80 is None:
            return 1e6

        err10 = (date10 - true10).astype('timedelta64[D]').astype(int)
        err80 = (date80 - true80).astype('timedelta64[D]').astype(int)

        total_cost += err10**2 + err80**2
        n_error += 2

    rmse = np.sqrt(total_cost / n_error)

    return rmse

#----------------------------------------------
# Minimization in parallel computing
#----------------------------------------------
def run_independent_de(run_idx, records, bounds):

    start_time = time.time()

    result = differential_evolution(
        cost_function,
        bounds=bounds,
        args=(records,),
        strategy='best1bin',
        popsize=20,
        maxiter=150,
        tol=0.001,
        mutation=(0.5, 0.9),
        recombination=0.9,
        polish=True,
        disp=True,
        seed=None #***LOCAL
        # rng=np.random.default_rng(run_idx) #***LINUX
    )

    elapsed_time = time.time() - start_time  # Calculate Computing time

    if result.success:
        print(f"✅ Run {run_idx:02d} Success! alpha: {result.x[0]:.5f}, H50: {result.x[1]:.2f}, b: {result.x[2]:.2f}, b2: {result.x[3]:.2f} | Cost: {result.fun:.2f}")
        print(f"Run {run_idx:02d} Complete (Computing time: {elapsed_time:.2f} sec)")
        return {'run': run_idx, 'alpha': result.x[0], 'H50': result.x[1], 'best_b': result.x[2], 'best_b2': result.x[3], 'cost': result.fun, 'status': 'Success'}
    else:
        print(f"❌ Run {run_idx:02d} Failed: {result.message}")
        return {'run': run_idx, 'alpha': np.nan, 'H50': np.nan, 'b': np.nan, 'b2': np.nan, 'cost': np.nan, 'status': f'Failed: {result.message}'}

def main():
    #---------------------------------
    # Parameters & Data Loading
    #---------------------------------
    yrs      = list(range(2015, 2025))
    locs    = {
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
    }
    bounds   = [
        (0.001, 1.0), 
        (10.0, 1000.0), 
        (-100,100), 
        (-100,100)
    ]

    #----------------
    # Read data
    #----------------
    filepath = r"D:/#jsy/260522-꿀벌과제/" #***LOCAL
    # filepath = r"/pine_disk1/syjung/HoneyBee/" #***LINUX
    ifil     = "DATA/revision2/refined/OBS_ASOS_1625_refined"
    df       = pd.read_csv(f"{filepath}{ifil}.csv", encoding='cp949')

    ifil2    = "DATA/revision2/refined/OBS_flowering_refined"
    df2      = pd.read_csv(f"{filepath}{ifil2}.csv", encoding='cp949')

    ifil3    = "DATA/revision2/refined/META_refined"
    df3      = pd.read_csv(f"{filepath}{ifil3}.csv", encoding='cp949')

    #-------------------------
    # Preprocessing
    #-------------------------
    # Weather dictionary
    # key = (location, year)
    # value = (dates ndarray, temp ndarray)
    df['date']   = pd.to_datetime(df['date'])
    weather_data = {} # make empty dictionary

    for (loc, year), group in df.groupby(['location', 'year']):
        weather_data[(loc, year)] = (
            group['date'].to_numpy(),
            group['temp_avg'].to_numpy(dtype=np.float64),
            group['tmin_mean'].to_numpy(dtype=np.float64)
        )

    # Observation dictionary
    # key = (location, year)
    # value = (flowering, full bloom)
    # no reason to groupby. It has only single year per single location
    obs_data = {}

    for row in df2.itertuples(index=False):
        obs_data[(row.location, int(row.year))] = (
            np.datetime64(row.flowering),
            np.datetime64(row.fullbloom)
        )

    # Meta dictionary
    # key = location
    # value = (lat, hgt)
    meta_data = {}

    for row in df3.itertuples(index=False):
        meta_data[row.location] = (
            float(row.lat_c)
            # float(row.hgt)
        )

    records = []

    for loc in locs:
        lat = meta_data[loc]
        
        for year in yrs:

            if (loc, year) not in obs_data:
                continue
            
            dates, temp, tmin  = weather_data[(loc, year)]
            true10, true80     = obs_data[(loc, year)]

            records.append(
                (
                    dates, temp, tmin, lat, true10, true80
                )
            )

    #--------------------------------------------
    # Parallel Execution (30 Runs)
    #--------------------------------------------
    total_runs = 30 #***LINUX
    pool_size  = 12 #***LINUX
    
    print(f"🚀 Starting {total_runs} independent DE runs using Process Pool (Size: {pool_size})...")
    
    # Execute Multiprocessing
    with mp.Pool(processes=pool_size) as pool:
        # Pack arguments for each run
        tasks = [
            (i, records, bounds)
            for i in range(1, total_runs + 1)
        ]

        # Map run_independent_de across workers in parallel
        results_list = pool.starmap(run_independent_de, tasks)

    #--------------------------------------------
    # Save Results to CSV
    #--------------------------------------------
    df_output = pd.DataFrame(results_list)
    output_file = f'{filepath}DATA/revision2/result/parameter_3.csv'
    df_output.to_csv(output_file, index=False, encoding='cp949')
    
    print(f"💾 All 30 runs completed. Results saved to {output_file}")

if __name__ == "__main__":
    main()
