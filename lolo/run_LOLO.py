#=================================================================================
# Run LOLO and save the results of bias from each year, location, and model
#=================================================================================
from Calibration_1 import main as run_calibration_1
from write_BiasAfterDE_1 import main as write_bias_1
from Calibration_2_lat import main as run_calibration_2_lat
from write_BiasAfterDE_2_lat import main as write_bias_2_lat
from Calibration_2_tmin import main as run_calibration_2_tmin
from write_BiasAfterDE_2_tmin import main as write_bias_2_tmin
from Calibration_3 import main as run_calibration_3
from write_BiasAfterDE_3 import main as write_bias_3

def main():
    all_locs = {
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
    target_yr = 26 # 1625 or 26

    for excluded_loc in sorted(all_locs):
        training_locs = all_locs - {excluded_loc}
        evaluation_locs = [excluded_loc]

        print(f"\nExcluded location: {excluded_loc}")
        print(f"Training locations: {sorted(training_locs)}")

        # # Run calibration and write bias for each model
        # run_calibration_1(
        #     locs=training_locs,
        #     excluded_loc=excluded_loc,
        # )
        # run_calibration_2_lat(
        #     locs=training_locs,
        #     excluded_loc=excluded_loc,
        # )
        # run_calibration_2_tmin(
        #     locs=training_locs,
        #     excluded_loc=excluded_loc,
        # )
        # run_calibration_3(
        #     locs=training_locs,
        #     excluded_loc=excluded_loc,
        # )

        # Write bias for each model
        write_bias_1(
            locs=evaluation_locs,
            target=target_yr,
            excluded_loc=excluded_loc,
        )
        write_bias_2_lat(
            locs=evaluation_locs,
            target=target_yr,
            excluded_loc=excluded_loc,
        )
        write_bias_2_tmin(
            locs=evaluation_locs,
            target=target_yr,
            excluded_loc=excluded_loc,
        )
        write_bias_3(
            locs=evaluation_locs,
            target=target_yr,
            excluded_loc=excluded_loc,
        )

    print("🥳All tasks completed.")

if __name__ == "__main__":
    main()