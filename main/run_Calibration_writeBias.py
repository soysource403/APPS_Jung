#===================================================
# Run all the calibration scripts in sequence
#===================================================
from Calibration_1 import main as run_calibration_1
from write_BiasAfterDE_1 import main as write_bias_1
from Calibration_2_lat import main as run_calibration_2_lat
from write_BiasAfterDE_2_lat import main as write_bias_2_lat
from Calibration_2_tmin import main as run_calibration_2_tmin
from write_BiasAfterDE_2_tmin import main as write_bias_2_tmin
from Calibration_3 import main as run_calibration_3
from write_BiasAfterDE_3 import main as write_bias_3

def main():
    target_yr = 26  # 1625 or 26

    run_calibration = False
    run_write_bias = True

    models = [
        ("1", run_calibration_1, write_bias_1),
        ("2_lat", run_calibration_2_lat, write_bias_2_lat),
        ("2_tmin", run_calibration_2_tmin, write_bias_2_tmin),
        ("3", run_calibration_3, write_bias_3),
    ]

    # Run calibration
    if run_calibration:
        for name, calibrate, write_bias in models:
            print(f"Calibration_{name} Running...")
            calibrate()

    # Write bias
    if run_write_bias:
        for name, calibrate, write_bias in models:
            print(f"write_BiasAfterDE_{name} Running...")
            write_bias(target=target_yr)

    print("🥳All tasks completed.")


if __name__ == "__main__":
    main()