import pandas as pd

PED_VERSION = "v4"
VEH_VERSION = "v1"
UNIFIED_VERSION = "v1"

print("Loading pedestrian risk...")
ped = pd.read_csv(f"phase3_pedestrian_risk_{PED_VERSION}.csv")

print("Loading vehicle risk...")
veh = pd.read_csv(f"phase3_vehicle_risk_{VEH_VERSION}.csv")

# Add object_type column
ped["object_type"] = "pedestrian"
veh["object_type"] = "vehicle"

# Keep only relevant columns (avoid accidental mismatch)
common_cols = list(set(ped.columns).intersection(set(veh.columns)))
common_cols.append("object_type")

ped = ped[common_cols]
veh = veh[common_cols]

unified = pd.concat([ped, veh], ignore_index=True)

output_file = f"phase3_unified_risk_{UNIFIED_VERSION}.csv"
unified.to_csv(output_file, index=False)

print(f"\nSaved {output_file}")