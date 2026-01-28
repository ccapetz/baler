#!/usr/bin/env python3
"""
Create proper scales file for data that's already in physical units
"""

import numpy as np
import os

def create_scales_from_data():
    """Create scales file from existing data"""
    
    # Load the existing data
    data_path = "../carter_data/processed_diphoton_data_all_periods.npz"
    
    if not os.path.exists(data_path):
        print(f"❌ Data file not found: {data_path}")
        return
    
    print(f"📂 Loading data from: {data_path}")
    data = np.load(data_path)
    kinematic_data = data["data"]
    names = data["names"]
    print(f"✅ Data loaded: {kinematic_data.shape}")
    print(f"📋 Column names: {names}")
    
    # The 8 kinematic variables are columns 1-8 (pt1, pt2, eta1, eta2, phi1, phi2, E1, E2)
    # Skip column 0 which is 'mass'
    kinematic_cols = [1, 2, 3, 4, 5, 6, 7, 8]
    kinematic_names = ['pt1', 'pt2', 'eta1', 'eta2', 'phi1', 'phi2', 'E1', 'E2']
    
    # Create scales array (8 variables, 2 values each: min and max)
    scales = np.zeros((8, 2))
    
    # For pt and E (columns 1, 2, 7, 8): use log10 min/max
    pt_e_cols = [0, 1, 6, 7]  # Indices in the 8-variable array
    for i, col in enumerate(pt_e_cols):
        actual_col = kinematic_cols[col]  # Map to actual data column
        values = kinematic_data[:, actual_col]
        # Filter out negative or zero values for log
        valid_values = values[values > 0]
        if len(valid_values) > 0:
            log_min = np.log10(np.min(valid_values))
            log_max = np.log10(np.max(valid_values))
            scales[col, 0] = log_min
            scales[col, 1] = log_max
            print(f"{kinematic_names[col]} (col {actual_col}): log10 range [{log_min:.3f}, {log_max:.3f}]")
        else:
            print(f"⚠️  {kinematic_names[col]} (col {actual_col}): No valid positive values for log")
    
    # For eta and phi (columns 3, 4, 5, 6): use min/max
    eta_phi_cols = [2, 3, 4, 5]  # Indices in the 8-variable array
    for i, col in enumerate(eta_phi_cols):
        actual_col = kinematic_cols[col]  # Map to actual data column
        values = kinematic_data[:, actual_col]
        min_val = np.min(values)
        max_val = np.max(values)
        scales[col, 0] = min_val
        scales[col, 1] = max_val
        print(f"{kinematic_names[col]} (col {actual_col}): range [{min_val:.3f}, {max_val:.3f}]")
    
    # Save the scales
    scales_path = "../carter_data/V5_precut_scales.npz"
    np.savez(scales_path, scales=scales)
    print(f"✅ Scales saved to: {scales_path}")
    print(f"   Scales shape: {scales.shape}")
    
    return scales

if __name__ == "__main__":
    scales = create_scales_from_data()
    if scales is not None:
        print("\n📊 Final scales array:")
        print(scales)
