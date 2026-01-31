import numpy as np
import os

# Path to your original data in physical units
data_path = "carter_data/processed_diphoton_data_all_periods.npz"

# Check if the data file exists
if not os.path.exists(data_path):
    print(f"❌ Data file not found: {data_path}")
    print("Please ensure the data file exists or update the path")
    exit(1)

try:
    # Load your original data in physical units
    print(f"📂 Loading data from: {data_path}")
    orig_data = np.load(data_path)["data"]
    print(f"✅ Data loaded successfully: {orig_data.shape}")
    
    # Check if we have the expected 8 columns
    if orig_data.shape[1] != 8:
        print(f"⚠️  Warning: Expected 8 columns, got {orig_data.shape[1]}")
        print("This script assumes data columns in order: pt1, pt2, eta1, eta2, phi1, phi2, E1, E2")
    
    # Calculate scales using the same method as Oscar's scripts
    print("🔧 Calculating normalization scales...")
    scales = []
    for i in range(min(8, orig_data.shape[1])):
        if i < 2 or i > 5:  # pt and E: logarithmic
            min_val = np.log10(np.min(orig_data[:, i]))
            max_val = np.log10(np.max(orig_data[:, i]))
            scales.append([min_val, max_val])
            print(f"   Column {i}: log10 range [{min_val:.3f}, {max_val:.3f}]")
        else:  # eta and phi: min-max
            min_val = np.min(orig_data[:, i])
            max_val = np.max(orig_data[:, i])
            scales.append([min_val, max_val])
            print(f"   Column {i}: range [{min_val:.3f}, {max_val:.3f}]")
    
    scales = np.array(scales)
    
    # Save with V5 naming
    output_path = "V5_precut_scales.npz"
    names = ["pt1", "pt2", "eta1", "eta2", "phi1", "phi2", "E1", "E2"]
    
    np.savez(output_path, data=scales, names=names)
    print(f"✅ Scales saved to: {output_path}")
    print(f"   Scales shape: {scales.shape}")
    print(f"   Names: {names}")
    
except Exception as e:
    print(f"❌ Error processing data: {e}")
    exit(1)