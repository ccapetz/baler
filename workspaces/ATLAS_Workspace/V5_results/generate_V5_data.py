import numpy as np
import uproot
import awkward
import pandas
import time
from tqdm import tqdm
import os

# Create save directory if it doesn't exist
save_path = "/Users/cartercapetz/Desktop/baler/carter_data/"
os.makedirs(save_path, exist_ok=True)

def cut_photon_pt(photon_pt):
    return (photon_pt[:,0] > 40000) & (photon_pt[:,1] > 30000)

def cut_photon_eta_transition(photon_eta):
    return ((abs(photon_eta[:,0])>1.52) | (abs(photon_eta[:,0])<1.37)) & ((abs(photon_eta[:,1])>1.52) | (abs(photon_eta[:,1])<1.37))

def cut_tightID(tightIDs):
    return tightIDs[:,0] & tightIDs[:,1]

def cut_isolation_et(photon_etcone20):
    return (photon_etcone20[:,0]<4000) & (photon_etcone20[:,1]<4000)

def minmax(arr):
    return (arr-min(arr))/(max(arr)-min(arr)), (np.astype(min(arr), np.float32), np.astype(max(arr), np.float32))

def log_minmax(arr):
    return ((np.log10(arr)-np.log10(min(arr)))/(np.log10(max(arr))-np.log10(min(arr))),
            (np.astype(np.log10(min(arr)), np.float32),
             np.astype(np.log10(max(arr)), np.float32)))

# Updated to use 2015-2016 ATLAS GamGam data from CERN Open Data Portal
# The data is available at: https://opendata.cern/record/93915
# This dataset has 36.6M events, 16 files, 9.2 GiB total
# We'll use a subset for testing to avoid memory issues

# For now, we'll create a script that can work with local ROOT files
# You'll need to download the ROOT files from the CERN Open Data Portal
# and place them in a local directory

# Local path for downloaded ROOT files (update this path)
local_data_path = "/Users/cartercapetz/Desktop/baler/V5_results/data_files/"

# Check if local data exists, otherwise provide instructions
if os.path.exists(local_data_path):
    # List all ROOT files in the directory
    root_files = [f for f in os.listdir(local_data_path) if f.endswith('.root')]
    if root_files:
        print(f"Found {len(root_files)} ROOT files in {local_data_path}")
        samples = [os.path.join(local_data_path, f) for f in root_files]
    else:
        print("No ROOT files found in data directory")
        print("Please download the ATLAS GamGam data from:")
        print("https://opendata.cern/record/93915")
        print(f"and place the ROOT files in: {local_data_path}")
        exit(1)
else:
    print(f"Data directory not found: {local_data_path}")
    print("Please create the directory and download the ATLAS GamGam data from:")
    print("https://opendata.cern/record/93915")
    print("Then update the 'local_data_path' variable in this script")
    exit(1)

print(f"Processing {len(samples)} ROOT files...")

full_data = np.empty((0, 8))
full_norm_data = np.empty((0,8))
length = 0

# Process each ROOT file
for i, path in enumerate(samples):
    print(f"Processing file {i+1}/{len(samples)}: {os.path.basename(path)}")
    start = time.time()

    try:
        with uproot.open(path + ":mini") as t:
            tree = t
            print(f"File open, took {time.time() - start:.2f}s")

            # Process data in smaller chunks to avoid memory issues
            chunk_size = 10000  # Process 10k events at a time
            
            for chunk_start in tqdm(range(0, len(tree), chunk_size), desc=f"File {i+1}"):
                chunk_end = min(chunk_start + chunk_size, len(tree))
                
                data = tree.arrays([
                    "photon_pt",
                    "photon_eta", 
                    "photon_phi",
                    "photon_E",
                    "photon_isTightID",
                    "photon_etcone20"
                ], entry_start=chunk_start, entry_stop=chunk_end, library="pd")
                
                # Apply cuts
                lens = data.photon_pt.apply(len)
                len_mask = (lens == 2).to_numpy()
                data = data[len_mask]
                
                if len(data) == 0:
                    continue
                    
                data = data[cut_tightID(data.photon_isTightID.to_numpy())]
                data = data[cut_isolation_et(data.photon_etcone20.to_numpy())]
                data = data[cut_photon_pt(data.photon_pt.to_numpy())]
                data = data[cut_photon_eta_transition(data.photon_eta.to_numpy())]
                
                if len(data) == 0:
                    continue
                
                # Stack data
                chunk_data = np.column_stack([data.photon_pt,
                                           data.photon_eta,
                                           data.photon_phi,
                                           data.photon_E])
                
                full_data = np.vstack((full_data, chunk_data))
                length += len(chunk_data)
                
                # Print progress every 50k events
                if length % 50000 == 0:
                    print(f"  Processed {length} events so far...")
                
                # Limit total events for testing (remove this for full dataset)
                if length >= 100000:  # Limit to 100k events for testing
                    print(f"  Reached limit of {length} events, stopping for testing")
                    break
            
            if length >= 100000:
                break
                
    except Exception as e:
        print(f"Error processing {path}: {e}")
        continue

    print(f"Finished processing file {i+1}\nTook {time.time() - start:.2f}s")
    print(f"Current Length {length}\n")

if len(full_data) == 0:
    print("No data processed successfully!")
    exit(1)

full_data = np.array(full_data, dtype=np.float32)

print(f"Final data shape: {full_data.shape}")
print(f"Total events processed: {len(full_data)}")

# Calculate normalization and scales
pt1, scale0 = log_minmax(full_data[:,0])
pt2, scale1 = log_minmax(full_data[:,1])
eta1, scale2 = minmax(full_data[:,2])
eta2, scale3 = minmax(full_data[:,3])
phi1, scale4 = minmax(full_data[:,4])
phi2, scale5 = minmax(full_data[:,5])
E1, scale6 = log_minmax(full_data[:,6])
E2, scale7 = log_minmax(full_data[:,7])
        
full_norm_data = np.column_stack([pt1, pt2, eta1, eta2, phi1, phi2, E1, E2])
scales = np.column_stack([[scale0, scale1], [scale2, scale3], [scale4, scale5], [scale6, scale7]])

names = ["pt1", "pt2", "eta1", "eta2", "phi1", "phi2", "E1", "E2"]

# Save with V5 naming
np.savez(save_path+"V5_precut_original.npz", data=full_data, names=names)
np.savez(save_path+"V5_precut_normalised.npz", data=full_norm_data, names=names)
np.savez(save_path+"V5_precut_scales.npz", data=scales, names=names)

print(f"✅ Data saved successfully!")
print(f"   Original data: {save_path}V5_precut_original.npz")
print(f"   Normalized data: {save_path}V5_precut_normalised.npz")
print(f"   Scales: {save_path}V5_precut_scales.npz")
print(f"   Data shape: {full_data.shape}")
print(f"   Data type: {full_data.dtype}")
