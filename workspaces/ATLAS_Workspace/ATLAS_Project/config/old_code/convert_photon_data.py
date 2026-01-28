#!/usr/bin/env python3
"""
Script to convert photon data from variable-length list format to fixed-width array format
for use with Baler compression.
"""

import numpy as np
import os

def convert_photon_data(input_path, output_path, max_photons=2):
    """
    Convert photon data from variable-length lists to fixed-width array.
    
    Args:
        input_path: Path to the input .npz file with 'photon_e' key
        output_path: Path to save the converted .npz file with 'data' key
        max_photons: Maximum number of photons to consider per event
    """
    print(f"Loading data from {input_path}...")
    
    # Load the original data
    data = np.load(input_path, allow_pickle=True)
    photon_energies = data['photon_e']
    
    print(f"Original data shape: {photon_energies.shape}")
    print(f"Sample data: {photon_energies[:3]}")
    
    # Convert to fixed-width array
    num_events = len(photon_energies)
    converted_data = np.zeros((num_events, max_photons))
    
    for i, event_photons in enumerate(photon_energies):
        # The data is stored as a 2D array where each row has one element containing a list
        # Extract the list from the first (and only) element
        if len(event_photons) > 0:
            energies = event_photons[0]  # Get the list from the first element
        else:
            energies = []
        
        # Fill the fixed-width array
        for j, energy in enumerate(energies[:max_photons]):
            converted_data[i, j] = float(energy)
    
    print(f"Converted data shape: {converted_data.shape}")
    print(f"Sample converted data:\n{converted_data[:3]}")
    
    # Create column names
    column_names = [f"photon_e_{i}" for i in range(max_photons)]
    
    # Save the converted data
    np.savez(output_path, data=converted_data, names=column_names)
    print(f"Saved converted data to {output_path}")
    
    return converted_data, column_names

if __name__ == "__main__":
    input_file = "workspaces/ATLAS_Workspace/data/processed_photon_data.npz"
    output_file = "workspaces/ATLAS_Workspace/data/processed_photon_data_converted.npz"
    
    # Create output directory if it doesn't exist
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    
    # Convert the data
    converted_data, column_names = convert_photon_data(input_file, output_file, max_photons=10)
    
    print(f"\nConversion complete!")
    print(f"Input file: {input_file}")
    print(f"Output file: {output_file}")
    print(f"Data shape: {converted_data.shape}")
    print(f"Column names: {column_names}") 