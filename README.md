[![DOI](https://zenodo.org/badge/576188110.svg)](https://zenodo.org/badge/latestdoi/576188110)\
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](https://opensource.org/licenses/Apache-2.0)\
![example workflow](https://github.com/baler-compressor/baler/actions/workflows/test_and_lint.yaml/badge.svg)
![example workflow](https://github.com/baler-compressor/baler/actions/workflows/docker.yaml/badge.svg)

# Introduction
Baler is a tool used to test the feasibility of compressing different types of scientific data using machine learning-based autoencoders. Baler provides you with an easy way to:
1. Train a machine learning model on your data
2. Compress your data with that model. This will also save the compressed file and model
3. Decompress the file using the model at a later time
4. Plot the performance of the compression/decompression

# Recent Major Contributions

## Physics-Informed Autoencoder Models for High-Energy Physics Data (Carter Capetz)

### Overview
Significant enhancements have been made to Baler to support physics-informed machine learning for high-energy physics data compression, particularly focused on ATLAS experiment diphoton data analysis.

### Key Contributions

#### 1. Enhanced Autoencoder Architecture
- **Physics-Informed Loss Functions**: Implemented specialized loss functions that preserve physical quantities during compression/decompression
- **Diphoton Invariant Mass Preservation**: Added `mse_loss_myy_l1` function that maintains the invariant mass of diphoton systems
- **Enhanced Model Architectures**: Extended the models module with physics-aware autoencoder variants

#### 2. ATLAS Workspace Integration
- **Complete ATLAS Data Pipeline**: Full integration with ATLAS Open Data Portal for GamGam (diphoton) analysis
- **Data Preprocessing**: Comprehensive notebooks for processing ATLAS 2015-2016 data with physics-based cuts
- **Physics Validation**: Tools for validating compressed data against physical constraints
- **Multi-Period Analysis**: Support for analyzing data across multiple ATLAS data-taking periods

#### 3. Advanced Data Processing
- **ROOT File Integration**: Seamless integration with CERN ROOT files via uproot
- **Physics-Based Filtering**: Implementation of ATLAS photon selection criteria:
  - Photon reconstruction quality cuts
  - Transverse momentum requirements (leading > 50 GeV, sub-leading > 30 GeV)
  - Calorimeter isolation cuts (< 5.5%)
  - Pseudorapidity transition region exclusions
  - Invariant mass-based isolation requirements

#### 4. Enhanced Core Modules
- **Models Module**: Extended with physics-aware autoencoder architectures
- **Utils Module**: Added physics calculation functions and specialized loss functions
- **Helper Module**: Enhanced with improved data handling and validation
- **Training Module**: Optimized for physics data with custom loss functions

#### 5. Scientific Validation
- **Invariant Mass Preservation**: Ensures compressed data maintains physical meaning
- **Performance Metrics**: Comprehensive evaluation of compression quality vs. physics preservation
- **Visualization Tools**: Enhanced plotting capabilities for physics analysis results

### Use Cases
- **ATLAS Diphoton Analysis**: Full pipeline from raw ROOT data to compressed representations
- **Physics Data Compression**: General framework for compressing scientific data while preserving physical constraints
- **High-Energy Physics**: Specialized tools for particle physics data analysis

### Technical Details
- **Data Format**: Support for .npz compressed data with physics metadata
- **Model Architecture**: Flexible autoencoder designs with physics-informed loss functions
- **Validation**: Comprehensive testing of compressed data against physical constraints
- **Scalability**: Designed to handle large-scale physics datasets

# Getting Started #
**NOTE:** For the same performance and version as presented in our [Arxiv](https://arxiv.org/abs/2305.02283) paper, please use release [v1.0.0](https://github.com/baler-collaboration/baler/tree/v1.0.0) and the setup instructions given there. v1.0.0 also has a working docker implementation. We are currently experiencing some performance issues on the main branch compared.

In the links below we offer instructions on how to set up Baler and working tutorial examples to get you started. We offer two ways to run baler:
* [Python](docs/setup/python_setup.md)
* [Docker/Singularity/Apptainer](docs/setup/docker_setup.md)

# Contributing

If you wish to contribute, please see the [contribution guidelines](https://github.com/baler-collaboration/baler/blob/main/docs/CONTRIBUTING.md).
