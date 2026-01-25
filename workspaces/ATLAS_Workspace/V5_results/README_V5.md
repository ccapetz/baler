# V5 Results - ATLAS GamGam Data Analysis

This directory contains updated scripts to work with the **2015-2016 ATLAS GamGam data** from CERN Open Data Portal.

## 🎯 **What Changed from V4**

- **Data source**: Updated from 2020 to 2015-2016 ATLAS data
- **File naming**: Changed from V4 to V5
- **Memory management**: Added chunked processing for large datasets
- **Error handling**: Better error handling and progress reporting
- **Testing mode**: Limited to 100k events for initial testing

## 📁 **Files**

- **`generate_V5_data.py`** - Main data generation script
- **`generate_scales.py`** - Generate normalization scales from existing data
- **`V5_calc_masses_and_plot.py`** - Analysis and plotting (copied from V4)
- **`setup_atlas_data.py`** - Setup and dependency checking script
- **`data_files/`** - Directory for downloaded ROOT files

## 🚀 **Quick Start**

### 1. **Setup and Dependencies**
```bash
cd V5_results
python setup_atlas_data.py
```

### 2. **Download ATLAS Data**
- Visit: https://opendata.cern/record/93915
- Download ROOT files (start with 1-2 for testing)
- Place in: `V5_results/data_files/`

### 3. **Generate Data**
```bash
python generate_V5_data.py
```

### 4. **Generate Scales (Alternative)**
If you have existing data:
```bash
python generate_scales.py
```

## 📊 **Data Details**

**Source**: ATLAS 2015-2016 GamGam skim
- **36.6M events** total
- **16 ROOT files**
- **9.2 GiB** total size
- **Diphoton selection**: ≥25 GeV pT per photon

**Processing**: 
- Chunked processing (10k events per chunk)
- Memory-efficient for large datasets
- Limited to 100k events for testing (configurable)

## 🔧 **Configuration**

### **Data Path**
Update in `generate_V5_data.py`:
```python
local_data_path = "/Users/cartercapetz/Desktop/baler/V5_results/data_files/"
```

### **Event Limit**
Change in `generate_V5_data.py`:
```python
if length >= 100000:  # Limit to 100k events for testing
    print(f"  Reached limit of {length} events, stopping for testing")
    break
```

### **Chunk Size**
Adjust memory usage:
```python
chunk_size = 10000  # Process 10k events at a time
```

## 📈 **Output Files**

Generated in `carter_data/`:
- **`V5_precut_original.npz`** - Raw data in physical units
- **`V5_precut_normalised.npz`** - Normalized data (0-1 range)
- **`V5_precut_scales.npz`** - Normalization parameters

## ⚠️ **Important Notes**

1. **Large Dataset**: 36.6M events is much larger than original 2020 data
2. **Memory Usage**: Script processes in chunks to avoid memory issues
3. **Testing Mode**: Limited to 100k events by default
4. **ROOT Files**: Must download from CERN Open Data Portal
5. **Dependencies**: Requires `uproot`, `numpy`, `pandas`

## 🐛 **Troubleshooting**

### **No ROOT Files Found**
- Check `V5_results/data_files/` directory
- Download data from CERN Open Data Portal
- Verify file extensions are `.root`

### **Memory Errors**
- Reduce `chunk_size` in the script
- Process fewer files initially
- Use smaller subset of data for testing

### **Import Errors**
- Install dependencies: `pip install uproot numpy pandas`
- Check Python path and working directory

## 🔗 **Useful Links**

- **CERN Open Data Portal**: https://opendata.cern
- **ATLAS GamGam Dataset**: https://opendata.cern/record/93915
- **ATLAS Open Data Website**: http://opendata.atlas.cern

## 📝 **Next Steps**

After generating V5 data:
1. **Update analysis scripts** to use V5 file names
2. **Run BALER pipeline** to compress/decompress
3. **Generate plots** using `V5_calc_masses_and_plot.py`
4. **Compare results** with V4 analysis
