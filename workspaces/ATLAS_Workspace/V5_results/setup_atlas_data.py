#!/usr/bin/env python3
"""
Setup script for ATLAS GamGam data (2015-2016)
This script helps you download and prepare the data needed for V5 analysis.
"""

import os
import sys
import subprocess
import requests
from pathlib import Path

def print_header():
    print("=" * 80)
    print("🚀 ATLAS GamGam Data Setup for V5 Analysis")
    print("=" * 80)
    print()

def check_dependencies():
    """Check if required packages are installed"""
    print("🔍 Checking dependencies...")
    
    try:
        import uproot
        print("   ✅ uproot: OK")
    except ImportError:
        print("   ❌ uproot: Not installed")
        print("      Install with: pip install uproot")
        return False
    
    try:
        import numpy
        print("   ✅ numpy: OK")
    except ImportError:
        print("   ❌ numpy: Not installed")
        print("      Install with: pip install numpy")
        return False
    
    try:
        import pandas
        print("   ✅ pandas: OK")
    except ImportError:
        print("   ❌ pandas: Not installed")
        print("      Install with: pip install pandas")
        return False
    
    print("   ✅ All dependencies satisfied!")
    return True

def create_directories():
    """Create necessary directories"""
    print("\n📁 Creating directories...")
    
    dirs = [
        "V5_results/data_files",
        "carter_data",
        "V5_results/output"
    ]
    
    for dir_path in dirs:
        Path(dir_path).mkdir(parents=True, exist_ok=True)
        print(f"   ✅ Created: {dir_path}")
    
    return True

def download_data_info():
    """Provide information about downloading the data"""
    print("\n📥 Data Download Information")
    print("-" * 40)
    print("The ATLAS GamGam data (2015-2016) is available at:")
    print("   🌐 https://opendata.cern/record/93915")
    print()
    print("Dataset details:")
    print("   📊 36,564,144 events")
    print("   📁 16 ROOT files")
    print("   💾 9.2 GiB total size")
    print("   🎯 GamGam skim (diphoton selection)")
    print()
    print("To download:")
    print("   1. Visit the URL above")
    print("   2. Click on individual ROOT files to download")
    print("   3. Place all .root files in: V5_results/data_files/")
    print()
    print("⚠️  Note: This is a large dataset. For testing, you can:")
    print("   - Download just 1-2 files initially")
    print("   - The script will limit processing to 100k events for testing")
    print()

def check_data_files():
    """Check if ROOT files are present"""
    print("\n🔍 Checking for ROOT files...")
    
    data_dir = Path("V5_results/data_files")
    root_files = list(data_dir.glob("*.root"))
    
    if not root_files:
        print("   ❌ No ROOT files found in V5_results/data_files/")
        print("   📥 Please download the ATLAS data first")
        return False
    
    print(f"   ✅ Found {len(root_files)} ROOT files:")
    for f in root_files[:5]:  # Show first 5 files
        print(f"      - {f.name}")
    if len(root_files) > 5:
        print(f"      ... and {len(root_files) - 5} more")
    
    return True

def run_test():
    """Run a test to verify everything works"""
    print("\n🧪 Running test...")
    
    try:
        # Try to import and run the generate script
        sys.path.append(".")
        import generate_V5_data
        print("   ✅ Script imports successfully")
        
        # Check if we can read a ROOT file
        data_dir = Path("V5_results/data_files")
        root_files = list(data_dir.glob("*.root"))
        
        if root_files:
            print(f"   ✅ Found {len(root_files)} ROOT files for processing")
            print("   🚀 Ready to run: python V5_results/generate_V5_data.py")
        else:
            print("   ❌ No ROOT files found - download data first")
            return False
            
    except Exception as e:
        print(f"   ❌ Test failed: {e}")
        return False
    
    return True

def main():
    """Main setup function"""
    print_header()
    
    # Check dependencies
    if not check_dependencies():
        print("\n❌ Please install missing dependencies and run again")
        return False
    
    # Create directories
    create_directories()
    
    # Show download info
    download_data_info()
    
    # Check for data files
    has_data = check_data_files()
    
    # Run test
    if has_data:
        if run_test():
            print("\n🎉 Setup complete! You can now run:")
            print("   python V5_results/generate_V5_data.py")
        else:
            print("\n❌ Setup incomplete - please check errors above")
    else:
        print("\n📋 Next steps:")
        print("   1. Download ATLAS GamGam data from CERN Open Data Portal")
        print("   2. Place .root files in V5_results/data_files/")
        print("   3. Run this setup script again")
        print("   4. Run the generate script")
    
    print("\n" + "=" * 80)
    return True

if __name__ == "__main__":
    main()
