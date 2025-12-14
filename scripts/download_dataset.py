#!/usr/bin/env python3
"""
Download GTSRB dataset from Kaggle.

Usage:
    python scripts/download_dataset.py

Requirements:
    - Kaggle API credentials (~/.kaggle/kaggle.json)
    - Or set KAGGLE_USERNAME and KAGGLE_KEY environment variables
"""

import os
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))


def download_from_kaggle():
    """Download GTSRB dataset from Kaggle."""
    try:
        import kaggle
    except ImportError:
        print("Installing kaggle package...")
        os.system("pip install kaggle")
        import kaggle
    
    data_dir = Path(__file__).parent.parent / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    
    dataset_name = "meowmeowmeowmeowmeow/gtsrb-german-traffic-sign"
    
    print(f"Downloading {dataset_name}...")
    print(f"Destination: {data_dir}")
    
    try:
        kaggle.api.dataset_download_files(
            dataset_name,
            path=str(data_dir),
            unzip=True
        )
        print("✅ Dataset downloaded and extracted successfully!")
        return True
        
    except Exception as e:
        print(f"❌ Error downloading from Kaggle: {e}")
        print("\nAlternative: Download manually from:")
        print("  https://www.kaggle.com/datasets/meowmeowmeowmeowmeow/gtsrb-german-traffic-sign")
        print("  or")
        print("  https://benchmark.ini.rub.de/gtsrb_dataset.html")
        return False


def verify_dataset():
    """Verify dataset structure."""
    data_dir = Path(__file__).parent.parent / "data" / "GTSRB_dataset"
    
    required_paths = [
        data_dir / "GTSRB_final_training_images",
        data_dir / "GTSRB_final_test_images",
        data_dir / "GTSRB_Final_Test_GT" / "GT-final_test.csv"
    ]
    
    all_exist = True
    for path in required_paths:
        if path.exists():
            print(f"  ✅ {path.name}")
        else:
            print(f"  ❌ Missing: {path}")
            all_exist = False
    
    return all_exist


def main():
    print("=" * 60)
    print("GTSRB Dataset Download")
    print("=" * 60)
    
    # Check if already exists
    data_dir = Path(__file__).parent.parent / "data" / "GTSRB_dataset"
    
    if data_dir.exists():
        print("\nDataset directory exists. Verifying...")
        if verify_dataset():
            print("\n✅ Dataset is ready!")
            return
        else:
            print("\n⚠️ Dataset incomplete. Re-downloading...")
    
    # Try Kaggle first
    print("\nAttempting download from Kaggle...")
    print("Note: Requires Kaggle API credentials")
    print("  Set up: https://www.kaggle.com/docs/api")
    
    if download_from_kaggle():
        if verify_dataset():
            print("\n✅ Dataset setup complete!")
        else:
            print("\n⚠️ Download completed but verification failed.")
            print("Please check the data directory structure.")
    else:
        print("\n" + "=" * 60)
        print("MANUAL DOWNLOAD INSTRUCTIONS")
        print("=" * 60)
        print("""
1. Go to: https://www.kaggle.com/datasets/meowmeowmeowmeowmeow/gtsrb-german-traffic-sign

2. Download the dataset (you may need to sign in to Kaggle)

3. Extract the zip file to: data/GTSRB_dataset/

4. Verify the structure:
   data/
   └── GTSRB_dataset/
       ├── GTSRB_final_training_images/
       │   ├── 00000/
       │   ├── 00001/
       │   └── ...
       ├── GTSRB_final_test_images/
       │   └── GTSRB/
       └── GTSRB_Final_Test_GT/
           └── GT-final_test.csv

5. Run this script again to verify: python scripts/download_dataset.py
        """)


if __name__ == "__main__":
    main()
