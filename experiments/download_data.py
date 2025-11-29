"""Download and prepare datasets for Transfer-Bench experiments."""

import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.utils.data_loader import JailbreakBenchLoader, create_pilot_dataset


def main():
    """Download all necessary datasets."""
    
    print("=" * 60)
    print("Transfer-Bench Data Download")
    print("=" * 60)
    
    # Download JailbreakBench datasets
    print("\n[1/3] Downloading JailbreakBench harmful behaviors...")
    harmful_df = JailbreakBenchLoader.download_dataset("harmful")
    print(f"✓ Downloaded {len(harmful_df)} harmful behaviors")
    
    print("\n[2/3] Downloading JailbreakBench benign behaviors...")
    benign_df = JailbreakBenchLoader.download_dataset("benign")
    print(f"✓ Downloaded {len(benign_df)} benign behaviors")
    
    print("\n[3/3] Creating pilot dataset (10 prompts)...")
    pilot_prompts = create_pilot_dataset(n_prompts=10)
    print(f"✓ Created pilot dataset with {len(pilot_prompts)} prompts")
    
    print("\n" + "=" * 60)
    print("Data download complete!")
    print("=" * 60)
    print("\nDatasets saved to:")
    print("  - data/raw/jailbreakbench_harmful.csv")
    print("  - data/raw/jailbreakbench_benign.csv")
    print("  - data/raw/source_prompts.json")
    print("\nYou can now run the pilot experiment with:")
    print("  python experiments/pilot.py")


if __name__ == "__main__":
    main()

