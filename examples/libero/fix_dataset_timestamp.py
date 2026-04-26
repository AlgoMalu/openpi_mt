"""Fix timestamp field in LeRobot dataset to avoid torch.stack() errors.

This script fixes the timestamp field format in a LeRobot dataset to be compatible
with the current LeRobot library version.
"""

import pathlib
import sys
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq


def fix_timestamp_in_parquet(parquet_path: Path):
    """Fix timestamp field in a parquet file."""
    print(f"Processing: {parquet_path}")
    
    # Read the parquet file
    table = pq.read_table(parquet_path)
    df = table.to_pandas()
    
    # Check if timestamp exists and fix it
    if "timestamp" in df.columns:
        # Convert timestamp to proper format (ensure it's a numeric array)
        if hasattr(df["timestamp"], "values"):
            # If it's already in the right format, ensure it's float32
            df["timestamp"] = df["timestamp"].astype("float32")
        else:
            # If it's a Column or other type, convert to numpy array first
            import numpy as np
            df["timestamp"] = np.array(df["timestamp"], dtype="float32")
        
        # Write back
        table = pq.Table.from_pandas(df)
        pq.write_table(table, parquet_path, compression="snappy")
        print(f"  ✓ Fixed timestamp in {parquet_path.name}")
    else:
        print(f"  - No timestamp field in {parquet_path.name}")


def fix_dataset_timestamps(dataset_path: str):
    """Fix all timestamp fields in a LeRobot dataset."""
    dataset_path = Path(dataset_path)
    data_dir = dataset_path / "data"
    
    if not data_dir.exists():
        print(f"Error: Data directory not found: {data_dir}")
        return
    
    # Find all parquet files
    parquet_files = list(data_dir.rglob("*.parquet"))
    
    if not parquet_files:
        print(f"No parquet files found in {data_dir}")
        return
    
    print(f"Found {len(parquet_files)} parquet files")
    
    for parquet_file in parquet_files:
        try:
            fix_timestamp_in_parquet(parquet_file)
        except Exception as e:
            print(f"  ✗ Error processing {parquet_file.name}: {e}")
    
    print("\n✅ Done fixing timestamps!")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python fix_dataset_timestamp.py <dataset_path>")
        print("Example: python fix_dataset_timestamp.py /path/to/dataset_lerobot")
        sys.exit(1)
    
    fix_dataset_timestamps(sys.argv[1])

