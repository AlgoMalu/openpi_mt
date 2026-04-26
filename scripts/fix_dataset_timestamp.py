"""Fix timestamp field in LeRobot dataset to avoid torch.stack() errors.

This script fixes the timestamp field format in a LeRobot dataset to be compatible
with the current LeRobot library version.
"""

import pathlib
import sys
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq


def fix_timestamp_in_parquet(parquet_path: Path):
    """Fix timestamp field in a parquet file."""
    import numpy as np
    
    try:
        # Read the parquet file
        table = pq.read_table(parquet_path)
        df = table.to_pandas()
        
        # Check if timestamp exists and fix it
        if "timestamp" in df.columns:
            # Convert timestamp to proper format (ensure it's a numeric array)
            # The issue is that LeRobot expects timestamp to be a proper numpy array,
            # not a Column object. We need to ensure it's converted to float32 array.
            timestamp_values = df["timestamp"].values
            
            # Convert to numpy array if it's not already
            if not isinstance(timestamp_values, np.ndarray):
                timestamp_values = np.array(timestamp_values, dtype="float32")
            else:
                # Ensure it's float32
                timestamp_values = timestamp_values.astype("float32")
            
            # Ensure it's 1D array (shape should be (n,))
            if timestamp_values.ndim > 1:
                timestamp_values = timestamp_values.flatten()
            
            # Update the dataframe
            df["timestamp"] = timestamp_values
            
            # Write back with same compression as original
            table = pa.Table.from_pandas(df)
            pq.write_table(table, parquet_path, compression="snappy")
            return True
        return False
    except Exception as e:
        raise RuntimeError(f"Error processing {parquet_path.name}: {e}") from e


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
    print("This may take a while...\n")
    
    fixed_count = 0
    skipped_count = 0
    error_count = 0
    error_files = []
    
    for i, parquet_file in enumerate(parquet_files, 1):
        if i % 50 == 0 or i == len(parquet_files):
            print(f"Progress: {i}/{len(parquet_files)} files processed (Fixed: {fixed_count}, Skipped: {skipped_count}, Errors: {error_count})...")
        try:
            if fix_timestamp_in_parquet(parquet_file):
                fixed_count += 1
            else:
                skipped_count += 1
        except Exception as e:
            error_count += 1
            error_files.append(parquet_file.name)
            print(f"  ✗ Error processing {parquet_file.name}: {e}")
    
    print(f"\n{'='*60}")
    print(f"✅ Done fixing timestamps!")
    print(f"{'='*60}")
    print(f"   Total files: {len(parquet_files)}")
    print(f"   Fixed: {fixed_count} files")
    print(f"   Skipped (no timestamp): {skipped_count} files")
    print(f"   Errors: {error_count} files")
    
    if error_files:
        print(f"\n⚠️  Files with errors:")
        for f in error_files[:10]:  # Show first 10 errors
            print(f"     - {f}")
        if len(error_files) > 10:
            print(f"     ... and {len(error_files) - 10} more")
    
    if error_count == 0:
        print(f"\n✅ All files processed successfully! You can now run compute_norm_stats.py")
    else:
        print(f"\n⚠️  Some files had errors. Please check the errors above.")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python fix_dataset_timestamp.py <dataset_path>")
        print("Example: python fix_dataset_timestamp.py /path/to/dataset_lerobot")
        sys.exit(1)
    
    fix_dataset_timestamps(sys.argv[1])

