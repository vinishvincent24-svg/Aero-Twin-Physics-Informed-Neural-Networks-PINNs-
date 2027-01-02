import pandas as pd
from pathlib import Path

# AeroTwin - Day 24
# Dataset Verification

# Project folder path
project_folder = Path(__file__).resolve().parents[1]
dataset_folder = project_folder / "dataset"

print("=" * 50)
print("AEROTWIN - DATASET VERIFICATION")
print("=" * 50)

csv_files = sorted(dataset_folder.glob("*.csv"))

results = []

if not csv_files:
    print("No CSV files found in dataset folder.")

else:
    for file in csv_files:
        print("\nChecking:", file.name)

        try:
            data = pd.read_csv(file)

            rows = len(data)
            columns = len(data.columns)
            missing = int(data.isnull().sum().sum())
            duplicates = int(data.duplicated().sum())

            print("Rows:", rows)
            print("Columns:", columns)
            print("Missing values:", missing)
            print("Duplicate rows:", duplicates)

            if missing > 0:
                print("Columns with missing values:")
                print(data.isnull().sum()[data.isnull().sum() > 0])

            results.append({
                "File": file.name,
                "Rows": rows,
                "Columns": columns,
                "Missing_Values": missing,
                "Duplicate_Rows": duplicates,
                "Status": "Checked"
            })

        except Exception as error:
            print("Could not read this file:", error)

            results.append({
                "File": file.name,
                "Rows": 0,
                "Columns": 0,
                "Missing_Values": 0,
                "Duplicate_Rows": 0,
                "Status": "Read Error"
            })

# Save verification results
if results:
    summary = pd.DataFrame(results)

    output_file = dataset_folder / "day24_dataset_verification.csv"
    summary.to_csv(output_file, index=False)

    print("\n" + "=" * 50)
    print("VERIFICATION SUMMARY")
    print("=" * 50)
    print(summary.to_string(index=False))

    print("\nTotal CSV files checked:", len(csv_files))
    print("Report saved:", output_file.name)

print("\nDay 24 verification completed!")