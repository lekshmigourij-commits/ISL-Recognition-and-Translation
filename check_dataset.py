
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent / "gestre_data"

print("\n========== ISL DATASET SUMMARY ==========\n")

if not ROOT.exists():
    print("Dataset folder not found:", ROOT)
    raise SystemExit

total = 0
expected_shape = (30, 84)

for folder in sorted(ROOT.iterdir()):
    if not folder.is_dir():
        continue

    files = sorted(folder.glob("*.npy"))
    valid = 0
    invalid = []

    for file in files:
        try:
            data = np.load(file, allow_pickle=False)

            if data.shape == expected_shape:
                valid += 1
            else:
                invalid.append((file.name, data.shape))

        except Exception as e:
            invalid.append((file.name, str(e)))

    total += valid

    print(f"{folder.name:15} | "
          f"Valid samples: {valid:4} | "
          f"Issues: {len(invalid)}")

    for item in invalid[:3]:
        print("   Problem:", item)

print("\nTotal valid samples:", total)
print("Expected shape:", expected_shape)

