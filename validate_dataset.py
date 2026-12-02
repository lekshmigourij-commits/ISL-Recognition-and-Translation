
import numpy as np
from pathlib import Path

# Dataset location
DATASET_DIR = Path("gestre_data")

# Five gestures selected for comparison
GESTURES = [
    "After",
    "Answer",
    "Form",
    "Interpret",
    "Language",
    "Place",
    "Question",
    "Read",
    "Sign",
    "Support"
]

EXPECTED_SHAPE = (30, 84)

total_samples = 0
total_valid = 0
total_invalid = 0

print("\n========== DATASET VALIDATION ==========\n")

for gesture in GESTURES:

    folder = DATASET_DIR / gesture
    files = sorted(folder.rglob("sample_*.npy"))

    valid = 0
    invalid = 0

    print(f"\nGesture: {gesture}")
    print(f"Total files found: {len(files)}")

    if not folder.exists():
        print("ERROR: Gesture folder not found!")
        continue

    for file in files:
        try:
            data = np.load(file, allow_pickle=False)

            if data.shape != EXPECTED_SHAPE:
                print(f"WRONG SHAPE: {file} -> {data.shape}")
                invalid += 1

            elif not np.all(np.isfinite(data)):
                print(f"INVALID VALUES: {file}")
                invalid += 1

            elif np.all(data == 0):
                print(f"EMPTY SAMPLE: {file}")
                invalid += 1

            else:
                valid += 1

        except Exception as e:
            print(f"CORRUPTED FILE: {file}")
            print(f"Reason: {e}")
            invalid += 1

    print(f"Valid samples: {valid}")
    print(f"Invalid samples: {invalid}")

    total_samples += len(files)
    total_valid += valid
    total_invalid += invalid

print("\n========== FINAL SUMMARY ==========")
print(f"Total samples: {total_samples}")
print(f"Valid samples: {total_valid}")
print(f"Invalid samples: {total_invalid}")

if total_invalid == 0 and total_samples > 0:
    print("\nSUCCESS! All samples passed validation.")
else:
    print("\nWARNING! Please inspect invalid samples.")
