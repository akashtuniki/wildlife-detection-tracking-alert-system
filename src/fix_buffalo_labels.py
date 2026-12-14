
from pathlib import Path
import shutil

# Dataset locations
DATASET = Path("dataset/yolo.v1-animals.yolo26")
SPLITS = ["train", "valid", "test"]

# Old IDs -> New IDs
# Buffalo (0) is actually Elephant, so it becomes ID 3.
CLASS_MAPPING = {
    0: 3,
    1: 0,
    2: 1,
    3: 2,
    4: 3,
    5: 4,
    6: 5,
    7: 6
}

NEW_NAMES = [
    "Deer",
    "Dog",
    "Donkey",
    "Elephant",
    "Leopard",
    "Lion",
    "Tiger"
]

BACKUP = DATASET / "backup_before_7class"

if BACKUP.exists():
    raise FileExistsError(
        f"Backup already exists: {BACKUP}. "
        "Stopping to avoid overwriting it."
    )

# Back up all original labels
for split in SPLITS:
    label_dir = DATASET / split / "labels"

    if not label_dir.exists():
        raise FileNotFoundError(f"Missing folder: {label_dir}")

    shutil.copytree(
        label_dir,
        BACKUP / split / "labels"
    )

# Back up the original YAML
shutil.copy2(DATASET / "data.yaml", BACKUP / "data.yaml")

# Validate and correct every annotation
for split in SPLITS:
    label_dir = DATASET / split / "labels"

    for file in label_dir.glob("*.txt"):
        new_lines = []

        for line in file.read_text().splitlines():
            if not line.strip():
                continue

            parts = line.split()
            old_id = int(parts[0])

            if old_id not in CLASS_MAPPING:
                raise ValueError(
                    f"Unexpected class ID {old_id} in {file}"
                )

            parts[0] = str(CLASS_MAPPING[old_id])
            new_lines.append(" ".join(parts))

        file.write_text(
            "\n".join(new_lines) +
            ("\n" if new_lines else "")
        )

# Create a separate 7-class configuration
new_yaml = DATASET / "data_7class.yaml"

yaml_content = """\
train: ../train/images
val: ../valid/images
test: ../test/images

nc: 7
names: ['Deer', 'Dog', 'Donkey', 'Elephant', 'Leopard', 'Lion', 'Tiger']
"""

new_yaml.write_text(yaml_content)

print("\nDataset correction completed!")
print("Classes:", NEW_NAMES)
print("Original labels backed up at:", BACKUP)
print("New configuration:", new_yaml)
