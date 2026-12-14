
import os

LABEL_DIR = "dataset/yolo.v1-animals.yolo26/train/labels"

print("Images containing Buffalo labels:\n")

for filename in os.listdir(LABEL_DIR):

    if not filename.endswith(".txt"):
        continue

    path = os.path.join(LABEL_DIR, filename)

    with open(path, "r") as file:
        lines = file.readlines()

    buffalo_count = sum(
        1 for line in lines
        if line.strip().split()
        and line.strip().split()[0] == "0"
    )

    if buffalo_count:
        print(f"{filename}  -> {buffalo_count} Buffalo label(s)")
