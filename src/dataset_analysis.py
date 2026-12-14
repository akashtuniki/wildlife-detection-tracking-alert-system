
import os
from collections import Counter

DATASET = "dataset/yolo.v1-animals.yolo26"

classes = [
    "Buffalo",
    "Deer",
    "Dog",
    "Donkey",
    "Elephant",
    "Leopard",
    "Lion",
    "Tiger"
]

for split in ["train", "valid", "test"]:

    label_folder = os.path.join(
        DATASET, split, "labels"
    )

    counts = Counter()

    if not os.path.exists(label_folder):
        print(f"\n{split}: labels folder not found")
        continue

    for filename in os.listdir(label_folder):

        if not filename.endswith(".txt"):
            continue

        path = os.path.join(label_folder, filename)

        with open(path, "r") as file:

            for line in file:

                parts = line.strip().split()

                if parts:
                    class_id = int(parts[0])
                    counts[classes[class_id]] += 1

    print(f"\n========== {split.upper()} ==========")

    for animal in classes:
        print(f"{animal:12}: {counts[animal]}")

    print("Total instances:", sum(counts.values()))
