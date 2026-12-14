
import os

LABEL_DIR = "dataset/yolo.v1-animals.yolo26/valid/labels"

for filename in os.listdir(LABEL_DIR):
    if not filename.endswith(".txt"):
        continue

    path = os.path.join(LABEL_DIR, filename)

    with open(path, "r") as file:
        lines = file.readlines()

    if any(
        line.strip().split()
        and line.strip().split()[0] == "0"
        for line in lines
    ):
        print(filename)
