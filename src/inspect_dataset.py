
import os
import cv2

DATASET = "dataset/yolo.v1-animals.yolo26"
SPLIT = "train"

IMAGE_DIR = os.path.join(DATASET, SPLIT, "images")
LABEL_DIR = os.path.join(DATASET, SPLIT, "labels")

OUTPUT_DIR = "outputs/buffalo_review"
os.makedirs(OUTPUT_DIR, exist_ok=True)

classes = [
    "Buffalo", "Deer", "Dog", "Donkey",
    "Elephant", "Leopard", "Lion", "Tiger"
]

count = 0

for filename in os.listdir(LABEL_DIR):

    if not filename.endswith(".txt"):
        continue

    label_path = os.path.join(LABEL_DIR, filename)
    image_name = os.path.splitext(filename)[0]

    image_path = None

    for ext in [".jpg", ".jpeg", ".png"]:
        candidate = os.path.join(
            IMAGE_DIR, image_name + ext
        )
        if os.path.exists(candidate):
            image_path = candidate
            break

    if image_path is None:
        continue

    with open(label_path, "r") as file:
        lines = file.readlines()

    if not any(
        line.strip().split()
        and line.strip().split()[0] == "0"
        for line in lines
    ):
        continue

    image = cv2.imread(image_path)

    if image is None:
        continue

    height, width = image.shape[:2]

    for line in lines:

        parts = line.strip().split()

        if len(parts) != 5:
            continue

        class_id = int(parts[0])

        if not 0 <= class_id < len(classes):
            continue

        x, y, w, h = map(float, parts[1:])

        x1 = int((x - w / 2) * width)
        y1 = int((y - h / 2) * height)
        x2 = int((x + w / 2) * width)
        y2 = int((y + h / 2) * height)

        color = (0, 0, 255) if class_id == 0 else (0, 255, 0)

        cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)

        cv2.putText(
            image,
            classes[class_id],
            (x1, max(20, y1 - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            color,
            2
        )

    output_path = os.path.join(
        OUTPUT_DIR, image_name + ".jpg"
    )

    cv2.imwrite(output_path, image)
    count += 1

    print("Saved:", output_path)

print("\nTotal Buffalo-labelled images:", count)
print("Review folder:", OUTPUT_DIR)
