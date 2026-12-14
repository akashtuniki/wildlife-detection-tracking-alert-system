from ultralytics import YOLO

model = YOLO("runs/detect/train/weights/best.pt")

results = model.val(
    data="dataset/yolo.v1-animals.yolo26/data.yaml",
    split="test",
    plots=True,
    conf=0.25
)

print("\nEVALUATION RESULTS")
print("mAP50:", results.box.map50)
print("mAP50-95:", results.box.map)

print("\nEvaluation completed!")