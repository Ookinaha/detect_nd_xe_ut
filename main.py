from ultralytics import YOLO

# Load a model
model = YOLO("yolo11m.pt")  # load a pretrained model (recommended for training)


# Train the model
results = model.train(data="mydata.yaml", epochs=100, imgsz=640)