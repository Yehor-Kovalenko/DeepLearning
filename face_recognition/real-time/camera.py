import sys
from pathlib import Path

import cv2
import torch

from skimage.data import lbp_frontal_face_cascade_filename
from skimage.feature import Cascade

from torchvision import transforms

BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR.parents[1]))  # repo root, so the script runs from any directory

from face_recognition.model import DEVICE

transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((218, 178)),  # (height, width), same as the CelebA training images
    transforms.ToTensor(),
])


# Crop that imitates aligned CelebA images (178x218): eyes at mid-height, about 39 px apart.
# The detector box is tight around the face, so the crop is wider and centered on the eyes.
CROP_SCALE = 2.6  # crop width relative to the detected box width
CROP_CENTER_Y = 0.2  # height of the eyes inside the detected box
CROP_ASPECT = 218 / 178


def crop_face(frame, box):
    x, y, w, h = box
    crop_w = round(w * CROP_SCALE)
    crop_h = round(crop_w * CROP_ASPECT)
    left = x + w // 2 - crop_w // 2
    top = y + round(h * CROP_CENTER_Y) - crop_h // 2
    right, bottom = left + crop_w, top + crop_h

    frame_h, frame_w = frame.shape[:2]
    face = frame[max(0, top):min(frame_h, bottom), max(0, left):min(frame_w, right)]

    # Repeat the edge pixels where the crop leaves the frame, so the face stays centered
    return cv2.copyMakeBorder(
        face,
        max(0, -top), max(0, bottom - frame_h),
        max(0, -left), max(0, right - frame_w),
        cv2.BORDER_REPLICATE,
    )


def detect(frame, detector):
    max_side = min(frame.shape[:2])  # largest square window that fits in the frame
    detections = detector.detect_multi_scale(img=frame, scale_factor=1.2, step_ratio=1,
                                             min_size=(100, 100), max_size=(max_side, max_side))
    boxes = []
    for detection in detections:
        x = detection['c']
        y = detection['r']
        w = detection['width']
        h = detection['height']
        boxes.append((x, y, w, h))
    return boxes

def get_labels(model, frame):
    img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    img = transform(img)
    img = img.unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        logits = model(img)
        probabilities = torch.sigmoid(logits)
        predictions = (probabilities >= 0.5).int()

    predictions = predictions[0].cpu().tolist()

    return f"Sex: {'Male' if predictions[0] == 1 else 'Female'}; Smiling: {'yes' if predictions[1] == 1 else 'no'}"

def draw(frame, boxes, texts):
    for (x, y, w, h), text in zip(boxes, texts):
        frame = cv2.rectangle(frame, (x, y), (x + w, y + h), color=(255, 0, 0), thickness=2)
        font = cv2.FONT_HERSHEY_TRIPLEX
        scale = 0.6
        thickness = 2

        (text_w, text_h), baseline = cv2.getTextSize(text, font, scale, thickness)

        pad = 4
        box_top = max(0, y - text_h - baseline - pad * 2)
        box_bottom = max(text_h + baseline + pad * 2, y)

        # background for the text
        cv2.rectangle(
            frame,
            (x, box_top),
            (x + text_w + pad * 2, box_bottom),
            color=(255, 255, 255),
            thickness=-1,
        )

        text_origin = (x + pad, box_bottom - baseline - pad)
        cv2.putText(
            frame,
            text,
            text_origin,
            font,
            scale,
            color=(0, 0, 0),
            thickness=thickness,
            lineType=cv2.LINE_AA,
        )



if __name__ == '__main__':
    #model
    print("Loading model...")
    model = torch.load(
        BASE_DIR.parent / "models/best_model.pth",
        map_location=DEVICE,
        weights_only=False
    )
    model.eval()

    #
    # file = lbp_frontal_face_cascade_filename()
    file = str(BASE_DIR / "face.xml")
    detector = Cascade(file)

    cap = cv2.VideoCapture(0)
    skip = 5
    i = 0
    boxes, texts = [], []
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Cannot read a frame from the camera, stopping")
                break
            if i % skip == 0:
                # Classify only fresh detections, on the frame they come from and before drawing
                boxes = detect(frame, detector)
                texts = [get_labels(model, crop_face(frame, box)) for box in boxes]
            draw(frame, boxes, texts)
            cv2.imshow('Test', frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
            i += 1
    finally:
        cap.release()
        cv2.destroyAllWindows()
