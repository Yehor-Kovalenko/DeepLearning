import cv2
import torch

from skimage.data import lbp_frontal_face_cascade_filename
from skimage.feature import Cascade

from face_recognition.model import DEVICE
from torchvision import transforms

transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((178, 218)),
    transforms.ToTensor(),
])


def detect(frame, detector):
    detections = detector.detect_multi_scale(img=frame, scale_factor=1.2, step_ratio=1,
                                             min_size=(100, 100), max_size=(200, 200))
    boxes = []
    for detection in detections:
        x = detection['c']
        y = detection['r']
        w = detection['width']
        h = detection['height']
        boxes.append((x, y, w, h))
    return boxes

def get_labels(frame):
    img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    img = transform(img)
    img = img.unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        logits = model(img)
        probabilities = torch.sigmoid(logits)
        predictions = (probabilities >= 0.5).int()

    predictions = predictions[0].cpu().tolist()

    return f"Sex: {"Male" if predictions[0] == 1 else "Female"}; Smiling: {"yes" if predictions[1] == 1 else "no"}"

def draw(frame, boxes):
    for x, y, w, h in boxes:
        frame = cv2.rectangle(frame, (x, y), (x + w, y + h), color=(255, 0, 0), thickness=2)
        #
        face = frame[y:y + h + 200, x:x + w + 200]

        text = get_labels(face)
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
        "../models/train_model.pth",
        map_location=DEVICE,
        weights_only=False
    )
    model.eval()

    #
    # file = lbp_frontal_face_cascade_filename()
    file = "./face.xml"
    detector = Cascade(file)

    cap = cv2.VideoCapture(0)
    skip = 5
    i = 0
    boxes = []
    while (True):
        ret, frame = cap.read()
        if i % skip == 0:
            boxes = detect(frame, detector)
        draw(frame, boxes)
        cv2.imshow('Test', frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
        i += 1
    # cap.release()
    # cv2.destroyAllWindows()
