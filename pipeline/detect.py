"""Face detection wrapper around OpenCV's YuNet (fp32, CPU) — Phase 1.1 baseline."""

import cv2

DEFAULT_MODEL_PATH = "models/face_detection_yunet_2023mar.onnx"


def load_detector(model_path: str = DEFAULT_MODEL_PATH, score_threshold: float = 0.7):
    return cv2.FaceDetectorYN_create(
        model_path,
        "",
        (0, 0),
        score_threshold=score_threshold,
        nms_threshold=0.3,
        top_k=5000,
    )


def detect_faces(detector, frame):
    """Returns a list of (x, y, w, h, score) boxes for the given BGR frame."""
    h, w = frame.shape[:2]
    detector.setInputSize((w, h))
    _, faces = detector.detect(frame)
    if faces is None:
        return []
    boxes = []
    for face in faces:
        x, y, fw, fh = face[0:4]
        score = face[14]
        boxes.append((int(x), int(y), int(fw), int(fh), float(score)))
    return boxes
