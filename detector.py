import os
import cv2
from PIL import Image
import numpy as np
import onnxruntime as ort
from typing import Tuple
from constants import MODEL_PATH

class SignatureDetector:
    def __init__(self, model_path: str = MODEL_PATH):
        self.model_path = model_path
        self.classes = ["signature"]
        self.input_width = 640
        self.input_height = 640
        self.session = ort.InferenceSession(model_path, providers=['CPUExecutionProvider'])
        self.color_palette = np.random.uniform(0, 255, size=(len(self.classes), 3))

    def preprocess(self, img: Image.Image) -> Tuple[np.ndarray, np.ndarray]:
        img_cv2 = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
        self.img_height, self.img_width = img_cv2.shape[:2]
        img_rgb = cv2.cvtColor(img_cv2, cv2.COLOR_BGR2RGB)
        img_resized = cv2.resize(img_rgb, (self.input_width, self.input_height))
        image_data = np.array(img_resized) / 255.0
        image_data = np.transpose(image_data, (2, 0, 1))
        image_data = np.expand_dims(image_data, axis=0).astype(np.float32)
        return image_data, img_cv2

    def draw_detections(self, img: np.ndarray, box: list, score: float, class_id: int) -> None:
        x, y, w, h = map(int, box)
        color = self.color_palette[class_id]

        cv2.rectangle(img, (x, y), (x + w, y + h), color, 2)

        label = f"{self.classes[class_id]}: {score:.2f}"
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.5
        thickness = 1
        (text_w, text_h), baseline = cv2.getTextSize(label, font, font_scale, thickness)

        label_y_pos = y - 10 if y - 10 > text_h else y + h + text_h + 5
        cv2.rectangle(img, (x, label_y_pos - text_h - baseline), (x + text_w, label_y_pos), color, cv2.FILLED)
        cv2.putText(img, label, (x, label_y_pos - baseline + 1), font, font_scale, (0, 0, 0), thickness, cv2.LINE_AA)

    def postprocess(self, input_image: np.ndarray, output: np.ndarray, conf_thres: float, iou_thres: float) -> np.ndarray:
        outputs = np.transpose(np.squeeze(output[0]))
        class_scores = outputs[:, 4:]
        max_scores = np.max(class_scores, axis=1)

        detections = outputs[max_scores >= conf_thres]
        if not detections.any():
            return cv2.cvtColor(input_image, cv2.COLOR_BGR2RGB)

        scores = max_scores[max_scores >= conf_thres]
        class_ids = np.argmax(detections[:, 4:], axis=1)
        
        boxes_raw = detections[:, :4]
        x_factor = self.img_width / self.input_width
        y_factor = self.img_height / self.input_height

        x = (boxes_raw[:, 0] - boxes_raw[:, 2] / 2) * x_factor
        y = (boxes_raw[:, 1] - boxes_raw[:, 3] / 2) * y_factor
        w = boxes_raw[:, 2] * x_factor
        h = boxes_raw[:, 3] * y_factor
        
        boxes = np.column_stack((x, y, w, h)).astype(int).tolist()

        indices = cv2.dnn.NMSBoxes(boxes, scores, conf_thres, iou_thres)
        if indices is not None:
            for i in indices.flatten():
                self.draw_detections(input_image, boxes[i], scores[i], class_ids[i])
        
        return cv2.cvtColor(input_image, cv2.COLOR_BGR2RGB)

    def detect(self, image: Image.Image, conf_thres: float = 0.25, iou_thres: float = 0.5) -> Image.Image:
        img_data, original_image = self.preprocess(image)
        outputs = self.session.run(None, {self.session.get_inputs()[0].name: img_data})
        output_image = self.postprocess(original_image, outputs, conf_thres, iou_thres)
        return output_image

