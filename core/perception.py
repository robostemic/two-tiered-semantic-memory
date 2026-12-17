from typing import List, Tuple, Optional
import cv2
import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation
import torch
import open_clip
from ultralytics import YOLOWorld

INDOOR_VOCAB = [
    "chair", "office chair", "armchair", "desk", "dining table",
    "refrigerator", "microwave", "monitor", "keyboard", "bed",
    "sofa", "door", "trash can", "backpack", "box", "shelf"
]

class OpenVocabPerception:
    def __init__(self, device: Optional[str] = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        self.detector = YOLOWorld("yolov8s-worldv2.pt")
        self.detector.set_classes(INDOOR_VOCAB)

        self.clip_model, _, self.clip_preprocess = open_clip.create_model_and_transforms(
            "MobileCLIP-S2", pretrained="datacompdr", device=self.device
        )
        self.clip_model.eval()
        self.tokenizer = open_clip.get_tokenizer("MobileCLIP-S2")

    @torch.no_grad
    def encode_text(self, text: str) -> np.ndarray:
        tokens = self.tokenizer([text]).to(self.device)
        feat = self.clip_model.encode_text(tokens)
        feat = feat / feat.norm(dim=-1, keepdim=True)
        return feat.squeeze(0).cpu().numpy().astype(np.float32)

    @torch.no_grad
    def encode_crop(self, bgr_crop: np.ndarray) -> np.ndarray:
        rgb_pil = Image.fromarray(cv2.cvtColor(bgr_crop, cv2.COLOR_BGR2RGB))
        tensor = self.clip_preprocess(rgb_pil).unsqueeze(0).to(self.device)
        feat = self.clip_model.encode_image(tensor)
        feat = feat / feat.norm(dim=-1, keepdim=True)
        return feat.squeeze(0).cpu().numpy().astype(np.float32)

    def process_rgbd_frame(
            self,
            bgr_img: np.ndarray,
            depth_m: np.ndarray,
            cam_xyz: np.ndarray,
            cam_quat_xyzw: np.ndarray,
            intrinsics: Tuple[float, float, float, float],
            conf_thresh: float = 0.30,
    ) -> List[dict]:
        fx, fy, cx, cy = intrinsics
        rot_cam_to_map = Rotation.from_quat(cam_quat_xyzw).as_matrix()

        results = self.detector.predict(bgr_img, conf=conf_thresh, verbose=False)[0]
        detections = []

        for box in results.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            cls_id = int(box.cls[0].item())
            label = INDOOR_VOCAB[cls_id]
            conf = float(box.conf[0].item())

            pad_x, pad_y = int((x2 - x1) * 0.25), int((y2 - y1) * 0.25)
            depth_roi = depth_m[y1 + pad_y : y2 - pad_y, x1 + pad_x : x2 - pad_x]
            valid_depths = depth_roi[(depth_roi > 0.2) & (depth_roi < 6.0)]
            if valid_depths.size < 10:
                continue

            z_cam = float(np.median(valid_depths))
            u_center, v_center = (x1 + x2) / 2.0, (y1 + y2) / 2.0

            x_cam = (u_center - cx) * z_cam / fx
            y_cam = (v_center - cy) * z_cam / fy
            pt_cam = np.array([x_cam, y_cam, z_cam], dtype=np.float32)
            pt_map = rot_cam_to_map @ pt_cam + cam_xyz

            w_m = max(0.15, (x2 - x1) * z_cam / fx)
            h_m = max(0.15, (y2 - y1) * z_cam / fy)
            bbox_size = np.array([w_m, w_m, h_m], dtype=np.float32)

            crop = bgr_img[max(0, y1):y2, max(0, x1):x2]
            if crop.size == 0:
                continue
            emb = self.encode_crop(crop)

            detections.append({
                "label": label,
                "xyz": pt_map,
                "bbox_size": bbox_size,
                "embedding": emb,
                "confidence": conf,
            })

        return detections
    