# === modules/face_recognition_module.py ===
"""
Face Recognition Module
-----------------------
Part A — encode_known_faces : builds 128-dim VGG-Face embeddings from images
                               in the known_persons/ folder and saves to JSON.
Part B — recognize_faces    : detects faces in a live frame via MTCNN, compares
                               embeddings using cosine similarity, and classifies
                               each face as Known or Unknown.
"""

import os
import json
import logging
import numpy as np
from typing import List, Dict, Any

logger = logging.getLogger(__name__)

# ── Cosine similarity helper ──────────────────────────────────────────────────

def _cosine_similarity(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    """Return cosine similarity ∈ [-1, 1] between two 1-D vectors."""
    a = np.array(vec_a, dtype=np.float32)
    b = np.array(vec_b, dtype=np.float32)
    denom = (np.linalg.norm(a) * np.linalg.norm(b))
    if denom == 0:
        return 0.0
    return float(np.dot(a, b) / denom)


# ─────────────────────────────────────────────────────────────────────────────
# PART A — Encoding
# ─────────────────────────────────────────────────────────────────────────────

def encode_known_faces(
    folder: str = "known_persons/",
    encodings_path: str = "encodings.json",
) -> Dict[str, List[float]]:
    """
    Scan *folder* for JPEG/PNG images, generate a VGG-Face embedding per image,
    and persist the results to *encodings_path* as JSON.

    Each image filename (without extension) is used as the person's name,
    e.g.  known_persons/john_doe.jpg  →  name = "john_doe".

    Parameters
    ----------
    folder : str
        Directory containing face images (one face per image, ideally).
    encodings_path : str
        Output JSON file path.

    Returns
    -------
    dict
        {name: embedding_list}  (also written to disk)
    """
    try:
        from deepface import DeepFace
    except ImportError:
        logger.error("[FaceRecognition] deepface is not installed. Run: pip install deepface")
        return {}

    encodings: Dict[str, List[float]] = {}
    supported_ext = {".jpg", ".jpeg", ".png", ".bmp"}

    if not os.path.isdir(folder):
        logger.warning(f"[FaceRecognition] known_persons folder not found: {folder}")
        return encodings

    image_files = [
        f for f in os.listdir(folder)
        if os.path.splitext(f)[1].lower() in supported_ext
    ]

    if not image_files:
        logger.warning(f"[FaceRecognition] No images found in {folder}")
        return encodings

    logger.info(f"[FaceRecognition] Encoding {len(image_files)} image(s) from {folder} …")

    for img_file in image_files:
        img_path = os.path.join(folder, img_file)
        name     = os.path.splitext(img_file)[0]  # filename → name

        try:
            # represent() returns a list of dicts; take the first face
            rep = DeepFace.represent(
                img_path=img_path,
                model_name="VGG-Face",
                enforce_detection=False,   # don't crash on unclear faces
            )
            if rep:
                embeddings_list = rep[0]["embedding"]
                encodings[name] = embeddings_list
                logger.info(f"  ✓ Encoded: {name}  (dim={len(embeddings_list)})")
        except Exception as exc:
            logger.warning(f"  ✗ Could not encode {img_file}: {exc}")

    # Persist to JSON
    try:
        with open(encodings_path, "w") as fp:
            json.dump(encodings, fp)
        logger.info(f"[FaceRecognition] Saved {len(encodings)} encoding(s) → {encodings_path}")
    except OSError as exc:
        logger.error(f"[FaceRecognition] Cannot write encodings file: {exc}")

    return encodings


def load_encodings(encodings_path: str = "encodings.json") -> Dict[str, List[float]]:
    """Load pre-computed encodings from JSON file."""
    if not os.path.isfile(encodings_path):
        logger.warning(f"[FaceRecognition] Encodings file not found: {encodings_path}")
        return {}
    try:
        with open(encodings_path, "r") as fp:
            data = json.load(fp)
        logger.info(f"[FaceRecognition] Loaded {len(data)} encoding(s) from {encodings_path}")
        return data
    except Exception as exc:
        logger.error(f"[FaceRecognition] Cannot load encodings: {exc}")
        return {}


# ─────────────────────────────────────────────────────────────────────────────
# PART B — Live Recognition
# ─────────────────────────────────────────────────────────────────────────────

class FaceRecognizer:
    """
    Detects and identifies faces in live video frames.
    """

    def __init__(
        self,
        encodings_db: Dict[str, List[float]],
        similarity_threshold: float = 0.80,
    ):
        """
        Parameters
        ----------
        encodings_db : dict
            {name: embedding_list} as loaded from encodings.json.
        similarity_threshold : float
            Cosine similarity ≥ threshold → face is considered Known.
        """
        self.encodings_db         = encodings_db
        self.similarity_threshold = similarity_threshold
        self._detector            = None   # lazy-load MTCNN
        self._deepface_ready      = False

        # Try loading MTCNN once
        try:
            from mtcnn import MTCNN
            self._detector     = MTCNN()
            self._deepface_ready = True
            logger.info("[FaceRecognition] MTCNN detector initialised.")
        except Exception as exc:
            logger.warning(f"[FaceRecognition] MTCNN not available: {exc}. Falling back to no detection.")

    # ─────────────────────────────────────────────────────────────────────────
    def recognize_faces(
        self, frame: np.ndarray
    ) -> List[Dict[str, Any]]:
        """
        Detect all faces in *frame*, generate VGG-Face embeddings, and match
        against the known encodings database.

        Parameters
        ----------
        frame : np.ndarray
            BGR frame from OpenCV.

        Returns
        -------
        list of dict
            Each dict: {name, status, similarity_score, bbox:[x,y,w,h]}
        """
        results: List[Dict[str, Any]] = []

        if not self._deepface_ready or self._detector is None:
            return results   # gracefully skip if dependencies unavailable

        try:
            from deepface import DeepFace
            import cv2

            # MTCNN expects RGB
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            faces = self._detector.detect_faces(rgb)
        except Exception as exc:
            logger.debug(f"[FaceRecognition] Face detection error: {exc}")
            return results

        for face_info in faces:
            conf = face_info.get("confidence", 0)
            if conf < 0.90:
                continue   # skip low-confidence face detections

            bx, by, bw, bh = face_info["box"]
            # Clamp coordinates to frame bounds
            bx, by = max(0, bx), max(0, by)
            bw = min(bw, frame.shape[1] - bx)
            bh = min(bh, frame.shape[0] - by)

            if bw <= 0 or bh <= 0:
                continue

            face_crop = frame[by: by + bh, bx: bx + bw]

            # Generate embedding for this crop
            try:
                rep = DeepFace.represent(
                    img_path     = face_crop,
                    model_name   = "VGG-Face",
                    enforce_detection = False,
                )
                if not rep:
                    continue
                query_embedding = np.array(rep[0]["embedding"], dtype=np.float32)
            except Exception as exc:
                logger.debug(f"[FaceRecognition] Embedding error: {exc}")
                continue

            # Compare against every known encoding
            best_name  = "Unknown"
            best_score = 0.0

            for name, stored_emb in self.encodings_db.items():
                sim = _cosine_similarity(query_embedding, stored_emb)
                if sim > best_score:
                    best_score = sim
                    best_name  = name

            if best_score >= self.similarity_threshold:
                status = "Known"
                name   = best_name
            else:
                status = "Unknown"
                name   = "Unknown"

            results.append({
                "name":             name,
                "status":           status,
                "similarity_score": round(best_score, 4),
                "bbox":             [bx, by, bw, bh],
            })

        return results

    # ─────────────────────────────────────────────────────────────────────────
    def draw_face_boxes(self, frame: np.ndarray, face_results: List[Dict]) -> np.ndarray:
        """
        Overlay face recognition results directly on *frame*.

        GREEN  label → Known person
        YELLOW label → Unknown person
        """
        import cv2

        for fr in face_results:
            bx, by, bw, bh = fr["bbox"]
            status = fr["status"]
            name   = fr["name"]
            score  = fr["similarity_score"]
            color  = (0, 255, 0) if status == "Known" else (0, 255, 255)

            cv2.rectangle(frame, (bx, by), (bx + bw, by + bh), color, 2)
            label = f"{name} ({score:.2f})"
            cv2.putText(
                frame, label,
                (bx, by - 8),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                color,
                1,
                cv2.LINE_AA,
            )

        return frame
