import numpy as np
import cv2
import insightface
import os


class FaceEncoder:
    def __init__(self):
        providers_raw = os.getenv("FACEAPP_PROVIDERS", "CPUExecutionProvider")
        providers = [p.strip() for p in providers_raw.split(",") if p.strip()]
        model_name = os.getenv("FACEAPP_MODEL_NAME", "buffalo_l").strip() or "buffalo_l"

        # Restrict to the modules used by this app (detection + recognition)
        # to reduce model load and per-frame inference overhead.
        modules_raw = os.getenv("FACEAPP_ALLOWED_MODULES", "detection,recognition")
        allowed_modules = [m.strip() for m in modules_raw.split(",") if m.strip()]

        det_size_raw = os.getenv("FACEAPP_DET_SIZE", "512")
        try:
            det_size = max(320, int(det_size_raw))
        except ValueError:
            det_size = 512

        self.app = insightface.app.FaceAnalysis(
            name=model_name,
            providers=providers,
            allowed_modules=allowed_modules,
        )
        # Choose CPU context when providers indicate CPU to avoid trying to
        # initialize a GPU context on machines without CUDA drivers.
        ctx_id = 0
        if any("cpu" in p.lower() for p in providers):
            ctx_id = -1
        self.app.prepare(ctx_id=ctx_id, det_size=(det_size, det_size))

    def l2_normalize(self, x):
        return x / np.sqrt(np.sum(np.square(x)))

    def encode_image(self, file_bytes):
        npimg = np.frombuffer(file_bytes, np.uint8)
        img = cv2.imdecode(npimg, cv2.IMREAD_COLOR)

        if img is None:
            print("⚠️ Could not read image bytes")
            return None

        faces = self.app.get(img)
        if len(faces) == 0:
            print("⚠️ No face detected in uploaded image")
            return None

        return self.l2_normalize(faces[0].embedding)
