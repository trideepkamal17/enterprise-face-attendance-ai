import os, base64, cv2, numpy as np
from fastapi import FastAPI
from pydantic import BaseModel
from insightface.app import FaceAnalysis

app = FastAPI()
FAST_MODE = os.getenv('FAST_MODE', '1') == '1'
MODEL_NAME = 'buffalo_s' if FAST_MODE else 'buffalo_l'
DET_SIZE = (320, 320) if FAST_MODE else (640, 640)
face_app = FaceAnalysis(name=MODEL_NAME, providers=['CPUExecutionProvider'])
face_app.prepare(ctx_id=-1, det_size=DET_SIZE)

class ImageRequest(BaseModel):
    image_base64: str
class FramesRequest(BaseModel):
    frames_base64: list[str]

def b64_to_img(data: str):
    if not data: return None
    if ',' in data: data = data.split(',', 1)[1]
    try:
        raw = base64.b64decode(data)
        arr = np.frombuffer(raw, np.uint8)
        return cv2.imdecode(arr, cv2.IMREAD_COLOR)
    except Exception:
        return None

def face_payload(face, idx):
    bbox = face.bbox.astype(int).tolist()
    return {
        'face_index': idx,
        'embedding': face.embedding.astype(float).tolist(),
        'bbox': {'x1': int(bbox[0]), 'y1': int(bbox[1]), 'x2': int(bbox[2]), 'y2': int(bbox[3])}
    }

@app.get('/')
def root():
    return {'success': True, 'message': 'Enterprise InsightFace AI Service Running', 'model': MODEL_NAME, 'det_size': DET_SIZE}

@app.post('/extract-embedding')
def extract_embedding(req: ImageRequest):
    img = b64_to_img(req.image_base64)
    if img is None: return {'success': False, 'message': 'Invalid image'}
    faces = face_app.get(img)
    if len(faces) == 0: return {'success': False, 'message': 'No face detected'}
    if len(faces) > 1: return {'success': False, 'message': 'Multiple faces detected. Keep one face for registration/self punch.'}
    return {'success': True, 'face_count': 1, 'embedding': faces[0].embedding.astype(float).tolist(), 'bbox': face_payload(faces[0],1)['bbox']}

@app.post('/extract-multiple-embeddings')
def extract_multiple(req: ImageRequest):
    img = b64_to_img(req.image_base64)
    if img is None: return {'success': False, 'message': 'Invalid image', 'face_count': 0, 'faces': []}
    faces = face_app.get(img)
    if len(faces) == 0: return {'success': False, 'message': 'No face detected', 'face_count': 0, 'faces': []}
    # Sort left-to-right for stable face_index
    faces = sorted(faces, key=lambda f: f.bbox[0])
    return {'success': True, 'message': f'{len(faces)} face detected', 'face_count': len(faces), 'faces': [face_payload(f, i+1) for i, f in enumerate(faces)]}

@app.post('/liveness-check')
def liveness_check(req: FramesRequest):
    imgs = [b64_to_img(x) for x in req.frames_base64[-4:]]
    imgs = [x for x in imgs if x is not None]
    if len(imgs) < 2:
        return {'success': True, 'liveness_pass': False, 'movement_score': 0, 'message': 'Need at least two frames'}
    grays = []
    for img in imgs:
        gray = cv2.cvtColor(cv2.resize(img, (160, 120)), cv2.COLOR_BGR2GRAY)
        grays.append(gray)
    diffs = []
    for a,b in zip(grays, grays[1:]):
        diffs.append(float(np.mean(cv2.absdiff(a,b))) / 255.0)
    score = max(diffs) if diffs else 0
    min_move = float(os.getenv('LIVENESS_MIN_MOVEMENT', '0.030'))
    return {'success': True, 'liveness_pass': score >= min_move, 'movement_score': score, 'min_required': min_move, 'message': 'Live movement detected' if score >= min_move else 'Static/photo blocked'}
