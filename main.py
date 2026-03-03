import cv2
import numpy as np
import os
import uuid
from contextlib import contextmanager
 
import psycopg2
from psycopg2 import pool
from psycopg2.extras import register_uuid
from pgvector.psycopg2 import register_vector
 
from fastapi import FastAPI, File, UploadFile, HTTPException, Form
from insightface.app import FaceAnalysis
from dotenv import load_dotenv
 
load_dotenv()
app = FastAPI()
 
# --- CONNECTION POOL ---
DATABASE_URL = os.getenv("DATABASE_URL")
 
connection_pool = psycopg2.pool.ThreadedConnectionPool(
    minconn=1,
    maxconn=10,
    dsn=DATABASE_URL
)
 
@contextmanager
def get_conn():
    conn = connection_pool.getconn()
    try:
        conn.autocommit = True   # ✅ FIRST before anything else
        register_uuid(conn)
        register_vector(conn)
        yield conn
    finally:
        connection_pool.putconn(conn)
 
# --- DB INIT ---
with get_conn() as conn:
    with conn.cursor() as cur:
        cur.execute("CREATE EXTENSION IF NOT EXISTS vector;")
        cur.execute("""
            CREATE TABLE IF NOT EXISTS face_users (
                id        UUID PRIMARY KEY,
                name      TEXT NOT NULL,
                embedding vector(512) NOT NULL
            )
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS face_users_embedding_idx
            ON face_users
            USING ivfflat (embedding vector_cosine_ops)
            WITH (lists = 100)
        """)
 
# --- FACE MODEL ---
face_app = FaceAnalysis(name="buffalo_l", providers=["CPUExecutionProvider"])
face_app.prepare(ctx_id=0, det_size=(640, 640))  # larger det_size too for better detection
 
 
# --- HELPERS ---
def normalize_embedding(embedding: np.ndarray) -> np.ndarray:
    return embedding / np.linalg.norm(embedding)
 
def decode_image(file_bytes: bytes) -> np.ndarray:
    nparr = np.frombuffer(file_bytes, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    return img
 
 
# --- ENDPOINTS ---
 
@app.post("/register")
async def register(name: str = Form(...), file: UploadFile = File(...)):
    """
    Input  : name (form field), file (image with ONE face)
    Output : { uuid, name }
    Same person can register multiple times with different names — all allowed.
    """
    contents = await file.read()
    img = decode_image(contents)
 
    if img is None:
        raise HTTPException(status_code=400, detail="Invalid image file")
 
    faces = face_app.get(img)
 
    if not faces:
        raise HTTPException(status_code=400, detail="No face detected in image")
 
    if len(faces) > 1:
        raise HTTPException(
            status_code=400,
            detail=f"Multiple faces detected ({len(faces)}). Please upload a single-face image."
        )
 
    emb = normalize_embedding(faces[0].embedding)
    user_uuid = uuid.uuid4()
 
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(
                "INSERT INTO face_users (id, name, embedding) VALUES (%s, %s, %s)",
                (user_uuid, name, emb)
            )
 
    return {
        "uuid": str(user_uuid)
    }
 
 
@app.post("/login")
async def login(
    file: UploadFile = File(...),
    threshold: float = Form(70.0)   # 70 instead of 75
):
    """
    Input  : file (image with ONE or MORE faces), threshold (default 75.0)
    Output : {
        total_faces_detected,
        recognized_count,
        unrecognized_count,
        results: [ { face_index, bbox, status, matches: [...] } ]
    }
    """
    contents = await file.read()
    img = decode_image(contents)
 
    if img is None:
        raise HTTPException(status_code=400, detail="Invalid image file")
 
    faces = face_app.get(img)
 
    if not faces:
        raise HTTPException(status_code=400, detail="No faces detected in image")
 
    distance_cutoff = 1.0 - (threshold / 100.0)
    results = []
 
    with get_conn() as conn:
        with conn.cursor() as cur:
 
            for i, face in enumerate(faces):
                emb = normalize_embedding(face.embedding)
                bbox = face.bbox.astype(int).tolist()
 
                cur.execute(
                    """
                    SELECT id, name, embedding <=> %s AS distance
                    FROM face_users
                    WHERE embedding <=> %s <= %s
                    ORDER BY distance ASC
                    """,
                    (emb, emb, distance_cutoff),
                )
                rows = cur.fetchall()
 
                if not rows:
                    cur.execute("SELECT COUNT(*) FROM face_users")
                    count = cur.fetchone()[0]
 
                    results.append({
                        "status": "no_users_in_db" if count == 0 else "unrecognized",
                        "matches": []
                    })
                    continue
 
                matches = [
                    {
                        "uuid": str(row[0]),
                        "name": row[1],
                        "accuracy": round((1.0 - row[2]) * 100, 2)
                    }
                    for row in rows
                ]
 
                results.append({
                    "status": "recognized",
                    "matches": matches
                })
 
    recognized   = [r for r in results if r["status"] == "recognized"]
    unrecognized = [r for r in results if r["status"] == "unrecognized"]
 
    return {
        "total_faces_detected": len(faces),
        "recognized_count":     len(recognized),
        "unrecognized_count":   len(unrecognized),
        "results":              results
    }
 
 
@app.post("/register_multi")
async def register(
    name: str = Form(...),
    files: list[UploadFile] = File(...)  # multiple frames, one registration
):
    """
    Input  : name, files (3-5 frames of same person from different angles)
    Output : { uuid, name, photos_used, photos_skipped }

    Client should capture: front, left, right, up, down
    All frames averaged into ONE embedding in DB.
    """
    embeddings = []
    skipped = 0

    for file in files:
        contents = await file.read()
        img = decode_image(contents)
        if img is None:
            skipped += 1
            continue

        faces = face_app.get(img)

        # Skip frames where face not detected or multiple faces
        if not faces or len(faces) > 1:
            skipped += 1
            continue

        embeddings.append(normalize_embedding(faces[0].embedding))

    if not embeddings:
        raise HTTPException(
            status_code=400,
            detail="No valid face frames found. Ensure each frame has exactly one face."
        )

    if len(embeddings) < 2:
        raise HTTPException(
            status_code=400,
            detail="At least 2 valid frames required for accurate registration."
        )

    # Average → renormalize → store ONE row
    avg_embedding = normalize_embedding(np.mean(embeddings, axis=0))

    user_uuid = uuid.uuid4()
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(
                "INSERT INTO face_users (id, name, embedding) VALUES (%s, %s, %s)",
                (user_uuid, name, avg_embedding)
            )

    return {
        "uuid": str(user_uuid),
        "name": name,
        "photos_used": len(embeddings),
        "photos_skipped": skipped
    }
 
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000, workers=1)