import cv2
import numpy as np
from insightface.app import FaceAnalysis
import pickle
import os
import base64
import requests
from io import BytesIO
from PIL import Image
import time

class FaceService:
    def __init__(self):
        print("Loading InsightFace model...")
        os.environ['INSIGHTFACE_HOME'] = 'D:/insightface_models'
        
        self.insight_app = FaceAnalysis(
            name='buffalo_sc',
            providers=['CPUExecutionProvider']
        )
        self.insight_app.prepare(ctx_id=0, det_size=(320, 320))  # Smaller = faster
        print("Model loaded!")
        
        self.known_faces = {}
        self.embeddings_file = "known_faces/embeddings.pkl"
        os.makedirs("known_faces", exist_ok=True)
        self.load_embeddings()
        
        self.supabase_url = os.getenv('SUPABASE_URL', '')
        self.supabase_key = os.getenv('SUPABASE_ANON_KEY', '')
        
        # Cache — har 5 min mein reload
        self.last_cloud_sync = 0
        self.cloud_sync_interval = 300  # 5 minutes
        
        # Startup pe cloud load karo
        if self.supabase_url:
            self.load_cloud_embeddings()
    
    def load_embeddings(self):
        if os.path.exists(self.embeddings_file):
            with open(self.embeddings_file, 'rb') as f:
                self.known_faces = pickle.load(f)
            print(f"Loaded {len(self.known_faces)} local faces")
    
    def save_embeddings(self):
        with open(self.embeddings_file, 'wb') as f:
            pickle.dump(self.known_faces, f)
    
    def decode_image(self, base64_str):
        if ',' in base64_str:
            base64_str = base64_str.split(',')[1]
        img_bytes = base64.b64decode(base64_str)
        img = Image.open(BytesIO(img_bytes))
        img = img.convert('RGB')
        return np.array(img)
    
    def get_embedding(self, img_array):
        bgr = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)
        faces = self.insight_app.get(bgr)
        if not faces:
            return None
        largest = max(faces, key=lambda f: (
            f.bbox[2]-f.bbox[0]) * (f.bbox[3]-f.bbox[1]))
        return largest.embedding
    
    def should_reload_cloud(self):
        """Sirf 5 min baad reload karo"""
        now = time.time()
        if now - self.last_cloud_sync > self.cloud_sync_interval:
            self.last_cloud_sync = now
            return True
        return False
    
    def load_cloud_embeddings(self):
        """Supabase se embeddings load karo — cached"""
        try:
            headers = {
                'apikey': self.supabase_key,
                'Authorization': f'Bearer {self.supabase_key}'
            }
            resp = requests.get(
                f'{self.supabase_url}/rest/v1/face_embeddings?select=*',
                headers=headers,
                timeout=5
            )
            if resp.status_code == 200:
                data = resp.json()
                for item in data:
                    uid = str(item['user_id'])
                    if item.get('embedding'):
                        self.known_faces[uid] = np.array(item['embedding'])
                self.last_cloud_sync = time.time()
                print(f"Cloud embeddings loaded: {len(data)}")
        except Exception as e:
            print(f"Cloud load error: {e}")
    
    def register_face(self, user_id, base64_image):
        try:
            img = self.decode_image(base64_image)
            embedding = self.get_embedding(img)
            
            if embedding is None:
                return {"success": False, "message": "No face detected"}
            
            # Local save
            self.known_faces[str(user_id)] = embedding
            self.save_embeddings()
            
            # Cloud save
            if self.supabase_url:
                self.save_embedding_to_cloud(user_id, embedding.tolist())
            
            return {"success": True, "message": f"Face registered for {user_id}"}
        except Exception as e:
            return {"success": False, "message": str(e)}
    
    def save_embedding_to_cloud(self, user_id, embedding_list):
        try:
            headers = {
                'apikey': self.supabase_key,
                'Authorization': f'Bearer {self.supabase_key}',
                'Content-Type': 'application/json',
                'Prefer': 'resolution=merge-duplicates'
            }
            data = {
                'user_id': str(user_id),
                'embedding': embedding_list
            }
            resp = requests.post(
                f'{self.supabase_url}/rest/v1/face_embeddings',
                json=data,
                headers=headers,
                timeout=5
            )
            print(f"Cloud embedding saved: {resp.status_code}")
        except Exception as e:
            print(f"Cloud save error: {e}")
    
    def delete_cloud_embedding(self, user_id):
        try:
            headers = {
                'apikey': self.supabase_key,
                'Authorization': f'Bearer {self.supabase_key}'
            }
            requests.delete(
                f'{self.supabase_url}/rest/v1/face_embeddings?user_id=eq.{user_id}',
                headers=headers,
                timeout=5
            )
        except Exception as e:
            print(f"Cloud delete error: {e}")
    
    def recognize_face(self, base64_image, threshold=0.5):
        try:
            # Sirf 5 min baad cloud reload
            if self.supabase_url and self.should_reload_cloud():
                self.load_cloud_embeddings()
            
            img = self.decode_image(base64_image)
            embedding = self.get_embedding(img)
            
            if embedding is None:
                return {"success": False, "message": "No face detected"}
            
            if not self.known_faces:
                return {"success": False, "message": "No registered faces"}
            
            best_match_id = None
            best_similarity = -1
            
            for uid, known_emb in self.known_faces.items():
                similarity = np.dot(embedding, known_emb) / (
                    np.linalg.norm(embedding) * np.linalg.norm(known_emb)
                )
                if similarity > best_similarity:
                    best_similarity = similarity
                    best_match_id = uid
            
            if best_similarity >= threshold:
                return {
                    "success": True,
                    "user_id": best_match_id,
                    "confidence": float(best_similarity)
                }
            
            return {
                "success": False,
                "message": "Face not recognized",
                "confidence": float(best_similarity)
            }
        except Exception as e:
            return {"success": False, "message": str(e)}