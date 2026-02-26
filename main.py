from flask import Flask, request, jsonify
from flask_cors import CORS
from face_service import FaceService
import os
from dotenv import load_dotenv

load_dotenv()

app = Flask(__name__)
CORS(app)

face_service = FaceService()

# ==========================================
# HEALTH CHECK
# ==========================================
@app.route('/health', methods=['GET'])
def health():
    return jsonify({
        "status": "ok",
        "known_faces": len(face_service.known_faces),
        "supabase_connected": bool(face_service.supabase_url)
    })

# ==========================================
# REGISTER — Local + Cloud
# ==========================================
@app.route('/register', methods=['POST'])
def register():
    data = request.json
    user_id = data.get('user_id')
    image = data.get('image')

    if not user_id or not image:
        return jsonify({"success": False, "message": "user_id and image required"}), 400

    result = face_service.register_face(user_id, image)
    return jsonify(result)

# ==========================================
# REGISTER FROM CLOUD — Mobile ne register kiya
# PC embedding banaye
# ==========================================
@app.route('/register-from-cloud', methods=['POST'])
def register_from_cloud():
    data = request.json
    user_id = data.get('user_id')
    image = data.get('image')

    if not user_id or not image:
        return jsonify({"success": False, "message": "user_id and image required"}), 400

    result = face_service.register_face(user_id, image)
    return jsonify(result)

# ==========================================
# RECOGNIZE — Face scan karo
# ==========================================
@app.route('/recognize', methods=['POST'])
def recognize():
    data = request.json
    image = data.get('image')

    if not image:
        return jsonify({"success": False, "message": "image required"}), 400

    result = face_service.recognize_face(image)
    return jsonify(result)

# ==========================================
# DELETE — Face remove karo
# ==========================================
@app.route('/delete/<user_id>', methods=['DELETE'])
def delete_face(user_id):
    if str(user_id) in face_service.known_faces:
        del face_service.known_faces[str(user_id)]
        face_service.save_embeddings()

        # Cloud se bhi delete karo
        if face_service.supabase_url:
            face_service.delete_cloud_embedding(user_id)

        return jsonify({"success": True, "message": f"Face deleted for {user_id}"})
    return jsonify({"success": False, "message": "User not found"}), 404

# ==========================================
# SYNC EMBEDDINGS — Supabase se load karo
# ==========================================
@app.route('/sync-embeddings', methods=['POST'])
def sync_embeddings():
    if not face_service.supabase_url:
        return jsonify({"success": False, "message": "Supabase not configured"}), 400

    face_service.load_cloud_embeddings()
    return jsonify({
        "success": True,
        "message": "Embeddings synced from cloud",
        "count": len(face_service.known_faces)
    })

# ==========================================
# LIST FACES — Registered faces dekho
# ==========================================
@app.route('/faces', methods=['GET'])
def list_faces():
    return jsonify({
        "success": True,
        "count": len(face_service.known_faces),
        "user_ids": list(face_service.known_faces.keys())
    })

# ==========================================
# RELOAD — Local embeddings reload karo
# ==========================================
@app.route('/reload', methods=['POST'])
def reload_embeddings():
    face_service.load_embeddings()
    return jsonify({
        "success": True,
        "message": "Local embeddings reloaded",
        "count": len(face_service.known_faces)
    })

if __name__ == '__main__':
    print("=" * 50)
    print("Face Recognition Service Starting...")
    print(f"Known faces: {len(face_service.known_faces)}")
    print(f"Supabase: {'Connected' if face_service.supabase_url else 'Not configured'}")
    print("=" * 50)
    app.run(host='0.0.0.0', port=5001, debug=False)