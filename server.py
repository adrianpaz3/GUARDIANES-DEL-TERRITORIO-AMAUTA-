

from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

app = Flask(__name__, static_folder=".")
CORS(app)

# ── Cargar el RAG al iniciar ────────────────────────────────────────
try:
    from rag_lmstudio import ask, collection, build_index_from_json, JSON_PATH
    RAG_AVAILABLE = True
    RAG_ERROR = None
except Exception as e:
    RAG_AVAILABLE = False
    RAG_ERROR = str(e)
    print(f"⚠️  No se pudo cargar el RAG: {e}")

# ── Indexar automáticamente si la colección está vacía ─────────────
if RAG_AVAILABLE:
    try:
        if collection.count() == 0:
            print("\n📂 Colección vacía — indexando documentos automáticamente...")
            build_index_from_json(JSON_PATH)
        else:
            print(f"✅ Colección lista: {collection.count()} chunks ya indexados.")
    except Exception as e:
        print(f"⚠️  Error durante la indexación automática: {e}")
        RAG_AVAILABLE = False
        RAG_ERROR = str(e)

# ── Ruta principal ──────────────────────────────────────────────────
@app.route("/")
def index():
    return send_from_directory(".", "index.html")

# ── Estado del sistema ──────────────────────────────────────────────
@app.route("/status")
def status():
    if not RAG_AVAILABLE:
        return jsonify({"ok": False, "error": RAG_ERROR, "chunks": 0})
    try:
        count = collection.count()
        return jsonify({"ok": True, "chunks": count})
    except Exception as e:
        return jsonify({"ok": False, "error": str(e), "chunks": 0})

# ── Endpoint principal de chat ──────────────────────────────────────
@app.route("/chat", methods=["POST"])
def chat():
    data = request.get_json()
    if not data or "message" not in data:
        return jsonify({"error": "Falta el campo 'message'"}), 400

    query = data["message"].strip()
    if not query:
        return jsonify({"error": "Mensaje vacío"}), 400

    if not RAG_AVAILABLE:
        return jsonify({"error": f"RAG no disponible: {RAG_ERROR}"}), 500

    try:
        respuesta = ask(query)
        return jsonify({"respuesta": respuesta})

    except Exception as e:
        return jsonify({"error": str(e)}), 500

# ── Iniciar servidor ────────────────────────────────────────────────
if __name__ == "__main__":
    print("\n" + "="*52)
    print("  ✦  AMAUTA — Asistente De Rioblanco Sotara")
    print("  Servidor web iniciando en http://localhost:5000")
    print("="*52)

    if RAG_AVAILABLE:
        try:
            count = collection.count()
            print(f"  ✅ RAG cargado — {count} chunks indexados")
        except:
            print("  ⚠️  RAG disponible pero sin datos aún")
    else:
        print(f"  ❌ Error RAG: {RAG_ERROR}")

    print("="*52 + "\n")
    app.run(host="localhost", port=5000, debug=False)