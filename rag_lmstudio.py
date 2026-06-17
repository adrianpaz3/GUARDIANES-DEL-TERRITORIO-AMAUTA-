import uuid
import os
import json
import requests
import numpy as np
from pathlib import Path
from sentence_transformers import SentenceTransformer
import chromadb
from chromadb.utils import embedding_functions



BASE_DIR = Path(__file__).parent.resolve()

JSON_PATH        = BASE_DIR / "documentos_ia_rag.json"
CHROMA_DIR       = str(BASE_DIR / "chroma_db")

EMBED_MODEL_NAME = "multi-qa-mpnet-base-dot-v1"
LMSTUDIO_URL     = "http://127.0.0.1:1234/v1/chat/completions"
LM_MODEL_NAME    = "mistral-7b-instruct-v0.2"
COLLECTION_NAME  = "yanacona_collection"

TOP_K            = 3      # 3 chunks es suficiente para Mistral
SIM_THRESHOLD    = 0.20   # umbral bajo
MAX_TOKENS       = 350    # suficiente para respuestas completas
TEMPERATURE      = 0.1
BATCH_SIZE       = 64
TIMEOUT_SECONDS  = 180

# =====================================================================

print("=" * 55)
print("  ✦  RAG Yanacona — iniciando")
print(f"  📁 Carpeta base : {BASE_DIR}")
print(f"  📄 JSON         : {JSON_PATH}")
print(f"  💾 ChromaDB     : {CHROMA_DIR}")
print("=" * 55)

if not JSON_PATH.exists():
    print(f"\n⚠️  ADVERTENCIA: No se encontró el archivo JSON en:")
    print(f"   {JSON_PATH}")
    print(f"   Asegúrate de que 'documentos_ia_rag.json' esté en la misma carpeta.")
else:
    print(f"✅ JSON encontrado: {JSON_PATH.name}")

# ------------------------------------------------------------------
# 1. Carga del modelo de embeddings
# ------------------------------------------------------------------
print("\n⏳ Cargando modelo de embeddings... (solo la primera vez tarda)")
try:
    embed_model = SentenceTransformer(EMBED_MODEL_NAME)
    print("✅ Modelo de embeddings cargado.")
except Exception as e:
    raise RuntimeError(f"No se pudo cargar el modelo de embeddings: {e}")

# ------------------------------------------------------------------
# 2. Inicializa ChromaDB persistente
# ------------------------------------------------------------------
Path(CHROMA_DIR).mkdir(parents=True, exist_ok=True)

try:
    chroma_client = chromadb.PersistentClient(path=CHROMA_DIR)
    embedding_function = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name=EMBED_MODEL_NAME
    )
    print("✅ ChromaDB inicializado.")
except Exception as e:
    raise RuntimeError(f"No se pudo inicializar ChromaDB: {e}")

try:
    collection = chroma_client.get_collection(
        name=COLLECTION_NAME,
        embedding_function=embedding_function
    )
    print(f"✅ Colección existente: '{COLLECTION_NAME}' ({collection.count()} chunks)")
except Exception:
    collection = chroma_client.create_collection(
        name=COLLECTION_NAME,
        embedding_function=embedding_function,
        metadata={"hnsw:space": "cosine"}
    )
    print(f"✅ Colección nueva creada: '{COLLECTION_NAME}'")


# =====================================================================
#  INDEXACIÓN
# =====================================================================
def build_index_from_json(json_path=None, force_reindex: bool = False):
    global collection

    if json_path is None:
        json_path = JSON_PATH
    json_file = Path(json_path)

    if collection.count() > 0 and not force_reindex:
        print(f"ℹ️  Colección ya tiene {collection.count()} chunks. Saltando indexación.")
        return

    if not json_file.exists():
        raise FileNotFoundError(
            f"\n❌ No se encontró el archivo JSON:\n"
            f"   {json_file}\n\n"
            f"   Solución: Asegúrate de que 'documentos_ia_rag.json' esté en:\n"
            f"   {BASE_DIR}"
        )

    print(f"\n📂 Leyendo: {json_file.name}")
    try:
        with open(json_file, "r", encoding="utf-8") as f:
            data = json.load(f)
    except json.JSONDecodeError as e:
        raise ValueError(f"El archivo JSON tiene errores de formato: {e}")

    chunks_data = data.get("chunks", [])
    if not chunks_data:
        raise ValueError(
            "El JSON no contiene el campo 'chunks' o está vacío.\n"
            "Verifica que el archivo fue generado correctamente."
        )

    total = len(chunks_data)
    print(f"📊 Chunks encontrados: {total}")

    if collection.count() > 0:
        print("🗑️  Limpiando colección anterior...")
        chroma_client.delete_collection(COLLECTION_NAME)
        collection = chroma_client.create_collection(
            name=COLLECTION_NAME,
            embedding_function=embedding_function,
            metadata={"hnsw:space": "cosine"}
        )

    texts, ids, metadatas = [], [], []
    for i, c in enumerate(chunks_data):
        texto = c.get("text", "").strip()
        if not texto:
            continue

        texts.append(texto)
        chunk_id = c.get("id", f"chunk_{i}_{uuid.uuid4().hex[:8]}")
        ids.append(str(chunk_id))
        metadatas.append({
            "source":      str(c.get("source", "")),
            "section":     str(c.get("section", "")),
            "topic":       str(c.get("topic", "")),
            "chunk_index": int(c.get("chunk_index", i)),
            "word_count":  int(c.get("word_count", len(texto.split()))),
            "language":    str(c.get("language", "es")),
        })

    if not texts:
        raise ValueError("Todos los chunks estaban vacíos. Verifica el JSON.")

    print(f"🔢 Calculando embeddings ({len(texts)} chunks en lotes de {BATCH_SIZE})...")
    try:
        all_embeddings = embed_model.encode(
            texts,
            batch_size=BATCH_SIZE,
            show_progress_bar=True,
            convert_to_numpy=True,
            normalize_embeddings=True
        )
    except Exception as e:
        raise RuntimeError(f"Error calculando embeddings: {e}")

    print("💾 Guardando en ChromaDB...")
    total_lotes = (len(texts) // BATCH_SIZE) + 1
    for i in range(0, len(texts), BATCH_SIZE):
        fin = min(i + BATCH_SIZE, len(texts))
        try:
            collection.add(
                documents=texts[i:fin],
                metadatas=metadatas[i:fin],
                ids=ids[i:fin],
                embeddings=all_embeddings[i:fin].tolist()
            )
            lote_num = (i // BATCH_SIZE) + 1
            print(f"   ✅ Lote {lote_num}/{total_lotes} guardado")
        except Exception as e:
            print(f"   ⚠️  Error en lote {i//BATCH_SIZE + 1}: {e}")
            continue

    print(f"\n✅ Indexación completa. Total: {collection.count()} chunks en ChromaDB.")


# =====================================================================
#  CONSULTA RAG
# =====================================================================
def ask(
    query: str,
    top_k: int = TOP_K,
    sim_threshold: float = SIM_THRESHOLD,
    lm_url: str = LMSTUDIO_URL,
    lm_model: str = LM_MODEL_NAME
) -> str:
    if not query or not query.strip():
        return "⚠️ La pregunta está vacía."

    if collection.count() == 0:
        return (
            "⚠️ La base de conocimiento está vacía. "
            "Asegúrate de que el JSON esté indexado correctamente."
        )

    try:
        q_emb = embed_model.encode(
            [query.strip()],
            convert_to_numpy=True,
            normalize_embeddings=True
        )
    except Exception as e:
        return f"⚠️ Error al procesar la pregunta: {e}"

    try:
        results = collection.query(
            query_embeddings=q_emb.tolist(),
            n_results=min(top_k, collection.count()),
            include=["documents", "metadatas", "distances"]
        )
    except Exception as e:
        return f"⚠️ Error al buscar en la base de conocimiento: {e}"

    docs      = results.get("documents", [[]])[0]
    distances = results.get("distances",  [[]])[0]
    metadatas = results.get("metadatas",  [[]])[0]

    if not docs:
        return "No encontré información relacionada con tu pregunta."

    similarities = [1.0 - (d / 2.0) for d in distances]

    if max(similarities) < sim_threshold:
        return (
            "Lo siento, no tengo información suficiente en mi base de conocimiento "
            "para responder esa pregunta con certeza."
        )

    ranked = sorted(
        zip(docs, similarities, metadatas),
        key=lambda x: x[1],
        reverse=True
    )

    context_parts = []
    for doc, sim, meta in ranked[:top_k]:
        section = meta.get("section", "")
        header  = f"[Sección: {section}]" if section else ""
        context_parts.append(f"{header}\n{doc}".strip())

    context = "\n\n---\n\n".join(context_parts)

    # Limitar contexto a 600 palabras — Mistral 7B se confunde con mas
    palabras_ctx = context.split()
    if len(palabras_ctx) > 600:
        context = " ".join(palabras_ctx[:600]) + "..."

    # Mistral en LM Studio rechaza 'system' — usamos formato [INST] en un solo mensaje 'user'
    prompt = (
        f"[INST] Eres AMAUTA, asistente Yanacona de Rioblanco. "
        f"Responde en espanol usando SOLO este CONTEXTO. "
        f"Si hay recetas incluye todos los pasos. Si hay listas incluye todos los items.\n\n"
        f"CONTEXTO:\n{context}\n\n"
        f"PREGUNTA: {query.strip()} [/INST]"
    )

    payload = {
        "model": lm_model,
        "messages": [
            {"role": "user", "content": prompt}
        ],
        "max_tokens":  MAX_TOKENS,
        "temperature": TEMPERATURE,
        "stream":      False
    }

    try:
        resp = requests.post(
            lm_url,
            json=payload,
            timeout=TIMEOUT_SECONDS
        )
        resp.raise_for_status()
        data   = resp.json()
        answer = data["choices"][0]["message"]["content"].strip()
        return answer if answer else "No obtuve una respuesta del modelo."

    except requests.exceptions.ConnectionError:
        return (
            "⚠️ No se pudo conectar a LM Studio. "
            "Verifica que esté abierto y el servidor esté activo en el puerto 1234."
        )
    except requests.exceptions.Timeout:
        return (
            "⚠️ El modelo tardó demasiado. "
            "Intenta una pregunta más corta o sube MAX_TOKENS en la configuración."
        )
    except requests.exceptions.HTTPError as e:
        return f"⚠️ Error HTTP de LM Studio: {e}"
    except (KeyError, IndexError):
        return "⚠️ La respuesta de LM Studio tiene un formato inesperado."
    except Exception as e:
        return f"⚠️ Error inesperado: {e}"


# =====================================================================
#  MODO INTERACTIVO — solo disponible al correr directamente
# =====================================================================
def chat_loop():
    print("\n" + "="*55)
    print("  Asistente Yanacona — RAG + LM Studio")
    print("  Escribe 'salir' para terminar")
    print("="*55 + "\n")

    while True:
        try:
            query = input("❓ Tu pregunta: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\n👋 Hasta luego.")
            break

        if not query:
            continue
        if query.lower() in ("salir", "exit", "quit"):
            print("👋 Hasta luego.")
            break

        print("⏳ Buscando respuesta...")
        answer = ask(query)
        print(f"\n🤖 Respuesta:\n{answer}\n")
        print("-" * 50)


# =====================================================================
#  MENSAJE AL IMPORTAR COMO MÓDULO
# =====================================================================
# Este bloque solo se ejecuta cuando el archivo se importa (no al correrlo directamente).
# Sirve para que server.py sepa que el RAG quedó listo.
if __name__ != "__main__":
    print("\n✅ rag_lmstudio.py importado correctamente como módulo.")
    print(f"   Chunks en memoria: {collection.count()}")
    print("   Listo para recibir consultas desde server.py\n")


# =====================================================================
#  CLI — solo se activa al correr: python rag_lmstudio.py
# =====================================================================
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="RAG local — Pueblo Yanacona")
    parser.add_argument("--index",     action="store_true", help="Indexar el JSON")
    parser.add_argument("--reindex",   action="store_true", help="Forzar re-indexación")
    parser.add_argument("--ask",       default=None,        help="Pregunta directa")
    parser.add_argument("--chat",      action="store_true", help="Modo chat interactivo")
    parser.add_argument("--json_path", default=str(JSON_PATH), help="Ruta al JSON")
    parser.add_argument("--lm_url",    default=LMSTUDIO_URL,   help="URL de LM Studio")
    parser.add_argument("--lm_model",  default=LM_MODEL_NAME,  help="Nombre del modelo")
    args = parser.parse_args()

    # Indexar si se pide o si la colección está vacía
    if args.index or args.reindex or collection.count() == 0:
        build_index_from_json(args.json_path, force_reindex=args.reindex)

    if args.ask:
        print(f"\n❓ Pregunta: {args.ask}")
        print("⏳ Buscando...")
        print(f"\n🤖 Respuesta:\n{ask(args.ask, lm_url=args.lm_url, lm_model=args.lm_model)}")
    elif args.chat:
        # ← CAMBIO CLAVE: el chat solo abre si explícitamente pasas --chat
        chat_loop()
    else:
        # Sin flags especiales: solo confirmar que el RAG está listo
        print("\n" + "="*55)
        print("  ✅ RAG listo.")
        print(f"  Chunks indexados: {collection.count()}")
        print("  Para chatear en terminal: python rag_lmstudio.py --chat")
        print("  Para el servidor web:     python server.py")
        print("="*55)