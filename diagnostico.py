# diagnostico.py
# Corre esto en la misma carpeta que rag_lmstudio.py
# Te dice exactamente en qué paso falla el sistema
# Uso: python diagnostico.py

import requests
import json
from pathlib import Path

LMSTUDIO_URL  = "http://127.0.0.1:1234/v1/chat/completions"
LM_MODEL_NAME = "mistral-7b-instruct-v0.2"
BASE_DIR      = Path(__file__).parent.resolve()
JSON_PATH     = BASE_DIR / "documentos_ia_rag.json"

SEP = "=" * 55

def titulo(texto):
    print(f"\n{SEP}")
    print(f"  {texto}")
    print(SEP)

def ok(texto):   print(f"  ✅ {texto}")
def mal(texto):  print(f"  ❌ {texto}")
def info(texto): print(f"  ℹ️  {texto}")

# ─────────────────────────────────────────────────────────
# TEST 1: LM Studio responde con prompt MÍNIMO
# ─────────────────────────────────────────────────────────
titulo("TEST 1 — LM Studio: prompt minimo sin contexto RAG")
try:
    payload = {
        "model": LM_MODEL_NAME,
        "messages": [
            {"role": "user", "content": "Di solo: hola"}
        ],
        "max_tokens": 20,
        "temperature": 0.1,
        "stream": False
    }
    r = requests.post(LMSTUDIO_URL, json=payload, timeout=60)
    r.raise_for_status()
    respuesta = r.json()["choices"][0]["message"]["content"].strip()
    ok(f"LM Studio responde: '{respuesta}'")
    TEST1 = True
except Exception as e:
    mal(f"LM Studio fallo: {e}")
    TEST1 = False

# ─────────────────────────────────────────────────────────
# TEST 2: LM Studio con system + user separados
# ─────────────────────────────────────────────────────────
titulo("TEST 2 — LM Studio: system + user separados")
if TEST1:
    try:
        payload = {
            "model": LM_MODEL_NAME,
            "messages": [
                {"role": "system", "content": "Responde muy corto."},
                {"role": "user",   "content": "Di solo: funciona"}
            ],
            "max_tokens": 20,
            "temperature": 0.1,
            "stream": False
        }
        r = requests.post(LMSTUDIO_URL, json=payload, timeout=60)
        r.raise_for_status()
        respuesta = r.json()["choices"][0]["message"]["content"].strip()
        ok(f"System+User funciona: '{respuesta}'")
        TEST2 = True
    except Exception as e:
        mal(f"System+User fallo: {e}")
        info("Mistral no acepta mensajes 'system' — usaremos solo 'user'")
        TEST2 = False
else:
    mal("Saltado — TEST 1 fallo")
    TEST2 = False

# ─────────────────────────────────────────────────────────
# TEST 3: LM Studio con contexto real del JSON
# ─────────────────────────────────────────────────────────
titulo("TEST 3 — LM Studio: pregunta con contexto del JSON")
if TEST1:
    # Leer un chunk real del JSON
    contexto_real = ""
    try:
        with open(JSON_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
        chunks = data.get("chunks", [])
        # Buscar chunk de pringapata
        for c in chunks:
            if "pringapata" in c.get("text","").lower() or "PRINGAPATA" in c.get("text",""):
                contexto_real = c["text"][:600]
                ok(f"Chunk de pringapata encontrado ({len(c['text'].split())} palabras)")
                break
        if not contexto_real:
            # Usar el primer chunk
            contexto_real = chunks[0]["text"][:400] if chunks else "sin datos"
            info("No encontre chunk de pringapata, usando chunk 0")
    except Exception as e:
        mal(f"No se pudo leer el JSON: {e}")
        contexto_real = "El resguardo de Rioblanco tiene platos tipicos como pringapata de cuy."

    # Prompt como lo hace el RAG actual
    prompt_completo = f"CONTEXTO:\n{contexto_real}\n\nPREGUNTA: como se prepara la pringapata\nRESPUESTA:"

    try:
        # Probar CON system
        if TEST2:
            payload = {
                "model": LM_MODEL_NAME,
                "messages": [
                    {"role": "system", "content": "Eres un asistente. Usa el CONTEXTO para responder en espanol."},
                    {"role": "user",   "content": prompt_completo}
                ],
                "max_tokens": 200,
                "temperature": 0.1,
                "stream": False
            }
        else:
            # Sin system
            payload = {
                "model": LM_MODEL_NAME,
                "messages": [
                    {"role": "user", "content": f"Eres un asistente. Usa el CONTEXTO para responder.\n\n{prompt_completo}"}
                ],
                "max_tokens": 200,
                "temperature": 0.1,
                "stream": False
            }

        r = requests.post(LMSTUDIO_URL, json=payload, timeout=120)
        r.raise_for_status()
        respuesta = r.json()["choices"][0]["message"]["content"].strip()
        ok("Respuesta con contexto real:")
        print(f"\n  >>> {respuesta[:300]}\n")
        TEST3 = True
    except Exception as e:
        mal(f"Fallo con contexto real: {e}")
        info(f"Codigo HTTP: {r.status_code if 'r' in dir() else 'N/A'}")
        try:
            info(f"Respuesta raw: {r.text[:300]}")
        except:
            pass
        TEST3 = False
else:
    mal("Saltado — TEST 1 fallo")
    TEST3 = False

# ─────────────────────────────────────────────────────────
# TEST 4: ChromaDB busca correctamente
# ─────────────────────────────────────────────────────────
titulo("TEST 4 — ChromaDB: busqueda semantica")
try:
    import chromadb
    from chromadb.utils import embedding_functions
    from sentence_transformers import SentenceTransformer

    CHROMA_DIR = str(BASE_DIR / "chroma_db")
    EMBED_MODEL = "multi-qa-mpnet-base-dot-v1"

    client = chromadb.PersistentClient(path=CHROMA_DIR)
    ef = embedding_functions.SentenceTransformerEmbeddingFunction(model_name=EMBED_MODEL)

    try:
        col = client.get_collection(name="yanacona_collection", embedding_function=ef)
        ok(f"Coleccion encontrada: {col.count()} chunks indexados")
    except:
        mal("Coleccion no existe — necesitas indexar primero")
        col = None

    if col and col.count() > 0:
        modelo = SentenceTransformer(EMBED_MODEL)
        preguntas_prueba = [
            "platos tipicos rioblanco",
            "pringapata cuy preparacion",
            "chirimia musica yanacona",
            "Dimas Onel Majin gobernador",
            "significado palabras vocabulario"
        ]

        for pregunta in preguntas_prueba:
            emb = modelo.encode([pregunta], normalize_embeddings=True)
            res = col.query(query_embeddings=emb.tolist(), n_results=2,
                           include=["documents","distances"])
            docs = res["documents"][0]
            dists = res["distances"][0]
            sims = [round(1.0 - (d/2.0), 3) for d in dists]

            print(f"\n  Pregunta: '{pregunta}'")
            print(f"  Similitud top-1: {sims[0]} | top-2: {sims[1] if len(sims)>1 else 'N/A'}")
            print(f"  Chunk: {docs[0][:100]}...")

            if sims[0] < 0.20:
                mal(f"Similitud muy baja ({sims[0]}) — el chunk no es relevante")
            elif sims[0] < 0.35:
                info(f"Similitud media ({sims[0]}) — resultado aceptable")
            else:
                ok(f"Buena similitud ({sims[0]})")

except ImportError as e:
    mal(f"Falta libreria: {e}")
except Exception as e:
    mal(f"Error en ChromaDB: {e}")

# ─────────────────────────────────────────────────────────
# RESUMEN
# ─────────────────────────────────────────────────────────
titulo("RESUMEN DE DIAGNOSTICO")
print(f"  Test 1 (LM Studio basico)  : {'OK' if TEST1 else 'FALLO'}")
print(f"  Test 2 (system+user)       : {'OK' if TEST2 else 'FALLO — usar solo user'}")
print(f"  Test 3 (contexto real)     : {'OK' if TEST3 else 'FALLO'}")
print()

if not TEST1:
    print("  SOLUCION: LM Studio no esta corriendo o el modelo no esta cargado.")
    print("  Abre LM Studio, carga el modelo y activa el servidor.")
elif not TEST3:
    print("  SOLUCION: El modelo falla con contexto largo.")
    print("  Intenta cargar un modelo diferente en LM Studio:")
    print("    - llama-3.2-3b-instruct (mas ligero)")
    print("    - phi-3-mini-4k-instruct (muy bueno para RAG)")
    print("    - qwen2.5-3b-instruct")
else:
    print("  Todo funciona. Si el chat web falla, reinicia python server.py")

print(f"\n{SEP}\n")