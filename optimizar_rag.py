"""
optimizar_rag.py
Convierte documentos_ia_rag.json a una versión optimizada para Mistral en LM Studio.
Coloca este archivo en la misma carpeta que documentos_ia_rag.json y ejecútalo.
"""

import json
import re
import uuid
from pathlib import Path

# =====================================================================
# CONFIGURACIÓN
# =====================================================================
BASE_DIR       = Path(__file__).parent.resolve()
JSON_ENTRADA   = BASE_DIR / "documentos_ia_rag.json"
JSON_SALIDA    = BASE_DIR / "documentos_ia_rag_optimizado.json"
MAX_PALABRAS   = 180   # máximo de palabras por chunk
OVERLAP        = 0     # sin solapamiento (evita confundir a Mistral)
MIN_PALABRAS   = 25    # descartar chunks muy cortos


def limpiar_texto(texto: str) -> str:
    """Limpia caracteres problemáticos y normaliza espacios."""
    # Caracteres unicode problemáticos
    reemplazos = {
        '\xa0': ' ', '\u2019': "'", '\u2018': "'",
        '\u201c': '"', '\u201d': '"', '\u2026': '...',
        '\u00e1': 'á', '\u00e9': 'é', '\u00ed': 'í',
        '\u00f3': 'ó', '\u00fa': 'ú', '\u00f1': 'ñ',
        '\u00c1': 'Á', '\u00c9': 'É', '\u00cd': 'Í',
        '\u00d3': 'Ó', '\u00da': 'Ú', '\u00d1': 'Ñ',
        '\u00fc': 'ü', '\u00e0': 'à', '\u00e8': 'è',
        '\u00e3': 'ã', '\u00f5': 'õ',
        '«': '"', '»': '"', '–': '-', '—': '-',
        '\u2022': '-',  # bullet point
    }
    for orig, reemplazo in reemplazos.items():
        texto = texto.replace(orig, reemplazo)

    # Normalizar espacios y saltos
    texto = re.sub(r' +', ' ', texto)
    texto = re.sub(r'\n{3,}', '\n\n', texto)
    # Quitar espacios al inicio/fin de línea
    texto = '\n'.join(line.strip() for line in texto.splitlines())
    return texto.strip()


def detectar_seccion(texto: str) -> str:
    """Detecta el título de sección si el chunk empieza con uno."""
    lineas = texto.strip().splitlines()
    for linea in lineas[:3]:
        linea = linea.strip()
        # Títulos en mayúsculas (más de 3 palabras en mayúsculas seguidas)
        if linea and linea.isupper() and len(linea.split()) >= 2:
            return linea[:80]
        # Títulos con formato "PALABRA:" al inicio
        if re.match(r'^[A-ZÁÉÍÓÚÑ][A-ZÁÉÍÓÚÑ\s]{5,}:', linea):
            return linea[:80]
    return ""


def dividir_chunk(texto: str, max_palabras: int = MAX_PALABRAS) -> list[str]:
    """
    Divide un texto largo en sub-chunks respetando párrafos y oraciones.
    Sin overlap para que Mistral no reciba información repetida.
    """
    palabras_total = len(texto.split())
    if palabras_total <= max_palabras:
        return [texto]

    resultado = []

    # Intentar dividir por párrafos primero
    parrafos = [p.strip() for p in re.split(r'\n{2,}', texto) if p.strip()]

    acumulado = []
    palabras_acum = 0

    for parrafo in parrafos:
        palabras_parr = len(parrafo.split())

        # Párrafo demasiado largo: dividir por oraciones
        if palabras_parr > max_palabras:
            # Guardar lo acumulado antes
            if acumulado:
                resultado.append(' '.join(acumulado))
                acumulado = []
                palabras_acum = 0

            # Dividir por oraciones (punto, exclamación, interrogación)
            oraciones = re.split(r'(?<=[.!?])\s+', parrafo)
            sub = []
            sub_palabras = 0

            for oracion in oraciones:
                w = len(oracion.split())
                if sub_palabras + w > max_palabras and sub:
                    resultado.append(' '.join(sub))
                    sub = []
                    sub_palabras = 0
                sub.append(oracion)
                sub_palabras += w

            if sub:
                resultado.append(' '.join(sub))

        # El párrafo cabe en el acumulado
        elif palabras_acum + palabras_parr <= max_palabras:
            acumulado.append(parrafo)
            palabras_acum += palabras_parr

        # El párrafo no cabe: guardar acumulado y empezar nuevo
        else:
            if acumulado:
                resultado.append(' '.join(acumulado))
            acumulado = [parrafo]
            palabras_acum = palabras_parr

    if acumulado:
        resultado.append(' '.join(acumulado))

    return [r for r in resultado if len(r.split()) >= MIN_PALABRAS]


def eliminar_duplicados(chunks_texto: list[str]) -> list[str]:
    """
    Elimina chunks cuyo texto ya apareció en el anterior
    (el JSON original tiene mucho solapamiento página a página).
    """
    vistos = set()
    resultado = []

    for texto in chunks_texto:
        # Usar los primeros 120 caracteres como clave de deduplicación
        clave = texto[:120].strip().lower()
        clave = re.sub(r'\s+', ' ', clave)

        if clave not in vistos:
            vistos.add(clave)
            resultado.append(texto)

    return resultado


def optimizar_json(ruta_entrada: Path, ruta_salida: Path):
    print(f"\n{'='*60}")
    print("  Optimizador RAG — Pueblo Yanacona")
    print(f"  Entrada : {ruta_entrada.name}")
    print(f"  Salida  : {ruta_salida.name}")
    print(f"{'='*60}\n")

    # Leer JSON original
    with open(ruta_entrada, 'r', encoding='utf-8') as f:
        data = json.load(f)

    chunks_originales = data.get('chunks', [])
    meta_original = data.get('rag_metadata', {})

    print(f"📊 Chunks originales : {len(chunks_originales)}")

    # Extraer todos los textos limpios
    textos_limpios = []
    for c in chunks_originales:
        texto = limpiar_texto(c.get('text', ''))
        if texto:
            textos_limpios.append(texto)

    # Eliminar duplicados (solapamiento página a página)
    textos_unicos = eliminar_duplicados(textos_limpios)
    print(f"✅ Tras deduplicar  : {len(textos_unicos)} textos únicos")

    # Dividir en chunks pequeños y limpios
    nuevos_chunks = []
    idx = 0

    for texto in textos_unicos:
        sub_chunks = dividir_chunk(texto, MAX_PALABRAS)
        for sub in sub_chunks:
            if len(sub.split()) < MIN_PALABRAS:
                continue

            seccion = detectar_seccion(sub)
            chunk_id = f"chunk_{idx:04d}_{uuid.uuid4().hex[:8]}"

            nuevos_chunks.append({
                "id": chunk_id,
                "chunk_index": idx,
                "source": "DOCUMENTOS_IA.pdf",
                "source_type": "document",
                "language": "es",
                "topic": "Pueblo Yanacona - Resguardo Rioblanco, Sotará, Cauca",
                "section": seccion,
                "text": sub,
                "word_count": len(sub.split()),
            })
            idx += 1

    print(f"✅ Chunks optimizados: {len(nuevos_chunks)}")

    # Estadísticas
    palabras = [c['word_count'] for c in nuevos_chunks]
    print(f"   Promedio palabras : {sum(palabras)//len(palabras)}")
    print(f"   Mínimo palabras   : {min(palabras)}")
    print(f"   Máximo palabras   : {max(palabras)}")

    # Construir JSON de salida
    nuevo_json = {
        "rag_metadata": {
            "version": "2.0_optimizado",
            "source_file": meta_original.get('source_file', 'DOCUMENTOS_IA.pdf'),
            "encoding": "utf-8",
            "language": "es",
            "total_chunks": len(nuevos_chunks),
            "avg_words_per_chunk": sum(palabras) // len(palabras),
            "min_words_chunk": min(palabras),
            "max_words_chunk": max(palabras),
            "total_words": sum(palabras),
            "chunk_strategy": "semantic_paragraphs_deduped",
            "chunk_size_target": MAX_PALABRAS,
            "chunk_overlap": OVERLAP,
            "topic": "Pueblo Yanacona - Resguardo Indígena de Rioblanco, Sotará, Cauca",
            "description": (
                "Documentos históricos, culturales y educativos del Resguardo "
                "Indígena Yanacona de Rioblanco — versión optimizada para Mistral"
            ),
            "optimizacion": {
                "chunks_originales": len(chunks_originales),
                "chunks_deduplicados": len(textos_unicos),
                "chunks_finales": len(nuevos_chunks),
                "max_palabras_por_chunk": MAX_PALABRAS,
                "cambios": [
                    "Texto limpiado de caracteres unicode problemáticos",
                    "Solapamiento entre páginas eliminado",
                    "Chunks divididos a máximo 180 palabras",
                    "Chunks cortos (< 25 palabras) descartados",
                    "Metadata simplificada para prompts más cortos"
                ]
            }
        },
        "chunks": nuevos_chunks
    }

    # Guardar
    with open(ruta_salida, 'w', encoding='utf-8') as f:
        json.dump(nuevo_json, f, ensure_ascii=False, indent=2)

    print(f"\n✅ Archivo guardado: {ruta_salida.name}")
    print(f"   Tamaño aproximado: {ruta_salida.stat().st_size // 1024} KB")
    print(f"\n{'='*60}")
    print("  SIGUIENTE PASO:")
    print("  1. Renombra documentos_ia_rag.json → documentos_ia_rag_backup.json")
    print("  2. Renombra documentos_ia_rag_optimizado.json → documentos_ia_rag.json")
    print("  3. Borra la carpeta chroma_db para forzar re-indexación")
    print("  4. Corre: python server.py")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    if not JSON_ENTRADA.exists():
        print(f"❌ No se encontró: {JSON_ENTRADA}")
        print("   Asegúrate de poner este script en la misma carpeta que documentos_ia_rag.json")
    else:
        optimizar_json(JSON_ENTRADA, JSON_SALIDA)