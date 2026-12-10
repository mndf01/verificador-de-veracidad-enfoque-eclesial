"""Corpus administrable: colección ChromaDB SEPARADA del corpus base de la tesis.

Reglas de diseño:
  * `corpus_canonico` (CIC, Compendio, Vaticano II) es de SOLO LECTURA. Nunca se
    toca desde el panel.
  * Lo que cargan los administradores vive en `corpus_admin`, con su propio
    `nivel_autoridad` y `categoria`, y se puede eliminar por documento.
  * Se usa el MISMO modelo de embeddings y el MISMO espacio coseno que el corpus
    base (la "regla de oro" del proyecto), para que las similitudes sean
    comparables y se puedan mezclar en el ranking.

`consultar()` devuelve el mismo contrato que `chromaDB.consultar()`.
"""
from __future__ import annotations

import logging
import math

log = logging.getLogger(__name__)

COLECCION_ADMIN = "corpus_admin"
TIPO_CORPUS = "corpus_admin"


def _cliente():
    from config import obtener_configuraciones, resolver_ruta
    import chromadb

    settings = obtener_configuraciones()
    return chromadb.PersistentClient(path=str(resolver_ruta(settings.paths.chroma_dir)))


def get_coleccion(con_embedding: bool = True, crear: bool = True):
    """Obtiene/crea la colección `corpus_admin` en el mismo directorio Chroma."""
    from config import obtener_configuraciones
    from src.base_datos.embeddings import obtener_funcion_embedding

    settings = obtener_configuraciones()
    cliente = _cliente()
    funcion = obtener_funcion_embedding() if con_embedding else None
    try:
        if crear:
            return cliente.get_or_create_collection(
                name=COLECCION_ADMIN,
                embedding_function=funcion,
                metadata={"hnsw:space": settings.chroma.espacio_hnsw},
            )
        return cliente.get_collection(name=COLECCION_ADMIN, embedding_function=funcion)
    except Exception:
        return None


def contar() -> int:
    """Número de fragmentos indexados en el corpus admin (0 si no existe)."""
    try:
        coleccion = get_coleccion(con_embedding=False, crear=False)
        return coleccion.count() if coleccion is not None else 0
    except Exception:
        return 0


def indexar_documento(doc_id: int, nombre: str, fragmentos: list[dict],
                      nivel_autoridad: float, categoria: str, url_origen: str | None = None) -> int:
    """Indexa los fragmentos de un documento admin. Devuelve cuántos indexó.

    :param fragmentos: lista de dicts con al menos `texto`; opcionalmente
        `etiqueta`, `id_norma`, `pagina_inicio`, `pagina_fin`, `contexto`.
    """
    from config import obtener_configuraciones

    coleccion = get_coleccion()
    if coleccion is None or not fragmentos:
        return 0

    settings = obtener_configuraciones()
    lote = max(1, settings.chroma.batch_size)
    nombre_doc = (nombre or "documento").replace(" > ", " - ")

    ids, textos, metas = [], [], []
    for i, f in enumerate(fragmentos):
        ids.append(f"{TIPO_CORPUS}:{doc_id}:{i:04d}")
        textos.append(f["texto"])
        contexto = f.get("contexto") or " > ".join(["Documento admin", nombre_doc])
        meta = {
            "fuente": nombre_doc,
            "tipo_corpus": TIPO_CORPUS,
            "id_norma": int(f.get("id_norma", 0) or 0),
            "contexto_jerarquico": contexto,
            "categoria": categoria,
            "nivel_autoridad": float(nivel_autoridad),
            "doc_admin_id": int(doc_id),
            "etiqueta": f.get("etiqueta", ""),
            "pagina_inicio": int(f.get("pagina_inicio", 0) or 0),
            "pagina_fin": int(f.get("pagina_fin", 0) or 0),
        }
        if url_origen:
            meta["url_origen"] = url_origen
        metas.append(meta)

    for i in range(0, len(ids), lote):
        coleccion.upsert(ids=ids[i:i + lote], documents=textos[i:i + lote], metadatas=metas[i:i + lote])
    return len(ids)


def eliminar_documento(doc_id: int) -> None:
    """Elimina todos los fragmentos de un documento admin."""
    try:
        coleccion = get_coleccion(con_embedding=False, crear=False)
        if coleccion is not None:
            coleccion.delete(where={"doc_admin_id": int(doc_id)})
    except Exception:
        log.exception("No se pudo eliminar el documento admin %s del índice.", doc_id)


def _similitud(distancia) -> float:
    try:
        d = float(distancia)
        return 0.0 if (math.isnan(d) or math.isinf(d)) else min(max(1.0 - d, 0.0), 1.0)
    except (TypeError, ValueError):
        return 0.0


def consultar(premisa: str, n_resultados: int = 5, where: dict | None = None) -> list[dict]:
    """Consulta SOLO el corpus admin. Mismo contrato que `chromaDB.consultar()`."""
    if not isinstance(premisa, str) or not premisa.strip():
        return []
    try:
        coleccion = get_coleccion(con_embedding=False, crear=False)
        if coleccion is None:
            return []
        total = coleccion.count()
        if total == 0:
            return []
        resultado = coleccion.query(
            query_texts=[premisa],
            n_results=min(int(n_resultados), total),
            include=["metadatas", "documents", "distances"],
        )
    except Exception:
        log.exception("Fallo al consultar el corpus admin.")
        return []

    contratos = []
    for id_chroma, meta, texto, distancia in zip(
        resultado["ids"][0], resultado["metadatas"][0],
        resultado["documents"][0], resultado["distances"][0],
    ):
        fuente = meta.get("fuente", "Documento admin")
        etiqueta = meta.get("etiqueta") or f"frag. {meta.get('doc_admin_id')}"
        contratos.append({
            "id_chroma": id_chroma,
            "texto": texto,
            "similitud": _similitud(distancia),
            "contexto": meta.get("contexto_jerarquico", ""),
            "fuente": fuente,
            "id_norma": meta.get("id_norma", 0),
            "tipo_corpus": TIPO_CORPUS,
            "categoria": meta.get("categoria", ""),
            "nivel_autoridad": meta.get("nivel_autoridad", 0.33),
            "url_origen": meta.get("url_origen") or "Sin url registrada",
            "cita": f"{fuente}, {etiqueta}" if etiqueta else fuente,
            "origen": "corpus_admin",
            "doc_admin_id": meta.get("doc_admin_id"),
        })
    return contratos
