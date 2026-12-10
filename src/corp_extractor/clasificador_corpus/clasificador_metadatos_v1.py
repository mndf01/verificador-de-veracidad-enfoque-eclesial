import json
import os
import re

# =====================================================================
# 1. EL MAPA DE REGLAS (MOTOR DE CLASIFICACIÓN)
# =====================================================================
# Escala graduada de autoridad canónica (J):
#   - 1.00 : Código de Derecho Canónico (legislación universal vigente)
#   - 0.85 : Constituciones del Concilio Vaticano II y Denzinger (magisterio solemne/dogmático)
#   - 0.70 : Decretos/Declaraciones Vaticano II y Dicasterio para la Doctrina de la Fe (DDF)
#   - 0.55 : Compendio DSI y Suma Teológica de Santo Tomás (síntesis magisterial/teológica)
#   - 0.33 : Normativa Externa / Particular (carga dinámica por sesión)

REGLAS_ETL = {
    "COMPENDIO": {
        "condicion_fuente": "Compendio de la Doctrina Social",
        "categoria_default": "Doctrina Social y Política",
        "autoridad_default": 0.55
    },
    "CANONICO": {
        "condicion_fuente": "Código de Derecho Canónico",
        "autoridad_default": 1.0,
        "mapeo_interno": {
            "LIBRO I": "Jerarquía y Gobierno Eclesiástico",
            "LIBRO II": "Derechos y Obligaciones de los Fieles (Laicado)",
            "LIBRO III": "Jerarquía y Gobierno Eclesiástico",
            "LIBRO IV": "Sacramentos y Liturgia",
            "LIBRO V": "Jerarquía y Gobierno Eclesiástico",
            "LIBRO VI": "Derecho Penal Eclesiástico",
            "LIBRO VII": "Derecho Penal Eclesiástico"
        }
    },
    "VATICANO_II": {
        "condicion_fuente": "Concilio Vaticano II",
        "mapeo_documentos": {
            # Constituciones (0.85)
            "Lumen gentium": {"categoria": "Jerarquía y Gobierno Eclesiástico", "autoridad": 0.85},
            "Dei Verbum": {"categoria": "Jerarquía y Gobierno Eclesiástico", "autoridad": 0.85},
            "Sacrosanctum concilium": {"categoria": "Sacramentos y Liturgia", "autoridad": 0.85},
            "Gaudium et spes": {"categoria": "Doctrina Social y Política", "autoridad": 0.85},
            # Decretos (0.70)
            "Christus Dominus": {"categoria": "Jerarquía y Gobierno Eclesiástico", "autoridad": 0.70},
            "Presbyterorum Ordinis": {"categoria": "Jerarquía y Gobierno Eclesiástico", "autoridad": 0.70},
            "Optatam Totius": {"categoria": "Jerarquía y Gobierno Eclesiástico", "autoridad": 0.70},
            "Perfectae Caritatis": {"categoria": "Jerarquía y Gobierno Eclesiástico", "autoridad": 0.70},
            "Apostolicam Actuositatem": {"categoria": "Derechos y Obligaciones de los Fieles (Laicado)", "autoridad": 0.70},
            "Orientalium Ecclesiarum": {"categoria": "Relaciones Internacionales y Ecumenismo", "autoridad": 0.70},
            "Unitatis redintegratio": {"categoria": "Relaciones Internacionales y Ecumenismo", "autoridad": 0.70},
            "Ad gentes": {"categoria": "Doctrina Social y Política", "autoridad": 0.70},
            "Inter Mirifica": {"categoria": "Doctrina Social y Política", "autoridad": 0.70},
            # Declaraciones (0.70)
            "Dignitatis humanae": {"categoria": "Doctrina Social y Política", "autoridad": 0.70},
            "Nostra aetate": {"categoria": "Relaciones Internacionales y Ecumenismo", "autoridad": 0.70},
            "Gravissimum Educationis": {"categoria": "Doctrina Social y Política", "autoridad": 0.70}
        },
        "categoria_default": "Derechos y Obligaciones de los Fieles (Laicado)",
        "autoridad_default": 0.70
    },
    "DENZINGER": {
        "condicion_fuente": "Denzinger",
        "autoridad_default": 0.85,
        "categoria_default": "Teología Dogmática y Moral",
        "mapeo_tematico": [
            {
                "categoria": "Sacramentos y Liturgia",
                "patron": r"\b(?:sacrament\w*|bautism\w*|eucarist\w*|misa|matrimoni\w*|ordenaci[óo]n|penitencia|confirmaci[óo]n|unci[óo]n|liturgi\w*|culto)\b"
            },
            {
                "categoria": "Derecho Penal Eclesiástico",
                "patron": r"\b(?:excomuni[óo]n|censura\w*|delito\w*|pena\s+can[óo]nica|penal)\b"
            },
            {
                "categoria": "Relaciones Internacionales y Ecumenismo",
                "patron": r"\b(?:ecumen\w*|cisma\w*|herej\w*|oriental\w*|interreligios\w*|libertad\s+religiosa)\b"
            },
            {
                "categoria": "Doctrina Social y Política",
                "patron": r"\b(?:doctrina\s+social|comunism\w*|socialism\w*|propiedad|estado\s+civil|sociedad\s+civil|pol[íi]tic\w*|trabajo|guerra)\b"
            },
            {
                "categoria": "Jerarquía y Gobierno Eclesiástico",
                "patron": r"\b(?:primado|infalibilidad|romano\s+pont[íi]fice|obispo\w*|episcop\w*|jerarqu\w*|magisterio|sacerdoci\w*)\b"
            }
        ]
    },
    "DDF": {
        "condicion_fuente": "Dicasterio para la Doctrina de la Fe",
        "autoridad_default": 0.70,
        "categoria_default": "Teología Dogmática y Moral",
        # Actos particulares/administrativos o explicativos (comunicados de prensa, prefacios,
        # conferencias de presentación y cartas a un obispo individual sobre fenómenos locales)
        # reciben autoridad 0.55; el magisterio doctrinal universal del DDF conserva 0.70.
        "reglas_autoridad": [
            {
                "autoridad": 0.55,
                "patron": (
                    r"\b(?:comunicado|nota\s+de\s+prensa|conferencia\s+de\s+presentaci[óo]n|"
                    r"presentaci[óo]n\s+de\s+la|prefacio|folio\s+para\s+la\s+audiencia|"
                    r"extracto\s+del\s+discurso|comentario\s+del\s+responsum|"
                    r"carta\s+al\s+(?:obispo|arzobispo)\s+de|carta\s+a\s+s\.e\.\s+mons\.|"
                    r"carta\s+del\s+dicasterio\s+para\s+la\s+doctrina\s+de\s+la\s+fe\s+al\s+obispo)\b"
                )
            }
        ],
        "mapeo_tematico": [
            {
                "categoria": "Derecho Penal Eclesiástico",
                "patron": r"\b(?:excomuni[óo]n|delitos?\s+(?:m[áa]s\s+graves|reservados)|graviora\s+delicta|abusos?|penal|cisma|sancion\w*)\b"
            },
            {
                "categoria": "Sacramentos y Liturgia",
                "patron": r"\b(?:sacrament\w*|bautism\w*|eucarist\w*|misa|matrimoni\w*|monogamia|ordenaci[óo]n|penitencia|bendicion\w*|liturgi\w*|culto|cremaci[óo]n)\b"
            },
            {
                "categoria": "Relaciones Internacionales y Ecumenismo",
                "patron": r"\b(?:ecumen\w*|interreligios\w*|nostra\s+aetate|di[áa]logo|religiones|unicidad|iglesias\s+orientales)\b"
            },
            {
                "categoria": "Doctrina Social y Política",
                "patron": r"\b(?:dignidad\s+humana|dignitas|bio[ée]tica|aborto|eutanasia|pol[íi]tic\w*|liberaci[óo]n|social\w*|vida\s+humana)\b"
            },
            {
                "categoria": "Derechos y Obligaciones de los Fieles (Laicado)",
                "patron": r"\b(?:laic\w*|fieles|mujer\w*|familia|vocaci[óo]n\s+eclesial)\b"
            },
            {
                "categoria": "Jerarquía y Gobierno Eclesiástico",
                "patron": r"\b(?:obispo\w*|episcop\w*|primado|sacerdoci\w*|pont[íi]fic\w*|magisterio|colegialidad|consagracion\w*\s+episcopal\w*)\b"
            }
        ]
    },
    "SUMA_TEOLOGICA": {
        "condicion_fuente": "Suma Teológica",
        "autoridad_default": 0.55,
        "categoria_default": "Teología Dogmática y Moral",
        "mapeo_tematico": [
            {
                "categoria": "Sacramentos y Liturgia",
                "patron": r"\b(?:sacrament\w*|bautism\w*|confirmaci[óo]n|eucarist\w*|penitencia|unci[óo]n|extremaunci[óo]n|orden\s+sagrado|matrimoni\w*|liturgi\w*|culto|religi[óo]n|sacrificio|adoraci[óo]n)\b"
            },
            {
                "categoria": "Doctrina Social y Política",
                "patron": r"\b(?:justicia|ley\s+(?:humana|natural|en\s+general)|propiedad|guerra|bien\s+com[úu]n|derecho|restituci[óo]n|usura)\b"
            },
            {
                "categoria": "Derechos y Obligaciones de los Fieles (Laicado)",
                "patron": r"\b(?:estados?\s+de\s+vida|vida\s+activa|vida\s+contemplativa|laic\w*)\b"
            },
            {
                "categoria": "Jerarquía y Gobierno Eclesiástico",
                "patron": r"\b(?:episcopado|obispo\w*|estado\s+de\s+perfecci[óo]n|jerarqu\w*|prelado\w*)\b"
            }
        ]
    }
}

# =====================================================================
# 2. EL MOTOR DE INYECCIÓN DE METADATOS
# =====================================================================

def clasificar_archivo(archivo_entrada, archivo_salida):
    if not os.path.exists(archivo_entrada):
        print(f"[!] No se encontró el archivo: {archivo_entrada}")
        return

    with open(archivo_entrada, 'r', encoding='utf-8') as f:
        data = json.load(f)

    fuente_global = data.get("fuente", "")
    print(f"[*] Clasificando: {fuente_global}...")

    # Identificar qué conjunto de reglas usar
    reglas_activas = None
    tipo_regla = None
    for clave, reglas in REGLAS_ETL.items():
        if reglas["condicion_fuente"] in fuente_global:
            reglas_activas = reglas
            tipo_regla = clave
            break

    if not reglas_activas:
        print(f"[!] No hay reglas definidas para la fuente: {fuente_global}")
        return

    # Inyectar metadatos a cada fragmento
    for item in data["datos"]:
        contexto = item.get("contexto_jerarquico", "")
        
        categoria_asignada = reglas_activas.get("categoria_default", "General")
        autoridad_asignada = reglas_activas.get("autoridad_default", 0.33)

        if tipo_regla == "CANONICO":
            for libro, cat in reglas_activas["mapeo_interno"].items():
                # El libro debe coincidir como palabra completa: con `libro in contexto`, "LIBRO I"
                # también coincidía con "LIBRO II", "LIBRO III"... y todos los cánones quedaban
                # clasificados como Libro I.
                if re.search(rf"(?<!\w){re.escape(libro)}(?!\w)", contexto):
                    categoria_asignada = cat
                    break
        
        elif tipo_regla == "VATICANO_II":
            for doc, meta in reglas_activas["mapeo_documentos"].items():
                if re.search(doc, contexto, re.IGNORECASE):
                    categoria_asignada = meta["categoria"]
                    autoridad_asignada = meta["autoridad"]
                    break

        elif "mapeo_tematico" in reglas_activas:
            for regla_tema in reglas_activas["mapeo_tematico"]:
                if re.search(regla_tema["patron"], contexto, re.IGNORECASE):
                    categoria_asignada = regla_tema["categoria"]
                    break
            for regla_aut in reglas_activas.get("reglas_autoridad", []):
                if re.search(regla_aut["patron"], contexto, re.IGNORECASE):
                    autoridad_asignada = regla_aut["autoridad"]
                    break

        item["categoria"] = categoria_asignada
        item["nivel_autoridad"] = autoridad_asignada

    with open(archivo_salida, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=4)
        
    print(f"[+] Éxito. {len(data['datos'])} items clasificados guardados en: {archivo_salida}\n")

# =====================================================================
# 3. EJECUCIÓN DEL SCRIPT
# =====================================================================
if __name__ == '__main__':
    import sys
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../../..")))
    from config import obtener_configuraciones, resolver_ruta
    settings = obtener_configuraciones()
    directorio_datos_in = resolver_ruta(settings.paths.raw_corpus_dir)
    directorio_datos_out = resolver_ruta(settings.paths.corpus_dir)
    
    # Mapeo de archivos de entrada -> archivos de salida clasificados
    archivos_a_procesar = [
        ("corpus_compendio_v1.json", "corpus_compendio_clasificado.json"),
        ("corpus_derecho_canonico_v1.json", "corpus_derecho_canonico_clasificado.json"),
        ("corpus_constituciones_v1.json", "corpus_constituciones_clasificado.json"),
        ("corpus_declaraciones_v1.json", "corpus_declaraciones_clasificado.json"),
        ("corpus_decretos_v1.json", "corpus_decretos_clasificado.json"),
        ("corpus_ddf_v1.json", "corpus_ddf_clasificado.json"),
        ("corpus_denzinger_v1.json", "corpus_denzinger_clasificado.json"),
        ("corpus_suma_teologica_v1.json", "corpus_suma_teologica_clasificado.json"),
    ]
    
    print("=== INICIANDO MOTOR DE CLASIFICACIÓN Y METADATOS ===")
    for arch_in, arch_out in archivos_a_procesar:
        ruta_in = os.path.join(directorio_datos_in, arch_in)
        ruta_out = os.path.join(directorio_datos_out, arch_out)
        clasificar_archivo(ruta_in, ruta_out)
        
    print("=== PROCESO FINALIZADO ===")
