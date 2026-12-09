from pathlib import Path
from functools import lru_cache
from pydantic import BaseModel
from pydantic_settings import BaseSettings, SettingsConfigDict, TomlConfigSettingsSource

CONFIG_PATH = Path(__file__).resolve().parent / "config.toml"

class ModelsConfig(BaseModel):
    sb_light_model: str
    sb_medium_model: str
    sb_activo: str

class PathsConfig(BaseModel):
    data_dir: str
    # Zona Bronze: crudos (_v1.json) que generan los scrapers
    raw_corpus_dir: str
    # Zona Gold: procesados (_clasificado.json) listos para la IA
    corpus_dir: str
    chroma_dir: str


def resolver_ruta(relativa: str | Path):
    """Resuelve una ruta de config.toml a absoluta contra la raíz del proyecto.

    Las rutas en config.toml son relativas (p. ej. "data/corp_extractor/raw").
    Al ejecutar los scripts desde distintos directorios, conviene anclarlas
    a la carpeta del proyecto (donde vive config.py) para que nunca se
    pierdan por el cwd.
    """
    ruta = Path(relativa)
    if ruta.is_absolute():
        return str(ruta)
    return str(CONFIG_PATH.parent / ruta)

class ChromaConfig(BaseModel):
    coleccion: str
    espacio_hnsw: str
    telemetria: bool
    batch_size: int
    max_results: int

class CorpExtractorConfig(BaseModel):
    modo_ejecucion: str


class ExpansionDinamicaConfig(BaseModel):
    """Carga transitoria de un PDF externo. Los defaults coinciden con config.toml."""
    max_mb: float = 20.0
    max_paginas: int = 300
    min_caracteres_por_pagina: int = 100
    max_fraccion_paginas_vacias: float = 0.5
    detectar_columnas: bool = True
    palabras_max_chunk: int = 500
    palabras_min_chunk: int = 20
    nivel_autoridad_default: float = 0.33
    categoria_default: str = "Normativa Externa (carga dinámica)"


class IvrConfig(BaseModel):
    """Pesos y parametros del IVR (Indice de Veracidad Relativa).

    Los pesos se normalizan solos en la formula (ver src/vectorizacion/ivr.py):
    solo importa su proporcion, no que sumen 1. El valor por defecto es la
    hipotesis de partida y se calibra en el Mes 3/4 con la importancia de
    variables del Random Forest.
    """
    peso_sb: float = 0.40
    peso_literal: float = 0.25
    peso_ontologico: float = 0.20
    peso_autoridad: float = 0.15
    # "contencion" = fraccion de los n-gramas de la premisa que aparecen en la
    # norma (default) | "dice" = similitud simetrica entre ambos textos.
    metrica_literal: str = "contencion"
    n_gramas: int = 2
    n_resultados: int = 5


class JevConfig(BaseModel):
    """Configuracion del arbitro Jev (System One model de TypeSafe).

    Jev no genera texto: devuelve probabilidades calibradas y confianza. Se usa
    para detectar si una noticia pertenece al corpus y para decidir si el
    veredicto del Random Forest es confiable. Si esta deshabilitado o no hay
    API key, el pipeline funciona igual (Jev se neutraliza devolviendo un
    resultado vacio/neutro).
    """
    habilitado: bool = True
    modelo: str = "jev-latest"
    endpoint: str = "https://api.typesafe.ai/v1/systemone"
    timeout: float = 15.0
    umbral_si: float = 0.7
    umbral_no: float = 0.3
    confianza_minima: float = 0.5
    max_evidencias_a_filtrar: int = 5


# TODO -> para agregar otros config files tipo .env falta adaptar esta clase para que lea.
class Settings(BaseSettings):
    models: ModelsConfig
    paths: PathsConfig
    chroma: ChromaConfig
        
    #extractor del corpus vaticano
    corp_extractor: CorpExtractorConfig

    # expansion dinamica: PDF externo cargado por el usuario (transitorio)
    expansion_dinamica: ExpansionDinamicaConfig = ExpansionDinamicaConfig()

    # capa logica: IVR (Indice de Veracidad Relativa)
    ivr: IvrConfig = IvrConfig()

    # arbitro de calibracion: Jev (System One model de TypeSafe)
    jev: JevConfig = JevConfig()

    model_config = SettingsConfigDict(
        toml_file=CONFIG_PATH
    )

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls,
        init_settings,
        env_settings,
        dotenv_settings,
        file_secret_settings,
    ):
        return (
            init_settings,
            TomlConfigSettingsSource(settings_cls, toml_file=CONFIG_PATH),
            env_settings,
            dotenv_settings,
            file_secret_settings,
        )

@lru_cache
def obtener_configuraciones() -> Settings:
    return Settings()