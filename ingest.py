"""Ingesta de documentos a Supabase (pgvector) — Microcredencial UCalda.

Carga los archivos de la carpeta docs/ (PDF, DOCX, TXT, MD), los divide en
fragmentos, genera embeddings con Gemini y los inserta en la tabla de Supabase.

Uso:
    python ingest.py --check                 # valida conexión, tabla y dimensión
    python ingest.py                         # ingesta todo lo que hay en docs/
    python ingest.py --solo reglamento.pdf   # ingesta un único archivo
    python ingest.py --reset                 # vacía la tabla y reingesta todo
    python ingest.py --docs ./documentos     # carpeta distinta de docs/

Requisitos:
    - .env con GOOGLE_API_KEY, SUPABASE_URL y SUPABASE_SERVICE_KEY
    - La tabla ya creada (ver PLAN.md, sección 4)
    - La función match_documents creada (ver PLAN.md, sección 5)
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path
from typing import Any, Callable

from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from supabase import Client, create_client

EXTENSIONES = {".pdf", ".docx", ".txt", ".md"}

# Lotes pequeños para no superar límites del free tier de Gemini ni el tamaño
# máximo de payload de PostgREST.
LOTE_EMBEDDINGS = 50
LOTE_INSERCION = 20
PAUSA_ENTRE_LOTES = 1.0  # segundos

SEPARADORES = ["\n\n", "\n", ". ", "; ", ", ", " ", ""]


# --------------------------------------------------------------------------- #
# Configuración
# --------------------------------------------------------------------------- #
def cargar_config() -> dict[str, Any]:
    load_dotenv()

    obligatorias = ["GOOGLE_API_KEY", "SUPABASE_URL", "SUPABASE_SERVICE_KEY"]
    faltantes = [nombre for nombre in obligatorias if not os.getenv(nombre)]
    if faltantes:
        sys.exit(
            "Faltan variables de entorno: "
            + ", ".join(faltantes)
            + ".\nCrea un archivo .env a partir de .env.example."
        )

    try:
        dimension = int(os.getenv("EMBEDDING_DIM", "1536"))
    except ValueError:
        sys.exit("EMBEDDING_DIM debe ser un número entero (por ejemplo 1536).")

    return {
        "google_api_key": os.environ["GOOGLE_API_KEY"],
        "supabase_url": os.environ["SUPABASE_URL"],
        "supabase_key": os.environ["SUPABASE_SERVICE_KEY"],
        "tabla": os.getenv("SUPABASE_TABLE", "documents"),
        "match_fn": os.getenv("SUPABASE_MATCH_FN", "match_documents"),
        "modelo_embeddings": os.getenv("EMBEDDING_MODEL", "gemini-embedding-001"),
        "dimension": dimension,
    }


def crear_embeddings(cfg: dict[str, Any]) -> GoogleGenerativeAIEmbeddings:
    # task_type="retrieval_document" se usa para los documentos; LangChain usa
    # "retrieval_query" automáticamente al llamar embed_query().
    return GoogleGenerativeAIEmbeddings(
        model=cfg["modelo_embeddings"],
        task_type="retrieval_document",
        output_dimensionality=cfg["dimension"],
        google_api_key=cfg["google_api_key"],
    )


def verificar_dimension(embeddings: GoogleGenerativeAIEmbeddings, esperada: int) -> None:
    print("Probando embeddings de Gemini...")
    try:
        vector = embeddings.embed_query("ping")
    except Exception as error:  # noqa: BLE001
        sys.exit(
            "No se pudo generar un embedding de prueba. Revisa GOOGLE_API_KEY, "
            f"la cuota de la API y el modelo de embeddings.\nDetalle: {error}"
        )

    if len(vector) != esperada:
        sys.exit(
            f"El modelo devolvió vectores de {len(vector)} dimensiones pero la tabla "
            f"espera {esperada}.\n"
            "Actualiza 'langchain-google-genai' (pip install -U langchain-google-genai) "
            "o ajusta EMBEDDING_DIM en el .env."
        )
    print(f"  OK: vectores de {len(vector)} dimensiones.")


# --------------------------------------------------------------------------- #
# Lectura de documentos
# --------------------------------------------------------------------------- #
def leer_texto(ruta: Path) -> str:
    for codificacion in ("utf-8", "utf-8-sig", "latin-1"):
        try:
            return ruta.read_text(encoding=codificacion)
        except UnicodeDecodeError:
            continue
    return ruta.read_text(encoding="utf-8", errors="replace")


def cargar_pdf(ruta: Path, origen: str) -> list[Document]:
    from pypdf import PdfReader

    try:
        lector = PdfReader(str(ruta))
    except Exception as error:  # noqa: BLE001
        print(f"  [aviso] No se pudo abrir {origen}: {error}")
        return []

    documentos: list[Document] = []
    for numero, pagina in enumerate(lector.pages, start=1):
        try:
            texto = pagina.extract_text() or ""
        except Exception:  # noqa: BLE001
            texto = ""
        if texto.strip():
            documentos.append(
                Document(
                    page_content=texto,
                    metadata={"source": origen, "page": numero},
                )
            )
    return documentos


def cargar_docx(ruta: Path, origen: str) -> list[Document]:
    import docx2txt

    texto = docx2txt.process(str(ruta)) or ""
    if not texto.strip():
        return []
    return [Document(page_content=texto, metadata={"source": origen})]


def cargar_documento(ruta: Path, origen: str) -> list[Document]:
    sufijo = ruta.suffix.lower()
    if sufijo == ".pdf":
        return cargar_pdf(ruta, origen)
    if sufijo == ".docx":
        return cargar_docx(ruta, origen)
    texto = leer_texto(ruta)
    if not texto.strip():
        return []
    return [Document(page_content=texto, metadata={"source": origen})]


# --------------------------------------------------------------------------- #
# Supabase
# --------------------------------------------------------------------------- #
def contar_filas(cliente: Client, tabla: str) -> int:
    respuesta = cliente.table(tabla).select("id", count="exact").limit(1).execute()
    return respuesta.count or 0


def borrar_fuente(cliente: Client, tabla: str, origen: str) -> None:
    """Elimina los fragmentos previos de un archivo para que reingerir no duplique."""
    cliente.table(tabla).delete().filter("metadata->>source", "eq", origen).execute()


def insertar_lote(
    cliente: Client,
    tabla: str,
    textos: list[str],
    metadatos: list[dict[str, Any]],
    vectores: list[list[float]],
) -> None:
    filas = [
        {"content": texto, "metadata": meta, "embedding": vector}
        for texto, meta, vector in zip(textos, metadatos, vectores)
    ]
    for inicio in range(0, len(filas), LOTE_INSERCION):
        cliente.table(tabla).insert(filas[inicio : inicio + LOTE_INSERCION]).execute()


def embeber(
    embeddings: GoogleGenerativeAIEmbeddings, textos: list[str]
) -> list[list[float]]:
    vectores: list[list[float]] = []
    for inicio in range(0, len(textos), LOTE_EMBEDDINGS):
        lote = textos[inicio : inicio + LOTE_EMBEDDINGS]
        vectores.extend(
            con_reintentos(
                lambda lote=lote: embeddings.embed_documents(lote),
                contexto="embeddings",
            )
        )
        if inicio + LOTE_EMBEDDINGS < len(textos):
            time.sleep(PAUSA_ENTRE_LOTES)
    return vectores


# --------------------------------------------------------------------------- #
# Utilidades
# --------------------------------------------------------------------------- #
def con_reintentos(
    funcion: Callable[[], Any], contexto: str, intentos: int = 4, espera: float = 5.0
) -> Any:
    for intento in range(1, intentos + 1):
        try:
            return funcion()
        except Exception as error:  # noqa: BLE001
            if intento == intentos:
                raise
            print(
                f"  [reintento {intento}/{intentos - 1}] Error en {contexto}: {error}. "
                f"Esperando {espera * intento:.0f}s..."
            )
            time.sleep(espera * intento)
    return None


def formatear_tamano(numero: int) -> str:
    return f"{numero:,}".replace(",", ".")


def seleccionar_archivos(carpeta: Path, solo: str | None) -> list[Path]:
    if not carpeta.exists():
        sys.exit(f"La carpeta '{carpeta}' no existe.")
    archivos = sorted(
        ruta
        for ruta in carpeta.rglob("*")
        if ruta.is_file() and ruta.suffix.lower() in EXTENSIONES
    )
    if solo:
        buscado = solo.lower()
        archivos = [
            ruta
            for ruta in archivos
            if ruta.name.lower() == buscado
            or ruta.relative_to(carpeta).as_posix().lower() == buscado
        ]
        if not archivos:
            sys.exit(f"No se encontró el archivo '{solo}' dentro de '{carpeta}'.")
    return archivos


# --------------------------------------------------------------------------- #
# Comandos
# --------------------------------------------------------------------------- #
def comando_check(cfg: dict[str, Any], cliente: Client) -> None:
    print(f"Tabla: {cfg['tabla']}")
    try:
        cliente.table(cfg["tabla"]).select("id, content, metadata, embedding").limit(
            1
        ).execute()
    except Exception as error:  # noqa: BLE001
        sys.exit(
            f"No se pudo leer la tabla '{cfg['tabla']}': {error}\n"
            "Verifica SUPABASE_TABLE y que existan las columnas id, content, metadata y embedding."
        )

    total = contar_filas(cliente, cfg["tabla"])
    print(f"  OK: tabla accesible con {formatear_tamano(total)} filas.")

    print(f"Probando función RPC '{cfg['match_fn']}'...")
    try:
        cliente.rpc(
            cfg["match_fn"],
            {"query_embedding": [0.0] * cfg["dimension"], "match_count": 1},
        ).execute()
    except Exception as error:  # noqa: BLE001
        print(f"  [aviso] No se pudo invocar '{cfg['match_fn']}': {error}")
        print("          Crea la función con el SQL de la sección 5 de PLAN.md.")
    else:
        print("  OK: función de búsqueda disponible.")

    print("\nTodo listo para ingerir. Ejecuta: python ingest.py")


def procesar_archivo(
    ruta: Path,
    carpeta: Path,
    cfg: dict[str, Any],
    cliente: Client,
    embeddings: GoogleGenerativeAIEmbeddings,
    splitter: RecursiveCharacterTextSplitter,
) -> int:
    origen = ruta.relative_to(carpeta).as_posix()
    print(f"\n→ {origen}")

    documentos = cargar_documento(ruta, origen)
    if not documentos:
        print(
            "  [aviso] No se extrajo texto. Si es un PDF escaneado necesita OCR "
            "(fuera del alcance de este proyecto)."
        )
        return 0

    trozos = splitter.split_documents(documentos)
    trozos = [trozo for trozo in trozos if trozo.page_content.strip()]
    if not trozos:
        print("  [aviso] El documento no generó fragmentos con contenido.")
        return 0

    for indice, trozo in enumerate(trozos):
        trozo.metadata["source"] = origen
        trozo.metadata["chunk"] = indice
        trozo.metadata.setdefault("page", 1)

    textos = [trozo.page_content for trozo in trozos]
    metadatos = [trozo.metadata for trozo in trozos]

    # Primero se generan los embeddings y solo después se reemplaza la versión
    # anterior: si la API de Gemini falla, los datos previos quedan intactos.
    print(f"  {len(trozos)} fragmentos. Generando embeddings ({cfg['modelo_embeddings']})...")
    vectores = embeber(embeddings, textos)

    print("  Reemplazando versión anterior en Supabase...")
    borrar_fuente(cliente, cfg["tabla"], origen)

    print("  Insertando en Supabase...")
    con_reintentos(
        lambda: insertar_lote(cliente, cfg["tabla"], textos, metadatos, vectores),
        contexto=f"insert de {origen}",
    )
    print(f"  OK: {len(trozos)} fragmentos insertados.")
    return len(trozos)


def comando_ingesta(
    args: argparse.Namespace, cfg: dict[str, Any], cliente: Client
) -> None:
    carpeta = Path(args.docs).expanduser().resolve()
    archivos = seleccionar_archivos(carpeta, args.solo)
    if not archivos:
        sys.exit(
            f"No hay archivos {', '.join(sorted(EXTENSIONES))} en '{carpeta}'.\n"
            "Copia los documentos allí y vuelve a ejecutar el script."
        )

    if args.reset:
        print(f"Vaciando la tabla '{cfg['tabla']}'...")
        cliente.table(cfg["tabla"]).delete().gte("id", 0).execute()
        print(f"  OK: {formatear_tamano(contar_filas(cliente, cfg['tabla']))} filas restantes.")

    print(f"Archivos a procesar: {len(archivos)}")

    embeddings = crear_embeddings(cfg)
    verificar_dimension(embeddings, cfg["dimension"])

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=150,
        separators=SEPARADORES,
    )

    total_fragmentos = 0
    procesados = 0
    for ruta in archivos:
        try:
            insertados = procesar_archivo(
                ruta, carpeta, cfg, cliente, embeddings, splitter
            )
        except Exception as error:  # noqa: BLE001
            print(f"  [error] No se pudo procesar {ruta.name}: {error}")
            continue
        if insertados:
            procesados += 1
            total_fragmentos += insertados

    print("\n" + "=" * 60)
    print("RESUMEN")
    print(f"  Archivos procesados:  {procesados}/{len(archivos)}")
    print(f"  Fragmentos insertados: {formatear_tamano(total_fragmentos)}")
    print(f"  Filas totales en '{cfg['tabla']}': {formatear_tamano(contar_filas(cliente, cfg['tabla']))}")
    print("=" * 60)
    if procesados:
        print("\nSiguiente paso: streamlit run app.py")


# --------------------------------------------------------------------------- #
# Entrypoint
# --------------------------------------------------------------------------- #
def parsear_argumentos() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Ingesta documentos a Supabase (pgvector) usando embeddings de Gemini.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Ejemplos:\n"
            "  python ingest.py --check\n"
            "  python ingest.py\n"
            "  python ingest.py --solo reglamento.pdf\n"
            "  python ingest.py --reset\n"
        ),
    )
    parser.add_argument(
        "--docs",
        default="docs",
        help="Carpeta con los documentos (por defecto: docs).",
    )
    parser.add_argument(
        "--solo",
        default=None,
        help="Procesa únicamente este archivo (nombre o ruta relativa dentro de --docs).",
    )
    parser.add_argument(
        "--reset",
        action="store_true",
        help="Vacía la tabla antes de ingerir.",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Valida conexión, tabla, función RPC y dimensión sin insertar nada.",
    )
    return parser.parse_args()


def main() -> None:
    args = parsear_argumentos()
    cfg = cargar_config()
    cliente = create_client(cfg["supabase_url"], cfg["supabase_key"])

    print("=" * 60)
    print("INGESTA — Microcredencial UCalda · Asistente Virtual Académico")
    print("=" * 60)

    if args.check:
        verificar_dimension(crear_embeddings(cfg), cfg["dimension"])
        comando_check(cfg, cliente)
        return

    comando_ingesta(args, cfg, cliente)


if __name__ == "__main__":
    main()
