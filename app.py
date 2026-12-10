"""Asistente Virtual Académico — Microcredencial UCalda.

Interfaz Streamlit + RAG (LangChain + Gemini + Supabase pgvector).

Ejecutar:
    streamlit run app.py
"""

from __future__ import annotations

import os
from typing import Any, Iterator

import streamlit as st
from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_google_genai import (
    ChatGoogleGenerativeAI,
    GoogleGenerativeAIEmbeddings,
)
from supabase import Client, create_client

load_dotenv()

TITULO = "Microcredencial UCalda — Asistente Virtual Académico"
MODELO_POR_DEFECTO = "gemini-3.5-flash"
MAX_MENSAJES_HISTORIAL = 6

PROMPT_SISTEMA = """Eres el Asistente Virtual Académico de la Universidad de Caldas.
Tu única fuente de información es el CONTEXTO entregado, extraído de documentos
oficiales de la universidad.

Reglas:
1. Responde en español, de forma clara, cordial y concisa.
2. Usa exclusivamente la información del CONTEXTO. No inventes datos, fechas,
   requisitos, costos ni procedimientos.
3. Si el CONTEXTO no contiene la respuesta, responde exactamente:
   "No encontré esa información en los documentos disponibles. Te recomiendo
   consultar directamente con la oficina correspondiente de la Universidad de Caldas."
4. Cuando uses información del contexto, cita la fuente con el formato [Fuente N],
   usando el número que aparece al inicio de cada bloque del CONTEXTO.
5. No menciones que eres un modelo de lenguaje ni describas el contexto como un
   texto externo.
6. Si la pregunta es ambigua, pide una aclaración breve antes de responder.
"""

PROMPT_REFORMULAR = """Dado el historial de una conversación y una pregunta de
seguimiento, reescribe la pregunta para que se entienda por sí sola, sin depender
del historial. Conserva el idioma original, no respondas la pregunta y devuelve
únicamente la pregunta reescrita, sin comillas ni explicaciones."""


# --------------------------------------------------------------------------- #
# Configuración y recursos
# --------------------------------------------------------------------------- #
def cargar_config() -> dict[str, Any]:
    obligatorias = ["GOOGLE_API_KEY", "SUPABASE_URL", "SUPABASE_SERVICE_KEY"]
    faltantes = [nombre for nombre in obligatorias if not os.getenv(nombre)]
    if faltantes:
        st.error(
            "Faltan variables de entorno: "
            + ", ".join(faltantes)
            + ". Crea un archivo `.env` a partir de `.env.example`."
        )
        st.stop()

    try:
        dimension = int(os.getenv("EMBEDDING_DIM", "1536"))
    except ValueError:
        st.error("EMBEDDING_DIM debe ser un número entero (por ejemplo 1536).")
        st.stop()

    return {
        "google_api_key": os.environ["GOOGLE_API_KEY"],
        "supabase_url": os.environ["SUPABASE_URL"],
        "supabase_key": os.environ["SUPABASE_SERVICE_KEY"],
        "tabla": os.getenv("SUPABASE_TABLE", "documents"),
        "match_fn": os.getenv("SUPABASE_MATCH_FN", "match_documents"),
        "modelo_llm": os.getenv("GEMINI_MODEL", MODELO_POR_DEFECTO),
        "modelo_embeddings": os.getenv("EMBEDDING_MODEL", "gemini-embedding-001"),
        "dimension": dimension,
    }


@st.cache_resource(show_spinner=False)
def obtener_llm(api_key: str, modelo: str) -> ChatGoogleGenerativeAI:
    return ChatGoogleGenerativeAI(
        model=modelo,
        temperature=0.2,
        max_output_tokens=2048,
        google_api_key=api_key,
    )


@st.cache_resource(show_spinner=False)
def obtener_embeddings(
    api_key: str, modelo: str, dimension: int
) -> GoogleGenerativeAIEmbeddings:
    return GoogleGenerativeAIEmbeddings(
        model=modelo,
        output_dimensionality=dimension,
        google_api_key=api_key,
    )


@st.cache_resource(show_spinner=False)
def obtener_supabase(url: str, key: str) -> Client:
    return create_client(url, key)


@st.cache_data(ttl=30, show_spinner=False)
def contar_documentos(url: str, key: str, tabla: str) -> int:
    cliente = create_client(url, key)
    respuesta = cliente.table(tabla).select("id", count="exact").limit(1).execute()
    return respuesta.count or 0


# --------------------------------------------------------------------------- #
# RAG
# --------------------------------------------------------------------------- #
def buscar(
    cliente: Client,
    embeddings: GoogleGenerativeAIEmbeddings,
    match_fn: str,
    pregunta: str,
    k: int,
) -> list[dict[str, Any]]:
    # Gemini distingue entre embeddings de documento y de consulta; si no se
    # indica, el cliente usa "retrieval_document" y la búsqueda pierde calidad.
    vector = embeddings.embed_query(pregunta, task_type="retrieval_query")
    respuesta = cliente.rpc(
        match_fn,
        {"query_embedding": vector, "match_count": k, "filter": {}},
    ).execute()
    return respuesta.data or []


def formatear_contexto(documentos: list[dict[str, Any]]) -> str:
    bloques: list[str] = []
    for indice, documento in enumerate(documentos, start=1):
        metadatos = documento.get("metadata") or {}
        fuente = metadatos.get("source", "documento desconocido")
        pagina = metadatos.get("page")
        referencia = f"[Fuente {indice}: {fuente}"
        if pagina:
            referencia += f", pág. {pagina}"
        referencia += "]"
        bloques.append(f"{referencia}\n{documento.get('content', '').strip()}")
    return "\n\n---\n\n".join(bloques)


def extraer_texto(contenido: Any) -> str:
    """Normaliza el contenido de Gemini, que puede ser str o una lista de bloques."""
    if isinstance(contenido, str):
        return contenido
    if isinstance(contenido, list):
        partes: list[str] = []
        for parte in contenido:
            if isinstance(parte, str):
                partes.append(parte)
            elif isinstance(parte, dict):
                texto = parte.get("text")
                if isinstance(texto, str):
                    partes.append(texto)
        return "".join(partes)
    if contenido is None:
        return ""
    return str(contenido)


def reformular_pregunta(
    llm: ChatGoogleGenerativeAI,
    pregunta: str,
    historial: list[dict[str, Any]],
) -> str:
    """Convierte una pregunta de seguimiento en una pregunta autocontenida."""
    if not historial:
        return pregunta

    conversacion = "\n".join(
        f"{'Usuario' if mensaje['role'] == 'user' else 'Asistente'}: {mensaje['content'][:500]}"
        for mensaje in historial[-4:]
    )
    mensajes = [
        SystemMessage(content=PROMPT_REFORMULAR),
        HumanMessage(
            content=(
                f"Historial de la conversación:\n{conversacion}\n\n"
                f"Pregunta de seguimiento: {pregunta}\n\n"
                "Pregunta autocontenida:"
            )
        ),
    ]
    try:
        respuesta = llm.invoke(mensajes).content
    except Exception:  # noqa: BLE001
        return pregunta

    reescrita = extraer_texto(respuesta).strip().strip('"').strip()
    return reescrita or pregunta


def construir_historial(mensajes: list[dict[str, Any]]) -> list[Any]:
    """Historial válido para Gemini: roles alternos y empieza por el usuario."""
    historial: list[Any] = []
    for mensaje in mensajes[-MAX_MENSAJES_HISTORIAL:]:
        if mensaje["role"] == "user":
            if historial and isinstance(historial[-1], HumanMessage):
                historial[-1] = HumanMessage(content=mensaje["content"])
                continue
            historial.append(HumanMessage(content=mensaje["content"]))
        else:
            if historial and isinstance(historial[-1], AIMessage):
                historial[-1] = AIMessage(content=mensaje["content"])
                continue
            historial.append(AIMessage(content=mensaje["content"]))

    while historial and not isinstance(historial[0], HumanMessage):
        historial.pop(0)
    return historial


def construir_mensajes(
    pregunta: str,
    documentos: list[dict[str, Any]],
    historial: list[dict[str, Any]],
) -> list[Any]:
    contexto = formatear_contexto(documentos)
    mensajes: list[Any] = [SystemMessage(content=PROMPT_SISTEMA)]
    mensajes.extend(construir_historial(historial))
    mensajes.append(
        HumanMessage(
            content=(
                f"CONTEXTO:\n{contexto}\n\n"
                f"PREGUNTA DEL USUARIO:\n{pregunta}\n\n"
                "Responde usando únicamente el contexto anterior y cita las fuentes."
            )
        )
    )
    return mensajes


def transmitir(llm: ChatGoogleGenerativeAI, mensajes: list[Any]) -> Iterator[str]:
    for trozo in llm.stream(mensajes):
        texto = extraer_texto(trozo.content)
        if texto:
            yield texto


# --------------------------------------------------------------------------- #
# UI
# --------------------------------------------------------------------------- #
def mostrar_fuentes(fuentes: list[dict[str, Any]]) -> None:
    if not fuentes:
        return
    with st.expander(f"📚 Fuentes ({len(fuentes)})"):
        for indice, fuente in enumerate(fuentes, start=1):
            metadatos = fuente.get("metadata") or {}
            nombre = metadatos.get("source", "documento desconocido")
            pagina = metadatos.get("page")
            similitud = fuente.get("similarity")
            partes = [f"**{indice}. {nombre}**"]
            if pagina:
                partes.append(f"pág. {pagina}")
            if isinstance(similitud, (int, float)):
                porcentaje = max(0.0, min(1.0, float(similitud))) * 100
                partes.append(f"similitud {porcentaje:.1f}%")
            st.markdown(" · ".join(partes))
            fragmento = (fuente.get("content") or "").strip().replace("\n", " ")
            if len(fragmento) > 320:
                fragmento = fragmento[:320] + "…"
            st.caption(fragmento)


def mensaje_de_error(error: Exception) -> str:
    detalle = str(error).lower()
    if "api key" in detalle or "api_key" in detalle or "unauthenticated" in detalle:
        return (
            "La GOOGLE_API_KEY no es válida. Revísala en Google AI Studio y "
            "actualiza tu archivo `.env`."
        )
    if "quota" in detalle or "resource_exhausted" in detalle or "429" in detalle:
        return (
            "Se agotó la cuota de la API de Gemini. Espera un momento o usa "
            "`GEMINI_MODEL=gemini-3.5-flash-lite` en el `.env`."
        )
    if (
        "does not exist" in detalle
        or "no existe" in detalle
        or "pgrst" in detalle
        or "schema" in detalle
        or "match_documents" in detalle
    ):
        return (
            "No se pudo consultar la base de datos. Verifica que la tabla y la "
            "función `match_documents` existan (ver `PLAN.md`, sección 5)."
        )
    if (
        "connection" in detalle
        or "conexión" in detalle
        or "conectar" in detalle
        or "nodename" in detalle
        or "getaddrinfo" in detalle
        or "supabase" in detalle
    ):
        return "No se pudo conectar con Supabase. Revisa `SUPABASE_URL` y `SUPABASE_SERVICE_KEY`."
    return "Ocurrió un error inesperado. Revisa los detalles técnicos abajo."


def main() -> None:
    st.set_page_config(page_title=TITULO, page_icon="🎓", layout="centered")

    cfg = cargar_config()
    llm = obtener_llm(cfg["google_api_key"], cfg["modelo_llm"])
    embeddings = obtener_embeddings(
        cfg["google_api_key"], cfg["modelo_embeddings"], cfg["dimension"]
    )
    cliente = obtener_supabase(cfg["supabase_url"], cfg["supabase_key"])

    if "messages" not in st.session_state:
        st.session_state.messages = []

    # ----------------------------- Sidebar ----------------------------- #
    with st.sidebar:
        st.title("🎓 Asistente UCalda")
        st.caption("Microcredencial · Universidad de Caldas")

        try:
            total = contar_documentos(
                cfg["supabase_url"], cfg["supabase_key"], cfg["tabla"]
            )
            st.metric("Fragmentos en la base", f"{total:,}".replace(",", "."))
            if total == 0:
                st.warning(
                    "La base de datos está vacía. Ejecuta `python ingest.py` "
                    "para cargar los documentos."
                )
        except Exception as error:  # noqa: BLE001
            st.error(mensaje_de_error(error))
            with st.expander("Detalle técnico"):
                st.exception(error)

        k = st.slider(
            "Fragmentos a recuperar (k)",
            min_value=3,
            max_value=8,
            value=5,
            help="Cuántos fragmentos de la base se envían como contexto al modelo.",
        )

        if st.button("🧹 Limpiar conversación"):
            st.session_state.messages = []
            st.rerun()

        st.divider()
        st.caption(f"**LLM:** `{cfg['modelo_llm']}`")
        st.caption(f"**Embeddings:** `{cfg['modelo_embeddings']}` · {cfg['dimension']} dims")
        st.caption(f"**Tabla:** `{cfg['tabla']}`")

    # ------------------------------ Chat ------------------------------- #
    st.title("🎓 Asistente Virtual Académico")
    st.caption(
        "Consulta información sobre programas, calendario académico, reglamentos "
        "y servicios de la Universidad de Caldas."
    )

    for mensaje in st.session_state.messages:
        with st.chat_message(mensaje["role"]):
            st.markdown(mensaje["content"])
            if mensaje["role"] == "assistant":
                mostrar_fuentes(mensaje.get("sources") or [])

    pregunta = st.chat_input("Escribe tu pregunta sobre la Universidad de Caldas...")
    if not pregunta:
        return

    historial_previo = list(st.session_state.messages)
    st.session_state.messages.append({"role": "user", "content": pregunta})

    with st.chat_message("user"):
        st.markdown(pregunta)

    with st.chat_message("assistant"):
        try:
            with st.spinner("Buscando en los documentos..."):
                consulta = reformular_pregunta(llm, pregunta, historial_previo)
                documentos = buscar(
                    cliente, embeddings, cfg["match_fn"], consulta, k
                )

            if not documentos:
                respuesta = (
                    "No encontré esa información en los documentos disponibles. "
                    "Te recomiendo consultar directamente con la oficina "
                    "correspondiente de la Universidad de Caldas."
                )
                st.markdown(respuesta)
                fuentes: list[dict[str, Any]] = []
            else:
                mensajes = construir_mensajes(pregunta, documentos, historial_previo)
                respuesta = st.write_stream(transmitir(llm, mensajes))
                fuentes = documentos
                mostrar_fuentes(fuentes)

        except Exception as error:  # noqa: BLE001
            respuesta = mensaje_de_error(error)
            fuentes = []
            st.error(respuesta)
            with st.expander("Detalle técnico"):
                st.exception(error)

    st.session_state.messages.append(
        {"role": "assistant", "content": respuesta, "sources": fuentes}
    )


if __name__ == "__main__":
    main()
