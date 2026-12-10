"""Diagnóstico de configuración y conexión a Supabase.

Genera un log detallado (consola + archivo `diagnostico.log`) indicando
exactamente qué variable de entorno o qué paso de la conexión está fallando.
Nunca imprime las claves completas.

Uso:
    python diagnostico.py
    python diagnostico.py --log mi_log.txt
"""

from __future__ import annotations

import argparse
import base64
import json
import logging
import os
import socket
import sys
from datetime import datetime
from pathlib import Path
from urllib.parse import urlparse

from dotenv import dotenv_values

RAIZ = Path(__file__).resolve().parent
LOG_POR_DEFECTO = RAIZ / "diagnostico.log"

PLACEHOLDERS = (
    "pega_aqui",
    "tu_api_key",
    "tu_service_role",
    "tu-proyecto",
    "xxxx",
    "tu_api_key_de",
)

resultados: list[tuple[str, str, str]] = []  # (nivel, paso, mensaje)


# --------------------------------------------------------------------------- #
# Logging
# --------------------------------------------------------------------------- #
def configurar_log(ruta: Path) -> logging.Logger:
    logger = logging.getLogger("diagnostico")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    formato = logging.Formatter(
        "%(asctime)s | %(levelname)-7s | %(message)s", "%Y-%m-%d %H:%M:%S"
    )

    consola = logging.StreamHandler(sys.stdout)
    consola.setFormatter(formato)
    logger.addHandler(consola)

    archivo = logging.FileHandler(ruta, mode="w", encoding="utf-8")
    archivo.setFormatter(formato)
    logger.addHandler(archivo)
    return logger


def registrar(logger: logging.Logger, nivel: str, paso: str, mensaje: str) -> None:
    resultados.append((nivel, paso, mensaje))
    if nivel == "OK":
        logger.info("[OK]    [%s] %s", paso, mensaje)
    elif nivel == "AVISO":
        logger.warning("[AVISO] [%s] %s", paso, mensaje)
    else:
        logger.error("[ERROR] [%s] %s", paso, mensaje)


def ok(logger: logging.Logger, paso: str, mensaje: str) -> None:
    registrar(logger, "OK", paso, mensaje)


def aviso(logger: logging.Logger, paso: str, mensaje: str) -> None:
    registrar(logger, "AVISO", paso, mensaje)


def error(logger: logging.Logger, paso: str, mensaje: str) -> None:
    registrar(logger, "ERROR", paso, mensaje)


# --------------------------------------------------------------------------- #
# Utilidades
# --------------------------------------------------------------------------- #
def es_placeholder(valor: str) -> bool:
    minusculas = valor.lower()
    return any(marca in minusculas for marca in PLACEHOLDERS)


def describir_secreto(valor: str) -> str:
    if not valor:
        return "vacío"
    if len(valor) <= 12:
        return f"len={len(valor)} valor={valor!r}"
    return f"len={len(valor)} inicio={valor[:6]!r} fin={valor[-4:]!r}"


def decodificar_jwt(llave: str) -> dict:
    """Lee el payload del JWT sin validar la firma (solo para diagnóstico)."""
    partes = llave.split(".")
    if len(partes) != 3:
        raise ValueError("no tiene 3 segmentos (no parece un JWT)")
    payload = partes[1] + "=" * (-len(partes[1]) % 4)
    return json.loads(base64.urlsafe_b64decode(payload))


def leer_bytes(ruta: Path) -> bytes:
    try:
        return ruta.read_bytes()
    except OSError:
        return b""


# --------------------------------------------------------------------------- #
# Diagnóstico
# --------------------------------------------------------------------------- #
def diagnosticar_archivo(logger: logging.Logger) -> dict[str, str]:
    paso = "1/8 .env"
    ruta = RAIZ / ".env"

    if not ruta.exists():
        error(logger, paso, f"No existe el archivo {ruta}. Cópialo de .env.example.")
        return {}

    contenido = leer_bytes(ruta)
    if contenido.startswith(b"\xef\xbb\xbf"):
        aviso(logger, paso, "El archivo tiene BOM UTF-8. Guarda .env como UTF-8 sin BOM.")
    if b"\r\n" in contenido:
        aviso(logger, paso, "El archivo usa saltos de línea CRLF (Windows). No es un problema.")

    valores = {k: (v or "") for k, v in dotenv_values(ruta).items() if k}
    ok(logger, paso, f".env encontrado en {ruta} con {len(valores)} variables.")
    return valores


def diagnosticar_obligatorias(
    logger: logging.Logger, valores: dict[str, str]
) -> None:
    paso = "2/8 variables"
    obligatorias = ["GOOGLE_API_KEY", "SUPABASE_URL", "SUPABASE_SERVICE_KEY"]

    for nombre in obligatorias:
        valor = valores.get(nombre, "")
        if not valor:
            error(logger, paso, f"{nombre} no está definida o está vacía.")
            continue
        if es_placeholder(valor):
            error(logger, paso, f"{nombre} conserva un valor de ejemplo: {valor!r}")
            continue
        if valor != valor.strip():
            error(logger, paso, f"{nombre} tiene espacios al inicio o al final.")
            continue
        if valor.startswith(("'", '"')) or valor.endswith(("'", '"')):
            error(logger, paso, f"{nombre} está entre comillas; quítalas.")
            continue
        ok(logger, paso, f"{nombre} definida ({describir_secreto(valor)}).")

    for nombre, defecto in (
        ("SUPABASE_TABLE", "documents"),
        ("SUPABASE_MATCH_FN", "match_documents"),
        ("EMBEDDING_DIM", "1536"),
        ("EMBEDDING_MODEL", "gemini-embedding-001"),
        ("GEMINI_MODEL", "gemini-3.5-flash"),
    ):
        ok(logger, paso, f"{nombre} = {valores.get(nombre) or defecto + ' (por defecto)'}")


def diagnosticar_url(logger: logging.Logger, valores: dict[str, str]) -> str | None:
    paso = "3/8 URL"
    url = valores.get("SUPABASE_URL", "")

    if not url:
        error(logger, paso, "No hay URL que validar.")
        return None

    if not url.startswith("https://"):
        error(logger, paso, "SUPABASE_URL debe empezar por https://")
        return None

    resto = url[len("https://") :]
    if "/" in resto:
        error(
            logger,
            paso,
            "SUPABASE_URL no debe incluir rutas. Usa solo https://<ref>.supabase.co",
        )
        return None

    host = resto.split(":")[0]
    if not host.endswith(".supabase.co"):
        aviso(logger, paso, f"El host '{host}' no termina en .supabase.co. ¿Es correcto?")

    ok(logger, paso, f"Formato correcto. Host: {host}")
    return host


def diagnosticar_llave(
    logger: logging.Logger, valores: dict[str, str], host: str | None
) -> None:
    paso = "4/8 clave"
    llave = valores.get("SUPABASE_SERVICE_KEY", "")

    if not llave:
        error(logger, paso, "SUPABASE_SERVICE_KEY está vacía.")
        return

    if llave.startswith("sb_secret_"):
        ok(logger, paso, "Formato: nueva secret key (sb_secret_...).")
        return
    if llave.startswith("sb_publishable_"):
        error(
            logger,
            paso,
            "Esa es la clave pública (publishable). Necesitas la secreta (sb_secret_... "
            "o service_role).",
        )
        return

    try:
        payload = decodificar_jwt(llave)
    except Exception as exc:  # noqa: BLE001
        error(logger, paso, f"La clave no es un JWT válido ni una secret key: {exc}")
        return

    rol = payload.get("role", "desconocido")
    ref = payload.get("ref", "")
    if rol != "service_role":
        error(
            logger,
            paso,
            f"La clave tiene rol '{rol}', se necesita 'service_role'. "
            "Copia la clave service_role, no la anon.",
        )
    else:
        ok(logger, paso, "La clave tiene rol 'service_role'.")

    if host and ref:
        ref_host = host.split(".")[0]
        if ref != ref_host:
            error(
                logger,
                paso,
                f"La clave pertenece al proyecto '{ref}' pero la URL apunta a "
                f"'{ref_host}'. Son de proyectos distintos.",
            )
        else:
            ok(logger, paso, f"La clave corresponde al proyecto '{ref}'.")

    exp = payload.get("exp")
    if isinstance(exp, (int, float)):
        vence = datetime.fromtimestamp(exp)
        if vence < datetime.now():
            error(logger, paso, f"La clave está vencida desde {vence:%Y-%m-%d %H:%M}.")
        else:
            ok(logger, paso, f"La clave vence el {vence:%Y-%m-%d %H:%M}.")


def diagnosticar_dns(logger: logging.Logger, host: str | None) -> bool:
    paso = "5/8 DNS"
    if not host:
        error(logger, paso, "Sin host, no se puede resolver DNS.")
        return False
    try:
        direccion = socket.getaddrinfo(host, 443)[0][4]
    except Exception as exc:  # noqa: BLE001
        error(
            logger,
            paso,
            f"No se pudo resolver '{host}': {exc}. Revisa la URL y tu conexión a internet.",
        )
        return False
    ok(logger, paso, f"{host} → {direccion}")
    return True


def diagnosticar_https(
    logger: logging.Logger, host: str | None, llave: str
) -> bool:
    paso = "6/8 HTTPS"
    if not host:
        error(logger, paso, "Sin host, no se puede probar HTTPS.")
        return False

    try:
        import httpx

        respuesta = httpx.get(
            f"https://{host}/rest/v1/",
            headers={"apikey": llave, "Authorization": f"Bearer {llave}"},
            timeout=20,
        )
    except Exception as exc:  # noqa: BLE001
        error(logger, paso, f"Error de red: {type(exc).__name__}: {exc}")
        return False

    if respuesta.status_code == 200:
        ok(logger, paso, "La API REST respondió 200. Credenciales aceptadas.")
        return True
    if respuesta.status_code in (401, 403):
        error(
            logger,
            paso,
            f"La API respondió {respuesta.status_code}: la clave no es válida o no "
            f"tiene permisos. Detalle: {respuesta.text[:200]}",
        )
        return False
    error(
        logger,
        paso,
        f"La API respondió {respuesta.status_code}: {respuesta.text[:200]}",
    )
    return False


def diagnosticar_tabla(
    logger: logging.Logger, valores: dict[str, str], host: str | None
) -> bool:
    paso = "7/8 tabla"
    if not host:
        return False

    tabla = valores.get("SUPABASE_TABLE") or "documents"
    try:
        from supabase import create_client

        cliente = create_client(
            f"https://{host}", valores.get("SUPABASE_SERVICE_KEY", "")
        )
        respuesta = (
            cliente.table(tabla).select("id", count="exact").limit(1).execute()
        )
    except Exception as exc:  # noqa: BLE001
        mensaje = str(exc)
        if "Could not find the table" in mensaje or "PGRST205" in mensaje:
            error(logger, paso, f"La tabla '{tabla}' no existe o no es visible desde la API.")
        elif "JWT" in mensaje or "401" in mensaje:
            error(logger, paso, f"Problema de autenticación al leer '{tabla}': {mensaje[:200]}")
        else:
            error(logger, paso, f"No se pudo leer '{tabla}': {mensaje[:300]}")
        return False

    total = respuesta.count if respuesta.count is not None else len(respuesta.data or [])
    ok(logger, paso, f"Tabla '{tabla}' accesible. Filas: {total}")
    return True


def diagnosticar_rpc(
    logger: logging.Logger, valores: dict[str, str], host: str | None
) -> bool:
    paso = "8/8 RPC"
    if not host:
        return False

    funcion = valores.get("SUPABASE_MATCH_FN") or "match_documents"
    try:
        dimension = int(valores.get("EMBEDDING_DIM") or 1536)
    except ValueError:
        error(logger, paso, "EMBEDDING_DIM no es un número entero.")
        return False

    try:
        from supabase import create_client

        cliente = create_client(
            f"https://{host}", valores.get("SUPABASE_SERVICE_KEY", "")
        )
        cliente.rpc(
            funcion,
            {"query_embedding": [0.0] * dimension, "match_count": 1},
        ).execute()
    except Exception as exc:  # noqa: BLE001
        mensaje = str(exc)
        if "Could not find the function" in mensaje or "PGRST202" in mensaje:
            error(
                logger,
                paso,
                f"La función '{funcion}' no existe o tiene otra firma. Créala con el "
                "SQL de PLAN.md, sección 5.",
            )
        elif "dimensions" in mensaje.lower() or "22000" in mensaje:
            error(
                logger,
                paso,
                f"La función '{funcion}' espera otra dimensión de vector. Debe ser "
                f"{dimension}.",
            )
        else:
            error(logger, paso, f"Error al invocar '{funcion}': {mensaje[:300]}")
        return False

    ok(logger, paso, f"Función '{funcion}' disponible.")
    return True


def diagnosticar_google(logger: logging.Logger, valores: dict[str, str]) -> None:
    llave = valores.get("GOOGLE_API_KEY", "")
    if not llave or es_placeholder(llave):
        error(logger, "extra Google", "GOOGLE_API_KEY no configurada; la ingesta fallará.")
    elif not llave.startswith("AIza"):
        aviso(
            logger,
            "extra Google",
            "GOOGLE_API_KEY no empieza por 'AIza'. Verifica que sea de Google AI Studio.",
        )
    else:
        ok(logger, "extra Google", f"GOOGLE_API_KEY con formato esperado ({describir_secreto(llave)}).")


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main() -> None:
    parser = argparse.ArgumentParser(description="Diagnóstico de conexión a Supabase.")
    parser.add_argument(
        "--log",
        default=str(LOG_POR_DEFECTO),
        help="Ruta del archivo de log (por defecto: diagnostico.log).",
    )
    args = parser.parse_args()

    logger = configurar_log(Path(args.log))
    logger.info("=" * 70)
    logger.info("DIAGNÓSTICO — Microcredencial UCalda · Asistente Virtual Académico")
    logger.info("=" * 70)

    valores = diagnosticar_archivo(logger)
    diagnosticar_obligatorias(logger, valores)
    host = diagnosticar_url(logger, valores)
    diagnosticar_llave(logger, valores, host)
    diagnosticar_google(logger, valores)

    conexion = diagnosticar_dns(logger, host)
    if conexion:
        conexion = diagnosticar_https(
            logger, host, valores.get("SUPABASE_SERVICE_KEY", "")
        )
    if conexion:
        diagnosticar_tabla(logger, valores, host)
        diagnosticar_rpc(logger, valores, host)

    conteo = {"OK": 0, "AVISO": 0, "ERROR": 0}
    for nivel, _, _ in resultados:
        conteo[nivel] = conteo.get(nivel, 0) + 1

    logger.info("-" * 70)
    logger.info(
        "RESUMEN: %d OK · %d avisos · %d errores", conteo["OK"], conteo["AVISO"], conteo["ERROR"]
    )
    if conteo["ERROR"]:
        logger.info("Revisa los mensajes [ERROR] de arriba para corregir .env.")
    else:
        logger.info("Todo en orden. Puedes ejecutar: python ingest.py")
    logger.info("Log guardado en: %s", Path(args.log).resolve())
    logger.info("=" * 70)

    if conteo["ERROR"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
