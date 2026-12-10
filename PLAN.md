# PLAN.md — Microcredencial UCalda: Asistente Virtual Académico

RAG simple con LangChain + Gemini + Supabase (pgvector) e interfaz en Streamlit.

---

## 1. Objetivo

Asistente conversacional que responde preguntas usando como única fuente de verdad un conjunto de documentos PDF con información de la Universidad de Caldas, mostrando siempre las fuentes (archivo y página) de cada respuesta.

## 2. Arquitectura

```
docs/  (PDFs con información de la U. de Caldas)
  │
  │  ingest.py  →  cargar → dividir en chunks → embeddings Gemini → insert
  ▼
Supabase Postgres + pgvector
  tabla public.documents (embedding vector(1536))
  función public.match_documents(...)
  ▲
  │  app.py  →  pregunta → embedding → match_documents(k) → prompt + contexto → Gemini → respuesta + fuentes
  └─ Streamlit (chat)
```

## 3. Entregables

```
Proyecto/
├── app.py               # Streamlit + lógica LangChain (retrieval + prompt + LLM)
├── ingest.py            # CLI de ingesta: carga, chunking, embeddings, insert
├── diagnostico.py       # Diagnóstico de .env y conexión (genera diagnostico.log)
├── requirements.txt
├── .env.example
├── PLAN.md              # este documento
└── docs/                # PDFs fuente (los carga el usuario)
```

No se incluye `supabase_setup.sql`: la tabla ya existe. Solo hay que crear la función
`match_documents` (ver sección 5) una única vez en el SQL Editor de Supabase.

## 4. Base de datos (estado actual confirmado)

```sql
create table documents (
  id bigserial primary key,
  content text not null,
  metadata jsonb,
  embedding vector(1536)
);
```

Decisiones:

- **Dimensión 1536** — `gemini-embedding-001` la soporta vía MRL
  (`output_dimensionality=1536`). 1536 < 2000, por lo que el índice HNSW de pgvector
  es válido.
- **Distancia coseno** (`<=>`): no requiere normalización manual de los vectores
  recortados a 1536.
- **Sin `SupabaseVectorStore` de `langchain-community`**: ese paquete está en retiro
  (sunset) y su integración rompe con `supabase-py >= 2.23`. Se usa una capa delgada
  propia: `supabase.table(...)` para insertar y `supabase.rpc(...)` para buscar.
  LangChain se sigue usando para loaders, splitter, embeddings, prompts y LLM.
- **`SUPABASE_SERVICE_KEY` (service_role) solo en `.env`**, nunca en el frontend.

## 5. SQL pendiente en Supabase (una sola vez)

```sql
create or replace function public.match_documents(
  query_embedding extensions.vector(1536),
  match_count int default 5,
  filter jsonb default '{}'::jsonb
)
returns table (id bigint, content text, metadata jsonb, similarity float)
language sql stable
as $$
  select d.id, d.content, d.metadata,
         1 - (d.embedding <=> query_embedding) as similarity
  from public.documents d
  where coalesce(d.metadata, '{}'::jsonb) @> filter
  order by d.embedding <=> query_embedding
  limit match_count;
$$;
```

Índice opcional pero recomendado si se superan unos miles de chunks:

```sql
create index if not exists documents_embedding_idx
  on public.documents using hnsw (embedding vector_cosine_ops);
```

> Nota: si el editor se queja del tipo `extensions.vector`, usar `vector(1536)`
> sin el prefijo de esquema (Supabase incluye `extensions` en el `search_path`).

## 6. Variables de entorno (`.env.example`)

```env
GOOGLE_API_KEY=tu_api_key_de_google_ai_studio
GEMINI_MODEL=gemini-3.5-flash

EMBEDDING_MODEL=gemini-embedding-001
EMBEDDING_DIM=1536

SUPABASE_URL=https://xxxx.supabase.co
SUPABASE_SERVICE_KEY=eyJ...   # service_role, no anon
SUPABASE_TABLE=documents
SUPABASE_MATCH_FN=match_documents
```

## 7. `ingest.py` — flujo de ingesta

1. `argparse`:
   - `--docs ./docs` (carpeta de entrada)
   - `--check` (valida conexión, columnas y dimensión sin escribir)
   - `--reset` (borra todas las filas de la tabla antes de ingerir)
   - `--solo archivo.pdf` (procesa solo ese archivo)
2. `load_dotenv()` y validación de variables obligatorias.
3. Carga por extensión con loaders de LangChain:
   - `.pdf` → `PyPDFLoader` (conserva `page` en metadata)
   - `.docx` → `Docx2txtLoader`
   - `.txt` / `.md` → `TextLoader(autodetect_encoding=True)`
4. Chunking: `RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)` con
   separadores en español (`\n\n`, `\n`, `. `, `; `, ` `).
5. Metadata por chunk: `{"source": "reglamento.pdf", "page": 3, "chunk": 12}`.
6. Idempotencia: antes de insertar un archivo, `delete` de las filas con
   `metadata->>source = <archivo>`. Re-ejecutar no duplica.
7. Embeddings:
   ```python
   GoogleGenerativeAIEmbeddings(
       model="gemini-embedding-001",
       task_type="retrieval_document",
       output_dimensionality=1536,
   )
   ```
   En lotes de ~50 con pausa de 1 s y reintentos simples (free tier ≈ 100 req/min).
8. `insert` en lotes de 50 y resumen final: archivos, chunks insertados, dimensión.
9. Chequeo previo: si `len(embed_query("ping")) != 1536`, aborta con mensaje claro
   (evita el clásico `expected 1536 dimensions, not 3072`).

## 8. `app.py` — flujo de consulta y UI

- **Sidebar**: título, estado de conexión, nº de chunks en BD (`count="exact"`),
  slider `k` (3–8), botón "Limpiar conversación".
- **Recursos cacheados** (`@st.cache_resource`): cliente Supabase, embeddings,
  `ChatGoogleGenerativeAI(model="gemini-3.5-flash", temperature=0.2)`.
- **Chat**: `st.chat_message` + `st.chat_input`, historial en
  `st.session_state.messages`. Respuesta en streaming con `st.write_stream`.
- **Reformulación de la pregunta** cuando hay historial: una llamada corta a Gemini
  convierte "¿y cuánto dura?" en una pregunta autocontenida antes del retrieval.
- **Prompt en español** con rol de asistente académico de la U. de Caldas, contexto
  numerado con `[Fuente: archivo, pág. N]` e instrucciones anti-alucinación:
  responder solo con el contexto; si no está, decir que no encontró la información
  en los documentos disponibles.
- **Fuentes**: `st.expander("📚 Fuentes")` con archivo, página, % de similitud y
  fragmento usado.
- **Errores**: `try/except` con mensajes accionables (API key inválida, cuota
  agotada, tabla vacía → "ejecuta ingest.py").

## 9. `requirements.txt`

```
streamlit>=1.40,<2
python-dotenv>=1.0
langchain>=0.3,<2
langchain-core>=0.3
langchain-google-genai>=2.1
langchain-text-splitters>=0.3
supabase>=2.10,<3
pypdf>=5
docx2txt>=0.8
```

Sin `langchain-community` ni `langchain-postgres`: menos dependencias y menos puntos
de fallo.

## 10. Puesta en marcha

1. Ejecutar el SQL de la sección 5 en el SQL Editor de Supabase.
2. `pip install -r requirements.txt`
3. Crear `.env` a partir de `.env.example` con las 4 variables de credenciales.
4. Copiar los PDFs a `docs/`.
5. `python diagnostico.py` → revisar `diagnostico.log` (variables, clave, DNS, tabla y RPC).
6. `python ingest.py --check` → validar conexión y dimensión.
7. `python ingest.py` → ingestar.
8. `streamlit run app.py`
9. Probar: pregunta conocida, pregunta de seguimiento, pregunta fuera de alcance y
   verificación de la fuente citada.
10. Re-ejecutar `python ingest.py` → confirmar que no duplica.

## 11. Riesgos y mitigaciones

| Riesgo | Mitigación |
|---|---|
| PDFs escaneados sin capa de texto | Detectar chunks vacíos y avisar; OCR queda fuera de alcance |
| Cuotas del free tier de Gemini | Lotes + pausas + reintentos; `gemini-3.5-flash-lite` como alternativa |
| Espacio vectorial incompatible (filas viejas) | `truncate public.documents` y reingestar con el mismo modelo |
| Tablas/horarios en PDF con mal layout | `chunk_size` mayor o conversión previa a Markdown |
| Cambios en nombres de modelos Gemini | Modelo configurable por `.env` |
| Fuga de la service key | Solo en `.env` local; `.gitignore` con `.env` |

## 12. Orden de implementación

1. `requirements.txt` + `.env.example`
2. `ingest.py` (con `--check`)
3. `app.py`
4. Pruebas de punta a punta y ajuste de `chunk_size` / `k`
