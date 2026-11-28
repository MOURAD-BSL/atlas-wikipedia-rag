#!/bin/sh
set -eu

export ATLAS_VECTOR_STORE="${ATLAS_VECTOR_STORE:-/var/lib/atlas/wikipedia_vectors}"
export ATLAS_METADATA_DB="${ATLAS_METADATA_DB:-/var/lib/atlas/atlas_metadata.sqlite3}"
export ATLAS_KNOWLEDGE_VECTOR_STORE="${ATLAS_KNOWLEDGE_VECTOR_STORE:-/var/lib/atlas/knowledge_vectors}"
export ATLAS_DOCUMENT_STORE="${ATLAS_DOCUMENT_STORE:-/var/lib/atlas/knowledge_documents}"

mkdir -p \
  "$(dirname "$ATLAS_METADATA_DB")" \
  "$ATLAS_VECTOR_STORE" \
  "$ATLAS_KNOWLEDGE_VECTOR_STORE" \
  "$ATLAS_DOCUMENT_STORE"

if [ ! -f "$ATLAS_VECTOR_STORE/manifest.json" ]; then
  echo "[ATLAS] No Wikipedia index found in the persistent volume; building it once."
  python build_index.py
fi

exec python -m streamlit run app.py \
  --server.address=0.0.0.0 \
  --server.port=8501 \
  --server.headless=true \
  --browser.gatherUsageStats=false
