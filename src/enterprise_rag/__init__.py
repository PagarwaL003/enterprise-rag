"""Permission-aware enterprise RAG copilot."""

import os

# Our models are public. Don't send a cached Hugging Face token: a stale one makes
# the Hub answer 401 even for public repos. Must run before huggingface_hub is
# imported (qdrant_client imports it), hence the package __init__.
os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
