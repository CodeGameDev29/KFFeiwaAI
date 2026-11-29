"""Box 2 memory engine (box2:8400, box2-LOCAL) — the read path of the platform's
knowledge base: LangGraph orchestration over Qdrant + the local encoders, with
every generation call going out through the LiteLLM gateway on a capped virtual
key. See README.md."""
