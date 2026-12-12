"""ADK entrypoint: ``adk web agents/`` and ``adk eval agents/claim_settlement ...`` load
``root_agent`` from here.

``root_agent`` is the Graph Workflow (an ADK 2.0 ``BaseNode``) wired with Gemini
(``GEMINI_FLASH_MODEL``, default ``gemini-2.5-flash``) on Vertex AI in ``asia-south1``
or the Gemini API, per ``GOOGLE_GENAI_USE_VERTEXAI`` in the project ``.env``.
"""

from __future__ import annotations

from .workflow import build_claim_settlement_workflow

root_agent = build_claim_settlement_workflow()
