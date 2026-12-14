# Glimiboo

**Talk through an idea, turn it into a canvas, and keep editing it together.**

Glimiboo is an experimental multimodal assistant. Ask it to explain a topic, open the result in Studio, then change a single step or undo an edit without regenerating the whole document.

[中文](README.zh-CN.md) · [Studio](web/public/studio.js) · [Tool loop](server/agent_runner.py) · [Duplex engine](server/duplex_engine.py)

## Explore the source

| Area | What to look for |
| --- | --- |
| [Conversation](server/public_app.py) | Text and voice turns share session context. A per-session lock orders concurrent updates. |
| [Studio](server/artifact_doc.py) | Edit, reorder and duplicate nodes. Version checks catch stale edits. Undo and redo keep changes reversible. |
| [Tools](server/agent_runner.py) | A bounded loop lets a compatible model calculate, list document nodes and update text. |
| [Live interaction](server/duplex_engine.py) | A separate experimental runtime takes audio and camera frames and streams speech. [Streaming ASR](server/asr_stream.py) handles partial transcripts separately. |

## Start with text and Studio

Use Python 3.10+ and an existing OpenAI-compatible chat server. Set the model ID to one served by your endpoint. The adapter appends `/v1/chat/completions` to the base URL.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
export OPENAI_BASE_URL=http://127.0.0.1:8000
export OPENAI_MODEL=local-model
export OPENAI_DISABLE_THINKING=0
python -m uvicorn server.openai_text_service:app --host 127.0.0.1 --port 8770 &
python -m uvicorn server.public_app:app --host 127.0.0.1 --port 8780
```

Open [the chat](http://127.0.0.1:8780/) and then [Studio](http://127.0.0.1:8780/studio) in the same browser. If required, supply `OPENAI_API_KEY` through your environment before starting either process. Agent actions require model support for tool calls.

## Scope and privacy

- The commands above cover the text gateway only. The live routes expect a separate local service on port 8765. Model weights, hardware-specific dependencies, reference audio and deployment files are excluded.
- Keep services on loopback. The experimental workbench has file-reading tools. The configured model provider receives prompts and tool context. Use synthetic examples and avoid sensitive media.
- This is a source release. The clean installation and hardware paths have not been revalidated for this snapshot. No latency or production-readiness claims are made.

[Apache License 2.0](LICENSE) covers the project code. Obtain model weights and dependencies under their respective terms.
