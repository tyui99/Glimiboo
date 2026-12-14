![Glimiboo · Voice + Canvas](docs/readme/glimiboo.svg)

**Show the AI where you got stuck, then try the idea yourself.** Glimiboo brings voice, screen sharing and text into one conversation. An interactive page opens beside the chat, so you can change a parameter and ask about the result without losing your place.

Take the claim that a cache saves computation. Which work does it save? As the slider moves in the demo, green blocks show what the model reuses. Purple marks the new input.

[中文](README.zh-CN.md) · [Run locally](#run-locally) · [Voice and vision](server/duplex_engine.py) · [Tool calling](server/agent_runner.py)

![A question about KV cache becomes a slider. Green blocks show reused keys and values, purple marks the new position.](docs/readme/canvas.webp)

*Captured in the [chat frontend](web/public/app.js) with a scripted reply and a sample HTML widget. Both clips use simulated API responses. Timing is illustrative.*

## From conversation to canvas

**Stay in the conversation.** The experimental [live runtime](server/duplex_engine.py) accepts microphone audio and camera or screen frames. Spoken and typed turns share session context, so you can follow up in text. Live input needs a separate runtime.

**Try the explanation.** Choose a card for a structured summary or an interactive page for a small experiment. The [canvas](web/public/app.js) keeps separate tabs for each result.

**Revise one step.** In Studio, make “reuse previous results” precise. Keep the first card intact, change the second, then undo and redo the edit.

![Studio edits the decoding step of a two-card note, saves, undoes and redoes the change.](docs/readme/studio.webp)

*The [Studio frontend](web/public/studio.js) opens a separate sample document. The HTML widget above is independent of this document.*

## Run locally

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

Open [chat](http://127.0.0.1:8780/). Enter a topic and choose **卡片** for cards or **交互页** for an interactive page. Results depend on the model. Provide `OPENAI_API_KEY` via the environment if required. Agent actions require a tool-capable model.

[Studio](web/public/studio.js) needs a document in the same browser session. The [document API](server/public_app.py) creates one with `POST /api/doc`. Use the returned `doc_id` in `/studio?doc=<doc_id>`. A bare Studio URL has no document to edit.

## Scope and privacy

- These commands start the text and canvas services. Live audio and video need a separate service on port 8765. Model weights, reference media and hardware dependencies are excluded.
- Keep services on loopback. The experimental workbench includes file-reading tools. Prompts and tool context go to the configured model provider. Use synthetic data.
- This release has not been revalidated on a clean installation or on accelerator hardware.

[Apache License 2.0](LICENSE) covers the project code. Models and dependencies have separate terms.
