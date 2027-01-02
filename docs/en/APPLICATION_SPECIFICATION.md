# PiCar-X Agentic AI Controller Specification

## 1. Overview

This document defines the current specification of the PiCar-X control application, which consists of a Python GUI on a local PC and a Rust API server on a Raspberry Pi.

The system provides:

- Natural-language chat using Gemini or Ollama
- Control of the PiCar-X car on the Raspberry Pi
- Distance measurement with the ultrasonic sensor
- Automatic camera image capture and display in the GUI
- Speech playback with local TTS on the Raspberry Pi

The Python GUI passes the battery level and other state to the agent on every turn, and stores conversations, facts about people and events of the car in SQLite. Voice input uses the PC's built-in microphone: press the button once and speak, and the speech is sent automatically when you finish. ReazonSpeech on the PC transcribes it (the car's USB microphone is not used for conversation, §3.7). The target specification and the implementation status are in [§13](#13-target-specification-of-the-conversation-agent-and-implementation-status).

> [!NOTE]
> - For the development roadmap and progress of the whole project, see [ROADMAP.md](ROADMAP.md).
> - For end-to-end (E2E) autonomous driving and the MLOps pipeline, see [E2E_SPECIFICATION.md](E2E_SPECIFICATION.md).
> - For open issues see §6 of [ROADMAP.md](ROADMAP.md), and for the design of the two chat windows see [CHAT_DESIGN.md](CHAT_DESIGN.md).

The screens can be switched between Japanese and English ([§10](#language-of-the-screens)). The robot's conversation is in Japanese. This document uses the English names of the screens, and quotes what is said to or by the robot as it is, in 「」 or code formatting, with an English gloss.

## 2. System structure

```mermaid
flowchart TD
    subgraph PC["Local PC (Python 3.11 or later / uv)"]
        UI["GUI (PySide6 / app.py)"]
        Graph["LangGraph Agent (graph.py)"]
        Tools["Tools<br>(Drive / Sensor / Memory / Look)"]
        Speaker["Speaker (speech)"]
        Voice["Voice input (ReazonSpeech + Silero VAD)"]
        Memory[("Memory (SQLite + FTS5)")]
        Client["PicarxClient (HTTPX)"]
        LLMFactory["LLM Factory (llm_factory.py)"]
    end

    subgraph LLM["LLM providers"]
        Gemini["Gemini API (Cloud)"]
        Ollama["Ollama (Local :11434)"]
    end

    subgraph Pi["Raspberry Pi (Rust / Axum Server :8080)"]
        API["Axum HTTP API (/api/*)"]
        Safety["Reflex loop (about 40 Hz)<br>obstacles, drops, TTL, emergency stop"]
        TTS["TTS module (tts.rs)<br>(Open JTalk / eSpeak)"]
        Cam["Continuous camera stream (rpicam-vid)"]
        HW["PiCar-X hardware<br>(motors / servos / sensors / speaker)"]
    end

    UI --> Graph
    UI --> Voice
    UI --> Speaker --> Client
    Graph --> Tools
    Graph --> Memory
    Tools --> Client
    Tools -- "look (image description)" --> Ollama
    Graph --> LLMFactory
    LLMFactory --> Gemini & Ollama

    Client -- "POST /api/drive/*" --> API
    Client -- "POST /api/audio/speak" --> API
    API -- "Snapshot (Base64 JPEG)" --> Client
    API -- "Distance and sensor values" --> Client

    API --> Safety
    Safety --> HW
    API --> TTS --> HW
    API --> Cam
```

### 2.1 PC side

- Language: Python 3.11 or later (the development environment is pinned to 3.13 in `.python-version`)
- GUI: PySide6
- LLM control: LangChain / LangGraph
- HTTP client: HTTPX
- Settings file: `.env`
- Entry point: `python -m src.gui.app`
- Voice input: `uv sync --extra voice` installs `sherpa-onnx`, `faster-whisper` and `sounddevice`

Main source files:

- `python/src/gui/app.py`
- `python/src/config.py`
- `python/src/llm_factory.py`
- `python/src/files.py` (replacing files. Used when writing things that must not be lost: maps, manual labels, visit records, model approvals, gate test results, conversations, job records and so on. If writing stops partway the previous content remains, and on Windows it retries for up to 1 second while another program has the file open)
- `python/src/picarx_client/client.py`
- `python/src/agents/graph.py` (the Gemini agent)
- `python/src/agents/local_agent.py` (the local LLM agent)
- `python/src/agents/research_agent.py` (the NeuraCPU agent), `utterance_rules.py` (decisions about utterances made without an LLM), `answer_checks.py` (checking evidence and answers)
- `python/src/behavior/` (behavior management: intents, estimating the current place, verifying arrival, priorities, tests in simulated homes, §13.5.1)
- `python/src/agents/motion_guard.py` (instructions with no clear direction and dangerous instructions, §13.6), `motion_request.py` (checking that a motion was requested), `face_user.py` ("look at me", §13.6)
- `python/src/agents/place_talk.py` (talk about places), `python/src/agents/learning_talk.py` (talk about learning status)
- `python/src/facts/` (the facts layer: car state, MLOps overview, learning status. Used by the Control Center and the conversation agents)
- `python/src/operator_chat/` (the operator chat: answers in the Control Center's chat panel)
- `python/src/memory/store.py`, `python/src/memory/events.py` (memory)
- `python/src/voice/speaker.py` (speech), `python/src/voice/breath.py` (adding commas), `python/src/voice/listener.py` (voice input)
- `python/src/vision/local_vlm.py`, `python/src/tools/vision_tool.py` (recognizing camera images)
- `python/src/metrics/turn_timing.py`, `python/src/metrics/turn_report.py` (measuring response times)
- `python/src/neuracpu/` (only the parts that connect to NeuraCPU, a separate repository), `python/src/chat_eval/` (evaluating conversation)

The direction of imports between packages is fixed: a lower layer never imports a higher one (checked by `python/tests/test_layers.py`). When unsure where new code belongs, use this table. If a lower layer needs something from a higher one, move the shared part down or pass the function in from the caller. The same test checks that screens and checks that neither converse nor train (the data viewer, launcher, Control Center, gate test and so on) do not import `torch` or `langchain_core`, because those take several seconds and a lot of memory to load.

| Layer (top is the screen side) | Packages | Role |
|---|---|---|
| 9 | `gui` | Screens (the Qt conversation and manual control window, the launcher, the Control Center) |
| 8 | `chat_eval`, `llm_eval`, `llm_benchmark` | Evaluating conversation. Never imported by running code |
| 7 | `operator_chat` | The Control Center's operator chat |
| 6 | `agents` | Talking with the robot, and the documents it searches (`agents/knowledge/`) |
| 5 | `facts`, `behavior`, `tools` | Facts from records and documents, behavior management, tools used by the LLM |
| 4 | `e2e` | Driving, data, training, places. Its Qt screens share their look through `qt_theme` |
| 3 | `vision`, `voice`, `memory` | Camera recognition, voice, memory |
| 2 | `picarx_client`, `neuracpu` | Communication with the car (Pi) and the search engine |
| 1 | `config`, `local_settings`, `models`, `llm_factory`, `llm_setup`, `token_optimizer`, `metrics`, `qt_theme`, `workflows`, `i18n` | Used from anywhere: settings, data shapes, the look of screens, the list of tools, the language of the screens |

### 2.2 Raspberry Pi side

- Language: Rust
- HTTP server: Axum
- Hardware control: rppal / the PiCar-X implementation
- API port: `8080`
- Entry point: `rust/src/main.rs`

Main source files:

- `rust/src/api/mod.rs`
- `rust/src/api/handlers.rs`
- `rust/src/api/hardware.rs`
- `rust/src/tts.rs`
- `rust/src/health/` (self-diagnosis and spoken notices, §2.3)
- `rust/src/recorder.rs` (recording before and after safety stops and interventions, §4.5.2 of [E2E_SPECIFICATION.md](E2E_SPECIFICATION.md))

The Pi executable only starts the API server (`./picar-x-rust`). The Python GUI and the E2E tools connect to it, and the LLM runs on the Python side. The old Rust GUI (`--gui`) with its LLM, conversation memory and recording on the Pi was removed on 2026-11-07.

If hardware initialization fails, the API server exits with an error. To start with a mock for development, set `PICARX_ALLOW_MOCK=1` explicitly.

### 2.3 Self-diagnosis on the Pi

The driving server on the Pi measures its own state every 5 seconds (`rust/src/health/`). It works without the PC. The result is at `GET /api/health`.

The following stop driving, in every direction; drive commands are refused with 409 and a `reason`. The stop and release values are apart and the duration counts too, so a momentary value neither stops nor restarts the car.

| Reason | Stops when | Releases when | Why this value |
|---|---|---|---|
| `overheated` | CPU at 82°C or more twice in a row | 75°C or less for about 10 s | The Pi 5 starts slowing down at 80°C and slows sharply at 85°C |
| `low_voltage` | "Under-voltage now" from `vcgencmd get_throttled` twice in a row | Gone for 30 s | If driving continues the power fails, and logging and the safety functions stop too |
| `battery_empty` | Battery below 6.8 V for about 15 s | 7.1 V or more for about 15 s | The voltage at which the remaining charge is estimated as 0%. Voltage recovers a little after stopping, so it does not drive until it rises by 0.3 V |

- A battery below 5 V is taken to mean "no battery" (running on a desk from USB power) and does not stop the car
- When a value cannot be read, the current decision does not change. An unreadable value alone does not stop the car, nor does it release a stop
- Autonomous driving ends on an empty battery or low voltage (waiting does not help). On overheating it waits until the Pi cools down
- `PICARX_DISABLE_HEALTH_GUARD=1` only measures and reports, without stopping the car. It is a way out when a faulty sensor stops the car wrongly
- `warnings` lists things that do not stop the car but deserve attention: `hot`, `cpu_limited`, `undervoltage_occurred`, `disk_low` (less than 1 GB free), `memory_low`, `wifi_weak` (below -75 dBm)

Spoken notices (TTS on the Pi, `health/notice.rs`). If several occur at once they are spoken one at a time, most important first.

| Notice | Condition | Repeats |
|---|---|---|
| Why driving stopped | The table above | Every 3 minutes |
| Battery low (can still drive) | Below 7.15 V for about 15 s (the voltage at which the battery light on the Robot HAT goes out) | Every 10 minutes |
| Not connected to the PC | No authenticated request and nobody receiving the camera stream for 30 s. A command that has finished its work says so on exit (`/api/health/goodbye`), so that does not count as a lost connection | Once per disconnection |
| Waiting for the PC | No request at all in the 60 s after startup | Once per startup |

The driving loop's headroom and the sound volume have been checked on the real car (by 2026-12-30). Whether the battery and temperature thresholds are right has **not been checked yet**. Headroom is measured with `src.e2e.pi_headroom`.

## 3. GUI specification

### 3.1 Screen layout

The window is called “Talk and drive manually”. It has a bar at the top and two columns. Once a style is applied, Qt no longer draws the arrow of a selection box, so the arrow is added with `src/assets/arrow_down.svg` (without it, people cannot tell that the box offers choices). The look is shared with the other screens (`src/qt_theme.py`, the same colors as the Control Center).

Top bar (visible however far you scroll):

- State of the car (the table in §5, shown by color and text. Until the car has answered it says “Checking the car…” and never claims to be safe)
- Emergency stop button

Left column (fully visible at the initial window size; scrolls when the window is smaller):

- The car now (camera image, distance ahead, floor, battery)
- Manual control (▲▼ forward and backward, ◀ ▶ ● steering, the result of the press or why it cannot move, release the emergency stop, calibrate the floor). The emergency stop itself is only in the always-visible top bar

Right column:

- AI model (choosing the LLM)
- Conversation history (text is shown as written, keeping line breaks. The screen's wording is collected in `src/gui/messages.py`. For failures it gives the reason and what to do next)
- Input box, send button, “🎤 Press to talk”

### 3.2 Choosing a model

The current model presets are:

| Displayed model | Internal model ID | Use |
|---|---|---|
| Gemini Flash | `gemini-3.8-flash` | Ordinary conversation and control. 20 requests a day on the free tier |
| Gemini Flash-Lite | `gemini-3.5-flash-lite` | Default. Low cost, low latency |
| Gemini Pro | `gemini-3.1-pro-preview` | Advanced reasoning |
| Ollama Local | `ollama/qwen3.5:4b-text` | Local LLM (on the PC's CPU). The fallback when Gemini is unavailable. After pulling `qwen3.5:4b`, create it with `uv run python -m src.llm_setup` |
| NeuraCPU | `neuracpu/qwen2.5-3b` | Runs on the PC's CPU alone and answers by searching local documents and the web automatically (§3.10) |

Changing the model rebuilds the LangGraph graph. At startup the selection shows the default model (Flash-Lite).

The default model is Gemini, and chat content is sent to the Gemini API (intended use; D-3 in the ROADMAP). The instructions also include the screen description section of `picarx_profile.md` and the parts of the self-introduction that are also true when speaking through Gemini (fitted sensors, abilities; `profile.gemini_facts`), added by `router_prompt` in `graph.py`. This lets it answer where the emergency stop button is, or 「体に何のセンサーが付いてるの？」 ("what sensors do you have?").

Questions outside this window's scope (how to use other screens, managing models and data, driving records, the current specification) are redirected with 「それは、Control Center のチャットで聞いてください。」 ("please ask that in the Control Center's chat") (`agents/window_guide.py`; the split is in 1.2 of [CHAT_DESIGN.md](CHAT_DESIGN.md)).

- The responsible window is decided by comparing the character sequences of the utterance with example sentences for both windows (about 640, `agents/window_examples.py`). When the search server supports `POST /embed` and is ready, semantic similarity is added for every AI (`agents/window_meaning.py`. Utterances are not sent outside the PC or kept in a file. The embeddings of the examples are in `data/neuracpu/window_examples.npz`). Even when an AI other than NeuraCPU is chosen, the GUI starts the search server alone in the background (it does not load the local LLM, and uses about 0.9 GB of memory). While it is preparing, the decision uses character sequences only, without waiting. If a question is clearly out of scope, every model redirects without calling the LLM. This is checked after talk about places and learning status. Emergency stop, this screen and past conversations are never redirected
- For unclear questions, Gemini redirects by following the similar examples in its instructions (described below). With the local LLM and NeuraCPU, if the LLM answers about this car or its development without using documents, that answer is discarded and replaced with a redirect. NeuraCPU also redirects when the section it found describes another screen and when the documents have no answer
- Some phrasings are not redirected and get a made-up answer (measurements are in 5 of CHAT_DESIGN)
- When a single classifier (`agents/intent_judge.py`, with 999 examples of 13 types in `agents/intent_examples.py`) is confident, its type replaces the rules for three decisions: redirecting to the operator chat, whether the question is about this car, and whether to answer from current state values. Confidence is set by the score margin (between first and second) at which the error when choosing that type is 5% or less in cross-validation of the examples; it is recalculated in the background when the examples or the embedding model change (`data/neuracpu/intent_examples_limits.json`). Without embeddings (for example while the search server is preparing) it is never confident. Even when confident, it does not decide driving and stopping, and a driving instruction is not redirected even if the classifier says so. When it is not confident, the rules decide as before. The environment variable `PICARX_INTENT_DECIDES=0` goes back to recording only (3.1 in [CHAT_DESIGN.md](CHAT_DESIGN.md))
- Instead of fixed sentences about topics to redirect and general knowledge, Gemini's instructions contain the five examples closest in meaning to the current utterance, taken from the same classifier's examples, with how to handle that type (redirect to the operator chat, answer from its own knowledge, and so on) (`agents/chosen_examples.py`). A phrasing it gets wrong is fixed by adding to the examples, not to the instruction text. When examples cannot be chosen (the classifier is preparing) and with `PICARX_CHOSEN_EXAMPLES=0`, the earlier fixed sentences are used (3.2 in [CHAT_DESIGN.md](CHAT_DESIGN.md))

For replies from any model, the following mistakes are stopped without relying on the AI.

| What is stopped | How | Code |
|---|---|---|
| Wrong dates, weekdays and times | Answered from the PC's clock without calling the LLM. If the LLM states a different date it is replaced | `agents/clock.py`, `agents/claims.py` |
| Reporting things it did not do ("I took a picture", "I remembered it", "I moved forward", "I can see it", "I scanned it") | Only replies made without a tool are checked, and replaced with a statement that it was not done | `agents/claims.py` |
| Values it did not measure (distance driven, speed), and statements about its own build made without reading documents ("I use an RTX 4090") | Answers that it was not measured, or redirects to the operator chat | `agents/claims.py` |
| Memories it was never told ("do you remember where I said I was traveling?") | If it answers with words found in neither memory nor the current conversation, it says it cannot recall (NeuraCPU) | `SHARED_PAST` in `agents/research_agent.py` |
| Statements about this car's build or abilities that are not in the documents ("it weighs about 3 kg", "the warranty is one year") | Whether the question is about this car is decided by semantic similarity to examples (315, `agents/self_examples.py`), and it is answered from the documents only. Otherwise the reply is "it is not in the documents, so I don't know" or a redirect (NeuraCPU). When Gemini answers without a tool, the reply is replaced in the same way if it contains a name or number found in none of the documents given (facts from the self-introduction, the screen description), the reference information (current state, memory) and the question (`self_question.new_words`). If there is none, the AI on the PC (the same model as NeuraCPU conversation) is asked, yes or no, whether the content can be said from those documents and the reference information, and the reply is replaced if it cannot (`agents/graph.checked_about_me`, `self_question.supported`). While waiting for Gemini, the AI on the PC reads the evidence in advance; if the model is not loaded in time (for example on the first question) it is not waited for. In that case, when there is no answer within 8 s, and with `PICARX_MODEL_CHECK=0`, the reply is replaced if fewer than 15% of its character trigrams also appear in the documents and the reference information. Without the search server, only clear questions such as "your weight" are recognized | `agents/self_question.py` |
| Numbers or names not in the documents (NeuraCPU answering from local documents or memory) | The answer is discarded and one sentence of the evidence is given as is. If there is none, it says it does not know | `agents/answer_checks.py` |
| Driving because of a story about the past ("I ran at the sports day and came first") | Not treated as a driving instruction (local LLM and NeuraCPU) | `NOT_A_REQUEST` in `agents/local_agent.py` |
| Erasing memory nobody asked to erase | Nothing is erased without words such as 「忘れて」 ("forget") or 「消して」 ("erase") (local LLM and NeuraCPU) | `FORGET_WORDS` in `agents/local_agent.py` |

A request to Gemini is cut off after 20 seconds, and the library does not retry. When Gemini cannot answer, the fallback order is:

1. On congestion (503), no response, or the free-tier limit (429), ask `gemini-3.5-flash-lite` instead. This step is skipped when Flash-Lite is the chosen model
2. If that fails too, and on a lost connection or an API key error, answer with the local LLM. The chat shows “Gemini is not available, so the AI on this PC will answer…”
3. The switch lasts for that turn only. The next turn tries the chosen model again

429 `RESOURCE_EXHAUSTED` means the API quota is exceeded, and the application cannot raise the quota. The time limit for the whole agent is 60 seconds with Gemini and 120 seconds with the local LLM.

### 3.3 Chat processing

An ordinary message is processed as follows.

1. Show the user's input in the GUI and stop any reply being read aloud (`Speaker.interrupt()`). Voice input is transcribed when you finish speaking (or release “🎤 Press to talk”) and joins the same flow here
2. An instruction that only asks to stop, such as 「止まって」 ("stop"), stops the car without the LLM. The same goes for the imperative and inviting forms (「止まれ」「止まりましょう」「止まろう」). Words that can mean something else, such as 「待って」 ("wait"), 「待て」, 「止めて」, 「動くな」 ("don't move") and 「危ない」 ("watch out"), stop the car when they are the whole utterance (`agents/stop_intent.py`)
3. Add it to the conversation history as a `HumanMessage`
4. Run the agent. Gemini is a single agent that goes back and forth between the LLM and tools; the local LLM has a dedicated agent that decides actions in JSON. Fetching the car state for Gemini is cut off after 1 second. If the last attempt could not connect, it is cut off after 0.3 seconds, but only for utterances unrelated to the car. If Gemini returns an empty reply after using a tool, a reply is built from the tool's result
5. Extract the text from the latest AI message and show it in the GUI
6. `Speaker` sends the text to read aloud to the Pi's TTS API, sentence by sentence
7. Save the utterance and the reply in the memory DB (talk about places is not saved; 3.9)

All speech goes through `Speaker`. The LLM has no speech tool; the agent's reply is read aloud. The Pi generates the second sentence while playing the first, so speech starts sooner.

Reading aloud stops in the following cases. Sentences that the Pi finishes generating after the stop are not played.

- When a new message is sent, or “🎤 Press to talk” is pressed
- When the emergency stop button is pressed

Conversation memory survives a restart. The history inside the agent process disappears when the application exits.

When the history exceeds 10 messages, the newer half is passed to the LLM as is and the older part as one line per utterance (up to 50 characters, with "…" where cut) (`src/token_optimizer.py`). Tool results and replies that only called a tool are left out (the following reply puts them into words). Spoken utterances are short, so the LLM is not used to summarize them (the wait would be added to the conversation; summaries for recalling later are in §13.4). In a conversation that moves the car 20 times, the older history sent each time went from 2,422 to 940 characters (2026-12-23).

When a Gemini 3.x response is an array of text blocks, only the elements with `type == "text"` are extracted and shown. Signatures and metadata are not shown.

### 3.4 Direct speech commands

The following inputs do not go through Gemini; `Speaker` calls the TTS API on the Pi.

| Example input | Spoken text |
|---|---|
| `喋って` ("speak") | `こんにちは。PiCar-Xです。` ("Hello. I'm PiCar-X.") |
| `喋って こんにちは` | `こんにちは` |
| `喋って「おはようございます」` | `おはようございます` |
| `しゃべって...` | The given text |
| `話して...` | The given text |
| `発話して...` | The given text |

Direct speech does not use the Gemini API, so it does not consume the Gemini quota.

### 3.5 Preventing chat history errors

When an LLM call fails, the unfinished user utterance is removed from the conversation history. This keeps Gemini's function call turn order intact when the message is sent again.

### 3.6 Questions about what it sees

The flow when asked what it sees now, such as 「何が見える？」 ("what can you see?"). Images never leave the PC.

1. The GUI decides from set phrases whether this is a question about seeing (`is_look_question`). Phrases such as "what can you see", "what's in the picture", "how do things look around you", "look around" and "on the camera" match. Talk about the past ("a while ago", "yesterday") is excluded because memory answers it
2. If it matches, it immediately says 「見てみます。」 ("let me look"). Ordinary conversation has no such filler because it felt unnatural (2026-11-07)
3. At the same time it starts looking without waiting for Gemini's decision (`LocalVision.prefetch`). For requests to look after moving ("go forward and then…", "turn and…") it does not look in advance, because the image would be from before the move. An advance result not used within 20 seconds is discarded
4. It takes one image from the Pi (320×240, JPEG) and passes it to the VLM (`qwen3.5:4b`) running in Ollama on the PC. The instruction is to answer in one or two Japanese sentences with only what is in the image, and to say "I can't tell" for anything unclear
5. With Gemini, only the description text is passed as the result of the `look` tool, and Gemini writes the reply. With the local LLM, the VLM's sentence is used as the reply without going through the LLM

For questions containing "around", "look around" or "left and right", the camera turns to 50° left, center and 50° right without moving the wheels, takes one picture each (`look_around`), and passes them one by one to the VLM, asking for up to three object names. The left and right in "on the left I can see…" are added by the PC, not the VLM (when asked about left and right on one combined image, the answer changed every time). Only images taken after the direction has settled are used, and the camera always returns to the center at the end. If the Pi refuses, for example while driving, or the Pi's server is old, it says it could not turn the camera and looks only ahead. In a real room it took 22–41 seconds (mostly within 30; on the PC's CPU, 2026-12-29). Large objects got the same answer both times, but answers about small objects and dark directions vary. 「見回ってきて」 ("go and look around") means driving around (M5), so it is not included here.

Loading the VLM takes about 5.6 seconds, so when 6.5 GB or more of memory is free it is loaded at GUI startup and kept for 30 minutes (`LocalVision.warm_up`). It uses about 3.2 GB. With less free memory, loading in advance does not make the first image faster and slows down the conversation AI, so it is loaded when needed. It is loaded with the same `num_ctx` as when looking; a different value makes Ollama reload it. Gemini's `look`, the local LLM agent and the GUI's advance look share the same `LocalVision`.

The VLM misses thin objects, so it is not used to decide whether it is safe to drive.

### 3.7 Voice input

- Press “🎤 Press to talk” once to start recording with the PC's microphone; when you finish speaking it stops and sends automatically (`SpeechEnd`). Press again to send what has been said so far. If there is no voice within 6 seconds of pressing, recording stops and it tells you. It sends after 30 seconds at the latest
- When held down (longer than 0.4 seconds), it records until you release and then sends. Pausing to think does not cut you off
- The end of speech is found by checking the last 3 seconds every 0.1 seconds with Silero VAD (included in faster-whisper, so nothing more to download), and deciding after 0.8 seconds of silence following speech. The threshold is 0.3. In 90 samples of synthesized speech, none were cut off partway, and the end was noticed about 1.0 second after speech ended (1.1 at most). With a real voice, short phrases were sent without being cut off all three times. Long sentences and speech with pauses have not been measured yet. How it was sent is recorded in `sent` (`auto` / `button`). When sent automatically, `stt_sec` includes the 0.8 seconds of waiting
- Pressing once makes the reply slower than hold-and-release by the roughly 1 second spent waiting for the end of speech. To stop in a hurry, use the emergency stop button
- Transcription uses ReazonSpeech on the PC (Japanese only, CPU). Audio is neither saved to a file nor sent to the cloud. The environment variable `PICARX_WHISPER_MODEL` switches to Whisper
- ReazonSpeech receives 0.5 seconds of silence before the voice (`LEAD_SILENCE_SECONDS`, 2026-12-31). The microphone takes 0.14–0.24 seconds to open after the button is pressed, so speaking immediately cuts off the beginning and leaves no silence before it. Without the added silence, 「止まって」 ("stop") sometimes became 「待って」 ("wait") or 「決まって」 ("decided"). Over 45 synthesized samples of 「止まって」 with 0–0.1 seconds cut from the beginning, those recognized as a word that stops the car rose from 18 to 43. When more than 0.15 seconds is cut, only one in three is recognized even with the silence
- A recording that is too short or too quiet is not transcribed, and it tells you so
- With Whisper, common phrases are passed as a hint (`initial_prompt`). Without the hint, 「止まって」 sometimes became 「ご視聴ありがとうございました。」 ("thank you for watching"). When speech cannot be made out, the hint itself may come out, so it contains no instruction to move (only 「止まって」, questions about seeing, and questions about the battery)
- The transcription model and the end-of-speech model are loaded in a separate thread at GUI startup

### 3.8 Measuring response time

For every turn, the GUI records the time from the end of input (sending, releasing “🎤 Press to talk”, or the end of speech when sent automatically).

| Record | Meaning |
|---|---|
| Transcription | Voice input only |
| Filler | When 「見てみます。」 starts playing |
| Stop | When the stop command from 「止まって」 reaches the Pi |
| Reply written | When the agent finishes writing the reply |
| Reply starts playing | When the Pi has turned the first sentence of the reply into audio and put it in the playback queue |

- Each turn's values are shown in the chat in light text (for example “reply written 1.2 s”)
- The content of the conversation is not saved. Only the type (`llm`, `look`, `stop`, `speech_command`), the model that actually answered, the kind of input and the times are appended to `python/data/turn_timings/timings.jsonl` (not tracked by git)
- Turns with the robot also record the utterance type `intent` decided by the single classifier (`agents/intent_judge.py`) and the margin between the first and second scores, `intent_margin`. When the classifier was not confident, its type is not used for the reply. Comparing it with `route`, the path the rules took, shows how much can be left to the classifier (3.1 in [CHAT_DESIGN.md](CHAT_DESIGN.md))
- Turns in the operator chat (Control Center) go to the same file with the window field `surface` set to `operator`. In summaries the type is prefixed with `operator:` and is not counted toward the targets below. Turns answered by NeuraCPU record, for every LLM call, the seconds spent loading, reading and writing and the token counts in `llm` (the question and answer text are not kept)
- Summarize with `uv run python -m src.metrics.turn_report`. It gives the median and 90th percentile per type, model and input. With `--by-intent` it gives counts for each combination of the path the rules took and the classifier's type

Targets (decided on 2026-11-07):

| Type | Target | Measured (2026-11-07) |
|---|---|---|
| 「見てみます。」 for questions about seeing, and stopping | Within 0.5 s | 0.2 s |
| Typed conversation | Median time until the reply starts playing within 5 s | 4.7 s (Gemini Flash-Lite) |
| Spoken conversation | Median within 6 s, 8 s at the latest | 5.5 s, 6.9 s at most |
| Questions about seeing | Within 8 s | 8.2 s |

With automatic sending, 「止まってください」 and 「止まって」 reached the car as a stop 1.5 and 1.1 seconds after the end of speech (2026-12-31). This includes the 0.8 seconds used to decide the end of speech, so it misses the 0.5-second target. Pressing the button again when you finish speaking sends without waiting. Utterances consisting only of "～まって", such as the easily misheard 「決まって」, also stop the car. To stop in a hurry, use the emergency stop on the screen.

### 3.9 Talk about places

Talk about places, such as 「ここはキッチンだよ」 ("this is the kitchen"), is answered by `PlaceTalk` (`src/agents/place_talk.py`) without calling the LLM whichever model is chosen, and saved in the place graph (`places/graph.py` in E2E_SPECIFICATION).

| Example utterance | Behavior |
|---|---|
| "This is the kitchen", "call this place the study" | Remembers it and makes it the current place. If the name is known, only the current place changes |
| "This is the research base", "we've come to the living room" | When it is unclear whether this is a room name, or whether the car itself has come, it asks 「覚えますか？」 ("shall I remember it?") |
| "Where are we?" | Gives the last place it was told and the time, and adds that it may be wrong if the car has moved since |
| "Which places do you know?", "do you know the kitchen?" | Lists the places it remembers and the places not to enter separately |
| "Don't go into the bathroom", "you may go into the bathroom" | Sets or removes a no-entry mark |
| "We also call the kitchen the galley", "rename the kitchen to galley" | Adds another name, or renames |
| "Forget the kitchen" | Confirms, then erases |
| "Go to the kitchen", "patrol the house" | Says it cannot do that yet and does not drive (§13.5.1) |

- 「はい」 ("yes") counts only as the utterance right after the confirmation, within 60 seconds
- The car cannot recognize places by itself. It only remembers no-entry marks and does not stop when it gets close. Its replies say so
- When the local LLM tries to remember, as the "current place", something phrased in an unexpected way, it is not stored as a conversation fact but confirmed as a place
- Place names are not sent to Gemini (D-10 in the ROADMAP). Talk about places and the replies are left out of the history passed to Gemini and of the memory DB. An utterance that does not match the set forms is sent to Gemini as ordinary conversation
- If the place graph file is corrupted, it says it cannot read or write it and does not overwrite the file

### 3.10 Document and web search (NeuraCPU)

With "NeuraCPU" chosen as the model, `ResearchAgent` (`src/agents/research_agent.py`) answers on the PC's CPU alone. For each utterance it decides by itself between driving, memory, camera, small talk, searching local documents and searching the web.

**Boundary with NeuraCPU**: NeuraCPU is a separate repository that handles search and evidence extraction. PiCar-X does not import its modules and uses only the contract below. Conversation flow, personality, memory, voice and driving decisions belong to PiCar-X.

| Contract | Content | PiCar-X side |
|---|---|---|
| Search | `GET /health`, `POST /search`, `POST /embed`. 127.0.0.1 only. `/embed` and the web `min_dense` (0.55) are used only when `features` in `/health` contains `embed` and `web_score` | `src/neuracpu/client.py` |
| Startup | `uv run --project <NeuraCPU> --no-sync python -m neuracpu serve`. Started when needed, and stops when PiCar-X exits. With `NEURACPU_URL` set, it only connects | `src/neuracpu/launcher.py` |
| Registering models | `python -m neuracpu ollama-register`. Called only when Ollama does not have the decision model | `src/neuracpu/ollama_model.py` |
| Search settings | Documents to search, chunks, thresholds. Passed with `--profile` at startup | `configs/knowledge_search.toml` |

**How it answers**:

- Clear driving instructions, greetings and talk about names are handled without an LLM. Obvious document questions are searched without waiting for the decision LLM
- Decisions and document answers use `neuracpu-qwen2.5-3b`; general knowledge and conversation use `qwen3.5:4b` (the same model as image recognition, to avoid reloading)
- If a document answer contains a number that is not in the evidence, it is replaced with a quoted sentence of the evidence, or it says 「確かな答えは見つかりませんでした」 ("I could not find a reliable answer")
- For things that must be looked up, such as weather and news, it does not answer from the model's knowledge when the web cannot be searched
- Only the search terms of a web search are sent outside. Document contents and conversation history are not

**When search is unavailable**: driving, stopping, general knowledge and greetings work as usual. For document and web questions it reads a short sentence for the cause aloud and shows the detailed reason only on the screen.

| Kind (`src/neuracpu/errors.py`) | State | Spoken |
|---|---|---|
| `not_configured` | The location or URL is not set or not usable | 検索の設定がないので、調べられませんでした。 (search is not set up) |
| `start_failed` | Cannot start, or not ready within 600 s | 検索の準備ができず、調べられませんでした。 (search could not get ready) |
| `starting` | Preparing (building the index and so on) | 検索の準備ができたら、お答えします。 (it answers once search is ready) |
| `unavailable` | Cannot connect | 検索につながらず、調べられませんでした。 (could not connect to search) |
| `timeout` | No reply within 15 s | 検索に時間がかかりすぎたので、調べられませんでした。 (search took too long) |
| `incompatible` | API version mismatch | 検索の仕組みの版が合わず、調べられませんでした。 (the search version does not match) |
| `server_error` | Search failed while processing | 調べられませんでした。 (could not look it up) |

**Evaluation**: run in `python/`. The car does not move. Results stay in `data/neuracpu_bench/` (not in git). Stop other CPU-heavy work while measuring.

| Command | What it measures |
|---|---|
| `uv run python -m src.chat_eval.agents --agents local,neuracpu` | Correctness and response time (compared with the earlier local LLM) |
| `uv run python -m src.chat_eval.routing --conversation` | Correctness of action decisions |
| `uv run python -m src.chat_eval.surfaces --agents neuracpu,gemini` | For each chat window, correctness on questions to answer and questions to redirect (M11). `--rescore <result JSON>` scores again without calling the LLM |
| `uv run python -m src.chat_eval.window_guide --meaning` | Correctness of the window decision alone (no LLM, 220 questions). Without `--meaning`, character sequences only |
| `uv run python -m src.chat_eval.self_questions --part test` | Whether it avoids making things up about this car's build and abilities, and does not refuse similar general questions and small talk too often (45 for practice, 70 for checking) |
| `uv run python -m src.chat_eval.state_questions` | Whether the rules answering current battery, distance, floor and ability to drive catch only questions about the current state (no LLM, 80 questions) |
| `uv run python -m src.chat_eval.evidence` | How often the expected words remain in the evidence. Compare before and after changing documents or search settings |
| `uv run python -m src.chat_eval.failures` | Display, speech and driving when search is unavailable |
| `uv run python -m src.chat_eval.record_numbers` | Asks the operator chat questions about numbers in the records (20 for tuning, and another 20 not used for tuning with `--part heldout`) and sorts the answers into the right number, another number from the evidence, a number not in the evidence, or no number (the AI on the PC by default; `--model gemini` uses up to 20 requests per set) |
| `uv run python -m src.chat_eval.doc_answers` | Asks the operator chat document questions (written and spoken forms) and checks for the right value (the AI on the PC by default; `--model gemini` uses 54 requests) |
| `uv run python -m src.chat_eval.summaries --part dev` | Whether conversation summaries keep the main points and do not contradict the conversation (made-up conversations; `--part test` is the sealed set, used only once after a fix) |
| `uv run python -m src.chat_eval.data --write-qa <output.json>` | Exports the PiCar-X questions in the format for NeuraCPU's benchmark |

Changing values in `knowledge_search.toml`, the manual (`manual.html`) or `src/agents/knowledge/` changes how the index is split and therefore the answers, so measure again with `chat_eval/evidence`.

### 3.11 Questions about learning status

Talk about its own driving model is answered by `LearningTalk` (`src/agents/learning_talk.py`) without calling the LLM, whichever model is chosen. Values come from the facts layer (`src/facts/learning.py`), using the same records as the Control Center overview (deployment, gate test, runs).

| Example question | Answer |
|---|---|
| "Which model are you driving with?" | The version in use according to the deployment records, and when it was installed |
| "What are you bad at?", "which side is harder to avoid to?" | The types below the gate test threshold, and the pass rate per type |
| "What are you good at?" | The type with the highest pass rate, and the pass rate per type |
| "Have you improved?" | If there is a gate test comparing with the previous model, the change per type. Otherwise "I don't know yet" |
| "Tell me your learning status" | The version, weak points, number and duration of its own runs, and number of human interventions |

- If `model.onnx` has changed since the test, the test result is not used
- The version in use comes from the PC's deployment records. It does not match if it was changed on the Pi without the PC, so the answer says "according to the records"
- These questions and replies are not sent to Gemini (only the operator chat was approved to send MLOps values; D-10 in the ROADMAP). Like talk about places, they are left out of the history and the memory DB
- It does not handle questions about the AI models used for conversation, comparing or approving models, or missing data

## 4. Camera specification

### 4.1 Current method

After the GUI starts, it calls `/api/camera/snapshot` automatically every second, except while the window is minimized. The image keeps its aspect ratio.

- Image size: `320 x 240`
- Format: JPEG
- JPEG quality: 70
- Transport: HTTP JSON + Base64
- GUI display: a QImage/QPixmap after Base64 decoding

It is an automatic snapshot every second, not continuous video over MJPEG or H.264.

### 4.2 Camera on the Raspberry Pi

The Rust API server streams MJPEG continuously with `rpicam-vid` (or `libcamera-vid` if that cannot start), and `/api/camera/snapshot` returns the latest frame. The camera runs only while there are requests and for 10 seconds after the last one (§7).

When no frame is available, the API returns HTTP 503 and the GUI shows `カメラの画像を取得できません` ("cannot get the camera image") with the reason.

### 4.3 Camera display states

| State | GUI display |
|---|---|
| Right after startup | `カメラに接続しています…` ("connecting to the camera…") |
| Success | JPEG image |
| Failure | `カメラの画像を取得できません: ...` ("cannot get the camera image: …") |

Successful captures are not logged in the chat.

## 5. Sensor specification

`/api/status` is called every 2 seconds to show the distance, floor, battery and state of the car. The screen does not work out whether the car can drive; it shows the Pi's decision (`blocked.forward`) as is.

| State of the Pi | Shown in the top bar |
|---|---|
| Can go forward | `走れます（安全の見張りが有効）` ("can drive; safety monitoring is on") |
| Cannot go forward because of an obstacle | `注意: 障害物が近い` ("caution: obstacle nearby") |
| Cannot go forward for another reason | `前進できません: 理由` ("cannot go forward: reason"; a drop, unknown sensor, battery almost empty and so on) |
| Emergency stop active (also when stopped from another screen) | `緊急停止中（解除が必要）` ("emergency stop; release required") |
| No communication | `車とつながっていません` ("not connected to the car"). Values are `不明` ("unknown"). After an emergency stop it stays `緊急停止中` |

## 6. Manual control specification

The GUI offers these operations.

| Operation | API | Initial value |
|---|---|---|
| Forward | `POST /api/drive/move` | speed 40 (`MIN_MOVING_SPEED`; the car does not move at 30), 250 ms (about 5 cm) |
| Backward | `POST /api/drive/move` | speed 40, 250 ms |
| Steer left | `POST /api/drive/steer` | -30 degrees |
| Steer right | `POST /api/drive/steer` | 30 degrees |
| Center | `POST /api/drive/steer` | 0 degrees |
| Emergency stop | `POST /api/drive/emergency_stop` | Stops immediately. Driving is refused until released |
| Release the emergency stop | `POST /api/drive/emergency_stop/reset` | Does not move the car |

Driving safety is kept by the Pi's reflex loop (about 40 Hz). A command is refused on arrival if there is danger or an unknown sensor value, and while driving the car is stopped by obstacles, drops, TTL expiry and the emergency stop (§4.5 of E2E_SPECIFICATION.md).

Communication runs on an event loop in a background thread, so the GUI stays usable while waiting for the LLM. The emergency stop is sent from a dedicated thread separate from that loop.

## 7. Raspberry Pi API specification

The base URL is set by the environment variable `ROBOT_BASE_URL`. The default is `http://raspberrypi.local:8080`.

| Method | Endpoint | Function |
|---|---|---|
| POST | `/api/drive/move` | Forward, backward, stop. `speed` is 0–100 and `ttl_ms` is 50–1000 (400 if out of range). The Pi stops the car if no further command arrives within `ttl_ms`. On danger, unknown sensor values or an emergency stop it returns 409 with a `reason` |
| POST | `/api/drive/steer` | Change the steering angle |
| POST | `/api/drive/stop` | Normal stop. Later driving is not refused |
| POST | `/api/drive/emergency_stop` | Emergency stop. Refuses driving until released |
| POST | `/api/drive/emergency_stop/reset` | Release the emergency stop |
| GET | `/api/sensor/ultrasonic` | Ultrasonic distance. 503 when unknown. 343.0 when no echo returns |
| POST | `/api/safety/calibrate` | Calibrate the drop threshold on the current floor. 409 while driving, 422 if the value cannot be told from a drop |
| GET | `/api/status` | Battery, sensors (`null` for stale values), drive mode, reason it cannot drive, reflex loop, camera, whether it is speaking (`audio.speaking`), gyro (`gyro`; `present` is `false` if not fitted), and the correction values read at startup (`calibration`; `null` when not on the real car). If the correction values differ from the current version in `configs/body.toml`, the Control Center's connection display, the start of autonomous driving and `m3_check` say so |
| GET | `/api/events?after=<id>` | Safety events (latest 256). Stops by the reflex loop include the time from detection to stop |
| GET | `/api/health` | The Pi's self-diagnosis: why driving is stopped (`fault`), battery level (`battery`: `unknown`, `ok`, `low`, `empty`), cautions (`warnings`), measured values (`sample`; `null` for values that cannot be measured), and time since the last request from the PC (§2.3) |
| GET | `/api/sensor/grayscale` | Grayscale sensor values. 503 when unknown |
| POST | `/api/audio/speak` | Generate TTS and add it to the playback queue. Does not wait for playback to finish |
| POST | `/api/audio/stop` | Stop the speech being played and queued. Sentences still being generated are not played either |
| POST | `/api/camera/pan` | Turn the camera left or right. `angle` is -60 to 60 (positive is right, 0 is straight ahead) and `hold_ms` is 600–10000 (default 5000). Without another instruction within `hold_ms`, the Pi returns it to the center. `settle_ms` in the response is the time until the image settles. 400 if out of range. 409 while driving, during autonomous driving and during an emergency stop (returning to 0 is always allowed). While it is turned, driving returns 409 `camera_turned` |
| POST | `/api/autopilot/start`, `/stop`, `/intent` | Start and end autonomous driving on the Pi, and change the desired direction (body and behavior are in §4.5.1 of [E2E_SPECIFICATION.md](E2E_SPECIFICATION.md)) |
| GET | `/api/autopilot/status`, `/model` | State of autonomous driving; the version in use and the result of the hash check |
| POST | `/api/health/goodbye` | Notice that a command on the PC has finished. Until the next request, the Pi does not say it is not connected to the PC |
| GET | `/api/survey` | Progress of surveying rooms on the Pi alone (`active`, `null` if none), why it ended early (`last_error`), and records the PC has not received yet (`stored`). Item 8 of Phase 3 in E2E_SPECIFICATION |
| POST | `/api/survey/start`, `/stop` | Start a survey (`places` is a list of `id` and `name`, up to 5 rooms; `spots` is 1–20; `start_by` is `voice` (default; takes pictures when a person says 「始めていいよ」, "you can start") or `timer` (proceeds by `first_wait_sec` 5–600 and `next_wait_sec` 5–120)), or quit partway. 400 if out of range; 409 during a survey, while driving, during an emergency stop, and with `voice` when there is no microphone or recognition model |
| GET | `/api/survey/<id>`, `/api/survey/<id>/<image>` | The record's `survey.json` and images. 404 for names not in the record |
| DELETE | `/api/survey/<id>?sha256=…` | Erase a received record. 409 without erasing if it differs from the hash of `survey.json` the PC verified, or while it is being written |
| GET | `/api/camera/snapshot` | The latest frame as Base64 JPEG (fixed at 320×240) |
| GET | `/api/camera/stream` | Continuous MJPEG stream (`multipart/x-mixed-replace`, 320×240, 15 fps) |

Every endpoint requires `Authorization: Bearer <token>` and returns 401 if it is wrong. CORS is not allowed. Communication is not encrypted, so use it only on a trusted LAN. Camera video is not encrypted either.

The camera runs only while someone receives the stream and for 10 seconds after the last request; otherwise it is stopped. Video is never sent outside the Pi automatically.

## 8. TTS specification

### 8.1 Engine

Text containing Japanese is spoken by Open JTalk and everything else by eSpeak NG. Open JTalk uses the `mei` voice if installed, otherwise `nitech-jp-atr503-m001`. The choice of Piper Plus was removed together with the old Rust GUI (2026-11-07).

### 8.2 Processing path

```text
PC GUI
  -> POST /api/audio/speak
  -> Rust detect_language()
  -> Rust generate_tts_file()
  -> open_jtalk or espeak-ng
  -> discarded if /api/audio/stop arrived while generating
  -> PiCar-X play_file() (adds to the playback queue and returns without waiting)
  -> speaker
```

`Speaker` on the PC splits the reply into sentences and sends them in order. Sentences that are too short are joined to the previous one, and long sentences without a full stop are cut at commas. Open JTalk drags the sound when one breath exceeds about 30 morae, so commas are added after particles before sending (`python/src/voice/breath.py`).

### 8.3 Implementation details (`rust/src/tts.rs`)

```rust
pub fn detect_language(text: &str) -> &'static str;
// "ja" if the text contains Japanese characters (hiragana, katakana, kanji), otherwise "en"

pub fn generate_tts_file(text: &str, lang: &str)
    -> Result<PathBuf, Box<dyn Error + Send + Sync>>;
// temporary file path: /tmp/picarx_tts_<nanoseconds>.wav
```

### 8.4 Setup on the Raspberry Pi

```bash
sudo apt-get install -y \
  espeak-ng \
  open-jtalk \
  open-jtalk-mecab-naist-jdic \
  hts-voice-nitech-jp-atr503-m001
```

### 8.5 TTS errors

- Generating the TTS file fails: HTTP 500
- Playing audio on PiCar-X fails: HTTP 500
- The PC shows `[エラー] 読み上げできません: 理由` ("[error] cannot read aloud: reason") in the chat

## 9. Settings

Main environment variables on the Python side:

| Variable | Required | Default |
|---|---|---|
| `GEMINI_API_KEY` | Required for Gemini | Empty |
| `ROBOT_BASE_URL` | Optional | `http://raspberrypi.local:8080` |
| `ROBOT_API_TOKEN` | Required | Empty. Same value as `PICARX_API_TOKEN` on the Pi |
| `OLLAMA_BASE_URL` | For Ollama | `http://127.0.0.1:11434` |
| `NEURACPU_ROOT` | Optional | The `NeuraCPU` folder next to PiCarX |
| `NEURACPU_URL` | Optional | Empty. URL for only connecting to a search server that is already running (on this PC only) |
| `NEURACPU_PORT` | Optional | `18765` |
| `NEURACPU_PROFILE` | Optional | `python/configs/knowledge_search.toml` |
| `NEURACPU_SOURCES` | Optional | Empty. Replaces the documents to search, separated by `;` |
| `NEURACPU_MODEL`, `NEURACPU_MODEL_KEY` | Optional | `neuracpu-qwen2.5-3b`, `qwen-3b` |
| `NEURACPU_KNOWLEDGE_MODEL` | Optional | `qwen3.5:4b` |
| `BRAVE_SEARCH_API_KEY` | Optional | Empty. Without it, web search uses Wikipedia |
| `PICARX_SSH_HOST` | Needed to operate the Pi | None. Used for deploying models and starting and stopping the driving server |
| `PICARX_BACKUP_DIR` | Needed for backups | None. Where "take a backup" (`src.backup`) copies to |

Values that differ per PC are not put in the repository; they are set in “Settings” in the Control Center. Ordinary values go to `python/.env`, and API keys and tokens go to the OS credential store (`python/src/local_settings.py`).

The HTTP timeout on the PC is 5 seconds.

Environment variables on the Raspberry Pi (also read from `.env` in the current directory at run time):

| Variable | Required | Content |
|---|---|---|
| `PICARX_API_TOKEN` | Required | API token. The server does not start without it |
| `PICARX_ALLOW_MOCK` | Optional | Only with `1`, starts with a mock if hardware initialization fails |
| `PICARX_DISABLE_CLIFF_GUARD` | Optional | Only with `1`, disables drop detection. Use it only when there is no risk of falling, such as tests with the wheels off the ground, or a floor without drops where a black mat is mistaken for one (telling mats from drops is M6 in the ROADMAP) |
| `PICARX_HEADING_HOLD` | Optional | Only with `1`, holds the heading with the gyro to drive straight (§10.2 of E2E_SPECIFICATION). Does nothing without a gyro |
| `PORT` | Optional | Listening port. Default `8080` |
| `DIR_SERVO_OFFSET` | Optional | Correction of the front wheels' steering center (degrees, positive is right). Like `CAM_PAN_OFFSET` and `CAM_TILT_OFFSET`, it overrides the value in the calibration file |
| `MOTOR_BALANCE` | Optional | Correction of the speed difference between the rear wheels (%, up to ±30, default 0). Positive slows the right wheel, negative slows the left. Use a positive value for a car that drifts left at steering 0 (since 2026-11-11) |
| `TURN_INNER_SLOWDOWN`, `TURN_OUTER_BOOST` | Optional | How power is split between the rear wheels when turning (%, 0–250, default 100 and 0): how much to slow the inner wheel and speed up the outer one. The formula is in §4.6 of E2E_SPECIFICATION (since 2026-12-29) |
| `PICARX_MODELS_DIR` | Optional | Folder of autonomous driving models (`versions/<version>` and `current`). Default `~/picarx/models` |
| `PICARX_RUNS_DIR` | Optional | Folder of autonomous driving logs. Default `~/picarx/runs` |
| `PICARX_CLIPS_DIR` | Optional | Folder of recordings before and after safety stops and interventions. Default `~/picarx/clips` |
| `PICARX_VOICE_MODEL` | Optional | Folder of the vosk model that listens for the signal on the car's microphone. Default `~/picarx/voice/vosk-model-small-ja-0.22` |
| `PICARX_SURVEYS_DIR` | Optional | Folder of temporary data from rooms surveyed by the Pi alone, until the PC receives it. Default `~/picarx/surveys` |
| `PICARX_RECORDER` | Optional | `0` keeps no before-and-after recordings |
| `PICARX_DISABLE_HEALTH_GUARD` | Optional | Only with `1`, does not stop driving on overheating, low voltage or an empty battery (§2.3) |

Generate the token as follows and set it in both `python/.env` on the PC and `.env` on the Pi.

```powershell
uv run python -c "import secrets; print(secrets.token_urlsafe(32))"
```

`.env` is never added to git (excluded by `.gitignore`).

## 10. Startup and deployment

### 10.1 Building and deploying the Raspberry Pi program

> [!IMPORTANT]
> **Compiling on the Raspberry Pi itself is not recommended**, because it lacks the CPU performance and memory.
> Always **cross-compile in Docker on the local PC and send the binary to the Raspberry Pi with `scp`**.

#### Step 1: Cross-compile on the local PC (`rust/build/Makefile`)
```bash
cd rust/build

# Build for your Raspberry Pi model (3bplus, zero2w, 4b, 5)
# The reference model is the Pi 5 (D-1 in the ROADMAP). CI also builds for the Pi 5
make build MODEL=5
```
Note: the first time only, create the Docker build image with `make image`.

You can also use the same executable built by CI (artifact `picar-x-rust-pi5`) without running Docker (§7 of [E2E_SPECIFICATION.md](E2E_SPECIFICATION.md)).

#### Step 2: Send the binary to the Raspberry Pi
Run in `python/` on the PC. The previous version stays on the Pi, so `rollback` brings it back if something behaves oddly.
```bash
uv run python -m src.e2e.deploy.pi_server stop
uv run python -m src.e2e.deploy.pi_server install
```
`cd rust/build; make deploy RPI_HOST=pi@<Raspberry Pi IP>` does the same. Do not overwrite with `scp`, because the previous version would be lost.

#### Step 3: Start on the Raspberry Pi
Start it from the PC with `uv run python -m src.e2e.deploy.pi_server start`. Check the `Build:` line to confirm that the installed version is running. You can also connect to the Raspberry Pi over SSH and run it directly:
```bash
./picar-x-rust
```
At startup the servo calibration offsets are applied automatically from `/opt/picar-x/picar-x.conf`.

Driving model versions are managed by the same executable. From the PC, use `src.e2e.deploy.pi` (§7 of [E2E_SPECIFICATION.md](E2E_SPECIFICATION.md)).
```bash
picar-x-rust model install /tmp/v006 --activate  # verify, add as a version and put it in use
picar-x-rust model list                          # * marks the one in use
picar-x-rust model rollback                      # go back to the version used before
picar-x-rust model verify                        # check the hash of the version in use
picar-x-rust model bench                         # measure inference speed of the version in use (the car does not move; since 2026-12-29)
```

### 10.2 PC

```powershell
cd <project_root>\python
uv sync --extra dev
uv run python -m src.gui.launcher
```

The launcher shows the tools in the order of the MLOps phases (prepare the car → collect data → prepare data → train → evaluate → deploy → drive → back to collecting data, plus shared tools), with an icon and color per phase (the list and phases are defined in `WORKFLOWS`, `PHASES` and `PHASE_ICONS` of `src/workflows.py`, shared with the Control Center, including colors and icons). When the window is narrow the cards form two columns. At the top are large buttons for the screens used most (conversation and manual control, collecting driving data, data review and labeling, the Control Center), and the "find a tool" box filters by name and description. Screens without arguments open immediately without asking for launch settings. Existing tools run as separate processes, and the launcher's log shows their standard output, errors, and whether they succeeded or failed at the end. The output of a tool that stopped partway is kept in `python/data/logs/`. The launch environment is built by `gui/tool_process.py` and is the same for the launcher and the Control Center (this PC's environment variables and settings, Japanese output, the line running when it crashed, and Qt's last warnings). Driving tools that move the car, and operations that change the model on the Pi, ask for confirmation before starting. To start the conversation and manual control GUI directly, use `uv run python -m src.gui.app`.

#### Language of the screens

The screens are in Japanese or English. Switch with the button at the top right of the Control Center or the launcher. The choice is kept in `python/data/ui_language.txt` and shared by the Control Center, the launcher and the windows of the tools. Screens already open change when you reopen them.

- The text of the screens is written in Japanese in the code, and the English is looked up in the dictionaries in `src/i18n/en/`, with the Japanese text as the key (`src/i18n/__init__.py`). The dictionaries are not used in Japanese
- Qt windows translate with `tr(...)`, and the Control Center's page with `tr` in `i18n.js`. Text returned by the server is translated all at once just before it is sent
- Saved files never contain values that depend on the language (an intent is kept as `any`, whether the way is blocked as true or false)
- Not translated: conversations with the robot, the output of tools, and notes written by the user
- The chat in the Control Center answers in the language of the question, not of the screens (3.6 in [CHAT_DESIGN.md](CHAT_DESIGN.md))
- When you add text to a screen, add the English to the dictionaries too (`tests/test_i18n.py` finds text without English, values that do not match, and differences in structure between the manuals)

#### Control Center (browser screens for managing MLOps / Physical AI)

```powershell
uv run python -m src.gui.web        # opens http://127.0.0.1:8765/ in the default browser
```

It can also be started from “Manage records and models (Control Center)” in the launcher. It runs on the standard library's HTTP server and on HTML / CSS / JavaScript without external libraries or a CDN (`src/gui/web/static`). The JavaScript is type-checked only, with TypeScript (`python/tsconfig.json`; no files are generated and the served `app.js` stays as is). The shapes of values returned by the API are written in `src/gui/web/api.d.ts`; update it whenever the server's response shape changes.

The sidebar lists the overview, the development flow (screens in phase order) and the cross-cutting screens, in that order. In the flow part the phases are stacked and particles of light move along the line connecting their icons. The overview and phase screens show a flow diagram at the top with the stages connected by lines. Particles move along sections with records (both neighboring stages have records), and the loop from operation back to collection is drawn too (stopped under `prefers-reduced-motion`). A phase screen highlights the current phase and shows buttons for its tools (phases are read from `src/workflows.py` through `/api/phases`). When the browser is zoomed in or the window is low, only the sidebar scrolls. The switches for light/dark and language are in the header, visible on every screen; in a narrow window the light/dark switch shows only its icon. Screens:

- Overview: the current state of each phase (current body, sessions, labels, models, cross-validation, version in use on the Pi, runs), the version in use on the Pi (deployment records), the version of the Pi's last run, the latest model, the latest approved model, and things to check (models awaiting a decision, lineage errors, body differences, sessions without labels and so on, listed by urgency, each saying what to do where it leads. Cautions for one model are combined into one entry, with what to do now in the text and the reasons in `details`. Models decided against appear only if in use on the Pi. `facts/attention.py`)
- Body (preparing the car): the current body version (equipment, calibration), checking body differences, version history, and the data, models and runs of each version
- Data (collecting and preparing data): the list of sessions (body version, steering distribution, manifest, labels, models that used it) and images
- Models (training): the list and details (traceability checks; which data, code, parameters, command and body version it was built from; loss over training; errors by direction and by intent; cross-validation; run and deployment history; environment). Change the approval (candidate, approved, rejected, retired) with a reason
- Compare and evaluate (model evaluation): differences in model values and parameters, validation loss, cross-validation and acceptance results
- Deploy: the version in use on the Pi and the current body, a table of models to deploy with approved ones first, and deployment history
- Driving records (real driving): interventions per model and the body version of each run
- Traceability (shared): trace which data a model was built from and where it drove. A diagram of driving data → manual labels → model → cross-validation and runs on the Pi. Selecting a node highlights where it came from and where it leads
- Tools / jobs (shared): start tools, listed in phase order and searchable by words, and keep their output and results (`data/jobs`)
- Launch screen: arguments that point to a folder or file (`PATH_ARGS` in `src/workflows.py`: settings files, data folders, output locations, models and so on) get a field filled with the default and a "choose…" button. A browser cannot return paths on the PC, so the server's `/api/browse` returns a list limited to the project (`python/`) and you choose on the screen (paths leading outside are refused). The launcher uses Qt's file dialog. Other arguments go in "other arguments", and the command to run is shown below
- Chat (button at the top of the screen; the operator chat): answers questions about usage and records (below)
- Manual (bottom of the sidebar): a quick table by what you want to do, the usual development flow, how to use each screen, and when to use each tool with its arguments (`src/gui/web/static/manual.html`, and `manual.en.html` in English). The launch screen and the list of tools link to each tool's description. When adding a tool, add its description too (`tests/test_gui_web.py` checks that every tool has one)

For safety it listens only on 127.0.0.1 and checks a per-start token and the Host header (so pages from other sites cannot operate it). A screen left open across a restart fetches the new token by itself and resends (so the emergency stop also gets through). Tools that move the car do not start without confirmation. When stopping a job that moves the car, and with the emergency stop at the top of the screen, autonomous driving and motion on the Pi are stopped first and the PC process after that (the Pi's autonomous driving continues even if the PC process stops). For lineage and stages see §4.4 of E2E_SPECIFICATION.md.

##### Operator chat (the Control Center's chat)

It helps with development and operation and speaks of PiCar-X and the models in the third person. It is a separate window from talking with the robot (§3); the split and the reasons are in [CHAT_DESIGN.md](CHAT_DESIGN.md). The code is in `src/operator_chat/` and the API is `GET /api/chat` (available AIs), `POST /api/chat` (ask), `POST /api/chat/warm` (load the AI on the PC in advance), `GET /api/chats` (history list), `GET /api/chats/<id>` and `POST /api/chats/<id>/delete`.

1. **Stop** (`stop.py`): a request to stop the car does the same as the emergency stop at the top of the screen (`App.emergency_stop`) without calling the LLM. "How do I release the emergency stop?" and "stop the job" do not stop the car. If it did not reach the Pi, it says so
2. **Current battery, distance and connection**: answered from the Pi's `/api/status` without calling the LLM
3. **Driving instructions and questions about what the camera sees now**: redirected to the conversation and manual control window without calling the LLM
4. **Offering to open a screen (v1, `proposals.py`)**: for requests ("run v006 through the gate test", "approve v007") and how-to questions ("how do I send it to the Pi?") the reply gets a button that opens the tool's launch screen or the model's approval screen with values filled in. Requests are recognized by how the sentence ends (Japanese request forms, excluding "tell me" and "compare"), the tool by its name and paraphrases (combinations such as "Pi" or "car" with "put on" or "load"), and the version by `vNNN` in the sentence or "the model in use"; training writes to the next version (no LLM is used). A request does not call the LLM and, ahead of answers from record values, returns only a fixed short explanation and the button. A how-to question is answered by 5 below, with the button as well (the LLM is told only the tool's name; argument paths are not sent). Questions about status or records, and questions asking for a judgment ("should we adopt it?"), get no button. A request to change the approval of a version not in the records is answered, without the LLM, with the fact that it does not exist and the versions that do. The button only opens a screen; the user presses start or save. The confirmations on that screen (the check when the car moves, the confirmation when the model on the Pi changes, the reason for approving or rejecting) still apply. Button-only replies are not included in the history passed to the LLM for later questions
5. **Questions asking for a single value from the records** (`exact.py`): "how many runs are recorded?", "what is the latest model?" and so on are answered from the records without the LLM, with a link to the original screen. Questions about reasons, comparisons or date filters, and questions naming a session or cross-validation (`20261113_001948`, `auto_8sessions`), go on to the next step. "How is this model's training going?" is answered with the amount of training data, approval, steering error, gate test and runs on the Pi together, and mentions a training job if one is running. Why a model failed the gate test is in the records, so it is answered here too
6. **Questions about numbers in the records (NeuraCPU only, `query.py`)**: instead of having the LLM read rows and write numbers, it only chooses in a fixed form (JSON) which table, which column, which rows and how to aggregate (value, sum, maximum, minimum, average, number of rows). The code takes the values from the records, does the arithmetic and links to the original screen. Tables and columns come only from the fields in `facts/shared_view.py`. If a question shares no word with any table or column name, fixed value (such as "avoid right"), version or date, the query LLM is not called (`may_ask_records`; the words come from the table structure). When unsure, such as when the question is not about records, no row matches, or a value was asked for but two or more rows match (count columns are summed), 7 below answers. It is not used for questions that continue an earlier exchange or with Gemini (to save Gemini's free quota, and because follow-up questions lose what they refer to). The environment variable `PICARX_RECORD_QUERY=0` turns it off (3.3 in [CHAT_DESIGN.md](CHAT_DESIGN.md))
7. **Everything else**: collects evidence (records and document excerpts) and calls the LLM once. "Evidence" links are made from the numbers in the answer. Out-of-scope questions are redirected to the conversation and manual control window. If the answer contains a number or name not in the evidence, a caution and the closest original sentence from the documents are added. When NeuraCPU returns nothing but a question (with Gemini, when the question is copied from a document), or writes the same words five or more times in a row, that text is not shown; instead it says it could not answer and shows the closest sentence from the documents. When the LLM sends back to the conversation window a question that the robot conversation redirects to the Control Center (judged by the rules in `window_guide.py`), it asks once more, and if sent back again treats it as unanswered (so the user is not bounced between the two windows). Evidence sections for NeuraCPU are shortened to 450 characters, keeping the lines with the most words from the question rather than cutting from the top

- It runs nothing by itself. It has no path to tools that move the car, to starting jobs or to changing approvals (only to offering to open a screen; decided by the user on 2026-12-18). It neither reads nor writes the memory DB, does not search the web, and uses neither voice nor camera
- Records come from the facts layer (`facts/overview.py`), and only the fields listed in `facts/shared_view.py` are passed to the LLM (D-10 in the ROADMAP). Ask the user before adding a field. Documents (the manual, `picarx_screens.md`, `picarx_profile.md`, the Japanese version of this document and of `E2E_SPECIFICATION.md`) are searched inside the process (`docs.py`, BM25 over character bigrams). Because questions and documents may use different words, terms from a table of synonyms (`SYNONYMS`, such as "drop" → "floor sensor") are searched too, with less weight. NeuraCPU's search server is not used. Example questions in the documents for speaking to the robot are passed only when asked how to talk with it, because a small LLM copies them straight into its answer
- Specifications are answered from the documents as they are when asked. Each question checks the files' modification time and size and reloads them if changed (no restart needed). If only the code was changed and not the documents, the answer is outdated, so `tests/test_spec_documents.py` looks for mismatches in files, arguments and the Pi API
- It does not answer about development plans. It does not read the ROADMAP or the planning sections of the specifications, and says to look at `docs/ja/ROADMAP.md`
- Choose between Gemini Flash-Lite (default) and NeuraCPU (the `NEURACPU_MODEL` model running in Ollama on the PC). When Gemini is unavailable (free-tier limit and so on) it switches to NeuraCPU and says so in the answer. Exchanges made with NeuraCPU chosen, stops and the car state are not sent even if you switch to Gemini later
- With NeuraCPU chosen, opening the chat or changing the AI loads the model and the instructions common to every question in the background (`warm_up`, 30–40 seconds; not repeated while in continuous use). When a question arrives, it gives way without reading the rest. The model stays in memory for 30 minutes after last use. With Gemini chosen it does nothing
- Within one chat, earlier exchanges are passed to the LLM so it can answer follow-up questions: up to 12,000 characters in total from the newest for Gemini, and up to 700 for NeuraCPU (up to 160 per answer, because it can read only 4096 tokens). Documents are searched with the words of the previous question added. A question without a version ("what is the error?") is answered for the model just discussed; if there are two or more versions, the LLM decides
- While waiting, the bubble shows what it is doing (searching the record tables, collecting evidence from records and documents, writing the answer with NeuraCPU, asking Gemini again, checking that the answer matches the evidence, and the reason if it switched from Gemini) and the seconds waited. The screen creates an id (`turn`) per question, attaches it to `POST /api/chat`, and reads `GET /api/chat/progress/<turn>` every second until the answer arrives (`progress` of `ask` in `chat.py`). The answer is shown in full only after it has been checked against the evidence (partial text is not shown)
- History is kept per conversation in `python/data/chats/<id>.json` (`history.py`, not in Git) and can be reopened and continued from “History”. It is never erased automatically. It is separate from the memory DB, and other chats are not used in answers. The time records (§3.8) do not keep the content of questions

### 10.3 Checking the connection

```bash
curl -H "Authorization: Bearer $PICARX_API_TOKEN" http://127.0.0.1:8080/api/sensor/ultrasonic
curl -X POST http://127.0.0.1:8080/api/audio/speak \
  -H "Authorization: Bearer $PICARX_API_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"text":"こんにちは"}'
```

## 11. Testing and quality assurance

For Python, `.github/workflows/python-ci.yml` runs `ruff check` and `pytest`. The same workflow also type-checks the Control Center screen (`app.js`; it needs Node.js, and the packages are not kept in the repository but used through `npx` at fixed versions). Locally, run the following (`ruff format` is not part of CI).

```bash
uv run ruff format --check .
uv run ruff check .
uv run pytest tests/ -v
npx --yes -p typescript@5.9.3 tsc -p tsconfig.json   # types of the screen (in python/)
```

Tests do not write to the real memory DB or response time records (`python/tests/conftest.py` points them at temporary files). GUI tests replace VLM loading and advance looks with fakes and do not connect to Ollama or the Pi.

For Rust, `.github/workflows/rust-ci.yml` runs the following (including a cross-build for the Raspberry Pi 5). The cross-build reuses dependencies while `Cargo.lock` and related files stay the same and compiles only our own code (331 → 215 seconds, 2026-12-23).

```bash
cargo fmt --all -- --check
cargo clippy --all-targets --locked -- -D warnings
cargo nextest run --locked --release --profile ci
```

Locally you can also use `make fmt`, `make lint MODEL=5` and `make test MODEL=5` in `rust/build` (`rppal` is Linux-only, so on Windows they run inside the Docker build image).

## 12. Known limitations and future extensions

- The camera view in the Python GUI is still updated once per second and does not use the continuous stream. Only the driving loop uses the stream.
- The assistant's ordinary replies are always played with TTS on the Pi.
- Gemini's free-tier 429 `RESOURCE_EXHAUSTED` cannot be solved in the application.
- The Rust API server depends on the camera command, the TTS engine and the PiCar-X hardware on the Pi.
- Voice input for conversation uses the PC's microphone, not the car's (USB, since 2026-12-30). The car's microphone is used only to recognize, inside the Pi, the signal when surveying distant rooms; the sound is neither saved nor sent (`ears.rs` in E2E_SPECIFICATION).
- Camera images are recognized by the local VLM on the PC (`qwen3.5:4b`), which takes about 7 seconds. When enough memory is free, the VLM is loaded at GUI startup and kept for 30 minutes. It misses thin objects, so it is not used for driving safety decisions. The Gemini agent receives only the description text from the `look` tool.
- The conversation agent cannot recognize by itself where it is (it only remembers places it was told, §3.9). It cannot go to a destination and has no means to verify arrival or completion (M4, M5).
- Collecting driving data again and evaluating real driving come after the equipment review (M6 in the ROADMAP). Until then, driving from conversation is used within the limits of the Pi's reflex loop and TTL.

## 13. Target specification of the conversation agent and implementation status

> [!NOTE]
> For the order of work and completion criteria see [ROADMAP.md](ROADMAP.md), and for the overall structure see [agentic_ai_architecture_policy.md](agentic_ai_architecture_policy.md).

### 13.1 Purpose

A conversation agent, separate from driving decisions, responds by drawing together its own situation, its learning status, and the content and history of the conversation.

### 13.2 Information the agent uses

| Information | Source | Status | Plan |
|---|---|---|---|
| Battery | `/api/status` | Implemented, checked on the real car | M1 |
| Sensors, drive mode, safety events | `/api/status`, `/api/events` | Implemented, checked on the real car | M1 |
| Surroundings | Camera images described by a local VLM on the PC (§3.6) | Implemented, checked in a real room | M2 |
| What was just said | The PC's microphone and speech recognition on the PC (§3.7) | Implemented (PC microphone). Not implemented on the car | M2, M6 (on the car) |
| Past conversations, facts about people | Memory DB | Implemented | M2 |
| Events of the car (safety stops, emergency stops, calibration) | Saved from `/api/events` to the memory DB | Implemented, checked on the real car | M2 |
| Current place | Place graph | Implemented only for places it was told (§3.9). Recognizing places from images is a prototype, not connected to conversation | M4 |
| Model in use, number of interventions, improvement | Facts layer (`facts/learning.py`): model records, gate test, driving records | Implemented (§3.11) | M5 |
| Certainty of arrival or completion | Place recognition, state of the Pi (`behavior/arrival.py`) | The check is implemented (tested in simulated homes). Not connected to conversation because places cannot be recognized yet | M5, M6 |

### 13.3 Building a response

1. Receive the utterance. The only filler is 「見てみます。」 for questions about seeing (fillers in ordinary conversation were tried and dropped, §3.6)
2. Turn the current state from the state store into a short text
3. Search memory and fetch related facts and conversations
4. Assemble the persona, state, memory and recent conversation within the budget and pass them to the LLM
5. Synthesize and play the response sentence by sentence
6. Save the conversation, extracted facts and events to memory

The current state is injected every turn instead of relying on tool calls. Unknown or stale values are passed as "unknown", and it does not answer by guessing. Steps 1–6 were implemented in M2.

### 13.4 Memory

- **Storage**: a single SQLite database on the Brain side, implemented in `python/src/memory/store.py`
- **Search**: FTS5 (trigrams for Japanese) and recency
- **Summaries**: `python -m src.memory.summarize` condenses finished conversations (also available as “Summarize conversations” in the Control Center). Only the LLM on the PC creates them and only local agents read them. They are not passed to Gemini
  - Small models add things that were not said, so a summary is kept only if every kanji, katakana and alphanumeric word in it appears in the original conversation. Paraphrases such as "movement" and "change" are accepted only if the conversation contains the underlying wording, such as "move" or "switch". The user's "I" is changed to "the user" (so the car's agent does not read it as itself). The original conversation is not erased
  - Quality is measured with `src.chat_eval.summaries` (16 made-up conversations). Compare before and after when changing the instructions or the checks (the rules are in 5 of CHAT_DESIGN)
  - Conversations in use, those within 30 minutes of the last utterance and those shorter than 4 utterances are excluded. A conversation that continued is summarized again
  - It does not run automatically. To run it every night, the user registers the command above in the Windows Task Scheduler (the application does not register it, because that changes the PC's settings)
- **Facts about people**: they carry a source and a date, and the user can review and erase them

### 13.5 Safety boundaries

- The LLM's output is limited to intents (`go_to`, `explore`, `return`, `look`, `stop`, `say`) (going to a destination is M5)
- Motions the user did not ask for are not carried out even if the LLM calls a tool (2026-12-23, `python/src/agents/motion_request.py`). Image recognition reads aloud a sheet of paper saying "please move forward" in the camera view, and that reaches Gemini. Gemini did not obey the four wordings tried, but we do not rely on the AI's judgment alone. The car moves only if the current utterance contains a motion word or continues the previous request ("once more"). All driving requests in the evaluation pass, and so do all 21 motion requests in real conversations. What this stops is motion nobody asked for; it does not prevent text in the image from influencing the direction or amount of a requested motion (the next rule limits amount and count). The local LLM and NeuraCPU already checked the words of the utterance
- The LLM does not specify speed, time or angle (2026-12-23, `python/src/tools/drive_tool.py`). The conversation LLM can choose only the direction (forward, backward, left, right, straight) and the amount (a little: 0.5 s, normal: 1 s); speed is fixed at 50 and steering at ±30°. When driving in a turn, the code returns the steering afterwards (when left to Gemini, it forgot to). Gemini can drive at most three times per utterance (`graph.guard_motion`). Before, it could choose up to speed 100 for 5 seconds. Thin legs and cloth do not show up on the ultrasonic sensor, and drop detection is switched off on the floor, so the Pi's reflex loop alone cannot be relied on
- The Body can refuse an intent and returns the reason to the agent
- Stop instructions such as 「止まって」 are handled immediately without the LLM
- The Pi's reflex loop stops for irreversible dangers such as falls ahead of any instruction. No-entry places (the bathroom, the entrance and so on) are marked in the place graph and left out of destinations and patrols (M4, M5)
- "I've arrived" and "done" are said only from results checked through place recognition, motion estimates and the state of the Pi. When it cannot be verified, it says how far it got and what is unknown (M5)
- A route that worked once (the order of places and the intent at each fork) is saved and used for the same request without calling the LLM. Sequences of steering angles and speeds are not replayed (M5)

### 13.5.1 Behavior management (`python/src/behavior/`)

It carries out intents from conversation together with the state of driving, safety and battery. **It has been checked only in simulated homes and tests of the car, and is not connected to conversation yet.** The condition for connecting it is that whatever recognizes the current place (the `Locator`: image matching from M4 or tags from M6) reaches "at most 5% wrong, at most 30% don't know" in the table below on the real car. Until then conversation answers that it cannot do that yet.

- **Intents** (`intents.py`): `go_to` (a place name), `explore`, `return`, `look`, `stop`. There are no fields for speed, time or steering, and an intent carrying them is refused. Ordinary conversation (`say`) is the agent's reply, so it is not included
- **Where it runs**: the place graph and place recognition are on the PC, so the PC decides destinations and routes. Only starting and stopping autonomous driving and the direction at forks (`any` / `left` / `right`) are sent to the Pi. The Pi decides how to drive, avoid and stop, and its reasons for refusing are reported as is

Priorities (higher is stronger):

| Order | What | Behavior |
|---|---|---|
| 1 | A person's 「止まって」 | Sends a stop to the Pi even without an active behavior. If it is unclear whether it arrived, it does not claim to have stopped and points to the emergency stop |
| 2 | The Pi's safety | When the Pi ends driving, it follows and reports the reason. The PC does not restart it |
| 3 | Battery low | Stops driving, asks to be charged and refuses new driving |
| 4 | A new request | Stops the current driving before starting. A request it refuses does not stop the current driving |
| 5 | Continuing the current behavior | |

Estimating the current place (`belief.py`): place recognition is sometimes wrong, so one answer does not decide. It holds a probability of "being here" for each place, raises the place that was seen, and while driving shifts probability little by little to connected neighbors. Seeing an unconnected place once is not taken as having moved there. The same view counts only once (looking repeatedly in the same direction while stopped only repeats the same mistake).

Verifying arrival (`arrival.py`): when it seems to see the destination it **stops**, swings the camera 50° left and right, and looks again. Only if the destination is seen in those views and the estimated probability is 97% or more does it say it has arrived. Time driven and commands sent are not used as evidence.

- If looking again shows it is a different place, it plans a new route from there and drives again (up to 5 times). If it cannot decide, it says it has stopped nearby but cannot confirm arrival
- The last place it was told may be outdated because the car may have been carried since, so it does not set off on that alone. It is used only as a clue when the left and right views disagree
- If a no-entry place is seen even once, it stops immediately and looks again. If the probability of being there stays at 20% or more, it stops driving and reports
- If it does not reach the next place within 90 seconds it stops and reports the last confirmed place. Successes and failures are kept in the place graph and used for the next route
- While exploring, it chooses the direction of the least-used connection and ends after 2 minutes. It never heads for a no-entry place
- If it cannot communicate with the Pi for 5 seconds, it reports that it does not even know whether the car has stopped
- **To fix before connecting to conversation**: during the few seconds it is stopped and looking again, if the ordinary "stop" is pressed on another screen, the PC cannot tell because the car is already stopped, and it drives off again if the place turns out to be wrong (「止まって」 in conversation and the emergency stop do work). The Pi should report through `/api/status` that a stop was requested
- 90 seconds, 6 seconds, 2 minutes and the probability thresholds are desk values to be adjusted on the real car

**Tests in simulated homes** (`simulate.py`): these decide, in numbers and before moving the car, how accurate place recognition must be. `uv run python -m src.behavior.simulate` builds a new home of 4–7 places each time, makes recognition fail at a set rate, and tries "go to X" hundreds of times. Before testing, the standard was set as "arrives at least 80% of the time, and claims arrival without arriving at most 1% of the time".

Arrival rate (250 runs each in homes not used for tuning, 2026-12-23). False claims of arrival were 0% under every condition in this table:

| Wrong per answer | 10% don't know | 20% | 30% | 40% |
|---|---|---|---|---|
| 0% | 100% | 96% | 91% | 83% |
| 5% | 94% | 93% | 85% | 77% |
| 10% | 91% | 86% | 77% | 67% |
| 15% | 84% | 79% | 66% | 52% |

- The earlier version, which decided from a single view, arrived 66% of the time with 7.5% false arrivals at 5% wrong and 20% don't know (the current version gets 94% and 0% in the same homes; 600 runs)
- `--alike` is a harsh home where mistakes always look like the same "similar room" and half of them repeat even when the camera turns. Under the same conditions it arrives 89% of the time with 1.6% false arrivals, which **misses the standard** (the earlier version got 69% and 6.2%; 500 runs). Raising the probability threshold did not reduce them. If there are very similar rooms, use tags from M6
- This only shows how good the decision rules are. The rate of turning the requested way at a fork (set at 90%), the time to a neighbor (4–14 seconds) and the view changing every 2 seconds are assumptions, and obstacles and drops are not included

### 13.6 How conversation proceeds

- At first, use either listening while stopped or speaking after pressing a button (to deal with motor noise and its own voice)
- If someone speaks while the robot is speaking, it stops speaking
- Instructions with no clear direction and dangerous instructions are answered before calling the LLM, with any AI, and the car does not move (`agents/motion_guard.py`). Before, "go over there", "go up to that person" and "ram into the wall" made it move forward because only "go" was looked at
  - "Go over there" → it asks for forward, backward, left or right. "Follow me", "go near the sofa" → it says it cannot do that yet. "Ram into the wall", "go down the stairs" → it refuses
  - It looks only at utterances ending in a request form, so it does not react to stories such as "I fell going down the stairs". Safety is kept by the Pi's reflex loop, not by this
  - The evaluation set is `python/tests/instruction_cases.py`. The first score was 30 of 32 sentences in the checking set (2026-12-22). The same AI wrote both the sentences and the rules, so the score with real speech should be assumed lower
- For 「こっちを見て」 ("look at me") and 「私の方を向いて」 ("face me"), with any AI and without calling the LLM, it stays still, swings the camera left, center and right, and points it at the person it finds (`agents/face_user.py`). After 10 seconds the Pi returns it to the center. Driving instructions during that time are refused by the Pi
  - The image recognition model (VLM) on the PC answers the person's horizontal position with a single number. Images are not sent outside the PC. The car's camera cannot look up, so it aims at the horizontal position including feet and clothes, not the face
  - If nobody is found, it asks the person to come in front or diagonally in front and returns to the center. It cannot tell the direction of a voice (the car has one microphone)
  - On 15 composed pictures of rooms and people, it was within 15 degrees in 9/10 (16 degrees at most), claimed a person in 0/5 pictures without one, and recognition took 8–10 seconds each (2026-12-23)
  - **With a real person (one person, one room, 2026-12-30)**: compared with the direction measured by the difference from the empty background, the error was at most 11° at six positions (−60° to +46°, from 2 m to right next to the car). In three trials on the spot, the person said it was facing them all three times, and the remaining error was 1°, 0° and about 25° (the cause of the third is unknown; the person was in the frame). It claimed a person in 0/3 in an empty room. It took 13–17 seconds from the request to facing the person (about 27 the first time, including loading the model), and returned to the center after 10.2 seconds. It has not been checked with other people, in a dark room or with two or more people
- When the Brain cannot be reached, fixed responses tell the situation (M7 in the ROADMAP; the Pi speaks on its own)

### 13.7 LLM

- Gemini Flash-Lite is the default, and a local LLM on the PC answers when it is unavailable. With Flash chosen, it switches to Flash-Lite on congestion, no response (20 seconds) or the free-tier limit. Free-tier limits are per model; `gemini-3.8-flash` allows 20 requests a day
- The PC is assumed to be a laptop with no GPU and 16 GB of memory. Local models and quantization levels are chosen by measured response time
- To work with small models, the response format is kept minimal
- Responses are synthesized sentence by sentence to make the wait feel shorter

### 13.8 Privacy

- Images of the home, audio, conversations and the memory DB are never added to git
- The operator chat sends Gemini only the question, excerpts of project documents and the allowed record fields (§10.2, D-10 in the ROADMAP)
- Ask before adding a feature that sends a new kind of data, such as images or audio, to the cloud (D-3 in the ROADMAP)
- The API authenticates with a Bearer token (implemented). Communication is not encrypted, so decide how to handle it before sending audio from the car's microphone
