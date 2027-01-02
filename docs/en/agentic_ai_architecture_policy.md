# PiCar-X Architecture Policy

This document defines the **target architecture**, split between a Raspberry Pi 5 (Body) and a PC (Brain), and the reasons behind it.

> [!IMPORTANT]
> This document describes the target. M1 (safety on the Pi), M2 (conversation), the driving loop on the Pi from M3, the facts layer with the two chat windows (M11), and the machine-independent platform (M10) are implemented. Going to a destination, autonomous learning, and place recognition connected to conversation are targets that are not implemented yet. For current behavior see [APPLICATION_SPECIFICATION.md](APPLICATION_SPECIFICATION.md) and [E2E_SPECIFICATION.md](E2E_SPECIFICATION.md); for plans and decisions see [ROADMAP.md](ROADMAP.md).

---

## 1. Basic policy

- **Separate the Body from the Brain**
  - **Body (Pi / Rust)**: motors, sensors, camera, audio input and output, safety functions, driving inference
  - **Brain (PC / Python)**: conversation agent, gathering state, memory, understanding places, training
- **The Body keeps itself safe on its own**: it stops by itself when Wi-Fi drops or the Brain stops
- **The Brain only sends intents**: the LLM never drives the motors directly, and the Body may refuse a request
- **The PC is on only while in use**: the PC is available whenever PiCar-X is used, so always-on operation is not assumed (D-2 in the ROADMAP). Without the PC, the Body stops and waits
- **Limit what is sent to the cloud**: the current use of Gemini is intended and accepted. Gemini is the default LLM and a local LLM on the PC is the fallback. Ask before adding a feature that sends a new kind of data, such as images or audio, to the cloud (D-3 in the ROADMAP)

---

## 2. Target architecture

```mermaid
flowchart TB
    subgraph Brain["Brain: PC (Python)"]
        direction TB
        Agent["Conversation agent<br>a single agent per window"]
        State["State store<br>position and confidence, place, battery, mode, model version, intervention rate"]
        Memory[("Memory (SQLite + FTS5)<br>conversations, facts about people, events")]
        Places[("Place graph")]
        Train["Training pipeline"]
        LLM["LLM (Gemini / local)"]

        Agent --> State
        Agent --> Memory
        Agent --> Places
        Agent <--> LLM
        Train --> State
    end

    subgraph Body["Body: Raspberry Pi (Rust)"]
        direction TB
        API["HTTP API<br>/api/status, /api/events, intent commands"]
        Reflex["Reflex loop, about 40 Hz<br>obstacles, drops, expiry, emergency stop"]
        Drive["E2E driving loop<br>inference, avoidance, logging"]
        Camera["Continuous camera stream"]
        Audio["Audio output, on-board microphone (spoken signals only)"]
        HW["Motors, servos, ultrasonic sensor, floor sensors, gyro"]

        API --> Reflex
        Drive --> Reflex
        Camera --> Drive
        Reflex --> HW
    end

    Agent -- "go_to, stop, say, ..." --> API
    API -- "state, events, images" --> State
```

---

## 3. Decisions and reasons

### 3.1 Safety functions live on the Pi

In the old design the driving loop ran on the PC at about 1 Hz, so it reacted late to drops and obstacles. Monitoring now runs in a loop inside the Pi, unaffected by Wi-Fi latency. It was implemented in M1. On the real car the reflex loop runs at about 40 Hz, and the time from detecting danger to the stop command is at most 20.0 ms (obstacle 16.9 ms, drop 20.0 ms).

### 3.2 A single agent

In the old design the Drive, Vision and Voice nodes were unreachable in the graph. With limited computing resources, designs that add model calls bring little benefit, so we use a single agent with a few tools. It was implemented in M2. There are two chat windows (M11), but each is a single agent inside and they never call each other (1.1 in [CHAT_DESIGN.md](CHAT_DESIGN.md)).

### 3.3 The state is injected into every prompt

Even a small local LLM can understand the situation without relying on tool calls, and fewer calls are needed.

### 3.4 Memory starts from SQLite + FTS5

It runs without extra services, and Japanese text is searched with trigrams. For conversation memory, vector search will be considered if search quality is not enough. Document and web search is handled by NeuraCPU, a separate project.

### 3.5 Gemini by default, a local LLM as the fallback

Gemini gives good and fast answers. But connections drop and quotas run out (429), so a local LLM on the PC is the fallback. The PC is assumed to have no GPU, so the model is chosen by measured response time. The Pi 5's memory is not used for an LLM; it is reserved for driving, safety and audio.

### 3.6 Limit what is sent to the cloud

No cloud can guarantee 100% safety. Under the Gemini API terms (the version effective 2026-03-23 was checked), input and output on the free tier are used to improve products and may be read by people. Even on the paid tier, logs are kept for a period to detect abuse. We continue the current use with that understood. Ask before adding a feature that sends a new kind of data, such as images of the home or audio.

### 3.7 Performance decides where audio is processed

An older version of this document said that "audio is too heavy for the network", but 16 kHz mono PCM is about 256 kbps, so bandwidth is not a decisive reason.

Speech is transcribed with the PC's microphone and local speech recognition on the PC (ReazonSpeech). Images are also recognized by a local VLM on the PC, and images and audio never leave the PC. The on-board USB microphone is used only for the spoken signal that starts a measurement in a distant room. Using it for conversation would require handling motor noise and the robot's own voice. Detecting the start of speech on the Pi is an option (M7).

### 3.8 Localization is held as connections between places

One forward ultrasonic sensor and dead reckoning cannot produce a precise map of the whole home. We first recognize places with the camera alone and hold them as a place graph. If accuracy per room is not enough, printed AprilTags are added in M6. The gyro was fitted to measure the heading (3.12). The occupancy grid is limited to nearby avoidance and visualization. GPS is not used: it is not precise enough inside a home and cannot tell the floor.

The car may be switched off and carried, so every startup begins with "I don't know where I am". It checks clues that need no question, a look around with the camera, and small forward turns, in that order, and asks a person only if that does not settle it. It does not act autonomously until the place is known. Floors of the building are told apart by appearance, by being told, and by Wi-Fi signal strength, with a barometer from M6 if that is not enough (M4 in the ROADMAP).

There is no sensor that measures wheel rotation, so the distance traveled and the angle turned are estimated from the gyro, the motion in camera images and the ultrasonic distance, not from the commands. Data that disagrees with the commands is not mixed into training or maps (M3 in the ROADMAP).

### 3.9 The Pi's spare capacity goes to functions that are useful on the Pi alone

The Pi 5's memory and CPU go first to driving, safety and audio output. The driving loop runs on the Pi (median inference 8.1 ms, about 15 Hz). Spare capacity is used for functions that help even when the PC is off: a drive recorder, self-diagnosis, and spoken notices without the PC (M7). For now no LLM runs on the Pi ("Postponed" in the ROADMAP).

### 3.10 Differences between machines are absorbed by a configuration table

The machine type, sensors, drivetrain and motor output range are written in a configuration table per machine. The Control Center and the calibration use it to decide which functions and measuring methods are available (M10, §4.6 of [E2E_SPECIFICATION.md](E2E_SPECIFICATION.md)). The aim is for the conversation, planning and learning layers to use only a machine-independent port (move, stop, know the distance, see). This has not been checked on a second real machine.

### 3.11 The learning infrastructure is not always on

The PC runs only while in use and has no resources to spare, so always-on servers (MinIO, PostgreSQL, Prometheus, Grafana and the like) are not used. Data is append-only per session, and a version is expressed by a list of hashes (a manifest). A model's `metadata.json` records the data, code, environment and settings used. Backups are copied to a separate physical disk. A model sent to the Pi is loaded only after its hash and input format are checked, and the previous version can be restored immediately. MLflow and DVC will be reconsidered when M8 increases the number of experiments (M3 and §7 in the ROADMAP).

### 3.12 Review the equipment before collecting driving data

Driving data only means something if the car moves as commanded. As of 2026-11-16 the car turned left at about 14° per second even at steering 0, and correction values stopped working within days. Thin furniture legs and cloth do not show up on the ultrasonic sensor, and the floor sensors cannot tell a black mat from a drop. Most human corrections collected in that state were cancelling the leftward drift rather than avoiding obstacles. So purchases moved from "last" to "before collecting driving data again"; M6 selects only the equipment needed and measures before and after (D-8 in the ROADMAP). The cause of the drift was the left front wheel dragging. It was repaired on 2026-12-31, and the gyro was fitted as well. Measures for unseen objects and the black mat remain.

### 3.13 The Pi prevents irreversible dangers first

The Pi's reflex loop stops for irreversible dangers such as falls ahead of the LLM, the driving model and remote human instructions. The current design, where the LLM can only state intents and the Body can refuse, satisfies this. However, dangers tied to a place (a bathroom, the step at the entrance) can only be judged once the place is known, so the Pi alone cannot guard against them. The place graph carries no-entry marks, and those places are left out of destinations and exploration plans (M4, M5). Floor brightness cannot tell a black mat from a drop, so M6 considers equipment that detects drops by distance.

### 3.14 The agent says "done" only from verified results

An LLM may say it succeeded when it failed. Arriving at a destination or completing a requested motion is checked independently through place recognition, camera motion estimates and the Pi's state, and the agent speaks only from those results. When it cannot be verified, the agent says how far it got and what is unknown (M5).

### 3.15 A new model is deployed only after passing past failure scenes

Even with a good cross-validation average, a model may fail where the previous one managed. Past failures and ordinary scenes are fixed as a gate test using tags from the data viewer, and a new model is not sent to the Pi unless it passes (M3). Replaying logs scores one frame at a time and cannot check the closed loop of a whole run, so the final decision to adopt uses the number of interventions in real driving.

### 3.16 Reuse routes, decide motions every time

A route that worked once (the order of places and the intent at each fork) is saved and used for the same request without calling the LLM. Sequences of steering angles and speeds are not replayed: a car without rotation sensors does not follow the same path from the same commands, and its starting position and heading differ every time. Avoiding obstacles is always done by the driving model and the Pi's safety functions (M5).

---

## 4. Interfaces

An excerpt of the current API:

| Purpose | Request | Response |
|---|---|---|
| Drive | `POST /api/drive/move` `{"direction":"forward","speed":50,"ttl_ms":500}` | `{"status":"ok"}` |
| Emergency stop | `POST /api/drive/emergency_stop`, `POST /api/drive/emergency_stop/reset` | `{"status":"ok"}` |
| Distance | `GET /api/sensor/ultrasonic` | `{"distance_cm":35.4,"age_ms":12}`. 503 when unknown |
| Speak | `POST /api/audio/speak` `{"text":"..."}` | `{"status":"ok"}` |
| Image | `GET /api/camera/snapshot` | `{"image_base64":"...","width":320,"height":240,"seq":1,"age_ms":20}` |
| Video | `GET /api/camera/stream` | Continuous MJPEG stream |
| State | `GET /api/status` | Battery, sensors, drive mode, reason it cannot drive |
| Safety events | `GET /api/events?after=<id>` | `{"events":[...],"latest_event_id":3}` |

Every request needs a Bearer token. The full list is in [APPLICATION_SPECIFICATION.md §7](APPLICATION_SPECIFICATION.md).

---

## 5. Plan

The order of work and the completion criteria are managed in one place, [ROADMAP.md](ROADMAP.md).
