# PiCar-X Development Roadmap

This is the single place for the plan and the order of work across the whole project. It holds only what to do, in which order, when it counts as done, the results that shaped decisions, and the open issues. Current behavior is in the specifications, and the history of the work is in git (reorganized on 2027-01-02).

> [!NOTE]
> - Current driving and MLOps specification, and the checks on the real car → [E2E_SPECIFICATION.md](E2E_SPECIFICATION.md)
> - Application and conversation agent specification → [APPLICATION_SPECIFICATION.md](APPLICATION_SPECIFICATION.md)
> - Architecture policy → [agentic_ai_architecture_policy.md](agentic_ai_architecture_policy.md)
> - Design of the two chat windows → [CHAT_DESIGN.md](CHAT_DESIGN.md)
> - How to calibrate the driving → [CALIBRATION_GUIDE.md](CALIBRATION_GUIDE.md)

---

## 1. Final goal

**PiCar-X talks with people, learns the layout of the home, and drives around it freely.**

To get there, a conversation agent that is separate from the driving decisions must be able to draw on all of the following.

- Its own situation: where it is, the battery, every sensor and the driving state
- How its driving is being learned: the model in use, how often people intervene, how much it has improved
- The conversation: what was just said, past conversations, and facts about people

### Constraints

- The machines and computing resources cannot grow much. A GPU is never assumed (the PC is a laptop with no GPU and 16 GB of memory)
- Keep costs to a minimum. Buy or add equipment **only what is needed, in M6, before driving data is collected again**
- Personal data (images of the home, audio, conversations, the memory DB, API keys) is never added to git

### Design principles

1. **Separate the Body from the Brain.** The Pi stays safe on its own and stops safely even if the Brain stops
2. **The Pi owns the safety functions.** No safety argument rests on a decision made over Wi-Fi
3. **The LLM only states intents.** It never drives the motors directly; the Body decides whether to act
4. **Completion is judged by measurements on the real car.** Existing code is not completion
5. **Limit what is sent to the cloud.** Ask before adding a feature that sends a new kind of data
6. **Prevent irreversible dangers first.** The Pi stops for a fall, for example, ahead of any decision or instruction
7. **"Done" is verified by measuring.** Agent reports and new models are both accepted on verified results, not on their own claims

---

## 2. Decisions

| ID | Date | Topic | Decision |
|---|---|---|---|
| D-1 | 2026-11-03 | Pi model | Raspberry Pi 5 with 8 GB of memory. The reference build is `MODEL=5` |
| D-2 | 2026-11-03 | When the PC runs | The PC is on only while PiCar-X is in use. Without the PC, the Body stops safely and waits |
| D-3 | 2026-11-03 | Cloud | Gemini is the default and a local LLM on the PC is the fallback. Ask before adding features that send images, audio and the like to the cloud |
| D-4 | 2026-11-03 | Equipment | The PC has a microphone. The car has a USB microphone (confirmed on 2026-12-30) and a gyro (fitted on 2027-01-01) |
| D-5 | 2026-11-07 | Where recognition runs | Speech recognition (now ReazonSpeech) and image recognition (the VLM `qwen3.5:4b`) run locally on the PC |
| D-6 | 2026-11-12 | Role of the driving model | The skill of "moving forward while avoiding obstacles". Where to go is passed down by the upper layer as an intent (`any` / `left` / `right`) |
| D-7 | 2026-11-14 | Where the driving loop runs | On the Pi (inference, avoidance, stuck detection, logging). It can drive without the PC |
| D-8 | 2026-11-17 | Collecting driving data | **Postponed until after M6.** The original equipment could not produce usable driving data (see below) |
| D-9 | 2026-12-13 | Where the operator chat lives | In the Control Center. Talking with the robot stays in the conversation and manual control window (Qt) |
| D-10 | 2026-12-13 | What the operator chat sends to Gemini | Allowed fields only. The table is in section 2 of [CHAT_DESIGN.md](CHAT_DESIGN.md) |
| D-11 | 2026-12-21 | How projects are split | One role per project. NeuraCPU is a general search-and-answer engine that knows nothing about PiCar-X. No new repositories for now; PiCarX is divided by role internally (M12) |
| D-12 | 2027-01-01 | Range of machines | **The Control Center and MLOps become a platform that does not depend on the machine.** PiCar-X is its first machine. Whatever can be detected automatically is not asked of people, and the robot calibrates itself. Existing data and models stay in use, unmodified, as belonging to PiCar-X (M10) |
| D-13 | 2026-12-18 | What the operator chat may do | For starting tools and changing a model's approval, it goes no further than offering to open the screen. The user presses the button |

Why D-8: the car turned left even at steering 0, thin furniture legs and cloth did not show up on the ultrasonic sensor, and the floor sensors could not tell a black mat from a drop. Most human corrections collected in that state were cancelling the leftward drift rather than avoiding obstacles. Repairing the front wheel on 2026-12-31 reduced the drift, but the other two problems remain.

**Undecided**: what to buy for the rest of M6 (M6 in §5).

---

## 3. Where we are (2027-01-02)

| Item | State |
|---|---|
| Driving loop | About 15 Hz on the Pi (limited by the camera), median inference 8.1 ms (after moving to `tract` 0.23, about 25% faster on a fixed input) |
| From detecting danger to stopping | At most 20.0 ms (obstacle 16.9 ms, drop 20.0 ms). At speed 50 the car stops about 12 cm short of a flat surface |
| Driving model | v006. Eight automatically collected sessions (about 10,000 frames). Cross-validation ±5.56° (always answering 0° gives ±9.19°). It fails the gate test, with 42% on scenes that call for avoiding to the right |
| Real driving | On the floor it got stuck on legs and bedding that the ultrasonic sensor cannot see, and a person often took over. Interventions per 10 minutes have not been compared yet |
| Driving straight | After removing washers from the front wheels, the car turns both ways (2026-12-31). On the day the gyro was fitted, all six 3-second straight runs stayed within 1°. In the self-calibration the next day, 4 of 10 straight runs of about 60 cm were outside ±3° (up to 6.0°). The same command gives a different result each time, so a steering correction does not fix it |
| Localization | Place names can be taught by conversation. There is a prototype that recognizes places from images, but its accuracy in real rooms has not been measured |
| Voice conversation | The median time until a reply starts playing is 2.3 s with Gemini and 3.0 s with NeuraCPU (real conversations in mid-December 2026). With automatic sending, "stop" takes effect 1.1–1.5 s after the end of speech |
| Behavior management | Intents, place estimation and arrival checks are built and tested in simulated homes. Rooms cannot be recognized yet, so conversations cannot use them |
| Machine-independent platform | Registration, the machine port, choosing how to measure, self-calibration and cause knowledge are built. Not tried on a second real machine |

---

## 4. Order of work

```mermaid
flowchart LR
    A["Stage 1: done<br>Work that needs no driving data"]
    B["Stage 2: now (M6)<br>Equipment review"]
    C["Stage 3: resume driving data<br>Rest of M3 → driving in M4 → real runs in M5"]
    D["Stage 4: future<br>Rest of M8–M10"]
    A --> B --> C --> D
```

Milestone numbers group the content; they are not an order. In each item, **[Now]** means it can be done now and **[After M6]** means it is done in stage 3.

What is left now:

| Needs | What is left |
|---|---|
| The car powered on, and the user | Find why straight driving varies from run to run, collect room images and floor values (M4), autonomous driving with the driving server running as a service |
| An action or decision by the user | Fix the Pi's IP address on the router (maintenance), the remaining M6 purchases, whether to use `web_sources` to add web search sources, trying press-once voice input with long sentences and pauses |
| A second real machine | Checking the machine-independent platform (M10) |
| M6 parts and driving data | All of stage 3 |

Until the parts arrive, development for on-board parts stops at calculations and interfaces that do not depend on the part. We will not build a simulated environment that renders images (3D rooms): it differs too much from real rooms to judge a driving model.

---

## 5. Milestones

The numbers in the completion criteria are proposals and are adjusted from measurements on the real car.

### M0: Stop the bleeding ✅ Done (2026-11-04)

Removing published information and fixing the stopping functions: a latched emergency stop, server-side checks of driving time and speed, token authentication for the API, never starting silently with a mock, and so on.

### M1: Rebuild the body ✅ Done (2026-11-09)

A fast camera and safety inside the Pi: continuous camera streaming, the reflex loop in Rust, drive commands with a TTL, timestamped sensor values, `/api/status` and `/api/events`. Results are in §9.1 of [E2E_SPECIFICATION.md](E2E_SPECIFICATION.md).

Remaining problems (and where they go):

- Thin furniture legs, cloth, low objects and steeply angled walls do not show up on the ultrasonic sensor → M6 (distance sensor, contact detection), M3 (camera). For something seen once, the car stops short of it by calculation even if the echo is lost
- A black mat is judged to be a drop. On the floor the car is sometimes driven with cliff detection off (`PICARX_DISABLE_CLIFF_GUARD=1`) → M6, M4 (a floor baseline per place)
- There is no sensor facing backward, so the car only backs up along its recorded path

### M2: Conversation v0 ✅ Done (2026-11-07)

While stopped, the robot answers using its own situation and past conversations. People speak into the PC's microphone, the state is passed in on every turn, memory lives in SQLite + FTS5, and a local VLM on the PC answers questions about what it sees. Details and response times are in [APPLICATION_SPECIFICATION.md](APPLICATION_SPECIFICATION.md).

### M3: Rebuild the driving 🟡 Foundation done; the driving-data part comes after M6

Rebuild data and evaluation around real-driving metrics, and run the driving on the Pi. Data management, the intent-conditioned model, the driving loop on the Pi, model deployment and rollback, intervention logging, lineage, body versions and the gate test are built (§4 of [E2E_SPECIFICATION.md](E2E_SPECIFICATION.md)).

Record of decisions (cross-validation uses the eight automatically collected sessions):

| Decision | Result |
|---|---|
| Relabel turning sections with the direction turned as the intent (adopted) | ±11.24° → ±5.56°. Better than the per-intent average (±6.77°), so the model now uses the image |
| Augment by left-right flipping (rejected) | No change at ±5.59°, and training takes twice as long |
| Learn "is the way ahead blocked" (weight stays 0) | Recall 0.62. It misses nearly 40%, so it cannot be used for safety |
| Human corrections from 2026-11-15 and 16 (not used for training) | Mostly cancelling the leftward drift (D-8). Kept, not deleted |
| Gate test threshold (stays at 70%) | v006 scores 97% on avoiding left, 100% on straight and 42% on avoiding right. This is the target for the next model |

[After M6]:

- [ ] Add driving data with right turns and bring "avoid right" in the gate test to 70% or more, while also proving that the model uses the image
- [ ] Once straight driving is confirmed, collect again under the rules (straight by default, toward the open side when blocked, in the intent's direction at a fork)
- [ ] Revisit "is the way ahead blocked" with driving data and manual labels from scenes with legs and bedding
- [ ] Measure interventions per 10 minutes in real runs and compare models. Also check the emergency stop during autonomous driving

**Completion criteria**: Improvement in the number of interventions can be compared across several models in the same environment. The Pi alone drives at 10 Hz or more. Wheel slip and getting stuck are detected and can be excluded from training. The same metrics can be reproduced from a clone in another folder. Data can be restored from the backup. The Pi refuses to load a model whose hash does not match. One action goes back to the previous model. A model that fails the gate test is not sent to the Pi.

### M4: Understand the home 🟡 Desk work done

We do not aim for a precise map of the whole home; the robot learns **places and how they connect**. Redrawing maps, the place graph, teaching places by conversation, looking around with the camera, the place recognition prototype, no-entry marks, recording floor values and surveying distant rooms are built (Phase 3 in §5 of [E2E_SPECIFICATION.md](E2E_SPECIFICATION.md)).

[Now]:

- [ ] Collect images of the taught rooms with the real car, measure the accuracy and choose a method. Aim for three or more rooms, two or three visits each on different days, six spots per room. The first room has had its two visits; two more rooms need two visits each. The user postponed this (2026-12-16)
- [ ] Record the floor values of the remaining rooms

[After M6]:

- [ ] Automatic calibration while driving (estimate the left-right difference from the logs, propose it, then apply it)
- [ ] Heading correction from image changes (visual odometry) and a record of where the car has been
- [ ] Confirm the place at startup: always begin with "I don't know where I am", then check clues, a look around and small turns in that order, and ask a person only if that does not settle it. No autonomous behavior until the place is known
- [ ] Detect being lifted, and tell floors of the building apart (appearance, being told, Wi-Fi strength; a barometer if that is not enough)

**Completion criteria**: The heading error after 3 minutes of driving is recorded. The accuracy on taught rooms is measured (target 90%; for going to a destination, at most 5% wrong and at most 30% "don't know" is enough. If that is not reached, tags from M6 fill the gap). Places are remembered after a restart. After being carried to another room and started, the robot knows the place correctly before it acts autonomously, and how often it had to ask is recorded.

### M5: Integration 🟡 Desk work done

Connect conversation and driving to deliver the core of the final goal. The intent API, arrival checks, place estimation, behavior on a low battery, learning reports and conversation summaries are built and tested in simulation (§13 of [APPLICATION_SPECIFICATION.md](APPLICATION_SPECIFICATION.md)).

[After M6] (requires recognizing places in M4):

- [ ] Going to a destination (`go_to`): plan the route on the place graph and pass the intent for each fork to the driving model. If it cannot go on, it stops and says why
- [ ] Reusing routes: save a route that worked and use it for the same request without calling the LLM. Sequences of steering angles and speeds are not replayed
- [ ] Exploring (`explore`): at a fork, choose the side not yet taken. No-entry places are left out
- [ ] Have the Pi report through `/api/status` a "stop" received while the car is standing still to look again (to be fixed before this is connected to conversation)

**Completion criteria**: "Go to the kitchen" makes the robot try, and it reports arrival or failure exactly as verified. While exploring, the share of ground covered twice is lower than without intents. "Has your driving improved lately?" is answered from real data.

### M6: Equipment review 🟡 In progress (front wheel repair and gyro done)

**Prepare the conditions for collecting driving data again.** The user chooses purchases from the candidates below. The same checks are measured before and after each change. Mounting is described in §10 of [E2E_SPECIFICATION.md](E2E_SPECIFICATION.md).

| Priority | Equipment | State | What it solves | How to check |
|---|---|---|---|---|
| Done | Repair of the left front wheel | 2026-12-31 | The leftward drift and being unable to turn right. One washer was removed on each side. If it turns badly again, check the play and the washers, then replace the rivet or the wheel | Straight runs and turns both ways with `m3_check` |
| Done | Gyro (I2C IMU) | 2027-01-01 | Measures and holds the heading. The correction shows no benefit yet, so it stays off by default | Within ±3° over 3 s straight |
| Done | USB microphone | 2026-12-30 | Spoken start signal in distant rooms | It acts on 「始めていいよ」 ("you can start") |
| 2 | An extra forward distance sensor (ToF or similar), or contact detection | To buy | Thin legs, cloth, low objects and angled walls that ultrasound misses | Stops short of legs or avoids them |
| 2 | Downward distance sensor | To buy | Telling a black mat from a real drop | Does not stop on the mat, stops at the edge of a desk |
| 3 | Rear sensor | Postponed | Obstacles and drops when backing up. No part fits the space | When a way to mount it is found |
| 3 | Wheel rotation sensor | To buy | Distance traveled. Requires replacing the motors | If the gyro and visual odometry are not enough |
| - | Printed AprilTags | Paper only | Correcting the position in each room | If place accuracy misses the target |
| - | Barometer | To buy | A change of floor when carried | If floors cannot be told apart otherwise |
| - | External disk | To buy | A backup outside the PC | When there is more driving data |

**Completion criteria**: 3 seconds straight stays within ±3° with no manual correction. The car stops short of legs that ultrasound misses, or avoids them. It does not stop on a black mat and does stop at a drop. For each piece of equipment fitted, the improvement is measured before and after.

### Maintenance (ongoing)

Vulnerability checks in CI, Dependabot, key-only SSH on the Pi, a firewall open only to the home LAN, and backups from the screen are done.

- [ ] Fix the Pi's IP address on the router (the user does this)
- [ ] Update the training and inference libraries (PyTorch, ONNX Runtime, LangChain and others) together: training and conversation must be measured again, so do this when retraining in stage 3
- [ ] Update Rust itself (pinned to 1.95) together with the Docker image
- [ ] CVE-2026-137940 in pillow is excluded from `pip-audit` (the affected feature is not used). When a fixed version is out, update and remove the exclusion
- [ ] The data viewer crashes very rarely (once in the tests on 2026-12-29, Windows `0xc0000374`): it could not be reproduced and the cause is unknown. If it happens again, keep the output in `data/logs` and investigate

**Completion criteria**: CI reports vulnerable dependencies. The Pi cannot be logged into with a password. The Pi's API cannot be reached from outside the home LAN.

### Document and web search (NeuraCPU): what is left (ongoing)

- [ ] Speak ten times for each route (driving, stopping, documents, web, conversation) and compare response times (`src.metrics.turn_report --by-route`)
- [ ] Check what the screen shows when the PC's Wi-Fi is really switched off
- [ ] Add evaluation questions not used for tuning, taken from real transcriptions
- [ ] On the NeuraCPU side: use the search rank when choosing evidence sentences, stop search from dropping words made only of symbols such as "▲", and load the embedding model before reporting ready

### M11: Two chat windows ✅ Everything planned is built (2026-12-23)

Conversation is split into the operator chat (Control Center) and talking with the robot. The design, the reasons, and the ideas that were tried and rejected are in [CHAT_DESIGN.md](CHAT_DESIGN.md).

- [ ] Measure Gemini on general questions again with the corrected evaluation (uses the free quota)

**Completion criteria**: On the evaluation sets, accuracy on in-scope questions is no lower than before the split, and at least 90% of out-of-scope questions are directed to the right window. Numbers from the operator chat match the Control Center screens. Either window can stop the car, and the operator chat can never move it. Only allow-listed fields are sent to Gemini. If one window stops working, the other window and the Pi's safety functions keep running.

### M12: Separate the projects' responsibilities 🟡 Reorganization inside PiCarX done (2026-12-22)

Give each project one role (D-11).

| Project | Role | What it does not hold |
|---|---|---|
| NeuraCPU (separate repository) | A general search-and-answer engine that runs on the CPU alone | PiCar-X names, documents or evaluations |
| PiCarX (this repository) | Moves the robot (Rust on the Pi), teaches it (driving and MLOps) and makes it talk (conversation agents and screens) | A general search-and-answer engine |

- **Plan B (done)**: PiCarX was reorganized internally by role. `python/tests/test_layers.py` checks the direction of imports
- **Plan C (decide when conditions are met)**: Move the Pi's Rust code or the shared conversation parts to another repository. Not now, because Rust and Python often change together. Revisit when a second real machine is used, when the Pi API, log format and model bundle can be versioned and frozen, or when a second project uses the shared conversation parts
- **Plan D (decide when needed)**: Move the parts that connect to NeuraCPU into NeuraCPU. Revisit when another application also uses the search server, or when contract changes keep forcing both sides to be fixed together

### M7: More functions on the Pi 🟡 Stage 1 implementation done

Use the Pi 5's spare capacity for functions that help even when the PC is off. Headroom measurement, self-diagnosis, spoken notices without the PC and the drive recorder are built and checked on the real car.

- [ ] Check on the real car that the battery and temperature thresholds are right
- [ ] [After M6] Detect the start of speech (VAD) from the on-board microphone on the Pi and send only the spoken parts to the PC

**Completion criteria**: The driving loop stays at 10 Hz or more with the added functions running. The recorder keeps images and sensor values from before and after a safety stop. With the PC off, the robot announces a low battery and a lost connection by voice.

### M8: Autonomous learning 🟡 Only gap detection is built

The robot finds places and situations where training is lacking, and goes from collecting data to training to deciding when to finish without human instructions.

- [ ] Gap detection: a tool that looks for situations where interventions cluster is built (`src.e2e.evaluation.weakness`). With the logs we have, clusters cannot be told from chance. Looking per place comes after M4
- [ ] Collecting data (drive slowly where data is lacking; ask in conversation if a person must help)
- [ ] Training and evaluation (do not adopt a model that is worse than the previous one)
- [ ] Deciding when to finish, and reporting how much was learned

**Completion criteria**: The robot automatically finds at least one place where training is lacking, goes from collecting data to deciding when to finish without human instructions, and measurements show fewer interventions at that place.

### M9: Harder instructions 🟡 Asking back and "look at me" done

- [x] "Look at me" (checked with one real person on 2026-12-30; at most 11° off), asking back on vague instructions, and refusing dangerous ones (§13.6 of [APPLICATION_SPECIFICATION.md](APPLICATION_SPECIFICATION.md))
- [ ] Instructions that involve a person's position or a time condition, such as "follow me" and "wait there"
- [ ] Measure the success rate of instructions as real users phrase them

**Completion criteria**: On "look at me", the robot faces a user who is within the camera's range. The success rate on the evaluation set is recorded. On a dangerous instruction it stops and says why.

### M10: Machine-independent platform and self-calibration 🟡 Built up to step 5 (not checked on a second real machine)

For any machine: connect it and its parts are known, it calibrates itself, and everything from data to model is verified with the same procedure (D-12).

**Rules**

- Detect automatically and ask people only about what remains unknown. Record how every value was decided. Unknown values start on the safe side and are replaced once measured
- Existing data, labels, models and training records keep their location and content. Records with no machine name are read as belonging to PiCar-X
- Calibration values are always measured. Values for a different weight cannot be calculated from experience with one machine
- Safety stays with the machine (on PiCar-X, the driving server on the Pi)

**Order**

1. [x] Registering machines and keeping their records (§4.6.2 of [E2E_SPECIFICATION.md](E2E_SPECIFICATION.md))
2. [x] The machine port and simulated machines (§4.6.3)
3. [x] Choosing how to measure, and cross-checking (§4.6.4)
4. [x] Self-calibration (§4.6.5). On PiCar-X it ran to the final verdict but did not reach ±3°
5. [x] Cause knowledge and the screen for switching machines (§4.6.6)
6. [ ] Check on a second real machine

**Completion criteria**: PiCar-X's straight driving can be calibrated to the end with nothing but a start signal. On three or more simulated machines with different drivetrains and sensors, the same code either finishes the calibration or says why it cannot and stops safely. Verification results for existing data and models do not change.

Simulated machines only show that the code is not tied to PiCar-X.

---

## 6. Open issues

Severity **S2** blocks the final goal, and **S3** concerns quality or the trustworthiness of evaluation. There is currently no **S1** in this table, meaning something that leads to a collision, a fall, being unable to stop, or a data leak (measures for objects that ultrasound misses are in M6).

| ID | Severity | Issue | Response | M |
|---|---|---|---|---|
| MAP-6 | S2 | One forward ultrasonic sensor and dead reckoning cannot map the whole home | Switch to recognizing places by camera and a place graph. If that is not enough, tags from M6 | M4 |
| LRN-2 | S2 | The driving model outputs steering only and has no notion of a destination | Limit it to short-range driving; the upper layer handles destinations | M4, M5 |
| LRN-3 | S2 | There is little driving data, and it was collected with a car that drifted left | Collect again after the equipment review | M3 |
| LRN-4 | S3 | Steering error does not show driving performance | Make "interventions per 10 minutes" the main metric | M3 |
| LRN-5 | S3 | The cleaner removes frames that disagree with the model, so numbers tend to look better | Judge improvement by real-driving metrics | M3 |
| LRN-7 | S3 | The "way ahead is blocked" output has a recall of 0.62 and cannot be used for safety | Revisit with driving data and manual labels for legs and cloth | M3 |

---

## 7. Postponed and rejected

### Postponed

- A local LLM on the Pi, and a vector DB (first check search quality with FTS5)
- Moving the camera, annotation and conversation screens into the Control Center, and a driving model that also predicts speed
- MLflow and DVC: the current lineage and the Control Center are enough. Reconsider when M8 increases the number of experiments
- A fixed test set: use cross-validation until there are about ten sessions
- A/B comparison of driving models and drift detection (M8), and signing models (if they are ever distributed from somewhere other than the PC)
- Compensating for latency in advance: at about 21 cm/s the car moves only about 2 cm during a 100 ms delay. Do this only once the delay is shown to matter
- Driving with small deliberate wobbles to find unfamiliar scenes (M8), and slowing down near people (M9)

### Rejected

- A precise map of the whole home from one forward ultrasonic sensor and dead reckoning
- Models that need a GPU, and 3D simulators
- Multi-agent designs
- Always-on MLOps infrastructure (MinIO, PostgreSQL, Prometheus, Grafana, Kubernetes)
- External labeling tools (Label Studio and others): correction logs and the data viewer are enough
- Driving by replaying recorded steering angles and speeds: the same command does not follow the same path, and the starting position and heading differ every time
- Moving the repository onto the backup disk
