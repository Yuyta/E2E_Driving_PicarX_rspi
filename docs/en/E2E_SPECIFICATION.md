# PiCar-X End-to-End (E2E) Autonomous Driving & MLOps System Specification

This document defines the current architecture and subsystem specifications of what is implemented on the SunFounder PiCar-X: **predicting the steering angle directly from images with a lightweight CNN (end-to-end)**, and **data collection, quality control and model management (MLOps)**. Plans are managed in [ROADMAP.md](ROADMAP.md).

> [!NOTE]
> - For the overall roadmap and progress, see [ROADMAP.md](ROADMAP.md).
> - For operating procedures, see the manual in the Control Center (`python/src/gui/web/static/manual.en.html`, in Japanese `python/src/gui/web/static/manual.html`). The commands are in [§7](#7-commands-using-uv).
> - For open issues, see §6 of [ROADMAP.md](ROADMAP.md).

---

## 1. Basic policy and scope

### 1.1 Basic ideas
- **Autonomous driving in open spaces at home**: drive freely through a home with no course, white lines or signs (rooms, corridors, between furniture), avoiding obstacles and dead ends and heading for open space.
- **No GPU (CPU assumed)**: a lightweight design in which both the PC and the Raspberry Pi run on the CPU alone.
- **Current architecture**: the safety functions and the autonomous driving loop run on the Pi (M1 and D-7 in the ROADMAP). The PC handles collection, training, evaluation and data management, and starting, watching and taking over runs.
  - PC: data collection GUI, data viewer, training and ONNX export, cross-validation, model deployment, operating the Pi's autonomous driving (`pi_autopilot.py`).
  - Raspberry Pi: a Rust/Axum HTTP server. Continuous camera stream, sensors, reflex loop, autonomous driving (inference with `tract`, §4.5.1), and run logs.
  - The two are connected by HTTP/JSON and the camera's MJPEG stream.
- **Driving data is collected after M6**: thin legs and cloth do not show up on the ultrasonic sensor, and a black mat cannot be told from a drop. The habit of turning left was reduced by repairing the front wheel on 2026-12-31. New driving data will be collected once the equipment review is finished and straight driving is confirmed (D-8 in the ROADMAP).

### 1.2 Out of scope
- ❌ **Large models (Vision Transformer / LLM) for frame-by-frame control**: they need a GPU and inference is slow. The LLM handles only higher-level intents such as destinations (M5 in the ROADMAP).
- ❌ **Heavy 3D simulators (Unreal Engine / CARLA)**: they consume dedicated GPU resources.
- ❌ **Large time-series deep learning (LSTM / video models)**: excluded to limit computation and memory.

### 1.3 Focus
- ⭕ **MLOps and experiment management**: automate versioning and quantitative evaluation of datasets and models.
- ⭕ **Continual learning (human in the loop)**: improve real driving by extracting failures and rebalancing data.
- ⭕ **On-board safety (Safety Layer)**: a multi-sensor fail-safe that does not depend on AI inference.
- ⭕ **Edge inference (Rust)**: ONNX inference completed on the Raspberry Pi alone (`tract`, implemented on 2026-11-14, §4.5.1).
- ⭕ **Tooling**: always use `uv` (`uv run` / `uv pip`) for the Python environment.

---

## 2. Overall structure

```mermaid
flowchart TD
    subgraph PC["Local PC (Python 3.11 or later / uv)"]
        GC["Data collection GUI<br>(gui_collector.py)"]
        RawData[("Raw data<br>data/raw/")]
        DC["Data cleaner<br>(cleaner.py)"]
        CleanData[("Clean data<br>data/processed/")]
        TR["Training & ONNX export<br>(train.py)"]
        Models[("Model registry<br>models/vXXX/")]
        EV["Model evaluation<br>(evaluate.py)"]
        CP["MLOps comparison CLI<br>(compare.py)"]
        AP["Operating and watching autonomous driving<br>(pi_autopilot.py)"]
    end

    subgraph Pi["Raspberry Pi (Rust / Axum Server :8080)"]
        API["HTTP API server<br>(/api/*)"]
        AD["Autonomous driving loop<br>(autopilot/)"]
        Calib[("Calibration file<br>/opt/picar-x/picar-x.conf")]
        Cam["Continuous camera stream (rpicam-vid)"]
        US["Ultrasonic sensor"]
        HW["Servo & motor PWM<br>(offsets applied automatically)"]
    end

    GC -- "Keyboard / gamepad" --> API
    API -- "Snapshot (Base64 JPEG)" --> GC
    GC --> RawData
    RawData --> DC
    Models -. "Residual inference" .-> DC
    DC --> CleanData
    CleanData --> TR
    RawData -. "Train on everything" .-> TR
    TR --> Models
    Models --> EV
    Models --> CP
    RawData & CleanData --> CP
    Models -- "Sent after the gate test" --> AD
    AP -- "Start, stop, desired direction" --> API
    API --> AD
    Cam -- "Images" --> AD
    AD -- "Steering and speed" --> HW
    Calib -. "Loaded automatically" .-> HW
```

---

## 3. About the development roadmap

Plans and progress are kept in [ROADMAP.md](ROADMAP.md) (milestones M0–M12). "Step" and "Phase" in this document are feature IDs used in code and comments.

---

## 4. Subsystem specifications

### 4.1 Data collection (`gui_collector.py`)
Drive manually while watching the camera on the PC, and record high-quality training data.

- **Module path**: `python/src/e2e/gui_collector.py`
- **Main functions**:
  - GUI built with PySide6
  - Real-time remote control with `PicarxClient` (synchronous HTTPX)
  - Recording toggle (`R` key / button) to save only the scenes needed
  - Images and steering labels written in full sync
  - Screen (since 2026-11-19, with the shared look of `src/qt_theme.py`): the top bar shows the destination, recording state, fps of arriving images (warning color below 10) and the emergency stop. On the left are the camera, the recording button and the number of saved frames; on the right the driving state (steering angle, speed, distance ahead, intent, motion check, gamepad), forward speed (the − and + buttons do not take the keyboard focus) and instructions. The right column scrolls when the screen is short
- **Keys**:
  - `W`: forward while held (set speed). The command is resent every 0.1 seconds and the car stops on release. It does not rely on key auto-repeat (the OS stops it when `A` or `D` is pressed while driving)
  - `S`: stop (speed 0)
  - `A` / `D`: while held, turn the steering left / right at 60° per second (up to ±35°). On release it returns to the center at the same rate
  - `X`: steering to neutral (0°) immediately
  - `Q` / `E`: while held, set the intent to left / right (both: no preference)
  - `R`: start / pause recording
  - After stopping because of a persistent mismatch, after stopping with `S`, or after the Pi refuses a command, the car does not start until every driving control (keys and gamepad) is released. When focus leaves the window, all keys are treated as released and the car stops (since 2026-11-09)
- **Gamepad (Nintendo Switch Pro Controller)** (`gamepad.py`, since 2026-11-11): read every 20 ms as an SDL GameController (pygame-ce, an additional dependency of `e2e`). Face buttons are read by position (`SDL_GAMECONTROLLER_USE_BUTTON_LABELS=0`) and mapped from position to the labels on the controller. It can be used together with the keyboard, and forward takes priority over backward
  - `A` / `ZR`: forward while held (set speed). `B` / `ZL`: backward while held (`DRIVE_SPEED`, because the lowest speed that turns the wheels backward has not been measured). Both: stop
  - Left stick left/right: steering in proportion to the tilt (the central 15% is ignored). D-pad left/right: full steering. Both approach the target at 60° per second like the keyboard
  - `X`: stop (same as `S`). `HOME`: emergency stop (same as the emergency stop on the screen). `＋`: toggle recording. `－`: steering to center. `Y` is not used, because it is next to `B` and easy to press by mistake
  - `L` / `R`: while held, set the intent (desired direction) to left / right. Neither or both means no preference. It does not change how the car moves (since 2026-11-12)
  - Connect to the PC by Bluetooth or USB-C. It can be disconnected even when listed under Bluetooth; if it does not respond, use USB-C or remove it and pair again
  - If the controller is disconnected, whatever was held is treated as released and the car stops. Check the connection and mapping with `uv run python -m src.e2e.gamepad`
- **Saved data format**: `python/data/raw/<session_timestamp>/` (not in git)
  - `images/frame_xxxxxx.jpg`: JPEG images at 160×120
  - `labels.jsonl`: one JSONL record per frame
    ```json
    {
      "index": 1,
      "timestamp": 1729000000.123,
      "frame": "frame_000001.jpg",
      "steering": -0.2857,
      "throttle": 0.5,
      "intent": "any",
      "stream_seq": 1234,
      "distance_cm": 42.3,
      "distance_far": false,
      "floor": [921, 939, 924],
      "battery_v": 7.88,
      "command": {"speed": 40, "steering_deg": -10.0, "since_s": 1.2, "camera_moving": false},
      "motion": {"yaw_rate_dps": -6.1, "expansion_rate": 0.08, "edge_flow_px_s": 14.2,
                 "image_moving": true, "approach_cm_s": 9.8, "...": "..."},
      "motion_check": {"flags": []}
    }
    ```
    - `steering` is normalized from `-1.0` (full left) to `+1.0` (full right) on a maximum steering angle of ±35°.
    - `throttle` is `0.5` only while a forward command is in effect, `-0.5` while a backward command is (since 2026-11-11), and `0.0` otherwise. `W` sends commands with a 600 ms expiry, so it becomes `0.0` once commands stop and the car halts (since 2026-11-08; earlier records stayed at `0.5` after stopping).
    - `intent` is the desired direction (`any` / `left` / `right`): which way to go at a fork, recorded only while `L` / `R` on the gamepad (`Q` / `E` on the keyboard) is held. It is the same value the upper layer (exploring and destinations in M5) passes to the driving model. The driving rule is "straight by default, toward the open side when blocked", choosing the intent's direction if there is one. Old frames without it are treated as `any` (since 2026-11-12).
    - `distance_cm` is the ultrasonic distance, `null` when nothing is detected. `distance_far` is `true` when no echo returned and the Pi judged it far.
    - `floor` is the floor sensor values (left, center, right) and `battery_v` the battery voltage. Both are read once per frame from the Pi's `/api/status`, `null` if unreadable (since 2026-11-09).
    - `stream_seq` is the sequence number of the camera stream. Collection uses this stream (about 15 fps). A gap in the numbers means frames were missed.
    - `command` is the command in effect at that frame (with its expiry), `motion` the actual motion estimated from camera images and the ultrasonic sensor, and `motion_check` the mismatch with the command (§4.7). Frames with a mismatch are left out of training. So are frames without a forward command (`command.speed` or `throttle` at 0 or below: stopped or going backward), because the steering angle then is no example of how to turn while moving forward in that scene (since 2026-11-10; the count is `skipped_stopped` in `metadata.json`).
- **When a mismatch persists**: if the same mismatch lasts 1 second, the car stops, the screen shows it, and memory keeps it as a "stopped driving" event.
- **Collection rate**: `CameraWorker` receives the continuous stream and reads the Pi's state once per frame. On the real car it ran at 15.0 fps with no missed frames (2026-11-09, and again in the collection on 2026-11-11). The old method, which fetched a still image and the ultrasonic value each time, took about 1 second (median).

---

### 4.2 Dataset management and automatic cleaning (`dataset.py`, `cleaner.py`)

#### 4.2.1 Dataset combining several sessions (`training/dataset.py`)
- **Module path**: `python/src/e2e/training/dataset.py`
- **Class**: `DrivingDataset(Dataset)`
- **Label rules**: `dataset/labels.py` (finding sessions, whether stopped, whether blocked, relabeling intents, steering classes). Training, the data viewer, the gate test and data reports use the same functions. It does not import `torch`, so screens that do not train stay light (the data viewer loads in 0.25 s and 25 MB instead of 3.8–4.0 s and 737 MB, 2026-12-23)
- **Specification**:
  - Whether `data_dir` is a single session, a list of sessions or a parent directory (`data/raw`, `data/processed`), it finds the `labels.jsonl` files below and joins them into one dataset.
  - Image paths are resolved per session. Records with a `source_dir`, such as cleaner output, read images from the original session.
  - `session_id` of each sample is the original session (used for splits and summaries). Old output that duplicated images uses `cleaned_meta.original_session`.
  - Preprocessing pipeline:
    1. Resize: 120×160 pixels (H×W)
    2. To tensor: `[0.0, 1.0]`
    3. Normalize: ImageNet values (`mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]`)

#### 4.2.2 Residual outlier filter (data cleaner) (`dataset/cleaner.py`)
- **Module path**: `python/src/e2e/dataset/cleaner.py`
- **Class / entry point**: `DatasetCleaner`, `clean_dataset()`
- **Detection algorithm (data-centric AI)**:
  1. Infer the steering angle $\hat{y}$ of every frame with a given trained model (`.onnx` or `.pth`).
  2. Compute the absolute residual $e = |\hat{y} - y|$ against the manual label $y$.
  3. Apply thresholds:
     - frames above the absolute error threshold (`--threshold`, default `0.4`, a deviation of about 14° or more)
     - or frames in the worst percentile (`--top_k_percent`)
     These are removed as late steering, confusion after a collision, or hand jitter.
- **Output**: `python/data/processed/<output_dir>/`
  - Images are not duplicated (the original data is the only source of truth)
  - `labels.jsonl`: the cleaned labels. `source_dir` in each record is a relative path to the original session (absolute if it cannot be relative)
  - `bad_cases.jsonl`: removed frames and the reasons (for debugging and analysis)
  - `cleaning_report.json`: removal rate and MAE before and after
  - `metadata.json`: statistics compatible with the registry
- **Caution**: because frames that disagree with the model are removed, the "MAE before and after" tends to look better. Do not use it as evidence of better driving.

#### 4.2.3 Manual labels (`dataset/annotations.py`)
- Driving data (`labels.jsonl`) is never rewritten; labels added by people go to `python/data/annotations/<session id>.json` (since 2026-11-16). Frames are identified by file name
- Values per frame: `tags` (free tags for filtering and counting), `exclude` (not used for training or evaluation), `intent` (overrides the training intent), `blocked` (overrides whether the way ahead is blocked; `null` makes it unknown), `note`
- Training (`annotations = true` in `configs/train.toml`): `exclude` frames are used neither for steering nor for learning whether the way is blocked. `intent` and `blocked` take priority over automatic labels (intent relabeling, ultrasonic distance, getting stuck). The hash of each session's annotations and the counts used are kept in `annotations` of `metadata.json` and of the cross-validation results
- Saving writes a temporary file and then replaces the original. Deleting the annotation file restores the original data

---

### 4.3 Model architecture and training (`training/model.py`, `train.py`)

#### 4.3.1 Model (`SmallDrivingCNN`)
A lightweight 4-layer CNN meant for CPU inference (median inference time on the Pi: 8.1 ms).

- **Input**: `[Batch, 3, 120, 160]` (RGB image, ONNX input name `input`) and `[Batch, 3]` (desired direction, 0 / 1 in the order `any`, `left`, `right`, ONNX input name `intent`, since 2026-11-12)
- **Output**: `[Batch, 1]` (predicted steering angle, `-1.0` to `+1.0`, ONNX output name `steering`) and `[Batch, 1]` (probability that the way ahead is blocked, `0.0` to `1.0`, ONNX output name `blocked`, since 2026-11-14). `blocked` is meaningful only when `blocked_output.trained` in `metadata.json` is true
- **Whether the way ahead is blocked**: another head (Linear(128 -> 32) + ReLU + Linear(32 -> 1)) gives a logit from the shared 128-dimensional features. ONNX outputs the probability after a sigmoid. It does not depend on the intent
- **Handling the intent**: a branched form with one output head per intent (conditional imitation learning). Image features and the first fully connected layer are shared, and only the value of the head matching the intent is output. This makes the model follow the intent more readily than concatenating the intent to the features. Without an intent it uses `any`. Old frames without a recorded intent are trained as `any`
- **Network**:
  ```text
  Input (3, 120, 160)
    │
    ├── Conv2d(3 -> 16, 5x5, stride=2) + BatchNorm2d + ReLU   -> (16, 58, 78)
    ├── Conv2d(16 -> 32, 5x5, stride=2) + BatchNorm2d + ReLU  -> (32, 27, 37)
    ├── Conv2d(32 -> 64, 5x5, stride=2) + BatchNorm2d + ReLU  -> (64, 12, 17)
    ├── Conv2d(64 -> 64, 3x3, stride=1) + BatchNorm2d + ReLU  -> (64, 10, 15)
    │
    ├── AdaptiveAvgPool2d((4, 4)) -> (64, 4, 4) = 1024 dimensions
    ├── Flatten
    ├── Linear(1024 -> 128) + ReLU + Dropout(0.3)               (shared by intents)
    │
    ├── head any  : Linear(128 -> 32) + ReLU + Linear(32 -> 1) + Tanh
    ├── head left : same
    ├── head right: same
    ├── output = sum of the three heads times the 0 / 1 intent (the value of the intent's head)
    │
    └── head blocked: Linear(128 -> 32) + ReLU + Linear(32 -> 1) (logit)
  ```

**A replacement we decided against (2026-12-23, measured on the PC only)**: small layers on top of features pre-trained on many images (DINOv2-small, frozen weights). Measured on 2,098 images, every 8th frame, leaving out one session at a time. The conditions are not identical to how the current model is measured, so this is a rough comparison.

| | Current CNN | DINOv2-small features |
|---|---|---|
| Share of blocked scenes found (about 74% of its claims are right) | 62% | 68% |
| Share of stuck scenes found (52 images) | 33% | 12% |
| Steering error, avoiding left / right (MAE, -1 to 1) | 0.280 / 0.323 | 0.326 / 0.311 |

It is not clearly better and does not solve getting stuck on thin legs that ultrasound misses, so we keep the current model. It does not replace the distance sensor in M6. Estimating distance from a single image (monocular depth) has been studied for indoor use, but we found no evidence for thin objects such as chair legs ([arXiv 2603.28890](https://arxiv.org/html/2603.28890v1)).

#### 4.3.2 Training (`training/train.py`)
- **Loss**: mean squared error (MSE) for the steering angle. When `blocked_loss_weight` is above 0, binary cross-entropy for "the way ahead is blocked" is added with that weight. The steering loss uses only frames valid for steering, and the blocked loss only frames with that label. With weight 0, training is exactly the same as without this head (checked, including the use of random numbers)
- **Labels for "the way ahead is blocked"**: assigned automatically from the ultrasonic distance. Below 40 cm is "blocked", 60 cm or more or no echo (`distance_far`) is "clear", and anything between or without a distance is not used (`blocked_near_cm`, `blocked_clear_cm`). Frames that were stopped, went backward, could not turn (`exclude`) or carry a mismatch flag are not used for steering but are used for this. Thin furniture legs and sound-absorbing objects are invisible to ultrasound, so "clear" labels contain mistakes too. Therefore frames where the car was told to go forward but could not (`no_motion`) are "blocked" regardless of ultrasound, and "clear" labels within 15 frames (about 1 second) before and after are not used (`blocked_stuck`, default true). Cross-validation also gives recall and precision per threshold, metrics on ultrasonic labels alone, and the share of stuck frames recognized from images (`blocked_detail`)
- **Relabeling turn intents** (`turn_intent`, true by default): the turning sections of automatic collection (`avoid` and `open_turn` in `policy_state`) and the following `cruise` frames until the steering returns to the center get the direction turned as their intent (`dataset.turn_intents`). Which way and how long to turn depends on what just happened and cannot be told from one image, so the upper layer (`avoidance.py` in autonomous driving) gives the direction as an intent. The recorded intent stays in `intent_recorded`
- **Optimizer**: Adam (`lr=1e-3`)
- **Settings**: `python/configs/train.toml` (epochs, batch size, learning rate, seed, validation sessions, `blocked_loss_weight`, `blocked_near_cm`, `blocked_clear_cm`, `blocked_stuck`, `turn_intent`, `flip_augment`). Command-line arguments override them
- **Reproducibility**: the seed is fixed and only deterministic algorithms on the CPU are used. The same data and settings give the same metrics
- **Splits**: by session. Without a validation session specified, the last one in name order is used. It does not train if there is only one session or validation is empty
- **Cross-validation** (`training/cross_validate.py`): trains leaving out one session at a time (fixed number of epochs, last weights) and evaluates on the session left out. Models are compared by this value. It also gives baselines that do not look at the image (`baselines`: always 0°, and the per-intent average of the training sessions). Since the intent states the turning direction, the model must beat the per-intent average. When the blocked output is trained it also gives recall, precision and the accuracy of always answering "clear"
- **Augmentation**: left-right flipping (`flip_augment`, default false). It adds copies of training frames with the image flipped, the sign of the steering reversed and left and right intents swapped. Evaluation uses original frames only
- **Export**:
  - Weights with the best validation loss: `best_model.pth`
  - ONNX: `model.onnx` (Opset 17, dynamic batch for input and output)
  - Metadata: `metadata.json`. Besides the number of epochs, batch size, best validation loss and sessions used, it holds the settings, split, preprocessing (input size, normalization values), metrics on the validation sessions, inference time on the PC, the data hash (computed from the content of the training samples) and the manifest hash of each session, the git commit and whether there were uncommitted changes, the environment (versions of Python, PyTorch and so on, and the hash of `uv.lock`), and the training history
  - Stack trace information is removed after the ONNX export (so local paths do not remain)

---

### 4.4 Offline evaluation and MLOps registry (`evaluation/`, `registry/`)

- **Offline evaluation (`evaluate.py`)**:
  - Mean absolute error (MAE) on the normalized scale and in degrees. It also gives MAE for left (below -0.15), straight and right (above 0.15), the mean difference between predictions of neighboring frames (wobble), and inference time on the PC (`evaluation/metrics.py`).
  - Results are written to `eval_metrics.json`.
  - It evaluates every frame in the given directory. If that contains training data, those frames are included. It is not used as a measure of driving performance.
- **Dataset registry (`registry/dataset.py`)**:
  - Analyzes each session's number of frames, driving time, FPS, straight/left/right ratio and mean steering angle.
- **Model registry (`registry/models.py`)**:
  - Scans saved models for version, epochs, validation loss, MAE and the presence of ONNX/PTH files.
- **MLOps comparison CLI (`registry/compare.py`)**:
  - `uv run python -m src.e2e.registry.compare` prints tables of raw datasets, processed datasets and model performance. The model table also shows the start of the data hash and of the git commit.
- **Lineage (traceability) (`registry/lineage.py`)**:
  - Using records alone, it links sessions → manual labels → model → cross-validation → runs on the Pi. Sessions and models are linked by `split` in `metadata.json`, labels by `data.annotations.hashes`, cross-validation by an identical training data hash (`data_fingerprint`), and runs by `model_version` in `run.json`. It only reads and never writes to data folders (unlike `registry/dataset.py`, it does not rewrite `metadata.json`).
  - Checked per model: presence of the ONNX file, preprocessing values, code commit and uncommitted changes, whether training data is unchanged since training (recorded manifest hash against the current manifest), label changes after training, and data hash mismatches between run logs and training. `verify_model_data` checks again with the hash of every file (“Verify data” in the Control Center).
  - Latest = the version with the newest creation time (`created_at` in `metadata.json`; the file time for old models without it). Valid = the stage is `approved` and the checks show no error.
  - Models trained from the Control Center are also linked to the job that made them (command, time, result, `data/jobs/<id>.json`).
  - Body versions are linked too ("Body versions" below). It warns about models trained on data from mixed versions, models whose data version differs from the current one, and versions whose content was rewritten after being recorded. If no version is registered it says nothing.
  - `uv run python -m src.e2e.registry.lineage --summary` prints a summary in JSON.
- **Body versions (`registry/body.py`, `configs/body.toml`)** (2026-11-21):
  - Driving data means different things depending on the body that collected it (equipment and calibration), so people record body versions in `configs/body.toml`. Each has an `id`, `since` (when it came into use), `title`, `equipment`, `calibration` (a copy of values on the real car such as the Pi's `~/.env`) and `notes`. The version at a given time is the last one before it. Existing versions are never rewritten; a change adds a new version (`uv run python -m src.e2e.registry.body add --id b4 --title … --set motor_balance=0`; list with `show`).
  - When collection starts (`gui_collector`, `auto_collector`), the version at that time is written to the session's `body.json` (version id, content hash, copies of equipment and calibration). Old sessions without `body.json`, and runs (`started_at` in `run.json`), get their version from the date. Collection and training continue even if the version file cannot be read.
  - Training records the version of each session and the content hash of each version in `body` of `metadata.json`.
  - The current version is b5 (2027-01-01, gyro fitted; calibration values as in b4). After changing equipment or calibration, register a new version before collecting driving data again.
- **Stages and deployment records (`registry/stages.py`)**:
  - Approval is kept in `models/registry.json`, in git together with the models: `candidate` (default), `approved`, `rejected`, `archived`. Every change adds the stages before and after, the time and the reason to the history.
  - Results of `push` (puts in use), `push --no_activate` (`install`) and `rollback` of `src.e2e.deploy.pi` are appended to `data/deployments.jsonl`. The host name is not kept. Stacking on push and going back one on rollback gives the version in use on the Pi according to the records. Operating the Pi outside the records makes this wrong, so it is shown next to the version of the Pi's last run.
- **Gate test (regression test) (`evaluation/gate.py`)** (2026-11-23):
  - Scenes are chosen by tags in the data viewer: `gate:left`, `gate:right` (scenes where it hit something, got stuck or failed to avoid; the direction it should avoid to) and `gate:straight` (scenes where it drove straight normally). If one frame has contradictory tags, the test does not start. Frames excluded from training can be tagged too (the test is separate from training).
  - It runs the `model.onnx` that goes to the Pi one frame at a time with the same preprocessing as training (values in `metadata.json`). The intent given to the model is set by the tag (the direction to avoid to, or `any` for straight; the recorded intent is not used, because it is the direction a person was pressing on the gamepad and not necessarily right for the scene). The driving model receives the direction as an intent and goes straight with `any`, so the test checks that it steers clearly in the given direction and does not turn on its own when given none. Left and right pass if it steers 5.25° (`STRAIGHT_LIMIT`) or more in the intent's direction; straight passes if the steering angle is 5.25° or less in size.
  - Conditions to pass (proposed values): at least 5 frames each for avoiding and straight scenes, pass rates of at least 70% for left and right and 90% for straight, and no type more than 5 points below the baseline. In addition, the model must use the image to decide the steering (next item). The baseline is the version in use on the Pi according to the deployment records, or else the latest `approved` version (choose with `--baseline`; `none` skips the comparison). Frames that passed before and fail now are listed.
  - **Whether it uses the image** (2026-12-23): passing the chosen scenes does not expose a model that ignores the image. Simply returning a fixed steering angle per intent (the averages of automatic collection: left -18.8°, no preference 0°, right 14.1°) passed all 144 frames. So on run logs not used for training (`val_sessions` in `metadata.json`), the steering error for the left and the right intent is compared with the best answer that ignores the image (the median steering angle of those logs), and the model fails unless its error is smaller. v006 has 8.7° on the left (12.5° without the image) and 9.6° on the right (12.7°), so it uses the image. It also fails when the logs are not available or there are fewer than 30 frames for either intent (a model that cannot be checked is not sent; a person can send it by giving a reason).
  - The result goes to `models/<version>/gate.json` (frame names and numbers only, no images). It keeps the hash of `model.onnx`, and lineage warns if the model changed after the test. The Control Center's model details show pass or fail and the pass rate per type.
  - `deploy.pi push` runs the test before sending. If it fails or cannot be run, it shows the reason, does not send, and keeps `gate failed: …` in the deployment records. Only when a person adds `--skip_gate "<reason>"` is the model sent without the test, and the reason is recorded.
  - It replays recorded images, so it cannot test the closed loop in which the model's decision changes the next image. Replaying whole runs has not been built yet.
- **Manifest (`dataset/manifest.py`)**:
  - Driving data is append-only per session. Each session gets a `manifest.json` (SHA256 and size of every file, and an overall hash), and `--verify` detects changes, missing files and additions. `metadata.json` can be rebuilt by summarizing, so it is excluded. Existing manifests are never rewritten.
- **Backup (`python/src/backup.py`)**:
  - Copies new and changed files of `python/data`, `python/models` and `data` to `PICARX_BACKUP_DIR` (the backup destination in the Control Center's settings). Run it from “Back up” in the Control Center or the launcher. Files at the destination are never erased. The memory DB is copied with SQLite's own mechanism, so the conversation window can stay open, and the previous copy is kept too (`.prev`). `--verify` compares contents and `--restore_to <empty folder>` restores
  - It contains images of the home and conversations, so folders synced to a cloud are refused. It warns when the destination is on the same drive as the repository
  - The time of the last backup is kept in `python/data/backup.json`. When driving data, runs or models have been added since, or 30 days have passed, the overview lists it under things to check

---

### 4.5 Where autonomous driving and safety functions run

Both the driving loop and the decision to stop run on the Pi (autonomous driving is in §4.5.1).

`autonomous_driver.py`, which ran inference on the PC and sent commands to the Pi, was removed on 2026-12-23. All 13 real runs since the loop moved to the Pi on 2026-11-14 ran on the Pi, which does the same processing (it can be restored from the Git history if needed). Its records remain in `data/disengagements/` (images before interventions, 2026-10-26 to 11-04) and `data/cycle_profiles/`. The steering values there are model outputs, not human corrections, so they are not used for training.

- **Measured period of the old method (analysis of the 2026-11-03 logs)**: median frame interval **1.14 s**, p10 1.04 s, p90 2.59 s (2,930 intervals). The main cause is thought to be starting `rpicam-still` for every picture. With continuous streaming, inference on the PC reached **15.0 Hz** too (p50; p95 88.1 ms; real car on 2026-11-04; M1 in the ROADMAP).

#### Where safety functions run

| Function | Runs on | When | Notes |
|---|---|---|---|
| Deciding whether driving is allowed | Pi (Rust) | On receiving `move` | 409 during an emergency stop, when the reflex loop has stopped, and with any danger or unknown value below |
| Ultrasonic stop (15 cm) | Pi (Rust) | Reflex loop (target 40 Hz), going forward | A value older than 300 ms is unknown and stops the car. With no echo, it counts as "far": forward is allowed and speed is limited to 60. However, if something was seen twice at nearly the same distance (within 15% or 10 cm) in the preceding 0.5 s, it is assumed to be still there and the nearer distance is used (2026-12-29, `held_echo` in `DistanceFilter`), because the echo drops out even when an object is there: with the car standing still, an object about 2 m away gave "no echo" 71% of the time (switching 80 times in 30 s; 90% of the gaps were within 1.24 s), and the run logs up to November contain 14 places where an object within 80 cm disappeared. A value seen only once (motor noise) is not used. Swapping the old and new versions in the same place, "no echo" was 20% (old) against 8% and 18% (new) for an object about 1.7 m away, and 100% and 99% (old) against 71% and 81% (new) at about 1.6 m. The lost time shrinks but does not vanish (gaps longer than 0.5 s are covered by the estimate in the next row). The car may hit sound-absorbing objects. |
| Stopping short of an object whose echo was lost | Pi (Rust) | Reflex loop, going forward | If the echo of something seen within 100 cm is lost or suddenly reads far, it is assumed to be still there at the last distance minus the distance traveled (forward is estimated 10% fast), and the car stops below 15 cm (2027-01-01, `safety/echo_track.rs`). If a new echo returns near the estimate (10 cm + 25% of the distance traveled unseen), that value is used. It is forgotten after turning 20° or more while unseen, or after 2 s unseen while standing still. Going backward is not blocked. Speed and wheelbase are the same values as `configs/motion.toml` (watched by a test). The stop event records that it stopped by calculation. **It does not help with objects that were never seen correctly (bedding, thin legs, steeply angled walls).** Measurements are in §9.3 |
| Drop detection | Pi (Rust) | Reflex loop, going forward | Calibrated from floor values. Below 35% of the floor per sensor (limit 300) is a drop. Going backward is not blocked. Rugs that reflect almost no light cannot be told from a drop and are treated as one (measured: rug about 30, beyond the edge of a desk 7–26). That is on the safe side, but the car cannot enter such a rug |
| Floor sensor fault | Pi (Rust) | Reflex loop, both directions | Stops if the value is older than 200 ms |
| Camera direction | Pi (Rust) | At the start of driving, and in the reflex loop | So the car never drives without looking where it is heading, forward and backward are refused until the camera has faced ahead for 0.6 s (`camera_turned`). The camera cannot be turned while driving, during autonomous driving or during an emergency stop. If instructions from the PC stop, it returns to the center on expiry. Autonomous driving returns it to the center before starting |
| Stop by TTL | Pi (Rust) | Reflex loop | `ttl_ms` is 50–1000. The car stops even if the PC disconnects |
| Normal stop `/api/drive/stop` | Pi (Rust) | On receipt | Stops the motors. Later driving is not refused (used for pausing the driving loop) |
| Emergency stop `/api/drive/emergency_stop` | Pi (Rust) | On receipt | Refuses forward and backward until the release API is called |
| Stop on exit | Pi (Rust) | SIGINT, SIGTERM | Stops the motors and exits. Does not run on SIGKILL or power loss |
| API token check | Pi (Rust) | Every request | `ROBOT_API_TOKEN` on the PC and `PICARX_API_TOKEN` on the Pi must match |
| Slowing down (when steering, near obstacles) | Pi (Rust) | Every autonomous driving cycle | `speed.rs`. Does not apply to manual commands |
| Backing up along the recent path | Pi (Rust) | In autonomous driving, at a drop or dead end | `trajectory.rs`. Never backs up beyond the recorded path |
| Detecting being stuck | Pi (Rust) | Every autonomous driving cycle | `stuck.rs` |
| Mismatch between command and actual motion | PC (Python) | During data collection | §4.7. Compares with the frame about 0.3 s earlier. Stops after 1 s |

---

### 4.5.1 Autonomous driving on the Pi (`rust/src/autopilot/`)

The whole driving loop runs on the Pi (decided on 2026-11-14), in a separate thread of the driving server. It can drive without the PC and is not affected by Wi-Fi latency.

- **One cycle**: wait for a new camera frame → do nothing if a human command has arrived → check with the safety decision whether it can go forward (switch the avoiding direction for an obstacle, and back up if held for about 1 second; back up from a drop and turn to the opposite side; wait if a sensor value is unknown; finish on an emergency stop) → preprocessing → check for being stuck → inference and avoidance → decide the speed and send the command (TTL 400 ms)
- **Preprocessing** (`preprocess.rs`): decodes the 320x240 JPEG, shrinks it to 160x120 by 2x2 averaging and normalizes with the values in the manifest. The same calculation as OpenCV on the PC (INTER_LINEAR at exactly half size)
- **Inference** (`model.rs`): `tract-onnx` 0.23 (upgraded from 0.22 on 2026-12-30. Measuring v006 on the car, answers to fixed inputs were identical and the median per inference went from 4.7 ms to 3.5 ms; `picar-x-rust model bench`, three times 200 each, without image preprocessing). Before loading, it checks the SHA256 of each file in the manifest, the input size, the order of intents and the output names, and refuses to load on a mismatch. An untrained `blocked` output is not used
- **Avoidance** (`avoidance.rs`): the same rules and values as `avoidance.py` on the PC
- **Speed** (`speed.rs`): the more it steers and the closer the obstacle, the nearer to the lowest speed (40). With no echo it is treated as having no distance
- **Backing up** (`trajectory.rs`): goes back with the same steering angles, only along the recorded forward path. Steps shorter than 50 ms because of a fast cycle are merged
- **Being stuck** (`stuck.rs`): compares a 40x30 brightness image with the one 0.5 s earlier. If the mean difference stays below 2.5 for 0.3 s, it records being stuck, switches the avoiding direction and backs up. Three times within 30 s ends the run
- **Human takeover**: when `/api/drive/move` or `/api/drive/steer` arrives during a run, autonomous commands stop (`human_takeover` is recorded). If taken over during inference or backing up, no autonomous command is sent. When human commands have been absent for 1.5 s, decisions from the middle of a turn are dropped and autonomy resumes. `pi_autopilot --gamepad` on the PC keeps sending the person's input until they press `＋` on the gamepad or touch nothing for 8 seconds. `/api/drive/stop` and the emergency stop end the run (`manual_intervention`)
- **Steering while avoiding**: it steers at least 20° in the intent's direction (`AVOID_MIN_STEER_DEG`; the model's value is kept if it steers harder). Speed is decided from the steering angle actually used
- **When it cannot get out**: at a drop it backs up only once along the path; still at the drop afterwards, no path to back along, or a second drop within 60 s. Being stuck three times within 30 s. Escaping by backing up more than four times within 30 s. Any of these ends the run. With `wait_for_help` (when using `pi_autopilot --gamepad`) it stops and waits for a person instead of ending (state `needs_help`, ends after 180 s). The PC asks for help by sound, gamepad vibration and display. When the person frees the car and lets go, the counts and the path start over and autonomy resumes
- **Floor calibration at the start**: refused if any sensor is darker than 40% of the brightest one (calibrating on a cable or mat would set the threshold too low). The PC shows why it was refused. A black mat cannot be told from a drop, so to drive on a floor without drops, start the driving server with `PICARX_DISABLE_CLIFF_GUARD=1` (the PC shows this)
- **Run logs** (`runlog.rs`): written to `~/picarx/runs/<run_id>/` (`PICARX_RUNS_DIR`). `run.json` (`model_version` and `data_fingerprint` from the manifest, the end reason `end_reason` in English (put into Japanese for screens and conversation by `python/src/e2e/end_reasons.py`), and the driving server's build commit `code.server`), `interventions.jsonl` (floor values and threshold for drops, distance for obstacles) and `cycles.jsonl` (per cycle: distance, the model's steering `model_deg`, actual steering, speed, intent, avoidance state, image change, inference time). Every write is flushed to disk (it survives power loss). Fetch them to the PC with `deploy.pi pull-runs`
- **Model versions** (`store.rs`, `picar-x-rust model ...`): stored in `~/picarx/models/versions/<version>/` and switched at once by replacing the `current` symbolic link. The version in use and the two before it are kept. The driving server only reads `current` (`PICARX_MODELS_DIR`)
- **API**: `POST /api/autopilot/start` (`speed`, `min_speed`, `intent`), `POST /api/autopilot/stop` (`intervention`), `POST /api/autopilot/intent`, `GET /api/autopilot/status`, `GET /api/autopilot/model`
- **PC side**: `src/e2e/pi_autopilot.py` (start, watch, stop, take over with the gamepad and record corrections), `src/e2e/deploy/` (building bundles, sending, rolling back, fetching run logs)
- **Limitations**: the Pi builds no map (occupancy grid) and shows no screen. Being stuck is checked only from image change; the PC's motion checks (optical flow, turning mismatch) have not been moved over

### 4.5.2 Drive recorder (`rust/src/recorder.rs`)

It keeps recent images and sensor values in memory and saves to the SD card only what came before and after an event. It does not save everything, because of the SD card's capacity and write endurance and to avoid keeping more indoor pictures than necessary.

- **Triggers**: safety stops by the reflex loop (except expiry), the emergency stop, and interventions in autonomous driving (human takeover, obstacle, drop, being stuck). Nothing is kept if the car has not driven in the preceding 20 seconds
- **Length**: 20 seconds before and 5 seconds after. Events in quick succession are merged, up to 60 seconds
- **Format**: in `~/picarx/clips/<date and time>/` (`PICARX_CLIPS_DIR`): `clip.json` (format version `format`, list of triggers `triggers`; `run_id` links it to the run log), `frames.jsonl` (per line: seconds from the start `t`, distance, floor, battery, direction, speed, steering angle, image name `image`) and `frames/NNNNNN.jpg` (the camera's JPEG as is)
- **Limits**: 200 clips and 500 MB in total; the oldest are erased beyond that. Nothing is written with less than 1 GB free on the SD card. It writes under another name and then renames, so a power loss leaves no partial record
- **Camera**: the recorder does not start the camera. It uses only images while another request keeps it running. Without images it still keeps sensor values every 0.2 s
- **Fetching**: `deploy.pi pull-clips` brings them to `data/clips` on the PC (not in git)
- **Checked on the real car** (2026-12-29): the driving loop stayed at 14.9 Hz or more while recording, and about 32 seconds around a stop were kept (§9.3)

### 4.5.3 systemd service (`scripts/pi/picarx.service`)

It runs the driving server with write access limited to the folders `runs`, `clips` and `surveys` (`python/tests/test_e2e_pi_server.py` checks that this matches the folders the server uses). The model folder is read-only, so a problem in the driving server cannot rewrite a model. Versions are switched only by `picar-x-rust model ...`, run by someone logged in over ssh. After an abnormal exit it restarts after 3 seconds (starting does not move the car).

The user installs it once, from a terminal on the PC: `uv run python -m src.e2e.deploy.pi_setup` (asks once for the Pi's administrator password, and then also does "Restricting access" below). Installing does not make it start automatically. After installation, `deploy.pi_server start` / `stop` use this service, and whether drop detection is off is rewritten to `~/picarx/server.env` at every start (a setting for one floor is not carried over). Without the installation everything works as before.

**Installed (2026-12-30, by the user).** Running as a service, floor calibration, the camera at 14.9 fps, the reflex loop at 39.9 Hz, speech, listening on the car's microphone, and saving to and erasing from `surveys` all worked, and after being crashed on purpose it restarted in about 3 seconds. Password-free `sudo` is allowed only for `start` and `stop` of this service (and `picarx-netcut` from before). **Autonomous driving under this service has not been tried yet.**

**Restricting access (`scripts/pi/install-lockdown.sh`)**: SSH accepts keys only (no passwords), and connections from outside the home LAN are refused (`lan-only.nft`. It does not block the Pi's outgoing traffic. Only connections from addresses used inside the home are accepted, so shared VPN addresses cannot get in). It is kept only if the PC can connect again afterwards, and is undone automatically if that is not confirmed within 60 seconds. Undo it with `pi_setup --undo_lockdown`. Before installation, the rules (LAN connects, outside is refused, outgoing works) and three cases (success, cannot reconnect, interrupted) were checked in an isolated environment on the Pi (2026-12-30). After installation, a password gives `Permission denied (publickey)`, a key gets in, and the Pi can reach the outside. Access from outside the LAN was tried only in the isolated environment.

### 4.6 Hardware calibration layer (`rust/src/picarx/core.rs`)

It absorbs individual differences in the PiCar-X servo gears (a few degrees) and the speed difference between the rear wheels. For now values are measured and set by hand. Estimating and correcting them from logs while driving is planned in M4 of the ROADMAP.

- **Loading the calibration file automatically**:
  - At startup it looks for `/opt/picar-x/picar-x.conf`, `/etc/picar-x/picar-x.conf` and `~/.config/picar-x/picar-x.conf`.
  - It parses `picarx_cam_pan_servo`, `picarx_cam_tilt_servo` and `picarx_dir_servo`.
- **Overriding with environment variables**:
  - `CAM_PAN_OFFSET`, `CAM_TILT_OFFSET` and `DIR_SERVO_OFFSET` override them.
- **Offsets added when driving the servos**:
  ```rust
  set_cam_pan_angle(pan_offset - angle);  // the servo turns left for positive values, so this is reversed to make right positive
  set_cam_tilt_angle(angle + tilt_offset);
  set_dir_servo_angle(angle + dir_offset);
  ```
  This makes the camera face straight ahead and removes the steering offset as soon as the Rust server starts.
- **Rear wheel speeds** (`try_drive`):
  - When steering, the inner wheel is slowed (`wheel_speeds`; at steering angle θ the inner wheel runs at speed ×(100−|θ|)/100). The split can be changed with `TURN_INNER_SLOWDOWN` (slowing the inner wheel, default 100) and `TURN_OUTER_BOOST` (speeding up the outer one, default 0) (2026-12-29, both in %, 0–250). Inner is speed ×(1−|θ|/100×inner/100) and outer is speed ×(1＋|θ|/100×outer/100), never beyond ±100. The values appear in `calibration` of `/api/status`, and a difference from the recorded body version is reported (compared with the defaults if the version does not state them)
  - Then `MOTOR_BALANCE` (%, up to ±30, default 0) corrects the left-right difference (`balance_wheels`, since 2026-11-11). Positive slows the right wheel and negative the left by that amount. Positive steers toward the right, the same direction as `DIR_SERVO_OFFSET`. It applies both forward and backward.
  - At startup it prints `✓ Servo offsets applied: Dir=…` and `✓ Motor balance applied: …%`.
- **Current values on the real car** (only in the Pi's `~/.env`, not in the repository): `DIR_SERVO_OFFSET=0`, `MOTOR_BALANCE=0`. `DIR_SERVO_OFFSET` went from 6 to 0 on 2026-12-31, when the dragging left front wheel was repaired (§9.3). The leftward drift before that did not respond to the rear wheel speed correction: the turning speed stayed the same with `MOTOR_BALANCE` at 0, 10 and 20.

### 4.6.1 Machine configuration table (`configs/machine.toml`, `registry/machine.py`)

It lists the parts fitted to the current machine and its range of motion, and derives the available functions and safety settings from them. A function lacking a part states what is missing as the reason.

- **Safety leans to the strict side**: without a forward distance it does not allow going forward. Without a view of the floor it does not allow driving where the car could fall. Without a rear distance, it backs up only along the path it came. What the machine cannot guarantee is listed as things people must watch
- **Not used for safety while driving**: the Pi's driving server protects itself with its own values. `python/tests/test_e2e_machine.py` compares the table with the Rust source to check that both agree (stopping distance, camera swing, speed limit). CI fails if they drift apart
- **Difference from `body.toml`**: `body.toml` is the history of equipment and calibration, used for the lineage of driving data. `machine.toml` describes only the current machine

### 4.6.2 Registering machines and keeping their records (`registry/probe.py`, `registry/machines.py`)

It examines a connected machine over ssh and drafts a configuration table (2027-01-01). It neither moves the car nor writes anything to the machine. `uv run python -m src.e2e.registry.probe` only shows the result, and `--save` registers it.

- **It records how each value was decided**: automatic (read from the machine), kit (recognized as a commercial kit in `configs/kits/`), safe side (unknown, so a slow or short value), person (an answer given with `--set`)
- **Detected automatically**: the computer, the camera model, audio parts and an I2C gyro (identified by both address and part number). If the driving server is running, it also checks whether distance, floor and battery values can be read
- **What it cannot know**: the drivetrain and range of motion are unknown until the machine moves. For a kit it fills in known values; for an unknown machine it asks a person about the drivetrain only. The camera is assumed to face forward on an unknown machine, to be confirmed. For speakers it can see only as far as the audio circuit
- **When parts are added**: they are appended to the configuration table, and a body version is created automatically (calibration values copied from the previous one). **Parts that are not found are not removed**, because the machine cannot tell a removed part from a fault or a loose wire
- **Machine name**: `machine` is kept in a session's `body.json`, in `body` of a model's `metadata.json` and in the `manifest.json` of the bundle that is sent. **Records without a name are read as belonging to `picar-x`.** Existing records are not rewritten
- **No mixing**: sessions from different machines cannot be trained together. A model for a different machine cannot be sent (there is no option to skip this)
- **Location**: PiCar-X stays in the existing `configs/` and `data/`. Other machines use `configs/machines/<id>/` and `data/machines/<id>/`. Which computer is which machine is in `data/machines.json` (not in git; serial numbers are hashed)
- **Still PiCar-X only**: driving, collection, the earlier calibration tools and the screens. Run logs (`run.json`) do not contain the machine name; they are separated by location
- **Check at every connection**: the Control Center's connection display tells you if the presence of the gyro differs from the registration. It does not examine the machine over ssh; it looks only at its state (`/api/status`)

Result on PiCar-X (2027-01-01): with the driving server running or stopped, and without any answers, the draft matched the hand-written `machine.toml` (except for how part numbers are written). However, the drivetrain, range of motion, camera direction and stopping distance came from the kit's known values, so they are not confirmed by measurement.

---

### 4.6.3 The machine port and simulated machines (`src/robot/`)

It gives "move", "measure" and "stop" one form, so calibration and verification procedures need not know the machine's name or how to communicate with it (2027-01-01, `robot/port.py`).

- **Contract**: output is −100 to 100% (positive is forward), turning −1 to 1 (1 is the machine's limit, positive is right), and turning rate is positive to the right. Values out of range are refused, not clamped. Values that are not fitted or cannot be read are None, distinct from "far". Refusals by the machine and lost connections are not hidden
- **PiCar-X** (`robot/picarx.py`): only calls the driving server's API; the Pi makes the safety decisions as before. The existing collection and autonomous driving do not go through this port yet
- **Connecting** (`registry/connect.py`): `adapter` in the configuration table selects the port. It does not connect to a machine other than the current destination. `uv run python -m src.e2e.registry.connect` only reads the state
- **Simulated machines** (`robot/sim.py`, `--id sim-<name>`): the clock is simulated too, so procedures can be tried in a short time

| Name | Drivetrain | Can measure | Hidden quirk |
|---|---|---|---|
| `small-steer` | Front-wheel steering | Distance ahead, floor, gyro, battery | Steering center 4° to the left |
| `two-wheel` | Left-right difference | Distance ahead, wheel rotation | Weak right wheel |
| `heavy-four` | Left-right difference, heavy | Distance ahead and behind, floor, gyro, battery | Weak left wheel, long stopping distance |
| `no-heading` | Left-right difference | Distance ahead only | None (cannot measure heading) |
| `dragging` | Front-wheel steering | Same as `small-steer` | Left wheel drags (a person must repair it) |
| `all-sensors` | Left-right difference | Everything (including a camera showing the pattern of the wall ahead) | Slightly weak right wheel. For testing cross-checks |

The numbers for simulated machines were not measured on real ones. Slipping on the floor and sound reflection are not reproduced. Camera images show only the pattern of a flat wall ahead.

### 4.6.4 Choosing how to measure, and cross-checking (`calibration/`)

Heading change, distance traveled and speed are measured with the parts that are fitted, not by the machine's name (2027-01-01, step 3 of M10 in the ROADMAP). `calibration/record.py` records "measure at rest → move → stop and wait → measure at rest", and `calibration/measure.py` chooses and cross-checks.

| Measured | Method (possible error) | Not used when |
|---|---|---|
| Heading | Gyro (±1° + 3% + jitter at rest) | Gaps, frozen values, or turning at the start or end |
| Heading | Difference in left and right wheel rotation (±2° + 10%) | The distance between wheels `drive.track_cm` is unknown |
| Heading | Comparing still images before and after (±2° + 15%) | Turned more than 15°, no matching spot found, or the field of view `camera.hfov_deg` is unknown |
| Heading | Image flow while driving (±9° + 20%) | Fewer than 60% of images usable, or turned more than 45° |
| Distance, speed | Wheel rotation (5% + 1 cm for distance, 0.5 cm/s for speed) | Turning at the start or end |
| Distance, speed | Change in distance ahead or behind (5% + 2 cm for distance, 1 cm/s for speed + the effect of the angle) | Farther than 150 cm, values jumped, heading changed more than 15°, or **the heading is unknown** |

- **Cross-check**: if values from different sensors are apart even allowing for their errors, the result is `conflict` and **none of the values is used**. There is no majority vote; if exactly one is off, it is named as the first thing to examine. With only one measurement the result is `single` (not cross-checked); if they agree it is `checked`, and the value with the smallest error is used. Two methods using the same camera do not count as a cross-check
- Speed is measured over the second half, excluding the start. It is not used if the speed keeps changing during that time
- **The errors are provisional**: set from disagreements on PiCar-X (§10.2) and experience. They have not been checked on other machines
- **Simulated machines** (9 sets, 648 runs in total, with random output, turning, duration and distance to the surface): every measured value had the true value within its error. This is the result after the first 3 sets revealed values outside the error and a false conflict, and three fixes were made (not using distance when the heading is unknown, not using image flow after a large turn, adding the effect of the angle to the error in speed)
- **PiCar-X**: measured three times at rest, and the gyro and photos agreed within 0.2°. Driving through the port has not been measured. Reading back the three straight runs of 2027-01-01, the gyro gave values, but the photos before and after were unusable all three times (white walls and floor have few features, and the view changes as the car advances). **Where there is little pattern, PiCar-X has only the gyro for heading and cannot cross-check**
- PiCar-X can measure distance and speed only by the distance ahead, without a cross-check (it has no wheel rotation or rear distance sensor)
- Usage: `uv run python -m src.e2e.calibration.measure` (what it can measure with), `--still` (measure at rest). This tool can drive only simulated machines

### 4.6.5 Procedures and self-calibration (`calibration/procedures.py`, `run.py`, `trim.py`)

The machine drives and measures itself to decide the correction for going straight (2027-01-02, step 4 of M10 in the ROADMAP). Each procedure states the parts it needs, what must be done first and the condition to pass, and only those suited to the machine are run.

| Procedure | First | Passes when |
|---|---|---|
| Output that moves the car | ― | Raising from a weak output by 5, it moves twice in a row at the same output. Straight runs use 1.25 times that or the usual output, whichever is larger |
| Correction for going straight | Output that moves the car | In ten runs of about 60 cm, the heading change is within ±3° every time (narrower when the available distance is short; ±2° at the least) |

How straight driving is calibrated:

1. Measure three times with the current correction. If already within range, continue to ten runs to confirm and do not change the correction
2. Try corrections **without saving them**, measure their effect, and find the value that makes the turn 0 (it is added to the turn command, so the form is the same on every machine)
3. Save it and measure ten more times. Keep it only if the size of the turns (root mean square) is below 70% of what it was. If any run is out of range it says "not a pass". If it did not improve, or stopped partway, the previous value is restored

It stops and tells a person, without correcting, when: the turn differs every time (more than three times what the error allows), the correction exceeds its limit of 0.25 (10° of steering on PiCar-X), the correction has no effect or the opposite effect, or only one side moves.

Safeguards while driving: it keeps "the distance at which the machine stops itself + 25 cm" ahead. It stops if the distance suddenly shrinks by 25 cm or more and stays so for 0.5 s, at a drop, when no motion is seen, or on turning more than 25°. Even if the time estimate is off, it stops by distance at the planned length (about 60 cm, 69 cm at most plus the reading delay). If the distance ahead jumps between two values at rest and does not settle, it does not drive. It backs up only along the path it drove, correcting heading and sideways offset, and ends if it cannot return to the starting place (20 cm, 10°, 25 cm sideways).

- **Saving**: on PiCar-X it rewrites only the `DIR_SERVO_OFFSET` line of `~/.env`, restarts the server, and adds a body version if the value changed. It does not read the other lines
- **When it cannot measure**: it records the reason and repeats the run. It stops after four failed measurements in one calibration
- **Records**: `data/calibrations/<date and time>.json` (every run and the results; not in git)
- **Resolution on PiCar-X**: steering moves in 1° steps. Calculated from a wheelbase of 12.5 cm and 21 cm/s, 1° changes the heading over 3 seconds by about 5°. A drift below about 2.5° cannot be corrected, so it is left alone
- **Simulated machines**: over 84 cases with random quirks and distances on four types (front-wheel steering, two-wheel, heavy four-wheel, all sensors), 66 passed, 10 improved but failed, 1 failed unchanged, 7 stopped (5 because the turn differed every time, 2 because the heavy machine lacked space ahead), and there were 0 collisions. The longest run was 71 cm. The dragging machine stopped and asked for a mechanical inspection, and the machine that cannot measure heading gave the reason without moving
- **The real PiCar-X** (2027-01-02, wooden floor, output 50, without the gyro's straight-line correction): with nothing but a start signal it made 18 runs and reached the final verdict. Runs were 59–63 cm for a plan of about 60 cm. Ten runs with the current correction averaged 2.3° to the right, and 4 were outside ±3° (6.0° at most). That drift is smaller than a 1° steering step, so the correction was not changed. The same command varies by a few degrees each time, so a steering correction alone does not pass
- **Found and fixed on the real car**: the gap of a half-open door reads as "far" (it does not drive if no surface is visible). In some places the distance ahead jumps repeatedly to a value about 45 cm shorter with nothing there (cause unknown; only 0.5 s in a row counts as an object, and it does not drive if the value does not settle at rest). Overestimating the coasting distance made it drive 95 cm (it now also stops by distance)
- **Unknown**: saving a correction and measuring again on the real car has not been tried, because no change was needed (only simulation and a fake ssh). The heading on the real car was measured by the gyro alone and could not be cross-checked with the camera at a white wall. The sideways offset is a calculated estimate, not a measurement. Soft objects and thin legs cannot be found by these safeguards either

### 4.6.6 Cause knowledge and switching machines (`configs/causes.toml`, `calibration/causes.py`, `gui/machines.py`)

When calibration fails or driving seems wrong, it picks causes from symptoms (2027-01-02, step 5 of M10 in the ROADMAP).

- **Knowledge (`configs/causes.toml`)**: 13 symptoms, 19 causes (how to check, how to fix, the drivetrains and sensors concerned) and 9 pieces of evidence (on which machine, when, and whether confirmed, suspected or ruled out). All evidence is from PiCar-X for now; a cause with none is shown as general knowledge
- **Order**: confirmed on this machine → suspected on this machine → confirmed on another machine → general knowledge → ruled out on this machine. Causes that do not fit the drivetrain and sensors (such as steering on a two-wheel machine) are not shown. It is an order for checking, not a probability
- **Link to calibration**: the reason a procedure stopped, and results with runs out of range, are given a symptom name. The command shows the top three
- **What people confirm**: recording "this was the cause" or "not this" on the screen adds to `causes_found.jsonl` in the machine's data location (not in git) and is used for ordering from then on. Nothing is kept for simulated machines
- **Switching machines**: each tool (`workflows.py`) states the kinds of machine it runs on (`runs_on`) and the parts it needs (`needs`). Only tools suited to the selected machine are shown; the others are grouped with the reason. The server checks again at launch
- **Protection against moving the wrong car**: if the selected real machine differs from the destination in the settings, tools that use the car cannot be started. The "this moves the car" confirmation is skipped only when the arguments point solely to the selected simulated machine. Rewriting the arguments to point to a real car is refused
- **Checked**: on a simulated machine with a dragging left wheel, calibration judged "only one side moves" and dragging came first. For the PiCar-X records of 2027-01-02, play in the steering (suspected) comes first. With PiCar-X selected, the tools and arguments are the same as before switching was built
- **Limitations**: the record screens (data, models, runs and so on) are not separated by machine; selecting another machine shows a notice that the records are PiCar-X's. Whether the order of causes is right has been checked only with the simulated dragging. It has not been tried on a second real machine

### 4.7 Detecting mismatches between commands and actual motion (`motion/`)

PiCar-X has no sensor for wheel rotation, so actual motion is estimated from camera images and the ultrasonic distance and compared with the command (M3 in the ROADMAP).

- **Image motion (`motion/estimator.py`)**: tracks feature points in 160×120 grayscale (Lucas-Kanade, dropping points that do not return when tracked back) and fits a model of translation + expansion + rotation with RANSAC. Motion of only part of the image, such as a person, becomes an outlier.
  - Compares with the frame about 0.3 s earlier and converts to values per second (so the same thresholds work at any rate)
  - Heading change (degrees/s): sideways shift of the scene × horizontal field of view / 160. Positive is clockwise. The horizontal field of view is 53.5° (the OV5647's value, not calibrated)
  - Expansion rate: positive when going forward. With one camera the distance in cm is unknown
  - Change in ultrasonic distance: used only within 150 cm and when the change is 100 cm/s or less
  - "Unknown" with fewer than 12 feature points or when tracking fails
  - About 1.3 ms per frame on the PC
- **Judging mismatches (`motion/checker.py`)**: no judgment for 0.5 s after a command changes, nor while the camera is moving.
  - `no_motion`: the command is speed 40 or more (`MIN_MOVING_SPEED`, the lowest speed at which the car reliably moves) but the image does not move and the ultrasonic distance does not change (images alone if ultrasound is unusable). Unknown if the image is unknown and ultrasound is unusable
  - `turn_mismatch`: turned faster than 8° per second in the opposite direction at 15° or more of steering, or faster than 15° per second at 3° or less. When going backward the direction is reversed for comparison. Once speed and wheelbase are calibrated, it compares with the amount expected from a bicycle model and flags anything outside 0.5–2 times
  - `uncommanded_motion`: while stopped, 60% or more of the feature points moved together (the whole scene moved). If the ultrasonic distance does not change, only the camera is assumed to have moved and the result is unknown
  - The same mismatch lasting 1 s counts as persistent
  - All thresholds are proposed values, to be calibrated on a course marked on the floor and with deliberate wheel slip
- **Monitoring (`motion/monitor.py`)**: follows the commands sent, including their expiry (TTL) (`CommandState`), and reports a persistent mismatch once. Shared by the collection GUI, automatic collection and `m3_check`. Memory keeps it as an event of type `motion_mismatch`.
- **Settings (`configs/motion.toml`)**: thresholds, horizontal field of view, speed and wheelbase. Read at startup by the collection GUI and autonomous driving. Calibrated by measuring on the real car (`src.e2e.m3_check`).
- **Measuring on the real car (`m3_check.py`)**: records estimates and judgments per scene (still, a person walking past, being pushed, straight, turning, wheels off the ground), and `calibrate` proposes values for the settings. The procedure is in §9.2.
- **Analyzing logs (`motion/analyze.py`)**: analyzes recorded sessions afterwards and writes `data/derived/motion/<session_id>.jsonl` (sessions are append-only, so they are not rewritten). Old-format logs have no command expiry, so many `no_motion` flags appear.

---

## 5. Feature details

[ROADMAP.md](ROADMAP.md) is the authority for plans and progress. This section describes what is implemented and its limitations.

### Phase 1: Lightweight MLOps and model registry
- **Dataset Registry (`registry/dataset.py`)**: computes statistics of each run log (total frames, driving time, FPS, straight/left/right ratio, mean steering angle).
- **Model Registry (`registry/models.py`)**: lists training settings, epochs, validation loss and MAE of `models/vXXX`.
- **Model Comparator CLI (`registry/compare.py`)**: shows them as tables with `uv run python -m src.e2e.registry.compare`.
- **Limitation**: it does not handle real-driving metrics such as the number of interventions.

---

### Phase 2: Collecting data and retraining
1. **Recording interventions**: the Pi writes the run logs (`rust/src/autopilot/runlog.rs`, §4.5.1). For human corrections, the PC keeps the images and input during a takeover with `pi_autopilot --gamepad` in `data/interventions/` (`intervention.py`, 2026-11-14).
2. **Dataset Merging**: training on several sessions together is supported.
3. **Retraining Pipeline**: the flow of training, cleaning and retraining is implemented. Earlier driving data, `clean_v1`/`clean_v2` and models `v001`–`v005` were erased on 2026-11-12, including backups, because the driving rules changed.
   - The current driving data is the eight sessions collected on 2026-11-13 under the new rules. See the current count under "Data" in the Control Center.

---

### Phase 3: Safety functions and spatial mapping
Functions that stop the car, and decisions about speed, backing up and being stuck, run on the Pi ([§4.5](#45-where-autonomous-driving-and-safety-functions-run)). The PC-side parts of Phase 3.2 (speed), 3.3 (watching the connection), 3.4 (backing up along the path) and 3.6 (being stuck) were removed on 2026-12-23.

1. **Phase 3.1: Drop detection (moved to the Pi)**: stops when any grayscale sensor under the car is below its calibrated value. The threshold is calibrated on the current floor at the start of a run. It passed the drop test on the real car (§9.1). A black mat cannot be told from a drop.
2. **Phase 3.5: Occupancy grid (`mapping/occupancy_grid.py`)**: builds a 2D map from dead reckoning and the forward ultrasonic sensor, decaying over time. Maps can be saved as `.npz`. The speed factor and wheelbase are the measured values in `configs/motion.toml`. To check without driving, redraw a map from the Pi's run logs and human corrections with `uv run python -m src.e2e.mapping.replay --run data/runs/<run id>`, or open a saved map with `--map <file>.npz`. `mapping/picture.py` draws a redrawn map as two images, an environment map and a confidence map. For confidence, the ultrasonic beam is taken as a 10° fan to each side, and the number of measurements from a different place or direction is counted per 2.5 cm cell: high (3 or more agree), low (2 or fewer), contradictory (the smaller side has 2 or more and at least a quarter of the total). Dead-reckoning drift is not included.
   - **Limitation**: with no encoders and with dead reckoning not using the gyro, errors from slipping accumulate. To continue an earlier map, place the car at the position and heading where it ended.
3. **Place graph (`places/graph.py`)**: holds places in the home (name, other names, no-entry mark, floor) and their connections. A connection has, per direction, the intent to pass to the driving model when leaving and the numbers of successes and failures. Routes take the fewest places and never pass a no-entry place. It is saved in `data/places/graph.json` (not in Git). Add to it by conversation (3.9 of APPLICATION_SPECIFICATION) or with `python -m src.e2e.places.graph`. Connections can be added only by command.
   - **Usual floor values (`places/floor.py`)**: for each place it remembers up to 10 calibrated floor values (left, center, right), newest first. If the next calibrated value is more than 1.6 times away from all of them, it says the floor differs from usual. The same white floor varies by about 1.25 times from day to day, and rugs and cables differ by more than 2 times, so the limit is between them
     - **It does not change the Pi's decisions**: only the Pi computes the threshold (35% of the floor, limit 300), holds the lower limit for refusing calibration (60) and decides to stop at a drop. Remembered values are never sent to the Pi as thresholds, because a mistaken place would make it miss a drop
     - Values from a different floor are remembered only when a person adds `--accept`. Mixing them in automatically would shift the baseline little by little
     - In autonomous driving it compares when given `pi_autopilot --place リビング` ("living room"), and only reports without stopping. 1.6 is a desk value and **has not been checked on a slightly dark rug** (the rug tried on 12-31 was as dark as about 30, so the Pi refused calibration before any comparison)
8. **Place recognition prototype (`places/images.py`, `places/carry_gui.py`, `places/recognize.py`)**: guesses which taught place the look-around images show. It is not used in conversation or driving yet.
   - **Images**: one collection is kept as a "visit" in `data/places/images/<date and time>/` (not in Git, never sent outside the PC). `look` puts the car on the floor and treats three images, left, center and right, as one question. `carry` is carried by hand, keeps one sharp image per second, and treats 5 seconds as one question. To collect by hand, use the screen (`places/carry_gui.py`): at each spot, turn once around in 15 seconds, with the start, halfway and end announced by the car's voice and a sound from the PC. The angle turned is estimated from image motion, and less than 270°, more than 540° or a gap in images means doing it again without saving (if the angle is still wrong after two retries, it is kept with a mark). Rooms with little pattern are kept, because leaving them out would inflate the accuracy. The angle estimate was checked on composed video but not yet on the real car. Places are stored by ID. Deleting a place leaves its images (`list` shows them as an erased place; delete the folder if not needed)
   - **Rooms out of the PC's range (`places/survey.py`, and `rust/src/survey.rs` on the Pi)**: give the room names and number of spots near the PC, and the Pi surveys on its own, guided by voice and with one person helping, storing to the SD card. Back near the PC, the data is received. Pictures are taken as in `look`, and what is received also becomes a `look` visit
     - **At each spot**: wait for the person's 「始めていいよ」 ("you can start"; a fixed time with `--timer`) → confirm with the floor sensors that the car is on the floor (same rule as calibration; there is no reflection while it is lifted. If still unclear after 30 seconds, treat it as a dark floor and take pictures without floor values) → take left, center and right → write them with floor, distance, battery and signal strength. **The wheels do not move and the Pi's drop threshold does not change**
     - **Voice signal (`rust/src/ears.rs`, `ears.py`)**: the time needed to carry the car differs per room, so it starts on a person's voice, not on time. The sound from the car's USB microphone is recognized inside the Pi with vosk (a small Japanese model). It distinguishes only set phrases; anything else becomes `[unk]`. Phrases such as 「始めていいよ」, 「始めて」, 「始めてください」, 「開始」 and 「スタート」 start it, and it does not start if 「まだ」 ("not yet"), 「待って」 ("wait") or a negative form is included. If unclear it asks again, repeats the request every 90 seconds, and after 15 minutes ends, keeping what was taken. The microphone is open only while waiting for the signal and not while the car speaks (so its own 「始めていいよ」 does not start it). Sound is neither saved nor sent, and recognized words are not logged. The microphone and model are checked before starting; without them it refuses
       - **Measured (2026-12-30, synthesized voice)**: the car's speaker heard through the car's microphone; all 4 signals and 3 other phrases were told apart, about 1 second after the end of speech. Loading the model takes about 1 second. A human voice nearby started it 2–3 seconds after the guidance ended, at both spots. With nobody speaking, it did not start in 25 seconds after the same guidance (the car does not react to its own voice). Noisy rooms and voices from a distance have not been checked
       - **Installing the model**: extract `vosk-model-small-ja-0.22.zip` (47.4 MB, https://alphacephei.com/vosk/models , MD5 `0e3163dd62dfb0d823353718ac3cbf79`) into `~/picarx/voice/` on the Pi. The Pi's `python3` needs `vosk`
     - **Dark rooms**: nobody can see the images from a distance, so the Pi checks brightness (average of 0–255). If 2 or more of the 3 images are below 40, it asks by voice for the light, waits for the signal and retakes up to twice. If still dark it keeps them with a mark (`dark`) and does not ask again in that room. The darkest image in a lit room was 47, and a night with the light off gave 20 (2026-12-30)
     - **Not losing data**: for each spot it writes the images and then `survey.json` (written under another name and renamed). After a power loss, finished spots remain. If pictures cannot be taken it tries three times, then says why and ends
     - **When data is erased**: only after the PC has checked each image by SHA-256, also re-reading it from its own disk, does it order the erasure, with the hash of `survey.json`. The Pi refuses if that differs from the hash of its current content. Interrupted or mismatching data stays on the Pi and can be fetched again with `fetch`. Old data is never erased automatically
     - **Floor values**: for each room, one value, the median over the spots, goes to `places/floor.py`. If spots differ by more than 1.6 times, it reports that instead of remembering
     - While surveying, it does not say it is disconnected from the PC (that is normal). It does say so if it still cannot connect after finishing. After the data has been received, the PC reports that it is done, so it says nothing
   - **People in the images (`places/people.py`)**: if the same person's feet or clothes appear in different rooms, they become a misleading clue, so feature points and colors inside a person's area are not used. The local VLM on the PC (`qwen3.5:4b`) is asked, image by image, whether and where a person appears, and the result is kept in `people` of `visit.json` (5–20 seconds and once per image. Images are not sent outside the PC and the originals are not changed). If feet or legs are found, the area up to their top edge is treated as a person too. If more than half the image is covered, it is not used. `recognize` checks this automatically first; if Ollama is unavailable it reports the number of unchecked images and continues. `people --sheet` makes an overview with frames around the areas found in the visit's folder, for checking by eye
   - **Different standing positions (`places/embed.py`)**: on 2026-12-16, in 60 images from 4 spots in one room, after excluding people, 0 images matched an image from another spot with `match` (of 6 matches before excluding people, 5 had a person in both images). Alignment split by furniture, and matching with synthesized oblique views (ASIFT), could not be told from chance either. So DINOv2-small, which represents what is in the image, was added as a candidate. **That it copes with different positions has not been confirmed**: with the 60 images, the estimate of the angle turned had many gaps, and on run logs (160×120, pairs before and after moving forward 1–4 seconds) it did not differ from `match`. The six methods will be compared in the same way on images of two or more rooms. From now on the estimated shooting direction is kept in `turned` of `visit.json`. The model (`data/models/dinov2-small/model.onnx`, 88.5 MB, not in Git) runs on the PC's CPU alone in about 0.1 seconds per image. Without it, these three methods are skipped and where to get it is shown
   - **Methods**: `color` (color distribution, a baseline), `vlad` (SIFT features gathered into one vector), `match` (narrowed by vlad, then compared by the number of matches consistent in position), `dino` (the average of DINOv2-small patch features), `dino_vlad` (the same features gathered like vlad), `mix` (the average of `dino_vlad`, `vlad` and `color`). The three using `dino` subtract the average of the examples to reduce the effect of things in every room, such as floors and walls. If the gap between first and second is below a threshold, it answers "don't know"
   - **How it is measured**: a whole visit is left out and guessed from the rest (having images from the same time among the examples would inflate the result). Accuracy is computed per room and then averaged. "Don't know" does not count as correct and is kept apart from mistakes. It also measures how often it names another room when the right one is removed from the examples. The threshold is set from results excluding the visit being scored, so that mistakes are 5% or less. For going to a destination, 30% "don't know" is acceptable if mistakes are 5% or less (from the simulated homes, §13.5.1 of APPLICATION_SPECIFICATION)
   - **Limitations**: accuracy in real rooms has not been measured yet. On images from run logs (160×120), SIFT's default settings gave almost no feature points, so contrast is corrected and the detection threshold lowered (matches with the image 4 frames later rose from 35% to 67%, with none on images from another day). It cannot guess when only a white wall is visible

---

### Planned features
- Collecting driving data again, revisiting "is the way ahead blocked" and comparing interventions in real driving come after the equipment review in M6

MLflow, DVC and model signing are not adopted ([ROADMAP.md §7](ROADMAP.md)).

---

### 4.8 Data viewer (`data_viewer.py`)

A screen for checking driving data, adding manual labels, and distributions and statistics (PySide6, since 2026-11-16). `uv run python -m src.e2e.data_viewer` (by default `data/raw` and `data/interventions`).

- **Frame table** (`dataset/frame_table.py`): computes, by the same rules as training, whether a frame is used, the training intent and the blocked label, and overlays manual labels. Sort by column header and right-click to choose the columns (kept in an INI settings file). Combine conditions (`=`, `≠`, `>10` or `10..20` for numbers, and "none") to filter
- **Warning marks** (`warnings_of`): hints for people to check; they do not remove frames from training automatically. Motion mismatch, being stuck, steering against the intent, turning with a clear way ahead (intent `any`, clear ahead, 17° or more), going straight while close (below 20 cm), and sudden steering (about 42° or more in one frame). Rows with a warning are yellow, rows excluded by hand have a red strikethrough, and rows not used for training are gray
- **Selecting a range**: the strip below the table draws the state and steering of every frame in the current session; drag to select a range. Shift+click in the table, or `I` and `O`, also work. Rows hidden by a filter are not selected
- **Labels**: add tags, exclusion (`X`), intent, blocked and notes to all selected frames at once. Every change is saved, and `Ctrl+Z` undoes it. `Space` plays
- **Statistics**: for the filtered frames, counts and shares per column (bars), histograms of numbers, and combinations of two columns (stacked bars). Double-clicking a row filters by that value and returns to the frames

---

## 6. Directory structure

```text
PiCarX/
├── README.md, README.ja.md        # getting started and list of documents (English, Japanese)
├── docs/
│   ├── ja/                        # Japanese documents
│   └── en/                        # English documents, including this one (same files and content as ja)
├── python/
│   ├── pyproject.toml             # uv / Python dependencies (dev, voice, e2e)
│   ├── configs/                   # train.toml, motion.toml, machine.toml, body.toml, causes.toml,
│   │                              # knowledge_search.toml, kits/ (commercial kit configurations)
│   ├── data/                      # driving data (not in git)
│   │   ├── raw/<session_id>/      # images/, labels.jsonl, manifest.json, body.json
│   │   ├── interventions/<run_id>/ # images and human input during takeovers (images/, labels.jsonl)
│   │   ├── annotations/<id>.json  # manual labels (data viewer)
│   │   ├── runs/<run_id>/         # run.json, interventions.jsonl, cycles.jsonl
│   │   ├── clips/                 # images and sensor values around stops
│   │   ├── cv/                    # cross-validation results
│   │   ├── calibrations/          # self-calibration records
│   │   ├── places/                # place graph and room images
│   │   ├── machines/<id>/         # records of machines other than PiCar-X
│   │   └── processed/clean_vX/    # labels.jsonl (refers to raw), bad_cases.jsonl, cleaning_report.json
│   ├── models/vXXX/               # best_model.pth, model.onnx, metadata.json, eval_metrics.json, gate.json
│   ├── src/robot/                 # machine port (port.py, picarx.py, sim.py)
│   ├── src/e2e/
│   │   ├── pi_autopilot.py        # start, watch and take over autonomous driving on the Pi
│   │   ├── gui_collector.py, auto_collector.py, gamepad.py  # data collection and gamepad
│   │   ├── data_viewer.py         # data viewer
│   │   ├── avoidance.py           # avoidance decisions (same rules as the Pi)
│   │   ├── m1_check.py, m3_check.py, speed_check.py, wheel_check.py, pi_headroom.py  # measurements on the real car
│   │   ├── calibration/           # choosing measurements, procedures, self-calibration, cause knowledge
│   │   ├── dataset/               # cleaner, manifest, labels, frame table, reports
│   │   ├── training/              # dataset, model, training, cross-validation, provenance
│   │   ├── evaluation/            # offline evaluation, cross-validation comparison, intervention rate, gate test
│   │   ├── motion/                # motion estimation, mismatch judgment, monitoring, analysis
│   │   ├── mapping/               # occupancy grid, map images, redrawing
│   │   ├── places/                # place graph, floor values, collecting images, surveying rooms, recognition
│   │   ├── registry/              # lists of data and models, lineage, stages, body versions, machines
│   │   └── deploy/                # sending and rolling back models, replacing the driving server, Pi setup
│   └── tests/                     # unit tests
├── rust/src/
│   ├── api/                       # HTTP API
│   ├── safety/                    # reflex loop (obstacles, drops, TTL, emergency stop)
│   ├── autopilot/                 # autonomous driving on the Pi (preprocessing, inference, avoidance, logs, model versions)
│   ├── health/                    # self-diagnosis and spoken notices
│   ├── gyro/                      # gyro (measuring and holding the heading)
│   ├── recorder.rs                # recording around stops
│   ├── survey.rs, ears.rs         # surveying rooms on the Pi alone, and the voice signal
│   ├── rpi_camera/                # continuous camera stream
│   ├── sensor_monitor/            # sensor polling
│   └── picarx/core.rs             # hardware control (loads calibration values)
└── scripts/pi/                    # service, access rules, simulated disconnection
```

---

## 7. Commands (using uv)

| Purpose | Command (PowerShell) |
|---|---|
| **Start the data collection GUI** | `uv run python -m src.e2e.gui_collector` |
| **Start the launcher** | `uv run python -m src.gui.launcher` (conversation and manual control, E2E tools, deployment. It can also open the Control Center) |
| **Data viewer (check, label, statistics)** | `uv run python -m src.e2e.data_viewer` (another folder with `--data_dir`) |
| **Collect automatically by driving with fixed rules** | `uv run python -m src.e2e.auto_collector --seconds 150 --i-understand-the-car-will-move` (the car moves. First clear cables and soft things such as bedding from the floor. The rules are at the top of `auto_collector.py`) |
| **Check the gamepad's connection and mapping** | `uv run python -m src.e2e.gamepad` (shows the label and action of the button pressed) |
| **Check collected sessions** | `uv run python -m src.e2e.dataset.session_report --data_dir data/raw` (fps, share of time driving, left-right and steering bias, mismatch flags, missed frames) |
| **Create and verify manifests** | `uv run python -m src.e2e.dataset.manifest --data_dir data/raw` (verify with `--verify`) |
| **Train on all raw data** | `uv run python -m src.e2e.training.train --config configs/train.toml --data_dir data/raw --output_dir models/v006` |
| **Cross-validation (evaluate leaving out one session)** | `uv run python -m src.e2e.training.cross_validate --config configs/train.toml --data_dir data/raw --output data/cv/<name>.json` |
| **Compare cross-validations (decide whether to adopt)** | `uv run python -m src.e2e.evaluation.compare_cv --current data/cv/<in use>.json --candidate data/cv/<candidate>.json --output data/cv/compare_<name>.json` (compares only results that left out the same sessions. `keep_current` if overall MAE gets worse or it loses to the per-intent average baseline) |
| **Backup** | `uv run python -m src.backup` (`--check` shows counts only, `--verify` verifies) |
| **Data cleaning (removing outliers)** | `uv run python -m src.e2e.dataset.cleaner --data_dir data/raw --model models/<version>/model.onnx --threshold 0.4 --output_dir data/processed/clean_v2` |
| **Retrain on clean data** | `uv run python -m src.e2e.training.train --data_dir data/processed/clean_v2 --output_dir models/<version> --epochs 25` |
| **Offline model evaluation** | `uv run python -m src.e2e.evaluation.evaluate --data_dir data/raw --model_path models/<version>/best_model.pth` |
| **Gate test** | `uv run python -m src.e2e.evaluation.gate --model_dir models/<version>` (choose the baseline with `--baseline models/<version>` and list scenes with `--list`. Exit code 1 on failure, 2 if the test cannot start) |
| **Check the MLOps registry** | `uv run python -m src.e2e.registry.compare` |
| **Control Center (lineage, approval, comparison, deployment, jobs, structure)** | `uv run python -m src.gui.web` (opens in the browser. For a lineage summary only, `uv run python -m src.e2e.registry.lineage --summary`. The structure screen lists parts by role, how they relate to safety, the current state of the Pi's safety functions, and the versions of the driving server, model in use, body and PC code. The list of parts is `python/src/gui/components.py`) |
| **Send a model to the Pi** | `uv run python -m src.e2e.deploy.pi --host pi@<host> push --model_dir models/<version>` (runs the gate test first and does not send on failure. `--skip_gate "<reason>"` sends without the test. `rollback` goes back, `list` shows versions on the Pi, `pull-runs` fetches run logs, and `pull-clips` fetches images and sensor values around stops. `PICARX_SSH_HOST` can replace `--host`) |
| **Start and stop the Pi's driving server** | `uv run python -m src.e2e.deploy.pi_server start` (`start --no_cliff_guard` to drive on the floor, `stop` to stop, `status` to check. It connects over ssh and runs in the background on the Pi. Output goes to `~/picarx/server.log` on the Pi. It does not ask for a password, so set up key login. Choose the destination with `--host` or `PICARX_SSH_HOST` (environment variable or `python/.env`)) |
| **One-time setup of the Pi** | `uv run python -m src.e2e.deploy.pi_setup` (the user runs it in a terminal; it asks for the Pi's administrator password. Installs the driving server's service and restricts access, §4.5.3. Undo with `--undo_lockdown`) |
| **Replace and roll back the Pi's driving server** | `uv run python -m src.e2e.deploy.pi_server install` (run `stop` first. Replaces it after checking what was sent and that it runs on that Pi. Another file with `--binary`). Up to five previous versions stay in `~/picar-x-rust.old/` on the Pi, and `rollback` restores one (choose with `--to <version>`, list with `versions`) |
| **Autonomous driving on the Pi** | `uv run python -m src.e2e.pi_autopilot --speed 50` (`--intent left` / `right`; `--gamepad` to take over with the gamepad and record corrections. Ctrl+C stops) |
| **Check the floor of a place** | `uv run python -m src.e2e.places.floor check リビング` (the car does not move. `--accept` remembers a different floor, `list` lists, `forget リビング` forgets; リビング is "living room") |
| **Measure the Pi's headroom** | `uv run python -m src.e2e.pi_headroom --seconds 60` (does not move the car. To measure the driving loop, start autonomous driving in another window first. Exit code 1 below 10 Hz) |
| **Intervention rate per model** | `uv run python -m src.e2e.evaluation.interventions --runs_dir data/runs` |
| **Find difficult situations** | `uv run python -m src.e2e.evaluation.weakness --runs_dir data/runs` (for each situation 2 seconds before an intervention, compares the count per driving time with the whole. It reports clustering only with 3 or more and a chance probability below 1%. `--model v006` narrows to a version) |
| **What this machine can do** | `uv run python -m src.e2e.registry.machine` (edit a copy of the configuration table and pass it with `--file` to see what adding a part changes) |
| **Measure motion on the real car** | `uv run python -m src.e2e.m3_check run --scenario still` (driving scenes need `--i-understand-the-car-will-move`) |
| **Analyze motion in logs** | `uv run python -m src.e2e.motion.analyze --data_dir data/raw/<session_id>` |
| **Collect images of places** | `uv run python -m src.e2e.places.carry_gui` (hold the car and turn once per spot following the signals; same as “Collect place images” in the launcher). Without the screen: `uv run python -m src.e2e.places.images look キッチン` (place on the floor and look around; キッチン is "kitchen"), `carry キッチン` (carry by hand for 30 seconds), `list`. For a place not taught, use `--unknown` instead of the name. The wheels do not move |
| **Survey distant rooms** | `uv run python -m src.e2e.places.survey run 寝室 台所 --teach` (bedroom and kitchen; the Pi surveys alone and the data is received on return. It takes each spot on the spoken 「始めていいよ」, or by time with `--timer`. Same as “Capture a distant room” in the launcher), `fetch` (receive only), `status`, `stop` |
| **Check place images for people** | `uv run python -m src.e2e.places.people --sheet` (`recognize` checks automatically, so only when you want an overview to check by eye) |
| **Accuracy of place recognition** | `uv run python -m src.e2e.places.recognize` (one method only with `--method match`, keep the numbers with `--json <file>`) |
| **Cross-compile Rust** | `cd rust/build; make build MODEL=5` (in Docker on the local PC. The reference model is the Pi 5) |
| **Use the Pi executable built by CI** | Look up the number with `gh run list -w rust-ci.yml -b main -s success -L 1`, then at the top of the repository run `gh run download <number> -n picar-x-rust-pi5 -D rust/target/aarch64-unknown-linux-gnu/release` (instead of a Docker build; same content as the latest main) |
| **Send the Rust program to the Raspberry Pi** | `uv run python -m src.e2e.deploy.pi_server install` (`cd rust/build; make deploy RPI_HOST=<destination>` does the same) |
| **Static analysis (local)** | `uv run ruff check --config pyproject.toml src tests` |
| **Run tests (local)** | `uv run pytest tests` |

---

## 8. Development process and quality rules

- **Running Python**: always use `uv` (`uv run python -m ...`, `uv pip install ...`).
- **Building and deploying Rust**: never compile on the real car. Always cross-compile in Docker on the local PC (`rust/build/Makefile`) and send to the Raspberry Pi with `src.e2e.deploy.pi_server install` (`make deploy`). Do not overwrite with `scp`, which keeps no previous version.
- **Code quality**:
  - Linter/formatter: `uv run ruff check --config pyproject.toml src tests`
  - Unit tests: `uv run pytest tests`
  - Keep all tests passing when adding features. For Python, `.github/workflows/python-ci.yml` runs `ruff check` and `pytest`.
  - Vulnerable dependencies: `.github/workflows/security-audit.yml` exports `uv.lock` for `pip-audit` and checks `Cargo.lock` with `cargo-audit`, on push, pull requests and every Monday. Updates are proposed by `.github/dependabot.yml` (uv, cargo, GitHub Actions). Vulnerability notices (Dependabot alerts) are enabled in the repository settings.
- **Secrets and personal data**: `.env`, driving data (which includes indoor images), audio and the memory DB are never added to git (excluded by `.gitignore`).

---

## 9. Checks on the real car and results

Procedures for checking the ROADMAP's completion criteria on the real car. Run them in `python/` on the PC. Procedures that drive need `--i-understand-the-car-will-move`.

### 9.1 M1: Safety (2026-11-04 to 09)

| Order | Check | Procedure | Pass | Result |
|---|---|---|---|---|
| 1 | State and reflex loop | `m1_check status` | 20 Hz or more; battery and sensors are measured values | 39.9 Hz, longest interval 28.1 ms |
| 2 | Camera | `m1_check camera` | 10 fps or more | 15.0 fps (median 66.7 ms) |
| 3 | Stop on disconnection | `m1_check ttl` on an open floor | `ttl_expired`, within TTL + 100 ms | 336 ms (TTL 300 ms) |
| 4 | Wi-Fi loss | `m1_check wifi --simulate --ssh_host <Pi> --ssh_key <key>` (simulated: the Pi drops incoming TCP 8080 for 8 s) | Stops within 100 ms of expiry | 11.4 ms after expiry |
| 5 | Obstacle | Drive toward a wall, then `m1_check events` | `obstacle`, 100 ms or less | 16.9 ms at most. At speed 50 it detects at 14.3 cm and coasts about 1.7 cm |
| 6 | Drop | Toward a drop, **with fall protection** | Stops with `cliff`, wheels still on the near side | 20.0 ms, coasts about 2.3 cm. When approaching at an angle the front wheel gets close to the edge |
| 7 | Floor types | Drive on the floors normally used | Does not stop where there is no drop | Bright floors pass. A black mat is judged to be a drop (2026-11-16) |
| 8 | Breakdown of the cycle | Measured when inference ran on the PC (2026-11-04; now `pi_headroom`) | 10 Hz or more | 15.0 Hz (p95 88.1 ms) |

The simulated loss uses `scripts/pi/picarx-netcut.sh` (drops incoming traffic for 1–30 seconds with `nft` and restores it on timeout, interruption or SSH disconnection), placed on the Pi with `scripts/pi/install-netcut.sh`. The PC connects over SSH with a dedicated key without a passphrase (`PICARX_SSH_HOST`, `PICARX_SSH_KEY`).

**Lowest speed that turns the wheels** (`speed_check`, 2026-11-09, battery 8.1 V, forward): the Pi uses the speed directly as the PWM duty cycle (%), and the motors do not turn below about 50%.

| Speed | From standstill | Slowing down while driving |
|---|---|---|
| 30 | Does not move | Does not move |
| 35 | Crawls at about 3.7 cm/s | About 2.7 cm/s |
| 40 | About 10 cm/s | About 7 cm/s |
| 50 | Moves (about 1 s to get going) | - |

`MIN_MOVING_SPEED = 40` (lower limit when slowing down, and for judging motion) and `DRIVE_SPEED = 50` (default) are in `python/src/models.py`. The lowest speed that moves the car backward has not been measured.

### 9.2 M3: Mismatch between commands and actual motion (2026-11-09, speed 50)

Preparation: a floor with a pattern, 1.5 m or more of space ahead, and a wall in front for step 6. Records stay in `data/m3_checks/` (no images).

| Order | Check | Procedure | Pass | Result |
|---|---|---|---|---|
| 1 | Still | `m3_check run --scenario still` | No flags | Pass (p99 0.18 px/s) |
| 2 | A person walks past | `--scenario walk` | No flags | Pass (covered frames are unknown) |
| 3 | Being pushed | `--scenario push` (push for about 2 s) | `uncommanded_motion` | Pass (persistent at 3.3 s) |
| 4 | Straight | `--scenario forward --seconds 3` | No flags | Pass after correction (below) |
| 5 | Turning | `--scenario left` / `right --seconds 2` | Left negative, right positive | Left −15.6°/s, right +17.5°/s |
| 6 | Straight toward a wall | `forward --note wall` from about 1.2 m | Approach speed is recorded | 11.3 cm per second |
| 7 | Wheels off the ground | `--scenario lifted` with only the rear wheels over the edge of a stand (lifting the whole car is refused as a drop) | Stops with `no_motion` | 1.61 s |
| 8 | Calibration | `m3_check calibrate --still ... --moving ... --push ... --turn ... --straight ... --wall ...` | Proposed values into `configs/motion.toml` | `moving_px_s` 5.1, `uncommanded_px_s` 6.7, `speed_cm_s_per_unit` 0.227 |

Straight driving (step 4) was right once after correction but stopped working within days (−23.8° over 3 s on 2026-11-16). The cause was the dragging left front wheel (§9.3). The current speed and wheelbase values were measured again after the front wheel was repaired (§9.3).

---

### 9.3 Checks after installing a new driving server (from 2026-12-29, in progress)

After installing a new version of the driving server, switch on the car and check from the top. Run in `python/` on the PC (`uv run python -m` is omitted). If you stop partway, continue from there next time.

Preparation: charge the battery. In steps 1–3, 5 and 7 the wheels do not turn. In steps 4, 6 and 8 the car moves, so use an open floor with nowhere to fall, ready to press the emergency stop.

| Order | Check | Procedure | Pass | Result |
|---|---|---|---|---|
| 1 | Replacement | `src.e2e.deploy.pi_server stop` → `install` → `start` | The commit in parentheses after `Build:` is the installed version. `versions` still lists the previous one | Pass (12-29) |
| 1b | Can it go back | `stop` → `rollback` → `start`, then once more `stop` → `rollback` → `start` | `Build:` shows the previous version the first time and the new one the second | Pass (12-29). A version that could not open audio output and did not start was actually rolled back this way |
| 2 | Basic operation | `src.e2e.m1_check status`, `src.e2e.m1_check camera` | 20 Hz or more, 10 fps or more | Pass (12-29, reflex 39.9 Hz, camera 14.6 fps) |
| 2b | Self-diagnosis | `src.e2e.pi_headroom --seconds 60` | No reason for stopping. Temperature, power and free space are all measured | Pass (12-29, at rest. CPU 2.9%, 33.7°C at most, 7.5 GB memory free) |
| 2c | Voice without the PC | Close every PC screen (Control Center, conversation and manual control) and wait 60 s. It does not speak if even one is open | Says once that it is not connected to the PC, loud enough to hear | Pass (12-30). Spoke once after about 30 s, about 20 dB above the surroundings |
| 3 | systemd | Install as in §4.5.3 (the user, `src.e2e.deploy.pi_setup`) → `src.e2e.deploy.pi_server start` | Step 2 passes again and speech is audible | Pass (12-30, §4.5.3) |
| 4 | Headroom while driving | Drive with `src.e2e.pi_autopilot --speed 50` and run `src.e2e.pi_headroom --seconds 60` in another window | Driving loop at 10 Hz or more | Pass (12-29, v006. Driving loop 14.9–16.0 Hz, inference 8.1–9.3 ms, CPU 10.5% at most, 45.8°C at most). Not checked under the service |
| 4b | Recording around a stop | Let it stop in front of a wall while driving, then `src.e2e.deploy.pi pull-clips` | `data/clips` has images and sensor values from 20 s before to 5 s after the stop | Pass (12-29. 236 images, 318 sensor values, about 32 s) |
| 5 | Looking around | 「周りの様子どう？」 ("how do things look around you?") in the conversation window | Swings left, center, right without touching anything and returns to the center. Left and right in the answer are correct | Pass (12-29). Moves 18.7–23.5° for a command of 20°. Answers about small objects and dark directions vary each time |
| 5b | Room images | “Collect place images” in the launcher (about 6 spots per room. What is left is in M4 of the ROADMAP) | Listed by `src.e2e.places.images list` | Only the first room is done |
| 5b2 | Distant rooms | `run <room name>` in “Capture a distant room” in the launcher. Carry the car, say 「始めていいよ」 each time you put it down, and return | The voice continues out of range, the data is received on return, and `status` shows no records left on the Pi | The test with the connection cut passed (12-30, 2 rooms, 4 spots, 12 images). Even after the driving server was killed partway, finished spots were received. **Actually carrying the car out of range, and the floor sensor's judgment while lifted, have not been checked** |
| 5c | Floor values | `src.e2e.places.floor check <place>` per room, then again on a rug | The same floor is "usual". A rug is reported as different, or the Pi refuses calibration if it is too dark | The same floor passes (12-30, within 10%). The Pi refused a dark rug (value about 30) (12-31). **Whether a slightly dark rug of 60 or more is reported as different has not been checked** |
| 6 | ▲▼ | Press ▲ and ▼ once each in the conversation and manual control window | Moves and stops by itself. Record the distance (cm) | Pass when sent through the API (12-31, 0.25 s. Forward 5.8–6.8 cm, backward 3.5–6.2 cm). Not pressed on the screen yet |
| 7 | "Look at me" | After step 5 passes, stand to the left, in front and to the right of the car and say it once each | Faces the person and returns to the center after 10 s | Pass (12-30, one person; §13.6 of APPLICATION_SPECIFICATION) |
| 8 | Steering return | Say "go forward a little while turning right" | The front wheels return to straight at the end | Pass (12-31, checked by eye once each way) |

If anything fails, `stop` → `rollback` → `start` restores the previous version. With the output of `src.e2e.deploy.pi_server log` and the logs from `src.e2e.deploy.pi pull-runs`, the cause can be investigated later.

**Why the car did not turn, and the result of the repair (2026-12-31)**: the main cause was most likely the left front wheel dragging. Before the repair the car drifted left at steering 0, did not turn right even at 30° to the right, and did not move on the left rear wheel alone. At first the left rear wheel was suspected, but only the left front wheel stopped early when flicked by finger. Removing one washer from the inner side of each front wheel to give some play made the car turn both ways with the usual power split, and the left rear wheel alone moved the car a long way. The steering center went from 6 to 0. How to recognize and fix this is in 3 of [CALIBRATION_GUIDE.md](CALIBRATION_GUIDE.md).

Measurements after the repair (night of 2026-12-31, steering center 0, speed 50, battery about 8.1 V):

| Measured | Result |
|---|---|
| Straight 1.5–2.5 s (15 runs, 4 of them at speed 40) | −2.6 to +2.3° |
| Straight 3 s (8 runs) | 6 within ±3°, the others −3.8° and −4.2° |
| Runs turning right at 10–20° per second | 0 of 23 (3 of 21 at midday the same day; cause unknown) |
| Straight after returning the steering to 0 from right and left (1.5 s, 4 each) | From the right 0 to +2.0°, from the left −0.8 to −2.6° |
| Left turns (steering 15°, 22°, 30°, 3 each) | 28°, 38°, 50° per second |
| Right turns (steering 15° 3 times, 22° 4 times, 30° once) | 28°, 37°, 53° per second (30° is a reference value from only 2 images) |
| Speed 40, speed 50 | About 15 cm/s, about 21 cm/s (speed 50 was 11.3 cm/s in November) |

`configs/motion.toml` was changed to `speed_cm_s_per_unit = 0.42` (21 cm/s at speed 50) and `wheelbase_cm = 12.5`. The earlier values are kept in `[[map.before]]`, and maps of earlier runs are drawn with the values matching the date in the run ID.

**Distance needed by the safety stop (2027-01-01, battery about 8.0 V)**: the braking is sufficient. The weakness is losing sight of things.

| Measured | Result |
|---|---|
| Speed 50, stopped from the PC (3 runs) | Stopped 1.6–2.4 cm after the value crossed the stopping line |
| Speed 50, the Pi's safety stop alone (3 runs) | Triggered at 14.3–14.5 cm, stopped 11.7, 12.1 and 12.0 cm short of the surface |
| Speed 40, the Pi's safety stop alone (1 run) | Triggered at 13.9 cm, stopped 10.7 cm short |
| Approaching a flat surface almost head-on | At about 54 cm the value jumped to 210–270 cm or dropped out for 0.2–0.55 s |
| Standing about 38 cm from a flat surface | No echo 22–43% of the time. The longest gap was about 1.5 s |
| Facing a flat surface at an angle | Kept reading 158 cm for a surface about 93 cm away |
| Bedding right in front | Read about 77 cm beyond it; the bedding did not show up |

**Trying the function that stops short of an object whose echo was lost (same day)**: it helps in some situations and not in others.

| Measured | Result |
|---|---|
| Slightly angled surface, speed 50 (2 runs) | In one, the surface was lost for 0.96 s, the echo returned and it stopped 11.9 cm short. In the other it advanced from 59 to 21 cm while lost for 1.64 s and stopped on timeout |
| Surface at about 15°, speed 40 | Lost at 86 cm, outside the tracking range (80 cm at the time), so it did not stop and ended on timeout |
| Steep angle to a wall, speed 40 | The echo vanished at 73 cm and the Pi stopped it by estimate. But it had been reading something beyond the wall, and **the car was touching the wall** |

From these results the tracking range was widened to 100 cm and forward motion is estimated 10% fast. **This fix cannot prevent a wall from going unseen at a steep angle.** That needs the forward distance sensor of M6 or recognition by camera. Until then, drive autonomously only when a person can stop the car at once.

To review the steering center, take the same measurements at steering 0, 30 and −30 and compare them with `m3_check steering` (the car does not move). If the car turns at least 0.25°/s per 1° both ways and the image fails to move in at most half of the runs, it proposes a new steering center. Otherwise it proposes nothing.

---

## 10. Buying and fitting equipment for the review (M6)

How to choose and fit what is bought in M6 ([ROADMAP.md](ROADMAP.md)). **Purchases are made only on Amazon.co.jp, with a budget of up to 7,000 yen**, and the user decides what to buy.

### 10.1 What to buy

The front wheel repair and the gyro (GY-521) are done. The weights and O-rings meant to increase the load on the front wheels are not needed, because the drift turned out to come from dragging at the washers.

| Priority | Item | How to choose |
|---|---|---|
| Candidate | Forward distance sensor (ToF or similar) | Whether thin legs, cloth and angled walls show up. I2C, 3.3 V, pins already soldered. Address must not clash with 0x14 or 0x68 |
| Candidate | Downward distance sensor (VL53L1X or similar) | Helps tell a black mat from a drop. Same conditions as forward. If two of the same type are used, the address must be changeable |
| Postponed | Rear ultrasonic sensor (HC-SR04P) | §10.4 |

Before ordering, check where it ships from and when it arrives, recent low ratings, how many pieces the price covers, and whether the photo matches the part number.

### 10.2 Mounting and wiring the IMU

Use screws, not double-sided tape or cable ties. Do not drill holes in the car body. On 2027-01-01 a GY-521 (MPU-6050) was fitted with the component side down.

1. Stand M2.5 spacers in the rear left and right corner holes of the Robot HAT (about 49 mm apart). Do not use the front two, which straddle the power switch
2. Lay a plastic bar (3 mm holes every 5 mm) across the spacers and fix the board to its center with M2 screws
3. Connect four jumper wires (female-female) to the HAT's 2.54 mm I2C connector. From the rear of the car to the front, its pins are SCL, SDA, 3V3, GND, a different order from the GY-521. **VCC goes to 3V3.** Match the printed labels wire by wire
4. Run `i2cdetect -y 1` on the Pi and check that 0x68 appears (0x69 if AD0 is at 3.3 V)

Software side (`rust/src/gyro/`, checked on the real car on 2027-01-01):

- At startup the driving server looks for 0x68 on I2C and, if found, reads it at 100 Hz. Otherwise it prints that the gyro is not used and works as before. No setting is needed
- Compatible parts may have a WHO_AM_I different from the original (0x68), such as 0x70 for the MPU-6500. An unknown number is used with just a warning
- Gravity tells the front of the board from the back, so it can be mounted either way. It is not used if tilted more than about 35°
- Each time the car stands still for 2.5 s, the value at rest (offset) is measured again and subtracted. Values while it is moved by hand are not used. The built-in low-pass filter (about 42 Hz) reduces motor vibration
- With `PICARX_HEADING_HOLD=1`, only while going forward at steering 0, it adds steering to hold the heading at the start (up to ±15°). A constant drift is learned and applied from the next start. Nothing is added during turn commands, when going backward or in autonomous driving (there, the driving model decides the steering from the camera; how to combine them will be decided after measuring)
- If it cannot be read for more than 0.1 s, the added steering returns to 0
- Current values are in `gyro` of `/api/status` (`turn_rate_dps` is the turning rate and `trim_deg` the steering being added; both positive to the right). They are not mixed into the requested steering `steer_angle`

How to check after fitting:

1. Stand still for 3 seconds, then turn the car to the right by hand during `m3_check run --scenario still`. `gyro` should become positive
2. Run `m3_check run --scenario forward` three times each without `PICARX_HEADING_HOLD` and with `1`, and compare the heading change (the target is within ±3° over 3 s)
3. If it wobbles left and right, lower `GAIN` in `heading.rs`

Measured results (2027-01-01. GY-521 fitted with the component side down. Server Build a5643a0):

- At rest: responds at 0x68, 859 readings in 10 s with 0 failures. Tilt about 7.5°; the offset of the vertical axis is about 0.4° per second and nearly constant over 10 s. The built-in self-test is within the normal range (1.04–1.07 times the factory values)
- Turned 180° by hand: left gave −179.6° and −181.1°. Right varied, +169.4° and +192.0°. The errors were both under and over, so they are thought to come from how the car was placed, but this was not checked. The sign of the direction is right
- Straight (speed 50, 4 s command, 3 runs each. Heading 3 s after the start of motion, positive to the right):

| Correction | Run 1 | Run 2 | Run 3 | Largest swing during the run |
|---|---|---|---|---|
| Off | −0.9° | −0.5° | −0.4° | 1.6° |
| On (`PICARX_HEADING_HOLD=1`) | −0.6° | +0.7° | +0.4° | 1.6° |

- Both are within the target of ±3°, and no benefit of the correction was visible (after the front wheel repair the car goes straight without it). The added steering was 4° at most, and no weaving shows in the values. The occasional large right turn seen at midday did not occur in any of the 6 runs, so it is unknown whether the correction prevents it. **The correction stays off, the default**
- The correction does not act when going backward, and the car turned 4.6° and 7.2° to the right in about 4 s
- The heading change seen from the sideways shift of photos after returning to the same place was about 4.7° and 6.4°, agreeing within about 2° with the gyro's 4.7° and 8.4°. In the same runs the estimate from images while driving was off by up to 9° (white walls and floor; 7–83% of images usable)

### 10.3 Load on the front wheels

No weights or O-rings are fitted. The drift to the left came not from too little load but from the left front wheel dragging (§9.3). If the car drifts again, first do the inspection in 3 of [CALIBRATION_GUIDE.md](CALIBRATION_GUIDE.md).

### 10.4 Rear ultrasonic sensor (postponed)

The HC-SR04P (about 45×20 mm) fits neither the silver plate at the back (about 34×23 mm, with a hole for the power wire in the center) nor between the motor caps (about 39 mm). These sizes are estimates from photos (about ±20%), so measure with a ruler before resuming (it fits if the gap between the caps is 45 mm or more). Buy it when a way to mount it is settled, or if backing up becomes a problem in real driving. Until then the car may hit something that came up behind it when backing up autonomously (it goes back only about 1.2 seconds along the recorded path). Detecting an impact with the IMU's acceleration and stopping would help here.

- Choose one marked "3.3V" or "3–5.5V" with four pins: VCC, Trig, Echo, GND. Candidates are [B0DQTJZJ75](https://www.amazon.co.jp/dp/B0DQTJZJ75) and [B09M3F1BN6](https://www.amazon.co.jp/dp/B09M3F1BN6) (RCWL-1601). An HC-SR04 without a 3.3 V marking outputs 5 V on Echo and may damage the Pi's pins
- **Always take power from 3V3.** Connect Trig to D0 (GPIO17) and Echo to D1 (GPIO4). `rust/src/picarx/ultrasonic/core.rs` can be used by changing the pin numbers

### 10.5 Robot HAT V4 connectors

| Connector | Current use | Free |
|---|---|---|
| Digital D0–D3 | D2 and D3 are the forward ultrasonic sensor (GPIO27, 22) | D0 (GPIO17), D1 (GPIO4) |
| I2C | The Robot HAT itself at 0x14, the gyro at 0x68 | The SH1.0 4-pin (the 2.54 mm 4-pin is used by the gyro; same bus) |
| ADC A0–A3 | A0–A2 are the floor sensors | A3 |
| PWM P0–P11 | P0–P2 are the servos | P3–P11 |

### 10.6 To check on the real car

- Whether there are free 3V3 and GND pins besides those used by the forward ultrasonic sensor and the gyro (otherwise a splitter is needed)

References: [PiCar-X v2.0](https://docs.sunfounder.com/projects/picar-x-v20/en/latest/), [Robot HAT V4 hardware](https://docs.sunfounder.com/projects/robot-hat-v4/en/latest/robot_hat_v4/hardware_introduction.html), [official assembly drawing](https://raw.githubusercontent.com/sunfounder/sf-pdf/master/assembly_file/z0104v33-a0001013-picar-x.pdf)
