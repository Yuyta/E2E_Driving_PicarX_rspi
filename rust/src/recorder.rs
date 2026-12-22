//! 走行の記録装置（ROADMAP の M7）。直前の画像とセンサー値をメモリに持ち、安全停止、介入、
//! 緊急停止の前後だけを SD カードへ残す。
//!
//! `<clips>/<日時>/` に `clip.json`（きっかけ）、`frames.jsonl`（1枚ごとの時刻、距離、床、指令）、
//! `frames/NNNNNN.jpg` を書く。室内の写真なので、Pi と PC の外へは送らない。
//! カメラを自分では動かさない。走っていない間の出来事では何も残さない。

use crate::api::handlers::AppState;
use crate::autopilot::runlog::unix_now;
use crate::health::DISK_LOW_MB;
use crate::rpi_camera::Frame;
use crate::safety::{DISTANCE_MAX_AGE, FLOOR_MAX_AGE, SafetyReason};
use serde_json::{Value, json};
use std::collections::VecDeque;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, MutexGuard};
use std::thread;
use std::time::{Duration, Instant};

pub const CLIPS_DIR_ENV: &str = "PICARX_CLIPS_DIR";
/// `0` で記録装置を使わない
pub const RECORDER_ENV: &str = "PICARX_RECORDER";

/// きっかけの前に残す時間
const BEFORE: Duration = Duration::from_secs(20);
/// 最後のきっかけの後に残す時間
const AFTER: Duration = Duration::from_secs(5);
/// きっかけが続いても、1つの記録はここまで
const MAX_LENGTH: Duration = Duration::from_secs(60);
/// カメラが 15fps なので、取りこぼさない間隔で見る
const POLL: Duration = Duration::from_millis(25);
/// 新しい画像がなくても、この間隔でセンサー値を残す
const SENSOR_ONLY: Duration = Duration::from_millis(200);
const MAX_CLIPS: usize = 200;
const MAX_TOTAL_BYTES: u64 = 500 * 1024 * 1024;
const MAX_TRIGGERS: usize = 100;
const CLIP_FILE: &str = "clip.json";

struct Moment {
    at: Instant,
    frame: Option<Arc<Frame>>,
    moving: bool,
    record: Value,
}

struct Trigger {
    at: Instant,
    record: Value,
}

struct Pending {
    start: Instant,
    until: Instant,
    triggers: Vec<Trigger>,
}

#[derive(Default)]
struct Inner {
    moments: VecDeque<Moment>,
    last_seq: u64,
    last_event: u64,
    pending: Option<Pending>,
}

/// SD カードへ書く前の1つの記録
pub struct Clip {
    start: Instant,
    triggers: Vec<Trigger>,
    moments: Vec<Moment>,
}

pub struct Recorder {
    dir: PathBuf,
    enabled: bool,
    inner: Mutex<Inner>,
    /// 書き込みと古い記録の削除を1つずつにする
    writing: Mutex<()>,
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|p| p.into_inner())
}

fn seconds(from: Instant, to: Instant) -> f64 {
    let ms = to.saturating_duration_since(from).as_millis();
    ms as f64 / 1000.0
}

impl Recorder {
    pub fn new(dir: PathBuf) -> Self {
        Self {
            dir,
            enabled: true,
            inner: Mutex::new(Inner::default()),
            writing: Mutex::new(()),
        }
    }

    pub fn from_env() -> Self {
        let dir = std::env::var(CLIPS_DIR_ENV)
            .map(PathBuf::from)
            .unwrap_or_else(|_| crate::autopilot::home_dir("clips"));
        Self {
            enabled: !std::env::var(RECORDER_ENV).is_ok_and(|v| v == "0"),
            ..Self::new(dir)
        }
    }

    /// 前後を残すきっかけ。走行のスレッドから呼ぶので、ここでは書かない
    pub fn trigger(&self, kind: &str, note: &str, run_id: Option<&str>) {
        let record = json!({"kind": kind, "note": note, "run_id": run_id, "time": unix_now()});
        self.add_trigger(Instant::now(), record);
    }

    fn add_trigger(&self, at: Instant, record: Value) {
        if !self.enabled {
            return;
        }
        let mut inner = lock(&self.inner);
        let trigger = Trigger { at, record };
        match inner.pending.as_mut() {
            Some(pending) => {
                pending.until = (at + AFTER).min(pending.start + MAX_LENGTH);
                if pending.triggers.len() < MAX_TRIGGERS {
                    pending.triggers.push(trigger);
                }
            }
            None => {
                // 止まっている時の緊急停止などでは、部屋の写真を残さない
                if !inner.moments.iter().any(|m| m.moving) {
                    return;
                }
                inner.pending = Some(Pending {
                    start: at.checked_sub(BEFORE).unwrap_or(at),
                    until: at + AFTER,
                    triggers: vec![trigger],
                });
            }
        }
    }

    /// 今の画像と値を足す。残す時間が過ぎた記録があれば返す
    pub fn step(&self, state: &AppState, now: Instant) -> Option<Clip> {
        if !self.enabled {
            return None;
        }
        self.observe(state, now);
        let mut inner = lock(&self.inner);
        if inner.pending.as_ref().is_some_and(|p| now >= p.until) {
            return take_clip(&mut inner);
        }
        let keep_from = match &inner.pending {
            Some(pending) => Some(pending.start),
            None => now.checked_sub(BEFORE),
        };
        if let Some(from) = keep_from {
            while inner.moments.front().is_some_and(|m| m.at < from) {
                inner.moments.pop_front();
            }
        }
        None
    }

    fn observe(&self, state: &AppState, now: Instant) {
        let frame = state.camera.latest();
        let sensors = state.hardware.sensors();
        let (motion, steer, events) = {
            let safety = state.safety();
            let after = lock(&self.inner).last_event;
            (
                safety.motion(),
                safety.steer_angle(),
                safety.events_after(after),
            )
        };
        for event in &events {
            let hazard = event.kind.kind == "reflex_stop"
                && event.kind.reason != Some(SafetyReason::TtlExpired);
            if hazard || event.kind.kind == "emergency_stop" {
                let record = json!({
                    "kind": event.kind.kind,
                    "reason": event.kind.reason,
                    "time": event.at_unix_ms as f64 / 1000.0,
                    "event_id": event.id,
                });
                self.add_trigger(now, record);
            }
        }

        let mut inner = lock(&self.inner);
        if let Some(event) = events.last() {
            inner.last_event = event.id;
        }
        let fresh = frame.filter(|f| f.seq != inner.last_seq);
        if let Some(frame) = &fresh {
            inner.last_seq = frame.seq;
        } else if inner
            .moments
            .back()
            .is_some_and(|m| now.saturating_duration_since(m.at) < SENSOR_ONLY)
        {
            return;
        }
        let at = fresh.as_ref().map_or(now, |f| f.captured_at);
        let record = json!({
            "time": unix_now() - seconds(at, now),
            "distance_cm": sensors.distance_cm.and_then(|r| r.fresh(now, DISTANCE_MAX_AGE)),
            "floor": sensors.grayscale.and_then(|r| r.fresh(now, FLOOR_MAX_AGE)),
            "battery_v": sensors.battery.map(|r| r.value.0),
            "direction": motion.map(|m| m.direction),
            "speed": motion.map(|m| m.speed),
            "steer_deg": steer,
        });
        inner.moments.push_back(Moment {
            at,
            frame: fresh,
            moving: motion.is_some(),
            record,
        });
    }

    /// 残す途中の記録を、待たずに書く（サーバーを終える時）
    pub fn finish(&self, state: &AppState) {
        let clip = take_clip(&mut lock(&self.inner));
        if let Some(clip) = clip {
            self.save(&clip, state.health.disk_free_mb());
        }
        drop(lock(&self.writing));
    }

    fn save(&self, clip: &Clip, disk_free_mb: Option<u64>) {
        if disk_free_mb.is_some_and(|mb| mb < DISK_LOW_MB) {
            eprintln!("⚠ SD カードの空きが足りないので、走行の前後の記録を残しません");
            return;
        }
        let _guard = lock(&self.writing);
        let written = write_clip(&self.dir, clip)
            .and_then(|_| remove_old(&self.dir, MAX_CLIPS, MAX_TOTAL_BYTES));
        if let Err(error) = written {
            eprintln!("⚠ 走行の前後の記録を書けません: {error}");
        }
    }
}

fn take_clip(inner: &mut Inner) -> Option<Clip> {
    let pending = inner.pending.take()?;
    let (start, until) = (pending.start, pending.until);
    let moments: Vec<Moment> = inner
        .moments
        .drain(..)
        .filter(|m| m.at >= start && m.at <= until)
        .collect();
    Some(Clip {
        start: moments.first().map_or(start, |m| m.at),
        triggers: pending.triggers,
        moments,
    })
}

/// 途中で電源が切れても半端な記録が残らないよう、別の名前で書いてから付け替える
fn write_clip(base: &Path, clip: &Clip) -> std::io::Result<PathBuf> {
    fs::create_dir_all(base)?;
    let stamp = chrono::Local::now().format("%Y%m%d_%H%M%S").to_string();
    let mut dir = base.join(&stamp);
    let mut n = 1;
    while dir.exists() {
        n += 1;
        dir = base.join(format!("{stamp}_{n}"));
    }
    let tmp = base.join(".writing");
    if tmp.exists() {
        fs::remove_dir_all(&tmp)?;
    }
    fs::create_dir_all(tmp.join("frames"))?;

    let mut lines = BufWriter::new(File::create(tmp.join("frames.jsonl"))?);
    let mut images = 0;
    for moment in &clip.moments {
        let mut record = moment.record.clone();
        record["t"] = json!(seconds(clip.start, moment.at));
        if let Some(frame) = &moment.frame {
            images += 1;
            let name = format!("frames/{images:06}.jpg");
            fs::write(tmp.join(&name), &frame.jpeg)?;
            record["image"] = json!(name);
        }
        writeln!(lines, "{record}")?;
    }
    lines.flush()?;
    lines.get_ref().sync_data()?;

    let triggers: Vec<Value> = clip
        .triggers
        .iter()
        .map(|trigger| {
            let mut record = trigger.record.clone();
            record["t"] = json!(seconds(clip.start, trigger.at));
            record
        })
        .collect();
    let info = json!({
        "format": 1,
        "server": crate::server_build(),
        "triggers": triggers,
        "moments": clip.moments.len(),
        "images": images,
    });
    let mut file = File::create(tmp.join(CLIP_FILE))?;
    writeln!(file, "{}", serde_json::to_string_pretty(&info)?)?;
    file.sync_all()?;
    fs::rename(&tmp, &dir)?;
    Ok(dir)
}

fn dir_bytes(dir: &Path) -> std::io::Result<u64> {
    let mut total = 0;
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        let meta = entry.metadata()?;
        total += if meta.is_dir() {
            dir_bytes(&entry.path())?
        } else {
            meta.len()
        };
    }
    Ok(total)
}

/// 上限を超えた分を、古いものから消す。この記録装置が書いたフォルダだけを対象にする
fn remove_old(base: &Path, max_clips: usize, max_bytes: u64) -> std::io::Result<()> {
    let mut clips = Vec::new();
    for entry in fs::read_dir(base)? {
        let path = entry?.path();
        let visible = path
            .file_name()
            .is_some_and(|n| !n.to_string_lossy().starts_with('.'));
        if visible && path.join(CLIP_FILE).is_file() {
            let written = fs::metadata(path.join(CLIP_FILE))?.modified()?;
            clips.push((written, dir_bytes(&path)?, path));
        }
    }
    clips.sort();
    let mut total: u64 = clips.iter().map(|(_, bytes, _)| bytes).sum();
    let mut count = clips.len();
    for (_, bytes, path) in clips {
        // 一番新しい記録は、大きくても残す
        if count <= 1 || (count <= max_clips && total <= max_bytes) {
            break;
        }
        fs::remove_dir_all(&path)?;
        total -= bytes;
        count -= 1;
    }
    Ok(())
}

pub fn spawn_recorder(state: Arc<AppState>) -> std::io::Result<thread::JoinHandle<()>> {
    thread::Builder::new()
        .name("recorder".to_string())
        .spawn(move || {
            loop {
                if let Some(clip) = state.recorder.step(&state, Instant::now()) {
                    // SD カードが遅くても、書いている間の画像を取りこぼさない
                    let worker = Arc::clone(&state);
                    thread::spawn(move || {
                        worker.recorder.save(&clip, worker.health.disk_free_mb());
                    });
                }
                thread::sleep(POLL);
            }
        })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn moment(at: Instant, moving: bool, jpeg: Option<&[u8]>) -> Moment {
        Moment {
            at,
            frame: jpeg.map(|jpeg| {
                Arc::new(Frame {
                    seq: 1,
                    jpeg: jpeg.to_vec(),
                    captured_at: at,
                })
            }),
            moving,
            record: json!({"distance_cm": 42.0}),
        }
    }

    /// 1秒ごとに1枚。`seconds` 秒まで走っていた
    fn recorder(dir: &Path, t0: Instant, seconds: u64, moving: bool) -> Recorder {
        let recorder = Recorder::new(dir.to_path_buf());
        {
            let mut inner = lock(&recorder.inner);
            for s in 0..=seconds {
                let at = t0 + Duration::from_secs(s);
                inner.moments.push_back(moment(at, moving, Some(b"jpeg")));
            }
        }
        recorder
    }

    fn pending_until(recorder: &Recorder) -> Option<Instant> {
        lock(&recorder.inner).pending.as_ref().map(|p| p.until)
    }

    #[test]
    fn a_clip_holds_the_frames_around_the_trigger() {
        let tmp = tempfile::tempdir().unwrap();
        let t0 = Instant::now();
        let recorder = recorder(tmp.path(), t0, 40, true);
        let at = t0 + Duration::from_secs(30);
        recorder.add_trigger(at, json!({"kind": "obstacle_stop"}));
        assert_eq!(pending_until(&recorder), Some(at + AFTER));
        let clip = take_clip(&mut lock(&recorder.inner)).unwrap();
        // 前の20秒と後の5秒
        assert_eq!(clip.moments.len(), 26);

        let dir = write_clip(tmp.path(), &clip).unwrap();
        let info: Value =
            serde_json::from_str(&fs::read_to_string(dir.join(CLIP_FILE)).unwrap()).unwrap();
        assert_eq!(info["images"], 26);
        assert_eq!(info["triggers"][0]["kind"], "obstacle_stop");
        assert_eq!(info["triggers"][0]["t"], 20.0);
        let lines = fs::read_to_string(dir.join("frames.jsonl")).unwrap();
        let first: Value = serde_json::from_str(lines.lines().next().unwrap()).unwrap();
        assert_eq!(
            (&first["t"], &first["distance_cm"]),
            (&json!(0.0), &json!(42.0))
        );
        assert_eq!(fs::read(dir.join("frames/000026.jpg")).unwrap(), b"jpeg");
        assert!(!tmp.path().join(".writing").exists());
        // 同じ秒に2つ目を書いても、前の記録を消さない
        assert_ne!(write_clip(tmp.path(), &clip).unwrap(), dir);
    }

    #[test]
    fn repeated_triggers_extend_one_clip_up_to_a_limit() {
        let tmp = tempfile::tempdir().unwrap();
        let t0 = Instant::now();
        let recorder = recorder(tmp.path(), t0, 25, true);
        for s in [25, 28, 31] {
            recorder.add_trigger(t0 + Duration::from_secs(s), json!({"kind": "stuck"}));
        }
        assert_eq!(pending_until(&recorder), Some(t0 + Duration::from_secs(36)));
        recorder.add_trigger(t0 + Duration::from_secs(64), json!({"kind": "stuck"}));
        // 25 - 20 秒から60秒まで
        assert_eq!(pending_until(&recorder), Some(t0 + Duration::from_secs(65)));
    }

    #[test]
    fn nothing_is_kept_when_the_car_was_not_moving() {
        let tmp = tempfile::tempdir().unwrap();
        let recorder = recorder(tmp.path(), Instant::now(), 10, false);
        recorder.trigger("emergency_stop", "", None);
        assert_eq!(pending_until(&recorder), None);
    }

    #[test]
    fn old_clips_are_removed_first_and_other_folders_are_left_alone() {
        let tmp = tempfile::tempdir().unwrap();
        fs::create_dir(tmp.path().join("notes")).unwrap();
        for name in ["a", "b", "c"] {
            let dir = tmp.path().join(name);
            fs::create_dir(&dir).unwrap();
            fs::write(dir.join(CLIP_FILE), vec![0u8; 100]).unwrap();
            thread::sleep(Duration::from_millis(20));
        }
        let left = || {
            let mut names: Vec<_> = fs::read_dir(tmp.path())
                .unwrap()
                .map(|e| e.unwrap().file_name().into_string().unwrap())
                .collect();
            names.sort();
            names
        };
        remove_old(tmp.path(), 2, 1000).unwrap();
        assert_eq!(left(), ["b", "c", "notes"]);
        remove_old(tmp.path(), 2, 150).unwrap();
        assert_eq!(left(), ["c", "notes"]);
        remove_old(tmp.path(), 2, 10).unwrap();
        assert_eq!(left(), ["c", "notes"]);
    }
}
