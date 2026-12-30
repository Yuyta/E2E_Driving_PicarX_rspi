//! PC から離れた部屋を Pi だけで測る（ROADMAP の M4）。
//!
//! PC から部屋の名前と回数を先に受け取り、その後は通信が切れていても続ける。人は車を持って歩き、
//! 床に置いて「始めていいよ」と話しかける（`crate::ears`）。1か所ごとに、カメラを左・正面・右に振って写し、床と距離の値と一緒に
//! SD カードへ残す。**車輪は動かさない**。
//!
//! `<surveys>/<日時>/` に `survey.json` と `NNNN.jpg` を書く。室内の写真なので、Pi と PC の外へは
//! 送らない。PC が受け取り、中身が同じと確かめた後の指示（`remove`）でだけ消す。

use crate::api::handlers::{AppState, PanError};
use crate::autopilot::model::sha256_file;
use crate::autopilot::preprocess::decode_jpeg;
use crate::ears::{CarMicrophone, Ears, Heard, Hearing};
use crate::health::DISK_LOW_MB;
use crate::safety::{
    CALIBRATION_SAMPLES, CliffCalibration, DISTANCE_MAX_AGE, FLOOR_MAX_AGE, PAN_SETTLE,
};
use serde::{Deserialize, Serialize};
use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

pub const SURVEYS_DIR_ENV: &str = "PICARX_SURVEYS_DIR";
const SURVEY_FILE: &str = "survey.json";
const FORMAT: u32 = 1;

/// PC の `look`（src/vision/look_around.py）と同じ向き
const ANGLES: [i32; 3] = [-50, 0, 50];
/// 1方向に使う時間より長くする。途中で止まっても、反射ループがこの時間で正面へ戻す
const PAN_HOLD: Duration = Duration::from_secs(5);
const FRAME_WAIT_SEC: u32 = 3;
const POLL: Duration = Duration::from_millis(20);

const MAX_PLACES: usize = 5;
const MAX_SPOTS: u32 = 20;
const FIRST_WAIT_SEC: std::ops::RangeInclusive<u32> = 5..=600;
const NEXT_WAIT_SEC: std::ops::RangeInclusive<u32> = 5..=120;
const MAX_NAME_CHARS: usize = 40;

/// 合図の言葉。`crate::ears` が聞き分ける言葉に入っていること
const ASK_SIGNAL: &str = "準備ができたら、始めていいよ、と話しかけてください。";
const ASK_AGAIN: &str = "もう一度、始めていいよ、と話しかけてください。";
/// 合図がない時に、もう一度頼むまでの時間
const REMIND_SEC: u32 = 90;
/// 合図がないままこれだけたったら、忘れられたとみなしてやめる
const SIGNAL_LIMIT_SEC: u32 = 15 * 60;

/// 始まる前に「あと10秒」と知らせる
const WARN_SEC: u32 = 10;
/// カメラの起動を待たずに写せるよう、この秒数だけ前から動かす
const CAMERA_AHEAD_SEC: u32 = 8;
/// 床に置かれるのを待つ時間。過ぎたら、暗い床とみなして床の値なしで写す
const FLOOR_WAIT_SEC: u32 = 30;
/// 置いた手が離れるのを待つ時間
const HANDS_OFF_SEC: u32 = 2;
const SPEECH_WAIT_SEC: u32 = 8;
/// 部屋の名前を入れた案内は長い。途中で聞き始めると、自分の「始めていいよ」を合図と間違える
const GUIDE_WAIT_SEC: u32 = 40;
const TRIES: u32 = 3;
const RETRY_WAIT_SEC: u32 = 5;
/// 画像の明るさ（0〜255 の平均）がこれより低ければ、暗くて使えない。明かりのある部屋の画像は
/// 一番暗い向きで 47、明かりを消した夜の部屋は 20 だった（2026-12-30）
const DARK_BRIGHTNESS: f64 = 40.0;
/// 明かりをつけてもらって写し直す回数
const DARK_TRIES: u32 = 2;
const DARK_WAIT_SEC: u32 = 20;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SurveyPlace {
    /// PC の場所グラフの ID。`None` は教えない場所
    #[serde(default)]
    pub id: Option<String>,
    /// 声で知らせる名前
    pub name: String,
}

/// 1か所ごとに、何を待って写すか
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum StartBy {
    /// 人の「始めていいよ」
    #[default]
    Voice,
    /// 決まった秒数
    Timer,
}

#[derive(Debug, Clone, Deserialize)]
pub struct Plan {
    pub places: Vec<SurveyPlace>,
    #[serde(default = "default_spots")]
    pub spots: u32,
    #[serde(default)]
    pub start_by: StartBy,
    /// 部屋へ運ぶ時間（`Timer` の時）
    #[serde(default = "default_first_wait")]
    pub first_wait_sec: u32,
    /// 次の場所へ動かす時間（`Timer` の時）
    #[serde(default = "default_next_wait")]
    pub next_wait_sec: u32,
}

fn default_spots() -> u32 {
    6
}
fn default_first_wait() -> u32 {
    60
}
fn default_next_wait() -> u32 {
    20
}

impl Plan {
    pub fn check(&self) -> Result<(), String> {
        if self.places.is_empty() || self.places.len() > MAX_PLACES {
            return Err(format!("部屋は1から{MAX_PLACES}までです"));
        }
        for place in &self.places {
            let name = place.name.trim();
            if name.is_empty() || name.chars().count() > MAX_NAME_CHARS {
                return Err(format!("部屋の名前は1から{MAX_NAME_CHARS}文字です"));
            }
        }
        if !(1..=MAX_SPOTS).contains(&self.spots) {
            return Err(format!("spotsは1から{MAX_SPOTS}の間である必要があります"));
        }
        for (key, value, range) in [
            ("first_wait_sec", self.first_wait_sec, FIRST_WAIT_SEC),
            ("next_wait_sec", self.next_wait_sec, NEXT_WAIT_SEC),
        ] {
            if !range.contains(&value) {
                let (from, to) = (range.start(), range.end());
                return Err(format!("{key}は{from}から{to}の間である必要があります"));
            }
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SurveyImage {
    pub file: String,
    /// カメラの向き（正が右）
    pub angle: i32,
    /// 明るさ（0〜255 の平均）。読めない画像ではない
    pub brightness: Option<f64>,
    pub bytes: u64,
    pub sha256: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SurveySpot {
    pub spot: u32,
    pub at: String,
    /// 床センサーの普段の値（左、中央、右）。暗すぎて決められなければない
    pub floor: Option<[u16; 3]>,
    pub floor_error: Option<String>,
    pub distance_cm: Option<f64>,
    pub battery_v: Option<f64>,
    pub wifi_dbm: Option<f64>,
    /// 明かりを頼んでも暗いままだった
    pub dark: bool,
    pub images: Vec<SurveyImage>,
}

/// `survey.json` の中身（1つの部屋の1回分）
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SurveyRecord {
    pub format: u32,
    pub id: String,
    pub server: String,
    pub place: SurveyPlace,
    pub started_at: String,
    /// 予定の回数を終えた時刻。途中でやめた時はない
    pub finished_at: Option<String>,
    pub planned_spots: u32,
    pub spots: Vec<SurveySpot>,
}

#[derive(Debug, Clone, Serialize)]
pub struct Progress {
    pub place_name: String,
    /// 1から数えた、今の部屋
    pub place_number: usize,
    pub places: usize,
    pub spots_done: u32,
    pub spots: u32,
    /// `signal`（人の声を待つ）、`waiting`（決まった時間を待つ）、`floor`（床に置かれるのを待つ）、`shooting`（写している）、
    /// `dark`（明かりがつくのを待つ）
    pub phase: &'static str,
    /// 今書いている記録
    pub id: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct Stored {
    pub id: String,
    pub place_name: String,
    pub started_at: String,
    pub finished: bool,
    pub spots: usize,
    pub images: usize,
    pub bytes: u64,
}

#[derive(Debug, Clone, Serialize)]
pub struct SurveyStatus {
    pub active: Option<Progress>,
    /// 最後の回が途中で終わった理由
    pub last_error: Option<String>,
    /// PC がまだ受け取っていない記録（書いている途中の物は入れない）
    pub stored: Vec<Stored>,
}

#[derive(Debug, PartialEq)]
pub enum RemoveError {
    NotFound,
    /// 書いている途中か、PC が確かめた中身と違う
    Refused(String),
    Io(String),
}

pub struct Survey {
    dir: PathBuf,
    /// 待ち時間の1秒の長さ。試験で短くする
    second: Duration,
    ears: Box<dyn Ears>,
    stop: AtomicBool,
    progress: Mutex<Option<Progress>>,
    last_error: Mutex<Option<String>>,
    worker: Mutex<Option<JoinHandle<()>>>,
}

struct Shot {
    angle: i32,
    jpeg: Vec<u8>,
    brightness: Option<f64>,
}

fn brightness(jpeg: &[u8]) -> Option<f64> {
    let image = decode_jpeg(jpeg).ok()?;
    let sum: u64 = image.data.iter().map(|&v| u64::from(v)).sum();
    Some(sum as f64 / image.data.len().max(1) as f64)
}

/// 半分より多くの向きが暗いか。1方向だけなら、物の陰のこともある
fn is_dark(shots: &[Shot]) -> bool {
    let dark = |shot: &&Shot| shot.brightness.is_some_and(|b| b < DARK_BRIGHTNESS);
    shots.iter().filter(dark).count() * 2 > shots.len()
}

/// 途中で終える理由
enum End {
    Stopped,
    Failed(String),
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|p| p.into_inner())
}

fn now_text() -> String {
    chrono::Local::now().format("%Y-%m-%dT%H:%M:%S").to_string()
}

/// スレッドが異常終了しても「測っている途中」のままにしない
struct Running<'a>(&'a Survey);

impl Drop for Running<'_> {
    fn drop(&mut self) {
        *lock(&self.0.progress) = None;
    }
}

impl Survey {
    pub fn new(dir: PathBuf, ears: Box<dyn Ears>) -> Self {
        Self {
            dir,
            second: Duration::from_secs(1),
            ears,
            stop: AtomicBool::new(false),
            progress: Mutex::new(None),
            last_error: Mutex::new(None),
            worker: Mutex::new(None),
        }
    }

    pub fn from_env() -> Self {
        let dir = std::env::var(SURVEYS_DIR_ENV)
            .map(PathBuf::from)
            .unwrap_or_else(|_| crate::autopilot::home_dir("surveys"));
        Self::new(dir, Box::new(CarMicrophone::from_env()))
    }

    #[cfg(test)]
    pub fn with_second(dir: PathBuf, ears: Box<dyn Ears>, second: Duration) -> Self {
        Self {
            second,
            ..Self::new(dir, ears)
        }
    }

    pub fn is_running(&self) -> bool {
        lock(&self.progress).is_some()
    }

    pub fn start(&self, state: &Arc<AppState>, plan: Plan) -> Result<(), String> {
        plan.check()?;
        let mut worker = lock(&self.worker);
        if self.is_running() {
            return Err("もう測っています".to_string());
        }
        if state.autopilot.is_running() || state.safety().motion().is_some() {
            return Err("走行中は始められません。止まってから実行してください".to_string());
        }
        if state.safety().is_emergency_stopped() {
            return Err("緊急停止中は始められません。解除してから実行してください".to_string());
        }
        if state
            .health
            .disk_free_mb()
            .is_some_and(|mb| mb < DISK_LOW_MB)
        {
            return Err("SD カードの空きが足りません".to_string());
        }
        fs::create_dir_all(&self.dir)
            .map_err(|e| format!("{} を作れません: {e}", self.dir.display()))?;
        // 部屋に着いてから聞こえないと分かっても直せないので、始める前に確かめる
        let ear = match plan.start_by {
            StartBy::Voice => Some(self.ears.open()?),
            StartBy::Timer => None,
        };

        self.stop.store(false, Ordering::SeqCst);
        *lock(&self.last_error) = None;
        *lock(&self.progress) = Some(Progress {
            place_name: plan.places[0].name.clone(),
            place_number: 1,
            places: plan.places.len(),
            spots_done: 0,
            spots: plan.spots,
            phase: match plan.start_by {
                StartBy::Voice => "signal",
                StartBy::Timer => "waiting",
            },
            id: None,
        });
        let state = Arc::clone(state);
        let spawned = thread::Builder::new()
            .name("survey".to_string())
            .spawn(move || state.survey.run(&state, &plan, ear));
        match spawned {
            Ok(handle) => {
                *worker = Some(handle);
                Ok(())
            }
            Err(error) => {
                *lock(&self.progress) = None;
                Err(format!("測るスレッドを起動できません: {error}"))
            }
        }
    }

    /// 途中でやめ、終わるまで待つ。写した分は残す
    pub fn stop(&self) {
        self.stop.store(true, Ordering::SeqCst);
        let worker = lock(&self.worker).take();
        if let Some(worker) = worker {
            let _ = worker.join();
        }
    }

    pub fn status(&self) -> SurveyStatus {
        let active = lock(&self.progress).clone();
        let writing = active.as_ref().and_then(|p| p.id.clone());
        SurveyStatus {
            stored: self
                .records()
                .into_iter()
                .filter(|record| Some(&record.id) != writing.as_ref())
                .map(|record| {
                    let images = record.spots.iter().flat_map(|spot| &spot.images);
                    Stored {
                        images: images.clone().count(),
                        bytes: images.map(|image| image.bytes).sum(),
                        spots: record.spots.len(),
                        finished: record.finished_at.is_some(),
                        id: record.id,
                        place_name: record.place.name,
                        started_at: record.started_at,
                    }
                })
                .collect(),
            active,
            last_error: lock(&self.last_error).clone(),
        }
    }

    /// 古い順
    fn records(&self) -> Vec<SurveyRecord> {
        let Ok(entries) = fs::read_dir(&self.dir) else {
            return Vec::new();
        };
        let mut records: Vec<SurveyRecord> = entries
            .flatten()
            .filter_map(|entry| {
                let record = read_record(&entry.path())?;
                (entry.file_name().to_str() == Some(record.id.as_str())).then_some(record)
            })
            .collect();
        records.sort_by(|a, b| a.id.cmp(&b.id));
        records
    }

    /// 記録のフォルダ。名前は自分が付けた形（数字と `_`）だけを受け取り、外のフォルダを指させない
    fn folder(&self, id: &str) -> Option<PathBuf> {
        let ours = !id.is_empty() && id.chars().all(|c| c.is_ascii_digit() || c == '_');
        let dir = self.dir.join(id);
        (ours && dir.join(SURVEY_FILE).is_file()).then_some(dir)
    }

    /// `survey.json` をそのまま返す。PC はこのハッシュを、消す時に渡す
    pub fn read_manifest(&self, id: &str) -> Option<Vec<u8>> {
        fs::read(self.folder(id)?.join(SURVEY_FILE)).ok()
    }

    /// 記録にある画像だけを返す
    pub fn read_image(&self, id: &str, file: &str) -> Option<Vec<u8>> {
        let dir = self.folder(id)?;
        let listed = read_record(&dir)?
            .spots
            .iter()
            .any(|spot| spot.images.iter().any(|image| image.file == file));
        listed.then(|| fs::read(dir.join(file)).ok()).flatten()
    }

    /// PC が受け取った記録を消す。`sha256` は PC が確かめた `survey.json` のハッシュで、
    /// 画像のハッシュもこの中にあるので、PC が見た物と違う記録は消えない
    pub fn remove(&self, id: &str, sha256: &str) -> Result<(), RemoveError> {
        let dir = self.folder(id).ok_or(RemoveError::NotFound)?;
        let writing = lock(&self.progress).as_ref().and_then(|p| p.id.clone());
        if writing.as_deref() == Some(id) {
            return Err(RemoveError::Refused(
                "測っている途中の記録は消せません".to_string(),
            ));
        }
        let actual = sha256_file(&dir.join(SURVEY_FILE)).map_err(RemoveError::Io)?;
        if actual != sha256 {
            return Err(RemoveError::Refused(
                "PC が受け取った記録と中身が違うので、消しません".to_string(),
            ));
        }
        fs::remove_dir_all(&dir).map_err(|e| RemoveError::Io(e.to_string()))
    }

    // ------------------------------------------------------------------ 測るスレッド

    fn run(&self, state: &AppState, plan: &Plan, mut ear: Option<Box<dyn Hearing>>) {
        let _running = Running(self);
        let mut end = None;
        for index in 0..plan.places.len() {
            if let Err(stopped) = self.survey_place(state, plan, index, &mut ear) {
                end = Some(stopped);
                break;
            }
        }
        if let Err(error) = state.face_front() {
            eprintln!("⚠ カメラを正面へ戻せません: {error}");
        }
        let (text, error) = match end {
            None => (
                "全部測り終わりました。PCの近くへ戻してください。".to_string(),
                None,
            ),
            Some(End::Stopped) => (
                "測るのをやめました。写した分は残してあります。".to_string(),
                Some("途中で止めました".to_string()),
            ),
            Some(End::Failed(reason)) => (
                format!("測るのをやめます。{reason}。写した分は残してあります。"),
                Some(reason),
            ),
        };
        if let Some(error) = &error {
            eprintln!("⚠ 部屋を測るのを途中で終えました: {error}");
        }
        *lock(&self.last_error) = error;
        self.say(state, &text);
    }

    fn survey_place(
        &self,
        state: &AppState,
        plan: &Plan,
        index: usize,
        ear: &mut Option<Box<dyn Hearing>>,
    ) -> Result<(), End> {
        let place = &plan.places[index];
        self.update(|p| {
            p.place_name = place.name.clone();
            p.place_number = index + 1;
            p.spots_done = 0;
            p.id = None;
        });
        let next = if index == 0 { "" } else { "次は" };
        let how = match plan.start_by {
            StartBy::Voice => format!("部屋の床に置いて、{ASK_SIGNAL}"),
            StartBy::Timer => format!(
                "{}秒後に始めます。部屋の床に置いてください。",
                plan.first_wait_sec
            ),
        };
        self.say(
            state,
            &format!("{next}{}を{}か所測ります。{how}", place.name, plan.spots),
        );
        let mut record = None;
        let mut accept_dark = false;
        for spot in 0..plan.spots {
            match plan.start_by {
                StartBy::Voice => self.wait_for_signal(state, "signal", ear.take())?,
                StartBy::Timer if spot == 0 => self.count_down(state, plan.first_wait_sec)?,
                StartBy::Timer => self.count_down(state, plan.next_wait_sec)?,
            }
            self.update(|p| p.phase = "floor");
            let floor = self.wait_for_floor(state)?;
            let shots = self.shoot(state, plan.start_by, &mut accept_dark)?;

            let record = match &mut record {
                Some(record) => record,
                None => record.insert(self.create(place, plan.spots).map_err(cannot_write)?),
            };
            self.add_spot(state, record, spot, floor, &shots)
                .map_err(cannot_write)?;
            self.update(|p| p.spots_done = spot + 1);

            let left = plan.spots - spot - 1;
            if left > 0 {
                let how = match plan.start_by {
                    StartBy::Voice => format!("次の場所へ動かして、{ASK_SIGNAL}"),
                    StartBy::Timer => "次の場所へ動かしてください。".to_string(),
                };
                self.say(
                    state,
                    &format!("{}か所目を写しました。あと{left}か所です。{how}", spot + 1),
                );
            } else {
                record.finished_at = Some(now_text());
                self.save(record).map_err(cannot_write)?;
                self.say(state, &format!("{}は終わりです。", place.name));
            }
        }
        Ok(())
    }

    fn update(&self, change: impl FnOnce(&mut Progress)) {
        if let Some(progress) = lock(&self.progress).as_mut() {
            change(progress);
        }
    }

    fn say(&self, state: &AppState, text: &str) {
        println!("[survey] {text}");
        if let Err(error) = state.hardware.speak(text) {
            eprintln!("⚠ 音声で知らせられません（{text}）: {error}");
        }
    }

    /// 少し眠る。やめる指示と、体の異常（電池切れなど）で終える
    fn pause(&self, state: &AppState) -> Result<(), End> {
        if self.stop.load(Ordering::SeqCst) {
            return Err(End::Stopped);
        }
        if let Some(fault) = state.health.report(Instant::now()).fault {
            return Err(End::Failed(fault.message().to_string()));
        }
        thread::sleep(POLL.min(self.second));
        Ok(())
    }

    /// 車の声が終わるのを待つ
    fn wait_quiet(&self, state: &AppState) -> Result<(), End> {
        let until = Instant::now() + self.second * GUIDE_WAIT_SEC;
        while state.hardware.is_speaking() && Instant::now() < until {
            self.pause(state)?;
        }
        Ok(())
    }

    /// 人が「始めていいよ」と言うまで待つ。車が話している間は聞かない
    fn wait_for_signal(
        &self,
        state: &AppState,
        phase: &'static str,
        mut ear: Option<Box<dyn Hearing>>,
    ) -> Result<(), End> {
        self.update(|p| p.phase = phase);
        let limit = Instant::now() + self.second * SIGNAL_LIMIT_SEC;
        loop {
            let mut hearing = match ear.take() {
                Some(hearing) => hearing,
                None => self.ears.open().map_err(End::Failed)?,
            };
            self.wait_quiet(state)?;
            hearing.listen().map_err(End::Failed)?;
            let remind = Instant::now() + self.second * REMIND_SEC;
            let ask = loop {
                match hearing.heard().map_err(End::Failed)? {
                    Some(Heard::Start) => {
                        self.say(state, "わかりました。");
                        return Ok(());
                    }
                    Some(Heard::Unclear) => break ASK_AGAIN,
                    Some(Heard::Other) | None => {}
                }
                let now = Instant::now();
                if now >= limit {
                    return Err(End::Failed("合図が聞こえません".to_string()));
                }
                if now >= remind {
                    break ASK_SIGNAL;
                }
                self.pause(state)?;
            };
            drop(hearing);
            self.say(state, ask);
        }
    }

    fn count_down(&self, state: &AppState, seconds: u32) -> Result<(), End> {
        self.update(|p| p.phase = "waiting");
        let deadline = Instant::now() + self.second * seconds;
        // 前の案内が長いので、待ち時間が短い時は言わない
        let mut warned = seconds < WARN_SEC * 3 / 2;
        while Instant::now() < deadline {
            let left = deadline.saturating_duration_since(Instant::now());
            if !warned && left <= self.second * WARN_SEC {
                warned = true;
                self.say(state, &format!("あと{WARN_SEC}秒です。"));
            }
            if left <= self.second * CAMERA_AHEAD_SEC {
                state.camera.note_request();
            }
            self.pause(state)?;
        }
        Ok(())
    }

    /// 床に置かれるのを待ち、床の値を返す。持ち上げている間は、段差と同じで反射がない
    fn wait_for_floor(&self, state: &AppState) -> Result<Result<[u16; 3], String>, End> {
        let deadline = Instant::now() + self.second * FLOOR_WAIT_SEC;
        let mut asked = false;
        loop {
            match self.read_floor(state)? {
                // 置いた直後は手で動いているので、少し待ってからもう一度読む
                Ok(_) => {
                    self.wait_with_camera(state, HANDS_OFF_SEC)?;
                    if let Ok(floor) = self.read_floor(state)? {
                        return Ok(Ok(floor));
                    }
                }
                Err(error) if Instant::now() >= deadline => return Ok(Err(error)),
                Err(_) if !asked => {
                    asked = true;
                    self.say(state, "床に置いてください。置いたら写します。");
                }
                Err(_) => {}
            }
        }
    }

    /// 段差の校正と同じ決まりで床の値を読む。**Pi の段差の閾値は変えない**
    fn read_floor(&self, state: &AppState) -> Result<Result<[u16; 3], String>, End> {
        let mut samples = Vec::with_capacity(CALIBRATION_SAMPLES);
        let mut last_at = None;
        let deadline = Instant::now() + Duration::from_secs(2);
        while samples.len() < CALIBRATION_SAMPLES && Instant::now() < deadline {
            if let Some(reading) = state.hardware.sensors().grayscale
                && last_at != Some(reading.at)
                && reading.fresh(Instant::now(), FLOOR_MAX_AGE).is_some()
            {
                samples.push(reading.value);
                last_at = Some(reading.at);
            }
            state.camera.note_request();
            self.pause(state)?;
        }
        Ok(CliffCalibration::from_samples(&samples).map(|c| c.baseline))
    }

    /// 離れていて人が画像を見られないので、暗い時はその場で知らせて写し直す。`accept_dark` は、
    /// 頼んでも暗いままだった部屋で、何度も頼まないための印
    fn shoot(
        &self,
        state: &AppState,
        start_by: StartBy,
        accept_dark: &mut bool,
    ) -> Result<Vec<Shot>, End> {
        let mut asked = 0;
        loop {
            self.update(|p| p.phase = "shooting");
            let shots = self.shoot_once(state)?;
            if !is_dark(&shots) || *accept_dark {
                return Ok(shots);
            }
            if asked == DARK_TRIES {
                *accept_dark = true;
                self.say(state, "暗いままですが、続けます。");
                return Ok(shots);
            }
            asked += 1;
            self.update(|p| p.phase = "dark");
            match start_by {
                StartBy::Voice => {
                    self.say(
                        state,
                        &format!("暗くてよく写りません。明かりをつけて、{ASK_SIGNAL}"),
                    );
                    self.wait_for_signal(state, "dark", None)?;
                    // 声を待つ間に止まったカメラを、写す前に動かしておく
                    self.wait_with_camera(state, HANDS_OFF_SEC)?;
                }
                StartBy::Timer => {
                    self.say(
                        state,
                        &format!(
                            "暗くてよく写りません。明かりをつけてください。{DARK_WAIT_SEC}秒後に写し直します。"
                        ),
                    );
                    self.wait_with_camera(state, DARK_WAIT_SEC)?;
                }
            }
        }
    }

    /// カメラを動かしたまま待つ
    fn wait_with_camera(&self, state: &AppState, seconds: u32) -> Result<(), End> {
        let until = Instant::now() + self.second * seconds;
        while Instant::now() < until {
            state.camera.note_request();
            self.pause(state)?;
        }
        Ok(())
    }

    fn shoot_once(&self, state: &AppState) -> Result<Vec<Shot>, End> {
        let mut attempt = 1;
        loop {
            self.say(state, "写します。動かさないでください。");
            let quiet = Instant::now() + self.second * SPEECH_WAIT_SEC;
            while state.hardware.is_speaking() && Instant::now() < quiet {
                state.camera.note_request();
                self.pause(state)?;
            }
            let result = self.look_around(state);
            // 途中で失敗しても、やめる時も正面へ戻す
            let front = state.face_front();
            match result.map_err(|end| (end, front.err())) {
                Ok(shots) => return Ok(shots),
                Err((End::Stopped, _)) => return Err(End::Stopped),
                Err((End::Failed(error), _)) if attempt >= TRIES => {
                    return Err(End::Failed(error));
                }
                Err((End::Failed(error), _)) => {
                    eprintln!("⚠ 写せませんでした（{attempt}回目）: {error}");
                    self.say(state, "写せませんでした。もう一度写します。");
                    self.wait_with_camera(state, RETRY_WAIT_SEC)?;
                    attempt += 1;
                }
            }
        }
    }

    fn look_around(&self, state: &AppState) -> Result<Vec<Shot>, End> {
        let mut shots = Vec::with_capacity(ANGLES.len());
        for angle in ANGLES {
            state
                .command_pan(angle, PAN_HOLD)
                .map_err(|error| match error {
                    PanError::Refused(reason) => End::Failed(reason.to_string()),
                    PanError::Hardware(error) => {
                        End::Failed(format!("カメラを振れません: {error}"))
                    }
                })?;
            let settled = Instant::now() + PAN_SETTLE;
            let deadline = settled + self.second * FRAME_WAIT_SEC;
            let jpeg = self.frame_after(state, settled, deadline)?;
            shots.push(Shot {
                angle,
                brightness: brightness(&jpeg),
                jpeg,
            });
        }
        Ok(shots)
    }

    /// 動いている間に写ったフレームを使わない
    fn frame_after(
        &self,
        state: &AppState,
        settled: Instant,
        deadline: Instant,
    ) -> Result<Vec<u8>, End> {
        loop {
            state.camera.note_request();
            if let Some(frame) = state.camera.latest()
                && frame.captured_at >= settled
            {
                return Ok(frame.jpeg.clone());
            }
            if Instant::now() >= deadline {
                eprintln!("⚠ カメラの理由: {:?}", state.camera.last_error());
                return Err(End::Failed("カメラの画像が届きません".to_string()));
            }
            self.pause(state)?;
        }
    }

    // ------------------------------------------------------------------ 書き込み

    /// 画像より先に `survey.json` を書く。途中で電源が切れても、PC から見えて消せるようにする
    fn create(&self, place: &SurveyPlace, planned_spots: u32) -> std::io::Result<SurveyRecord> {
        let stamp = chrono::Local::now().format("%Y%m%d_%H%M%S").to_string();
        let mut id = stamp.clone();
        let mut n = 1;
        while self.dir.join(&id).exists() {
            n += 1;
            id = format!("{stamp}_{n}");
        }
        // 先に「書いている途中」の印を付ける。後だと、その間に来た PC が空の記録として消せてしまう
        self.update(|p| p.id = Some(id.clone()));
        fs::create_dir_all(self.dir.join(&id))?;
        let record = SurveyRecord {
            format: FORMAT,
            id,
            server: crate::server_build(),
            place: place.clone(),
            started_at: now_text(),
            finished_at: None,
            planned_spots,
            spots: Vec::new(),
        };
        self.save(&record)?;
        Ok(record)
    }

    fn add_spot(
        &self,
        state: &AppState,
        record: &mut SurveyRecord,
        spot: u32,
        floor: Result<[u16; 3], String>,
        shots: &[Shot],
    ) -> std::io::Result<()> {
        let dir = self.dir.join(&record.id);
        let taken: usize = record.spots.iter().map(|s| s.images.len()).sum();
        let mut images = Vec::with_capacity(shots.len());
        for (index, shot) in shots.iter().enumerate() {
            let file = format!("{:04}.jpg", taken + index);
            let path = dir.join(&file);
            let mut out = File::create(&path)?;
            out.write_all(&shot.jpeg)?;
            out.sync_all()?;
            images.push(SurveyImage {
                file,
                angle: shot.angle,
                brightness: shot.brightness.map(|b| (b * 10.0).round() / 10.0),
                bytes: shot.jpeg.len() as u64,
                sha256: sha256_file(&path).map_err(std::io::Error::other)?,
            });
        }
        let now = Instant::now();
        let sensors = state.hardware.sensors();
        let (floor, floor_error) = match floor {
            Ok(values) => (Some(values), None),
            Err(error) => (None, Some(error)),
        };
        record.spots.push(SurveySpot {
            spot,
            at: now_text(),
            floor,
            floor_error,
            distance_cm: sensors
                .distance_cm
                .and_then(|r| r.fresh(now, DISTANCE_MAX_AGE)),
            battery_v: sensors.battery.map(|r| r.value.0),
            wifi_dbm: state.health.report(now).sample.and_then(|s| s.wifi_dbm),
            dark: is_dark(shots),
            images,
        });
        self.save(record)
    }

    /// 別の名前で書いてから付け替え、1か所ごとの記録を電源切れで失わないようにする
    fn save(&self, record: &SurveyRecord) -> std::io::Result<()> {
        let dir = self.dir.join(&record.id);
        let tmp = dir.join(".survey.json.tmp");
        let mut file = File::create(&tmp)?;
        writeln!(file, "{}", serde_json::to_string_pretty(record)?)?;
        file.sync_all()?;
        fs::rename(&tmp, dir.join(SURVEY_FILE))?;
        // 付け替えそのものも SD カードへ書く
        File::open(&dir)?.sync_all()
    }
}

fn cannot_write(error: std::io::Error) -> End {
    eprintln!("⚠ 測った記録を書けません: {error}");
    End::Failed("SDカードに書けません".to_string())
}

fn read_record(dir: &Path) -> Option<SurveyRecord> {
    let text = fs::read_to_string(dir.join(SURVEY_FILE)).ok()?;
    serde_json::from_str(&text).ok()
}
