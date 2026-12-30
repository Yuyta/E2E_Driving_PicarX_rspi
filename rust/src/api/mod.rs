pub mod autopilot;
pub mod handlers;
pub mod hardware;
pub mod models;
pub mod survey;

use crate::api::handlers::{
    AppState, RobotHardware, calibrate_floor, calibrate_handler, emergency_stop_handler,
    emergency_stop_reset_handler, events_handler, goodbye_handler, grayscale_handler,
    health_handler, move_handler, pan_handler, require_token, snapshot_handler, speak_handler,
    status_handler, steer_handler, stop_handler, stop_speech_handler, stream_handler,
    ultrasonic_handler,
};
use crate::api::models::DriveDirection;
use crate::gyro::{Gyro, spawn_gyro_loop};
use crate::health::{Health, spawn_health_loop};
use crate::recorder::{Recorder, spawn_recorder};
use crate::rpi_camera::{CameraHub, spawn_camera_supervisor};
use crate::safety::SafetyController;
use crate::safety::reflex::spawn_reflex_loop;
use crate::sensor_monitor::{SensorSnapshot, Timed};
use crate::survey::Survey;
use axum::{
    Router, middleware,
    routing::{get, post},
};
use std::sync::{Arc, Mutex};
use std::time::Instant;

/// APIトークンを指定する環境変数
const API_TOKEN_ENV: &str = "PICARX_API_TOKEN";
/// ハードウェア初期化失敗時のモック起動を許可する環境変数
const ALLOW_MOCK_ENV: &str = "PICARX_ALLOW_MOCK";
/// 段差検知を無効にする環境変数。車輪を浮かせて試験する時など、落下の恐れがない時だけ使う
const DISABLE_CLIFF_GUARD_ENV: &str = "PICARX_DISABLE_CLIFF_GUARD";

pub fn create_router(state: Arc<AppState>) -> Router {
    Router::new()
        .route("/api/drive/move", post(move_handler))
        .route("/api/drive/steer", post(steer_handler))
        .route("/api/drive/stop", post(stop_handler))
        .route("/api/drive/emergency_stop", post(emergency_stop_handler))
        .route(
            "/api/drive/emergency_stop/reset",
            post(emergency_stop_reset_handler),
        )
        .route("/api/safety/calibrate", post(calibrate_handler))
        .route("/api/status", get(status_handler))
        .route("/api/events", get(events_handler))
        .route("/api/health", get(health_handler))
        .route("/api/health/goodbye", post(goodbye_handler))
        .route("/api/sensor/ultrasonic", get(ultrasonic_handler))
        .route("/api/sensor/grayscale", get(grayscale_handler))
        .route("/api/audio/speak", post(speak_handler))
        .route("/api/audio/stop", post(stop_speech_handler))
        .route("/api/camera/snapshot", get(snapshot_handler))
        .route("/api/camera/stream", get(stream_handler))
        .route("/api/camera/pan", post(pan_handler))
        .route("/api/autopilot/start", post(autopilot::start_handler))
        .route("/api/autopilot/stop", post(autopilot::stop_handler))
        .route("/api/autopilot/intent", post(autopilot::intent_handler))
        .route("/api/autopilot/status", get(autopilot::status_handler))
        .route("/api/autopilot/model", get(autopilot::model_handler))
        .route("/api/survey", get(survey::status_handler))
        .route("/api/survey/start", post(survey::start_handler))
        .route("/api/survey/stop", post(survey::stop_handler))
        .route(
            "/api/survey/{id}",
            get(survey::manifest_handler).delete(survey::remove_handler),
        )
        .route("/api/survey/{id}/{file}", get(survey::image_handler))
        .layer(middleware::from_fn_with_state(state.clone(), require_token))
        .with_state(state)
}

/// 実機初期化失敗時のフォールバックモック
struct MockFallbackHardware;

impl RobotHardware for MockFallbackHardware {
    fn drive(&self, _direction: DriveDirection, _speed: i32) -> Result<(), String> {
        Ok(())
    }
    fn steer(&self, _angle: i32) -> Result<(), String> {
        Ok(())
    }
    fn pan(&self, _angle: i32) -> Result<(), String> {
        Ok(())
    }
    fn stop(&self) -> Result<(), String> {
        Ok(())
    }
    fn sensors(&self) -> SensorSnapshot {
        let now = Instant::now();
        SensorSnapshot {
            distance_cm: Some(Timed::new(100.0, now)),
            grayscale: Some(Timed::new([500, 500, 500], now)),
            battery: Some(Timed::new((7.4, 50), now)),
        }
    }
    fn speak(&self, _text: &str) -> Result<(), String> {
        Ok(())
    }
    fn stop_speech(&self) -> Result<(), String> {
        Ok(())
    }
    fn is_speaking(&self) -> bool {
        false
    }
}

/// 終了シグナルを待つ
async fn shutdown_signal() -> std::io::Result<()> {
    use tokio::signal::unix::{SignalKind, signal};
    let mut terminate = signal(SignalKind::terminate())?;
    tokio::select! {
        result = tokio::signal::ctrl_c() => result,
        _ = terminate.recv() => Ok(()),
    }
}

/// API サーバーを起動
pub async fn run_server(port: u16) -> Result<(), Box<dyn std::error::Error>> {
    let api_token = std::env::var(API_TOKEN_ENV).unwrap_or_default();
    if api_token.is_empty() {
        return Err(format!("{API_TOKEN_ENV} を設定してください").into());
    }

    let allow_mock = std::env::var(ALLOW_MOCK_ENV).is_ok_and(|value| value == "1");
    let (hardware, is_real): (Box<dyn RobotHardware>, bool) = match hardware::PiCarHardware::new() {
        Ok(hw) => {
            println!("✓ PiCar-X 実機ハードウェアを初期化しました");
            (Box::new(hw), true)
        }
        Err(e) if allow_mock => {
            eprintln!("⚠ 実機ハードウェア初期化失敗 ({ALLOW_MOCK_ENV}=1 のためモックで起動): {e}");
            (Box::new(MockFallbackHardware), false)
        }
        Err(e) => {
            return Err(format!("実機ハードウェアの初期化に失敗しました: {e}").into());
        }
    };

    let cliff_guard_enabled = !std::env::var(DISABLE_CLIFF_GUARD_ENV).is_ok_and(|v| v == "1");
    if !cliff_guard_enabled {
        eprintln!("⚠ {DISABLE_CLIFF_GUARD_ENV}=1: 段差検知は無効です。落下に注意してください");
    }

    let camera = Arc::new(CameraHub::new());
    if is_real {
        spawn_camera_supervisor(Arc::clone(&camera))?;
    }

    let state = Arc::new(AppState {
        hardware,
        safety: Mutex::new(SafetyController::new(cliff_guard_enabled)),
        api_token,
        camera,
        autopilot: crate::autopilot::Autopilot::from_env(),
        health: Health::default(),
        recorder: Recorder::from_env(),
        gyro: Gyro::default(),
        survey: Survey::from_env(),
    });
    spawn_reflex_loop(Arc::clone(&state))?;
    if is_real {
        // 空きを調べるのは、走行の記録を書く場所と同じ SD カード
        let home = std::env::var("HOME").unwrap_or_else(|_| "/".to_string());
        spawn_health_loop(Arc::clone(&state), home.into())?;
        spawn_recorder(Arc::clone(&state))?;
        spawn_gyro_loop(Arc::clone(&state))?;
    }

    if cliff_guard_enabled {
        match calibrate_floor(&state).await {
            Ok(calibration) => println!("✓ 段差の閾値を校正しました: {calibration:?}"),
            Err((_, error)) => eprintln!(
                "⚠ 段差の校正に失敗しました。POST /api/safety/calibrate まで前進できません: {error}"
            ),
        }
    }

    let app = create_router(Arc::clone(&state));
    let addr = std::net::SocketAddr::from(([0, 0, 0, 0], port));
    println!(
        "🚀 PiCar-X API サーバーが起動しました: http://0.0.0.0:{}",
        port
    );

    let listener = tokio::net::TcpListener::bind(addr).await?;
    let serve = async { axum::serve(listener, app).await };
    tokio::select! {
        result = serve => result?,
        result = shutdown_signal() => {
            result?;
            println!("終了シグナルを受信しました。モーターを停止します");
            if state.autopilot.request_stop(None, "server shutdown") {
                state.autopilot.join();
            }
            if let Err(error) = state.stop_motors() {
                eprintln!("⚠ 終了時の停止に失敗しました: {error}");
            }
            state.survey.stop();
            state.recorder.finish(&state);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api::handlers::refusal_reason;
    use crate::api::models::CalibrationStatus;
    use crate::ears::{Ears, Heard, Hearing};
    use crate::gyro::{GyroLoop, GyroStatus};
    use crate::picarx::ultrasonic::FAR_DISTANCE_CM;
    use crate::safety::reflex::reflex_tick;
    use crate::safety::{
        CALIBRATION_SAMPLES, CliffCalibration, FAR_MAX_SPEED, PAN_SETTLE, SafetyReason,
    };
    use axum::body::{Body, to_bytes};
    use axum::http::{Request, StatusCode};
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::time::Duration;
    use tower::util::ServiceExt; // for oneshot

    const TOKEN: &str = "test-token";
    const FORWARD: &str = r#"{"direction":"forward","speed":30,"ttl_ms":500}"#;
    const BACKWARD: &str = r#"{"direction":"backward","speed":30,"ttl_ms":500}"#;
    const SHORT_TTL: &str = r#"{"direction":"forward","speed":30,"ttl_ms":50}"#;
    const FLOOR: [u16; 3] = [500, 500, 500];

    /// `None` の項目は読み取り失敗を表す
    #[derive(Clone, Copy)]
    struct MockSensors {
        distance: Option<f64>,
        floor: Option<[u16; 3]>,
    }

    #[derive(Default)]
    struct Counters {
        drive: AtomicUsize,
        last_speed: AtomicUsize,
        stop: AtomicUsize,
        fail_stop: AtomicBool,
        fail_pan: AtomicBool,
        pans: Mutex<Vec<i32>>,
        steers: Mutex<Vec<i32>>,
        speaking: AtomicBool,
    }

    struct MockHardware {
        sensors: Arc<Mutex<MockSensors>>,
        counters: Arc<Counters>,
    }

    const CALIBRATION: CalibrationStatus = CalibrationStatus {
        dir_servo_offset: 6,
        motor_balance: -10,
        turn_inner_slowdown: 100,
        turn_outer_boost: 0,
    };

    impl RobotHardware for MockHardware {
        fn calibration(&self) -> Option<CalibrationStatus> {
            Some(CALIBRATION)
        }
        fn drive(&self, _direction: DriveDirection, speed: i32) -> Result<(), String> {
            self.counters.drive.fetch_add(1, Ordering::SeqCst);
            self.counters
                .last_speed
                .store(speed as usize, Ordering::SeqCst);
            Ok(())
        }
        fn steer(&self, angle: i32) -> Result<(), String> {
            self.counters.steers.lock().unwrap().push(angle);
            Ok(())
        }
        fn pan(&self, angle: i32) -> Result<(), String> {
            if self.counters.fail_pan.load(Ordering::SeqCst) {
                return Err("i2c error".to_string());
            }
            self.counters.pans.lock().unwrap().push(angle);
            Ok(())
        }
        fn stop(&self) -> Result<(), String> {
            self.counters.stop.fetch_add(1, Ordering::SeqCst);
            if self.counters.fail_stop.load(Ordering::SeqCst) {
                return Err("i2c error".to_string());
            }
            Ok(())
        }
        fn sensors(&self) -> SensorSnapshot {
            let now = Instant::now();
            let sensors = *self.sensors.lock().unwrap();
            SensorSnapshot {
                distance_cm: sensors.distance.map(|d| Timed::new(d, now)),
                grayscale: sensors.floor.map(|f| Timed::new(f, now)),
                battery: Some(Timed::new((7.6, 50), now)),
            }
        }
        fn speak(&self, _text: &str) -> Result<(), String> {
            self.counters.speaking.store(true, Ordering::SeqCst);
            Ok(())
        }
        fn stop_speech(&self) -> Result<(), String> {
            self.counters.speaking.store(false, Ordering::SeqCst);
            Ok(())
        }
        fn is_speaking(&self) -> bool {
            self.counters.speaking.load(Ordering::SeqCst)
        }
    }

    /// マイクの代わり。`words` の順に聞こえ、なくなれば静か
    #[derive(Default)]
    struct FakeEars {
        words: Mutex<std::collections::VecDeque<Result<Heard, String>>>,
        missing: AtomicBool,
        opened: AtomicUsize,
    }

    impl FakeEars {
        fn hear(&self, word: Result<Heard, &str>) {
            let word = word.map_err(String::from);
            self.words.lock().unwrap().push_back(word);
        }
    }

    impl Ears for Arc<FakeEars> {
        fn open(&self) -> Result<Box<dyn Hearing>, String> {
            if self.missing.load(Ordering::SeqCst) {
                return Err("マイクが見つかりません".to_string());
            }
            self.opened.fetch_add(1, Ordering::SeqCst);
            Ok(Box::new(FakeHearing(Arc::clone(self), false)))
        }
    }

    struct FakeHearing(Arc<FakeEars>, bool);

    impl Hearing for FakeHearing {
        fn listen(&mut self) -> Result<(), String> {
            self.1 = true;
            Ok(())
        }
        fn heard(&mut self) -> Result<Option<Heard>, String> {
            assert!(self.1, "聞き始める前に読んだ");
            self.0.words.lock().unwrap().pop_front().transpose()
        }
    }

    struct TestApp {
        state: Arc<AppState>,
        router: Router,
        sensors: Arc<Mutex<MockSensors>>,
        counters: Arc<Counters>,
        surveys: tempfile::TempDir,
        ears: Arc<FakeEars>,
    }

    impl TestApp {
        fn new(distance: f64) -> Self {
            let sensors = Arc::new(Mutex::new(MockSensors {
                distance: Some(distance),
                floor: Some(FLOOR),
            }));
            let counters = Arc::new(Counters::default());
            let surveys = tempfile::tempdir().unwrap();
            let ears = Arc::new(FakeEars::default());
            let mut safety = SafetyController::new(true);
            safety
                .set_cliff(CliffCalibration::from_samples(&[FLOOR; CALIBRATION_SAMPLES]).unwrap());
            let state = Arc::new(AppState {
                hardware: Box::new(MockHardware {
                    sensors: Arc::clone(&sensors),
                    counters: Arc::clone(&counters),
                }),
                safety: Mutex::new(safety),
                api_token: TOKEN.to_string(),
                camera: Arc::new(CameraHub::new()),
                autopilot: crate::autopilot::Autopilot::new(
                    std::env::temp_dir().join("picarx-test-models-none"),
                    std::env::temp_dir().join("picarx-test-runs"),
                ),
                health: Health::default(),
                recorder: Recorder::new(std::env::temp_dir().join("picarx-test-clips")),
                gyro: Gyro::default(),
                survey: Survey::with_second(
                    surveys.path().to_path_buf(),
                    Box::new(Arc::clone(&ears)),
                    Duration::from_millis(20),
                ),
            });
            Self {
                surveys,
                ears,
                router: create_router(Arc::clone(&state)),
                state,
                sensors,
                counters,
            }
        }

        fn set_distance(&self, distance: Option<f64>) {
            self.sensors.lock().unwrap().distance = distance;
        }

        fn set_floor(&self, floor: Option<[u16; 3]>) {
            self.sensors.lock().unwrap().floor = floor;
        }

        fn drives(&self) -> usize {
            self.counters.drive.load(Ordering::SeqCst)
        }

        fn stops(&self) -> usize {
            self.counters.stop.load(Ordering::SeqCst)
        }

        /// 反射ループを進めずに要求を送る
        async fn request(
            &self,
            method: &str,
            uri: &str,
            body: Option<&str>,
        ) -> (StatusCode, serde_json::Value) {
            let request = Request::builder()
                .method(method)
                .uri(uri)
                .header("authorization", format!("Bearer {TOKEN}"))
                .header("content-type", "application/json")
                .body(body.map_or_else(Body::empty, |b| Body::from(b.to_string())))
                .unwrap();
            let response = self.router.clone().oneshot(request).await.unwrap();
            let status = response.status();
            let bytes = to_bytes(response.into_body(), 1024 * 1024).await.unwrap();
            let value = serde_json::from_slice(&bytes).unwrap_or(serde_json::Value::Null);
            (status, value)
        }

        /// 走行要求を送る。実機では反射ループが常に動いているので、直前に1周進める。
        async fn send_move_json(&self, body: &str) -> (StatusCode, serde_json::Value) {
            reflex_tick(&self.state);
            self.request("POST", "/api/drive/move", Some(body)).await
        }

        async fn send_move(&self, body: &str) -> StatusCode {
            self.send_move_json(body).await.0
        }

        async fn send(&self, method: &str, uri: &str, body: Option<&str>) -> StatusCode {
            self.request(method, uri, body).await.0
        }

        async fn status(&self) -> serde_json::Value {
            self.request("GET", "/api/status", None).await.1
        }

        async fn last_event(&self) -> serde_json::Value {
            let (_, body) = self.request("GET", "/api/events", None).await;
            body["events"].as_array().unwrap().last().unwrap().clone()
        }
    }

    #[tokio::test]
    async fn test_drive_move_safe() {
        let app = TestApp::new(30.0); // 障害物まで30cm (安全)
        assert_eq!(app.send_move(FORWARD).await, StatusCode::OK);
        assert_eq!(app.drives(), 1);
    }

    #[tokio::test]
    async fn test_drive_move_unsafe_obstacle() {
        let app = TestApp::new(10.0); // 障害物まで10cm (危険)
        let (status, body) = app.send_move_json(FORWARD).await;
        assert_eq!(status, StatusCode::CONFLICT);
        assert_eq!(refusal_reason(&body), Some(SafetyReason::Obstacle));
        assert_eq!(app.drives(), 0);
    }

    #[tokio::test]
    async fn motion_is_refused_before_the_reflex_loop_has_started() {
        let app = TestApp::new(30.0);
        let (status, body) = app.request("POST", "/api/drive/move", Some(FORWARD)).await;
        assert_eq!(status, StatusCode::CONFLICT);
        assert_eq!(refusal_reason(&body), Some(SafetyReason::ReflexStalled));
    }

    #[tokio::test]
    async fn no_echo_drives_at_a_limited_speed_and_is_reported() {
        let app = TestApp::new(FAR_DISTANCE_CM);
        let fast = r#"{"direction":"forward","speed":100,"ttl_ms":500}"#;
        assert_eq!(app.send_move(fast).await, StatusCode::OK);
        assert_eq!(
            app.counters.last_speed.load(Ordering::SeqCst),
            FAR_MAX_SPEED as usize
        );
        let status = app.status().await;
        assert_eq!(status["sensors"]["distance"]["far"], true);
        assert_eq!(status["motion"]["speed"], FAR_MAX_SPEED);

        app.set_distance(Some(40.0));
        assert_eq!(app.send_move(fast).await, StatusCode::OK);
        assert_eq!(app.counters.last_speed.load(Ordering::SeqCst), 100);
        assert_eq!(app.status().await["sensors"]["distance"]["far"], false);
    }

    #[tokio::test]
    async fn unknown_distance_is_not_treated_as_safe() {
        let app = TestApp::new(30.0);
        app.set_distance(None);
        let (status, body) = app.send_move_json(FORWARD).await;
        assert_eq!(status, StatusCode::CONFLICT);
        assert_eq!(refusal_reason(&body), Some(SafetyReason::DistanceUnknown));
        assert_eq!(
            app.send("GET", "/api/sensor/ultrasonic", None).await,
            StatusCode::SERVICE_UNAVAILABLE
        );
    }

    #[tokio::test]
    async fn unknown_floor_is_not_treated_as_safe() {
        let app = TestApp::new(30.0);
        app.set_floor(None);
        assert_eq!(app.send_move(BACKWARD).await, StatusCode::CONFLICT);
        assert_eq!(
            app.send("GET", "/api/sensor/grayscale", None).await,
            StatusCode::SERVICE_UNAVAILABLE
        );
    }

    #[tokio::test]
    async fn reflex_stops_a_running_motor_when_an_obstacle_appears() {
        let app = TestApp::new(30.0);
        assert_eq!(app.send_move(FORWARD).await, StatusCode::OK);

        app.set_distance(Some(10.0));
        reflex_tick(&app.state);

        assert_eq!(app.stops(), 1);
        assert_eq!(app.status().await["mode"], "idle");
        let event = app.last_event().await;
        assert_eq!(event["kind"], "reflex_stop");
        assert_eq!(event["reason"], "obstacle");
        assert!(event["stop_latency_ms"].is_number());
    }

    #[tokio::test]
    async fn reflex_stops_at_a_cliff_and_allows_backing_away() {
        let app = TestApp::new(30.0);
        assert_eq!(app.send_move(FORWARD).await, StatusCode::OK);

        app.set_floor(Some([500, 8, 500]));
        reflex_tick(&app.state);
        assert_eq!(app.stops(), 1);
        assert_eq!(app.last_event().await["reason"], "cliff");

        assert_eq!(app.send_move(FORWARD).await, StatusCode::CONFLICT);
        assert_eq!(app.send_move(BACKWARD).await, StatusCode::OK);
    }

    #[tokio::test]
    async fn reflex_stops_when_the_ttl_expires_without_a_new_command() {
        let app = TestApp::new(30.0);
        assert_eq!(app.send_move(SHORT_TTL).await, StatusCode::OK);

        reflex_tick(&app.state);
        assert_eq!(app.stops(), 0);

        tokio::time::sleep(Duration::from_millis(60)).await;
        reflex_tick(&app.state);
        assert_eq!(app.stops(), 1);
        assert_eq!(app.last_event().await["reason"], "ttl_expired");

        // 停止後は走行中ではないので、繰り返し止めない
        reflex_tick(&app.state);
        assert_eq!(app.stops(), 1);
    }

    #[tokio::test]
    async fn a_new_command_does_not_get_stopped_by_an_older_deadline() {
        let app = TestApp::new(30.0);
        assert_eq!(app.send_move(SHORT_TTL).await, StatusCode::OK);
        assert_eq!(app.send_move(FORWARD).await, StatusCode::OK);

        tokio::time::sleep(Duration::from_millis(60)).await;
        reflex_tick(&app.state);
        assert_eq!(app.stops(), 0);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn the_reflex_thread_stops_the_motor_without_any_client_traffic() {
        let app = TestApp::new(30.0);
        assert_eq!(app.send_move(SHORT_TTL).await, StatusCode::OK);
        spawn_reflex_loop(Arc::clone(&app.state)).unwrap();

        tokio::time::sleep(Duration::from_millis(500)).await;
        assert_eq!(app.stops(), 1);
    }

    #[tokio::test]
    async fn failed_stop_is_retried_until_it_succeeds() {
        let app = TestApp::new(30.0);
        assert_eq!(app.send_move(FORWARD).await, StatusCode::OK);

        app.counters.fail_stop.store(true, Ordering::SeqCst);
        app.set_distance(Some(10.0));
        reflex_tick(&app.state);
        reflex_tick(&app.state);
        assert_eq!(app.stops(), 2);

        app.counters.fail_stop.store(false, Ordering::SeqCst);
        reflex_tick(&app.state);
        assert_eq!(app.stops(), 3);
        reflex_tick(&app.state);
        assert_eq!(app.stops(), 3);
    }

    #[tokio::test]
    async fn status_reports_sensors_mode_and_blocks() {
        let app = TestApp::new(30.0);
        reflex_tick(&app.state);
        let status = app.status().await;
        assert_eq!(status["mode"], "idle");
        assert_eq!(status["sensors"]["distance"]["cm"], 30.0);
        assert_eq!(status["sensors"]["battery"]["percent"], 50);
        assert_eq!(status["sensors"]["floor"]["values"][0], 500);
        assert!(status["blocked"]["forward"].is_null());
        assert_eq!(status["calibration"]["dir_servo_offset"], 6);
        assert_eq!(status["calibration"]["motor_balance"], -10);
        assert_eq!(status["calibration"]["turn_inner_slowdown"], 100);

        app.send_move(FORWARD).await;
        let status = app.status().await;
        assert_eq!(status["mode"], "forward");
        assert!(status["motion"]["ttl_remaining_ms"].as_u64().unwrap() <= 500);

        app.set_distance(None);
        let status = app.status().await;
        assert!(status["sensors"]["distance"]["cm"].is_null());
        assert_eq!(status["blocked"]["forward"], "distance_unknown");
        assert!(status["blocked"]["backward"].is_null());
    }

    #[tokio::test]
    async fn events_can_be_read_incrementally() {
        let app = TestApp::new(30.0);
        app.send("POST", "/api/drive/emergency_stop", None).await;
        let (_, first) = app.request("GET", "/api/events", None).await;
        let latest = first["latest_event_id"].as_u64().unwrap();
        assert_eq!(
            first["events"].as_array().unwrap().last().unwrap()["kind"],
            "emergency_stop"
        );

        let uri = format!("/api/events?after={latest}");
        let (_, empty) = app.request("GET", &uri, None).await;
        assert!(empty["events"].as_array().unwrap().is_empty());

        app.send("POST", "/api/drive/emergency_stop/reset", None)
            .await;
        let (_, next) = app.request("GET", &uri, None).await;
        assert_eq!(next["events"][0]["kind"], "emergency_stop_reset");
    }

    #[tokio::test]
    async fn calibration_is_refused_while_moving() {
        let app = TestApp::new(30.0);
        app.send_move(FORWARD).await;
        assert_eq!(
            app.send("POST", "/api/safety/calibrate", None).await,
            StatusCode::CONFLICT
        );
    }

    #[tokio::test]
    async fn calibration_reads_the_floor_and_rejects_a_lifted_car() {
        let app = TestApp::new(30.0);
        let (status, body) = app.request("POST", "/api/safety/calibrate", None).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(body["baseline"][0], 500);

        app.set_floor(Some([8, 13, 11]));
        assert_eq!(
            app.send("POST", "/api/safety/calibrate", None).await,
            StatusCode::UNPROCESSABLE_ENTITY
        );
        // 失敗しても以前の校正値は残る
        assert!(app.status().await["cliff"]["calibration"].is_object());
    }

    const PAN_LEFT: &str = r#"{"angle":-60,"hold_ms":700}"#;
    const PAN_FRONT: &str = r#"{"angle":0}"#;

    impl TestApp {
        async fn pan(&self, body: &str) -> StatusCode {
            self.send("POST", "/api/camera/pan", Some(body)).await
        }

        fn pans(&self) -> Vec<i32> {
            self.counters.pans.lock().unwrap().clone()
        }
    }

    #[tokio::test]
    async fn a_turned_camera_blocks_driving_until_it_faces_the_front() {
        let app = TestApp::new(30.0);
        let (status, body) = app.request("POST", "/api/camera/pan", Some(PAN_LEFT)).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(body["angle"], -60);
        assert_eq!(body["settle_ms"], PAN_SETTLE.as_millis() as u64);
        assert_eq!(app.status().await["camera"]["pan_angle"], -60);

        for command in [FORWARD, BACKWARD] {
            let (status, body) = app.send_move_json(command).await;
            assert_eq!(status, StatusCode::CONFLICT);
            assert_eq!(refusal_reason(&body), Some(SafetyReason::CameraTurned));
        }
        assert_eq!(app.drives(), 0);
        // 車輪は、カメラを振っている間に一度も動かない
        assert_eq!(app.pan(PAN_FRONT).await, StatusCode::OK);
        tokio::time::sleep(PAN_SETTLE).await;
        assert_eq!(app.send_move(FORWARD).await, StatusCode::OK);
        assert_eq!(app.pans(), [-60, 0]);
    }

    #[tokio::test]
    async fn the_camera_returns_to_the_front_when_the_client_goes_silent() {
        let app = TestApp::new(30.0);
        assert_eq!(app.pan(PAN_LEFT).await, StatusCode::OK);
        reflex_tick(&app.state);
        assert_eq!(app.pans(), [-60]);

        tokio::time::sleep(Duration::from_millis(710)).await;
        app.counters.fail_pan.store(true, Ordering::SeqCst);
        reflex_tick(&app.state);
        assert_eq!(app.status().await["camera"]["pan_angle"], -60);
        // 失敗しても、次の周で戻す
        app.counters.fail_pan.store(false, Ordering::SeqCst);
        reflex_tick(&app.state);
        reflex_tick(&app.state);
        assert_eq!(app.pans(), [-60, 0]);
        assert_eq!(app.status().await["camera"]["pan_angle"], 0);
    }

    #[tokio::test]
    async fn the_camera_is_not_turned_while_driving_or_emergency_stopped() {
        let app = TestApp::new(30.0);
        assert_eq!(app.send_move(FORWARD).await, StatusCode::OK);
        assert_eq!(app.pan(PAN_LEFT).await, StatusCode::CONFLICT);
        app.send("POST", "/api/drive/emergency_stop", None).await;
        assert_eq!(app.pan(PAN_LEFT).await, StatusCode::CONFLICT);
        assert_eq!(app.pans(), [] as [i32; 0]);
        assert_eq!(app.pan(PAN_FRONT).await, StatusCode::OK);
    }

    #[tokio::test]
    async fn invalid_pan_values_and_failures_are_reported() {
        let app = TestApp::new(30.0);
        for body in [
            r#"{"angle":61}"#,
            r#"{"angle":-61}"#,
            r#"{"angle":30,"hold_ms":100}"#,
            r#"{"angle":30,"hold_ms":10001}"#,
        ] {
            assert_eq!(app.pan(body).await, StatusCode::BAD_REQUEST, "{body}");
        }
        app.counters.fail_pan.store(true, Ordering::SeqCst);
        assert_eq!(app.pan(PAN_LEFT).await, StatusCode::INTERNAL_SERVER_ERROR);
        assert_eq!(app.pans(), [] as [i32; 0]);
        // 向きが変わっていないので、走行はできる
        assert_eq!(app.send_move(FORWARD).await, StatusCode::OK);
    }

    #[tokio::test]
    async fn starting_to_drive_by_itself_first_turns_the_camera_to_the_front() {
        let app = TestApp::new(30.0);
        app.pan(PAN_LEFT).await;
        let state = Arc::clone(&app.state);
        tokio::task::spawn_blocking(move || state.face_front())
            .await
            .unwrap()
            .unwrap();
        assert_eq!(app.pans(), [-60, 0]);
        assert_eq!(app.send_move(FORWARD).await, StatusCode::OK);
    }

    #[tokio::test]
    async fn snapshot_returns_the_latest_frame() {
        let app = TestApp::new(30.0);
        app.state.camera.publish(vec![0xFF, 0xD8, 0xFF, 0xD9]);
        let (status, body) = app.request("GET", "/api/camera/snapshot", None).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(body["image_base64"], "/9j/2Q==");
        assert_eq!(body["seq"], 1);
    }

    #[tokio::test]
    async fn stream_sends_frames_as_multipart_parts() {
        let app = TestApp::new(30.0);
        let request = Request::builder()
            .uri("/api/camera/stream")
            .header("authorization", format!("Bearer {TOKEN}"))
            .body(Body::empty())
            .unwrap();
        let response = app.router.clone().oneshot(request).await.unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(
            response.headers()["content-type"],
            "multipart/x-mixed-replace; boundary=frame"
        );

        app.state.camera.publish(vec![0xFF, 0xD8, 0xFF, 0xD9]);
        let mut body = response.into_body().into_data_stream();
        let chunk = tokio::time::timeout(
            Duration::from_secs(1),
            futures_util::StreamExt::next(&mut body),
        )
        .await
        .unwrap()
        .unwrap()
        .unwrap();
        let text = String::from_utf8_lossy(&chunk);
        assert!(text.starts_with("--frame\r\nContent-Type: image/jpeg\r\n"));
        assert!(text.contains("Content-Length: 4\r\n"));
        assert!(chunk.ends_with(&[0xFF, 0xD8, 0xFF, 0xD9, b'\r', b'\n']));
    }

    #[tokio::test]
    async fn stream_requires_the_token() {
        let app = TestApp::new(30.0);
        let request = Request::builder()
            .uri("/api/camera/stream")
            .body(Body::empty())
            .unwrap();
        let response = app.router.clone().oneshot(request).await.unwrap();
        assert_eq!(response.status(), StatusCode::UNAUTHORIZED);
    }

    #[tokio::test]
    async fn test_sensor_ultrasonic() {
        let app = TestApp::new(25.5);
        let (status, body) = app.request("GET", "/api/sensor/ultrasonic", None).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(body["distance_cm"], 25.5);
    }

    #[tokio::test]
    async fn test_audio_speak() {
        let app = TestApp::new(50.0);
        assert_eq!(
            app.send("POST", "/api/audio/speak", Some(r#"{"text":"こんにちは"}"#))
                .await,
            StatusCode::OK
        );
    }

    #[tokio::test]
    async fn speech_can_be_stopped_and_is_reported_in_status() {
        let app = TestApp::new(50.0);
        assert_eq!(app.status().await["audio"]["speaking"], false);

        app.send("POST", "/api/audio/speak", Some(r#"{"text":"こんにちは"}"#))
            .await;
        assert_eq!(app.status().await["audio"]["speaking"], true);

        assert_eq!(
            app.send("POST", "/api/audio/stop", None).await,
            StatusCode::OK
        );
        assert_eq!(app.status().await["audio"]["speaking"], false);
    }

    #[tokio::test]
    async fn emergency_stop_blocks_motion_until_reset() {
        let app = TestApp::new(30.0);

        assert_eq!(
            app.send("POST", "/api/drive/emergency_stop", None).await,
            StatusCode::OK
        );
        assert_eq!(app.stops(), 1);

        assert_eq!(app.send_move(FORWARD).await, StatusCode::CONFLICT);
        assert_eq!(app.send_move(BACKWARD).await, StatusCode::CONFLICT);
        // 拒否された要求の後も保持され続ける
        assert_eq!(app.send_move(FORWARD).await, StatusCode::CONFLICT);
        assert_eq!(app.drives(), 0);
        assert_eq!(app.status().await["mode"], "emergency_stop");

        assert_eq!(
            app.send("POST", "/api/drive/emergency_stop/reset", None)
                .await,
            StatusCode::OK
        );
        assert_eq!(app.send_move(FORWARD).await, StatusCode::OK);
        assert_eq!(app.drives(), 1);
    }

    #[tokio::test]
    async fn plain_stop_does_not_block_following_moves() {
        let app = TestApp::new(30.0);
        assert_eq!(
            app.send("POST", "/api/drive/stop", None).await,
            StatusCode::OK
        );
        assert_eq!(app.stops(), 1);
        assert_eq!(app.send_move(FORWARD).await, StatusCode::OK);
    }

    #[tokio::test]
    async fn stop_direction_is_allowed_during_emergency_stop() {
        let app = TestApp::new(30.0);
        app.send("POST", "/api/drive/emergency_stop", None).await;
        assert_eq!(
            app.send_move(r#"{"direction":"stop"}"#).await,
            StatusCode::OK
        );
    }

    #[tokio::test]
    async fn invalid_move_values_are_rejected() {
        let app = TestApp::new(30.0);
        for body in [
            r#"{"direction":"forward","speed":30,"ttl_ms":0}"#,
            r#"{"direction":"forward","speed":30,"ttl_ms":49}"#,
            r#"{"direction":"forward","speed":30,"ttl_ms":1001}"#,
            r#"{"direction":"backward","speed":101,"ttl_ms":500}"#,
            r#"{"direction":"backward","speed":-1,"ttl_ms":500}"#,
        ] {
            assert_eq!(app.send_move(body).await, StatusCode::BAD_REQUEST, "{body}");
        }
        assert_eq!(app.drives(), 0);
    }

    #[tokio::test]
    async fn boundary_move_values_are_accepted() {
        let app = TestApp::new(30.0);
        for body in [
            r#"{"direction":"forward","speed":100,"ttl_ms":50}"#,
            r#"{"direction":"forward","speed":0,"ttl_ms":1000}"#,
        ] {
            assert_eq!(app.send_move(body).await, StatusCode::OK, "{body}");
        }
    }

    #[tokio::test]
    async fn requests_without_valid_token_are_rejected() {
        let app = TestApp::new(30.0);
        for auth in [
            None,
            Some("Bearer wrong-token"),
            Some(TOKEN),
            Some("Bearer "),
        ] {
            let mut builder = Request::builder()
                .method("POST")
                .uri("/api/drive/move")
                .header("content-type", "application/json");
            if let Some(value) = auth {
                builder = builder.header("authorization", value);
            }
            let request = builder.body(Body::from(FORWARD)).unwrap();
            let response = app.router.clone().oneshot(request).await.unwrap();
            assert_eq!(response.status(), StatusCode::UNAUTHORIZED, "{auth:?}");
        }
        assert_eq!(app.drives(), 0);
    }

    #[test]
    fn token_comparison_rejects_empty_expected_token() {
        assert!(!crate::api::handlers::token_matches("", ""));
        assert!(crate::api::handlers::token_matches("abc", "abc"));
        assert!(!crate::api::handlers::token_matches("abc", "abd"));
    }

    #[tokio::test]
    async fn autopilot_endpoints_report_status_and_refuse_to_start_without_a_model() {
        let app = TestApp::new(150.0);
        let (status, body) = app.request("GET", "/api/autopilot/status", None).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(body["running"], false);

        let (status, body) = app.request("POST", "/api/autopilot/start", None).await;
        assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);
        assert!(body["message"].as_str().unwrap().contains("モデル"));

        let (status, _) = app
            .request("POST", "/api/autopilot/start", Some(r#"{"speed": 20}"#))
            .await;
        assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);
        let (status, _) = app
            .request("POST", "/api/autopilot/start", Some("not json"))
            .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);

        let (status, _) = app
            .request(
                "POST",
                "/api/autopilot/intent",
                Some(r#"{"intent": "left"}"#),
            )
            .await;
        assert_eq!(status, StatusCode::OK);
        let (_, body) = app.request("GET", "/api/autopilot/status", None).await;
        assert_eq!(body["upper_intent"], "left");

        let (status, body) = app.request("POST", "/api/autopilot/stop", None).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(body["running"], false);

        let (status, body) = app.request("GET", "/api/autopilot/model", None).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(body["verified"], false);
        assert!(body["current"].is_null());
    }

    #[tokio::test]
    async fn manual_drive_still_works_while_the_autopilot_is_idle() {
        let app = TestApp::new(150.0);
        assert_eq!(app.send_move(FORWARD).await, StatusCode::OK);
        assert_eq!(app.drives(), 1);
    }

    #[tokio::test]
    async fn health_faults_refuse_driving_and_show_up_in_the_report() {
        use crate::health::{guard::HealthGuard, notice::Notices, sample::HealthSample, tick};
        let app = TestApp::new(150.0);
        let (mut guard, mut notices) = (HealthGuard::default(), Notices::default());
        let hot = HealthSample {
            cpu_temp_c: Some(84.0),
            ..Default::default()
        };
        let t0 = Instant::now();
        let mut notice = None;
        for s in [0, 5] {
            let now = t0 + Duration::from_secs(s);
            notice = tick(&app.state, &mut guard, &mut notices, hot, now, true);
        }
        assert!(notice.unwrap().contains("冷めるまで"));
        let (status, body) = app.send_move_json(FORWARD).await;
        assert_eq!(status, StatusCode::CONFLICT);
        assert_eq!(refusal_reason(&body), Some(SafetyReason::Overheated));
        let (_, report) = app.request("GET", "/api/health", None).await;
        assert_eq!(report["fault"], "overheated");
        assert_eq!(report["sample"]["cpu_temp_c"], 84.0);
        assert_eq!(report["warnings"][0], "hot");
        assert!(report["pc_silent_ms"].as_u64().is_some());

        // 止めない設定なら、知らせるだけにする
        let now = t0 + Duration::from_secs(10);
        tick(&app.state, &mut guard, &mut notices, hot, now, false);
        assert_eq!(app.send_move(FORWARD).await, StatusCode::OK);
    }

    /// 止まっている時の値を測り終えたジャイロ。`t` は最後に読んだ時刻
    fn rested_gyro(app: &TestApp, hold: bool, t: &mut Instant) -> GyroLoop {
        let mut gyro = GyroLoop::new(hold);
        read_gyro(app, &mut gyro, t, 2.0, 300);
        assert!(app.state.gyro.status().ready);
        gyro
    }

    fn read_gyro(app: &TestApp, gyro: &mut GyroLoop, t: &mut Instant, rate: f64, times: u32) {
        for _ in 0..times {
            *t += Duration::from_millis(10);
            gyro.tick(&app.state, Ok(rate), *t);
        }
    }

    #[tokio::test]
    async fn the_gyro_holds_a_straight_line_without_changing_the_requested_steering() {
        let app = TestApp::new(150.0);
        let mut t = Instant::now();
        let mut gyro = rested_gyro(&app, true, &mut t);
        assert!(app.counters.steers.lock().unwrap().is_empty());

        assert_eq!(app.send_move(FORWARD).await, StatusCode::OK);
        read_gyro(&app, &mut gyro, &mut t, 2.0 - 14.0, 60); // 左へ寄っている
        let (_, body) = app.request("GET", "/api/status", None).await;
        let trim = body["gyro"]["trim_deg"].as_i64().unwrap();
        assert!(trim > 0, "{body}");
        assert_eq!(body["gyro"]["turn_rate_dps"], -14.0);
        assert_eq!(body["steer_angle"], 0);
        let last = || i64::from(*app.counters.steers.lock().unwrap().last().unwrap());
        assert_eq!(last(), trim);

        // 舵 0 をもう一度頼まれても、足した分は消えない。曲がる指令には足さない
        app.state.command_steer(0).unwrap();
        assert_eq!(last(), trim);
        app.state.command_steer(20).unwrap();
        read_gyro(&app, &mut gyro, &mut t, 2.0, 10);
        assert_eq!(last(), 20);
        app.state.command_steer(0).unwrap();
        assert_eq!(last(), 0);
    }

    #[tokio::test]
    async fn the_gyro_lets_go_when_it_stops_answering_or_the_car_stops() {
        let app = TestApp::new(150.0);
        let mut t = Instant::now();
        let mut gyro = rested_gyro(&app, true, &mut t);
        assert_eq!(app.send_move(FORWARD).await, StatusCode::OK);
        read_gyro(&app, &mut gyro, &mut t, -12.0, 60);
        assert_ne!(app.state.gyro.status().trim_deg, 0);

        gyro.tick(&app.state, Err("i2c".into()), t + Duration::from_millis(20));
        assert_ne!(app.state.gyro.status().trim_deg, 0); // 1回だけなら続ける
        t += Duration::from_millis(200);
        gyro.tick(&app.state, Err("i2c".into()), t);
        assert_eq!(app.state.gyro.status(), GyroStatus::default());
        assert_eq!(app.counters.steers.lock().unwrap().last(), Some(&0));

        read_gyro(&app, &mut gyro, &mut t, -12.0, 60);
        assert_ne!(app.state.gyro.status().trim_deg, 0);
        app.state.stop_motors().unwrap();
        read_gyro(&app, &mut gyro, &mut t, 2.0, 1);
        assert_eq!(app.counters.steers.lock().unwrap().last(), Some(&0));
    }

    #[tokio::test]
    async fn the_gyro_only_reports_unless_it_is_asked_to_hold() {
        let app = TestApp::new(150.0);
        let mut t = Instant::now();
        let mut gyro = rested_gyro(&app, false, &mut t);
        assert_eq!(app.send_move(FORWARD).await, StatusCode::OK);
        read_gyro(&app, &mut gyro, &mut t, -12.0, 60);
        assert!(app.counters.steers.lock().unwrap().is_empty());
        assert_eq!(app.state.gyro.status().turn_rate_dps, Some(-14.0));
    }

    // ---------------------------------------------------------------- 離れた部屋を測る

    /// 5ミリ秒ごとに違う画像を出し続ける。捨てると止まる
    struct FakeCamera(Arc<AtomicBool>);

    impl FakeCamera {
        fn start(app: &TestApp) -> Self {
            Self::showing(app, |n| format!("jpeg {n}").into_bytes())
        }

        fn showing(app: &TestApp, jpeg: impl Fn(u32) -> Vec<u8> + Send + 'static) -> Self {
            let on = Arc::new(AtomicBool::new(true));
            let (camera, running) = (Arc::clone(&app.state.camera), Arc::clone(&on));
            std::thread::spawn(move || {
                let mut n = 0;
                while running.load(Ordering::SeqCst) {
                    n += 1;
                    camera.publish(jpeg(n));
                    std::thread::sleep(Duration::from_millis(5));
                }
            });
            Self(on)
        }
    }

    impl Drop for FakeCamera {
        fn drop(&mut self) {
            self.0.store(false, Ordering::SeqCst);
        }
    }

    impl TestApp {
        async fn start_survey(&self, places: &str, spots: u32) -> (StatusCode, serde_json::Value) {
            let body = format!(
                r#"{{"places":{places},"spots":{spots},"start_by":"timer","first_wait_sec":5,"next_wait_sec":5}}"#
            );
            self.request("POST", "/api/survey/start", Some(&body)).await
        }

        /// 人の合図で写す測り方
        async fn start_survey_by_voice(&self, spots: u32) -> (StatusCode, serde_json::Value) {
            let body = format!(r#"{{"places":{ONE_ROOM},"spots":{spots}}}"#);
            self.request("POST", "/api/survey/start", Some(&body)).await
        }

        async fn survey_until(
            &self,
            done: impl Fn(&serde_json::Value) -> bool,
        ) -> serde_json::Value {
            let deadline = Instant::now() + Duration::from_secs(20);
            loop {
                let status = self.request("GET", "/api/survey", None).await.1;
                if done(&status) {
                    return status;
                }
                assert!(Instant::now() < deadline, "{status}");
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        }

        async fn bytes(&self, uri: &str) -> (StatusCode, Vec<u8>) {
            let request = Request::builder()
                .uri(uri)
                .header("authorization", format!("Bearer {TOKEN}"))
                .body(Body::empty())
                .unwrap();
            let response = self.router.clone().oneshot(request).await.unwrap();
            let status = response.status();
            let bytes = to_bytes(response.into_body(), 1024 * 1024).await.unwrap();
            (status, bytes.to_vec())
        }
    }

    fn sha256(bytes: &[u8]) -> String {
        use sha2::Digest;
        sha2::Sha256::digest(bytes)
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect()
    }

    fn idle(status: &serde_json::Value) -> bool {
        status["active"].is_null()
    }

    const TWO_ROOMS: &str = r#"[{"id":"p001","name":"部屋1"},{"name":"部屋2"}]"#;
    const ONE_ROOM: &str = r#"[{"id":"p001","name":"部屋1"}]"#;

    #[tokio::test]
    async fn rooms_are_surveyed_without_the_pc_and_kept_until_the_pc_has_the_same_files() {
        let app = TestApp::new(30.0);
        let _camera = FakeCamera::start(&app);
        let cliff = app.state.safety().cliff();
        let (status, body) = app.start_survey(TWO_ROOMS, 1).await;
        assert_eq!(status, StatusCode::OK, "{body}");
        assert_eq!(body["active"]["place_name"], "部屋1");
        // 2つ目は受け付けない
        assert_eq!(app.start_survey(ONE_ROOM, 1).await.0, StatusCode::CONFLICT);

        let done = app.survey_until(idle).await;
        assert_eq!(done["last_error"], serde_json::Value::Null);
        let stored = done["stored"].as_array().unwrap();
        let names: Vec<_> = stored.iter().map(|s| s["place_name"].clone()).collect();
        assert_eq!(names, ["部屋1", "部屋2"]);
        assert!(
            stored
                .iter()
                .all(|s| s["finished"] == true && s["spots"] == 1 && s["images"] == 3)
        );
        // 車輪は動かさず、部屋ごとに左、正面、右を写して正面へ戻す。段差の閾値も変えない
        assert_eq!(app.drives(), 0);
        let pans = app.counters.pans.lock().unwrap().clone();
        assert_eq!(pans, [-50, 0, 50, 0, -50, 0, 50, 0]);
        assert_eq!(app.state.safety().cliff(), cliff);

        let id = stored[0]["id"].as_str().unwrap();
        let (_, manifest) = app.bytes(&format!("/api/survey/{id}")).await;
        let record: serde_json::Value = serde_json::from_slice(&manifest).unwrap();
        assert_eq!(record["place"]["id"], "p001");
        assert_eq!(record["spots"][0]["floor"], serde_json::json!(FLOOR));
        let images = record["spots"][0]["images"].as_array().unwrap();
        let mut seen = Vec::new();
        for image in images {
            let file = image["file"].as_str().unwrap();
            let (status, jpeg) = app.bytes(&format!("/api/survey/{id}/{file}")).await;
            assert_eq!(status, StatusCode::OK);
            assert_eq!(image["sha256"], sha256(&jpeg));
            assert!(!seen.contains(&jpeg), "同じ画像を2回使わない");
            seen.push(jpeg);
        }

        // 記録にない物は渡さず、PC の見た中身と違えば消さない
        for wrong in [
            format!("/api/survey/{id}/survey.json"),
            format!("/api/survey/{id}/..%2F..%2Fsecret"),
            "/api/survey/..".to_string(),
            "/api/survey/.".to_string(),
        ] {
            assert_eq!(app.bytes(&wrong).await.0, StatusCode::NOT_FOUND, "{wrong}");
        }
        let remove = |sha: String| format!("/api/survey/{id}?sha256={sha}");
        let wrong = app.send("DELETE", &remove(sha256(b"other")), None).await;
        assert_eq!(wrong, StatusCode::CONFLICT);
        assert!(app.surveys.path().join(id).is_dir());
        let right = app.send("DELETE", &remove(sha256(&manifest)), None).await;
        assert_eq!(right, StatusCode::OK);
        assert!(!app.surveys.path().join(id).exists());
        let left = app.survey_until(idle).await;
        assert_eq!(left["stored"].as_array().unwrap().len(), 1);
    }

    #[tokio::test]
    async fn every_spot_waits_for_a_person_to_say_go() {
        let app = TestApp::new(30.0);
        let _camera = FakeCamera::start(&app);
        assert_eq!(app.start_survey_by_voice(2).await.0, StatusCode::OK);
        let waits = |s: &serde_json::Value| s["active"]["phase"] == "signal";
        app.survey_until(waits).await;
        // 関係のない話と、はっきりしない声では始めない。はっきりしなければ、聞き直す
        app.ears.hear(Ok(Heard::Other));
        app.ears.hear(Ok(Heard::Unclear));
        let deadline = Instant::now() + Duration::from_secs(20);
        while app.ears.opened.load(Ordering::SeqCst) < 2 {
            assert!(Instant::now() < deadline);
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        assert!(app.counters.pans.lock().unwrap().is_empty());

        app.ears.hear(Ok(Heard::Start));
        let second = |s: &serde_json::Value| s["active"]["spots_done"] == 1 && waits(s);
        app.survey_until(second).await;
        assert_eq!(app.counters.pans.lock().unwrap().len(), 4);
        app.ears.hear(Ok(Heard::Start));
        let done = app.survey_until(idle).await;
        assert_eq!(done["last_error"], serde_json::Value::Null);
        assert_eq!(done["stored"][0]["images"], 6);
    }

    #[tokio::test]
    async fn a_dark_room_waits_for_a_person_to_turn_on_the_light() {
        let app = TestApp::new(30.0);
        let dark = include_bytes!("../../tests/fixtures/dark.jpg").to_vec();
        let _camera = FakeCamera::showing(&app, move |_| dark.clone());
        app.ears.hear(Ok(Heard::Start));
        assert_eq!(app.start_survey_by_voice(1).await.0, StatusCode::OK);
        app.survey_until(|s| s["active"]["phase"] == "dark").await;
        assert_eq!(app.counters.pans.lock().unwrap().len(), 4);
        app.ears.hear(Ok(Heard::Start));
        app.ears.hear(Ok(Heard::Start));
        let done = app.survey_until(idle).await;
        assert_eq!(done["stored"][0]["images"], 3);
        assert_eq!(app.counters.pans.lock().unwrap().len(), 4 * 3);
    }

    #[tokio::test]
    async fn a_survey_by_voice_needs_a_working_microphone() {
        let app = TestApp::new(30.0);
        let _camera = FakeCamera::start(&app);
        app.ears.missing.store(true, Ordering::SeqCst);
        let (status, body) = app.start_survey_by_voice(1).await;
        assert_eq!(status, StatusCode::CONFLICT);
        assert_eq!(body["message"], "マイクが見つかりません");
        assert!(!app.state.survey.is_running());

        // 途中で抜けた時は、写した分を残して終わる
        app.ears.missing.store(false, Ordering::SeqCst);
        app.ears.hear(Ok(Heard::Start));
        app.ears.hear(Err("マイクの音が届きません"));
        assert_eq!(app.start_survey_by_voice(2).await.0, StatusCode::OK);
        let done = app.survey_until(idle).await;
        assert_eq!(done["last_error"], "マイクの音が届きません");
        assert_eq!(done["stored"][0]["spots"], 1);
        assert_eq!(done["stored"][0]["finished"], false);
    }

    #[tokio::test]
    async fn a_command_that_says_goodbye_is_not_a_lost_pc() {
        let app = TestApp::new(30.0);
        app.request("GET", "/api/status", None).await;
        let later = Instant::now() + Duration::from_secs(120);
        assert!(app.state.health.report(later).pc_silent_ms.unwrap() > 60_000);
        let goodbye = app.send("POST", "/api/health/goodbye", None).await;
        assert_eq!(goodbye, StatusCode::OK);
        assert_eq!(app.state.health.report(later).pc_silent_ms, Some(0));
    }

    #[tokio::test]
    async fn a_stopped_survey_keeps_the_spots_it_finished() {
        let app = TestApp::new(30.0);
        let _camera = FakeCamera::start(&app);
        assert_eq!(app.start_survey(ONE_ROOM, 20).await.0, StatusCode::OK);
        let active = app.survey_until(|s| s["active"]["spots_done"] == 1).await;
        // 書いている途中の記録は、一覧に出さず、消させない
        assert_eq!(active["stored"], serde_json::json!([]));
        let id = active["active"]["id"].as_str().unwrap().to_string();
        let (_, manifest) = app.bytes(&format!("/api/survey/{id}")).await;
        let uri = format!("/api/survey/{id}?sha256={}", sha256(&manifest));
        assert_eq!(app.send("DELETE", &uri, None).await, StatusCode::CONFLICT);

        let (_, stopped) = app.request("POST", "/api/survey/stop", None).await;
        assert!(idle(&stopped));
        assert_eq!(stopped["stored"][0]["finished"], false);
        assert!(stopped["stored"][0]["spots"].as_u64().unwrap() >= 1);
        assert_eq!(app.state.safety().pan().angle, 0);
    }

    #[tokio::test]
    async fn a_floor_too_dark_to_measure_is_pictured_without_floor_values() {
        let app = TestApp::new(30.0);
        let _camera = FakeCamera::start(&app);
        app.set_floor(Some([5, 5, 5]));
        assert_eq!(app.start_survey(ONE_ROOM, 1).await.0, StatusCode::OK);
        app.survey_until(|s| s["active"]["phase"] == "floor").await;
        let done = app.survey_until(idle).await;
        let id = done["stored"][0]["id"].as_str().unwrap();
        let (_, record) = app.request("GET", &format!("/api/survey/{id}"), None).await;
        assert_eq!(record["spots"][0]["floor"], serde_json::Value::Null);
        assert!(record["spots"][0]["floor_error"].is_string());
        assert_eq!(record["spots"][0]["images"].as_array().unwrap().len(), 3);
    }

    #[tokio::test]
    async fn a_dark_room_asks_for_light_twice_and_then_keeps_dark_pictures() {
        let app = TestApp::new(30.0);
        let dark = include_bytes!("../../tests/fixtures/dark.jpg").to_vec();
        let _camera = FakeCamera::showing(&app, move |_| dark.clone());
        assert_eq!(app.start_survey(ONE_ROOM, 2).await.0, StatusCode::OK);
        app.survey_until(|s| s["active"]["phase"] == "dark").await;
        let done = app.survey_until(idle).await;
        assert_eq!(done["stored"][0]["images"], 6);
        // 1か所目は3回写し、2か所目では頼まない
        assert_eq!(app.counters.pans.lock().unwrap().len(), 4 * 4);
        let id = done["stored"][0]["id"].as_str().unwrap();
        let (_, record) = app.request("GET", &format!("/api/survey/{id}"), None).await;
        assert!(
            record["spots"]
                .as_array()
                .unwrap()
                .iter()
                .all(|s| s["dark"] == true)
        );
        assert!(
            record["spots"][0]["images"][0]["brightness"]
                .as_f64()
                .unwrap()
                < 40.0
        );
    }

    #[tokio::test]
    async fn a_bright_room_is_pictured_once() {
        let app = TestApp::new(30.0);
        let bright = include_bytes!("../../tests/fixtures/bright.jpg").to_vec();
        let _camera = FakeCamera::showing(&app, move |_| bright.clone());
        assert_eq!(app.start_survey(ONE_ROOM, 1).await.0, StatusCode::OK);
        let done = app.survey_until(idle).await;
        assert_eq!(app.counters.pans.lock().unwrap().len(), 4);
        let id = done["stored"][0]["id"].as_str().unwrap();
        let (_, record) = app.request("GET", &format!("/api/survey/{id}"), None).await;
        assert_eq!(record["spots"][0]["dark"], false);
    }

    #[tokio::test]
    async fn a_survey_ends_with_a_reason_when_the_camera_is_silent() {
        let app = TestApp::new(30.0);
        assert_eq!(app.start_survey(ONE_ROOM, 2).await.0, StatusCode::OK);
        let done = app.survey_until(idle).await;
        assert_eq!(done["last_error"], "カメラの画像が届きません");
        assert_eq!(done["stored"], serde_json::json!([]));
        assert_eq!(app.state.safety().pan().angle, 0);
    }

    #[tokio::test]
    async fn a_survey_is_refused_when_it_cannot_run() {
        let app = TestApp::new(30.0);
        for (places, spots) in [("[]", 1), (ONE_ROOM, 0), (r#"[{"name":" "}]"#, 1)] {
            let (status, _) = app.start_survey(places, spots).await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "{places} {spots}");
        }
        assert_eq!(app.send_move(FORWARD).await, StatusCode::OK);
        assert_eq!(app.start_survey(ONE_ROOM, 1).await.0, StatusCode::CONFLICT);
        app.send("POST", "/api/drive/emergency_stop", None).await;
        assert_eq!(app.start_survey(ONE_ROOM, 1).await.0, StatusCode::CONFLICT);
        assert!(!app.state.survey.is_running());
    }
}
