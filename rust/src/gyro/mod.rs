//! ジャイロ（I2C の IMU、ROADMAP の M6）。付いていなければ何もしない
//!
//! 起動時に I2C の 0x68 を調べ、見つかれば 100Hz で読む。止まっている間に、止まっている時の
//! 値（ずれ）を測り、`/api/status` の `gyro` に出す。`PICARX_HEADING_HOLD=1` なら、舵 0 の前進の間、
//! 走り始めの向きを保つよう舵を足す（自律走行の間は足さない）。足した分は `gyro.trim_deg` に出し、
//! 頼まれた舵（`steer_angle`）には混ぜない。

pub mod heading;
pub mod mpu6050;

use crate::api::handlers::AppState;
use crate::api::models::DriveDirection;
use crate::safety::SafetyController;
use heading::{HeadingKeeper, Motion};
use mpu6050::{ADDRESS, Mpu6050, Registers};
use rppal::i2c::I2c;
use serde::Serialize;
use std::sync::{Arc, Mutex, MutexGuard};
use std::thread;
use std::time::{Duration, Instant};

/// 舵 0 の前進の間、向きを保つようにする環境変数
const HEADING_HOLD_ENV: &str = "PICARX_HEADING_HOLD";
const READ_PERIOD: Duration = Duration::from_millis(10);
/// 設定を書いてから、値が落ち着くまで
const POWER_UP: Duration = Duration::from_millis(100);
/// これより読めない時間が続いたら、向きは分からないとみなす
const MAX_GAP: Duration = Duration::from_millis(100);

#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize)]
pub struct GyroStatus {
    /// 見つかって、値が読めている
    pub present: bool,
    /// 止まっている時の値を測り終えた
    pub ready: bool,
    /// 向きの変わる速さ（°/s、右が正）
    pub turn_rate_dps: Option<f64>,
    /// まっすぐ走るために足している舵（°、右が正）
    pub trim_deg: i32,
}

#[derive(Debug, Default)]
pub struct Gyro(Mutex<GyroStatus>);

impl Gyro {
    fn lock(&self) -> MutexGuard<'_, GyroStatus> {
        self.0
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    pub fn status(&self) -> GyroStatus {
        *self.lock()
    }
}

/// 値を1つ受け取り、必要なら舵を足す
pub struct GyroLoop {
    keeper: HeadingKeeper,
    hold: bool,
    read_at: Option<Instant>,
}

impl GyroLoop {
    pub fn new(hold: bool) -> Self {
        Self {
            keeper: HeadingKeeper::default(),
            hold,
            read_at: None,
        }
    }

    pub fn tick(&mut self, state: &AppState, reading: Result<f64, String>, now: Instant) {
        let gap = self.read_at.map(|at| now.saturating_duration_since(at));
        let gap = gap.filter(|gap| *gap <= MAX_GAP);
        // 頼まれた舵と入れ替わらないよう、走行の指令と同じロックの中で決めて送る
        let safety = state.safety();
        let Ok(raw) = reading else {
            if gap.is_none() {
                // 向きが分からないまま、足した舵を残さない
                self.steer(state, &safety, 0);
                *state.gyro.lock() = GyroStatus::default();
            }
            return;
        };
        self.read_at = Some(now);
        let trim = match gap {
            Some(gap) => self
                .keeper
                .update(raw, motion_of(state, &safety), gap.as_secs_f64()),
            // 読めない間に向きがどれだけ変わったか分からないので、保ち直す
            None => self.keeper.update(raw, Motion::Other, 0.0),
        };
        self.steer(state, &safety, if self.hold { trim } else { 0 });
        let mut status = state.gyro.lock();
        status.present = true;
        status.ready = self.keeper.is_ready();
        status.turn_rate_dps = self
            .keeper
            .rate(raw)
            .map(|rate| (rate * 10.0).round() / 10.0);
    }

    fn steer(&self, state: &AppState, safety: &SafetyController, trim: i32) {
        let mut status = state.gyro.lock();
        // 舵が 0 でなければ、頼まれた舵がもうサーボへ送られている
        if safety.steer_angle() != 0 {
            status.trim_deg = 0;
        } else if trim != status.trim_deg {
            match state.hardware.steer(trim) {
                Ok(()) => status.trim_deg = trim,
                Err(error) => eprintln!("⚠ 向きを保つ舵を送れません: {error}"),
            }
        }
    }
}

fn motion_of(state: &AppState, safety: &SafetyController) -> Motion {
    match safety.motion() {
        None => Motion::Stopped,
        // 自律走行では、走行モデルがカメラを見て舵を決める
        Some(motion)
            if motion.direction == DriveDirection::Forward
                && safety.steer_angle() == 0
                && !state.autopilot.is_running() =>
        {
            Motion::Straight
        }
        Some(_) => Motion::Other,
    }
}

impl Registers for I2c {
    fn write(&mut self, register: u8, value: u8) -> Result<(), String> {
        self.smbus_write_byte(register, value)
            .map_err(|error| error.to_string())
    }

    fn read(&mut self, register: u8, buffer: &mut [u8]) -> Result<(), String> {
        self.write_read(&[register], buffer)
            .map_err(|error| error.to_string())
    }
}

fn open() -> Result<Mpu6050<I2c>, String> {
    let mut bus = I2c::new().map_err(|error| error.to_string())?;
    bus.set_slave_address(ADDRESS)
        .map_err(|error| error.to_string())?;
    Mpu6050::open(
        bus,
        || thread::sleep(POWER_UP),
        |message| eprintln!("⚠ ジャイロ: {message}。このまま使います"),
    )
}

/// ジャイロがあれば読み始める。なくても走行サーバーは動く
pub fn spawn_gyro_loop(state: Arc<AppState>) -> std::io::Result<()> {
    let mut sensor = match open() {
        Ok(sensor) => sensor,
        Err(error) => {
            println!("ジャイロは使いません: {error}");
            return Ok(());
        }
    };
    let hold = std::env::var(HEADING_HOLD_ENV).is_ok_and(|value| value == "1");
    println!(
        "✓ ジャイロを使います（まっすぐ走る補正: {}）",
        if hold { "入" } else { "切" }
    );
    thread::Builder::new()
        .name("gyro".to_string())
        .spawn(move || {
            let mut turns = GyroLoop::new(hold);
            loop {
                let reading = sensor.turn_rate();
                turns.tick(&state, reading, Instant::now());
                thread::sleep(READ_PERIOD);
            }
        })?;
    Ok(())
}
