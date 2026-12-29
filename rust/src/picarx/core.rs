use crate::picarx::ultrasonic::Ultrasonic;
use rodio::cpal::BufferSize;
use rodio::cpal::traits::HostTrait;
use rodio::source::{SineWave, Source};
use rodio::{Decoder, Device, DeviceSinkBuilder, DeviceTrait, MixerDeviceSink, Player};
use rppal::gpio::{Gpio, OutputPin};
use rppal::i2c::I2c;
use std::collections::HashMap;
use std::fs::File;
use std::io::BufReader;
use std::path::Path;
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Duration;

const HAT_ADDR: u16 = 0x14;

// GrayScale
const REG_ADC_BASE: u8 = 0x10; // A0=0x10, A1=0x11, A2=0x12...
const ADC_MASK: u16 = 0xFFF; // 12bit ADC

// PWM channel register (for servo)
const REG_PWM_CH0: u8 = 0x20; // サーボ P0 (Pan)
const REG_PWM_CH1: u8 = 0x21; // サーボ P1 (Tilt)
const REG_PWM_CH2: u8 = 0x22; // サーボ P2 (Steering)

// [robothat v4: mode1] ドライブモーターの速度制御PWMレジスタ
const REG_MOTOR1_PWM: u8 = 0x20 + 13; // P13 (左モーター速度)
const REG_MOTOR2_PWM: u8 = 0x20 + 12; // P12 (右モーター速度)

// GPIOピン番号 (BCM)
const PIN_MCU_RST: u8 = 5;
const PIN_SERVO_EN: u8 = 26;
const PIN_MOTOR1_DIR: u8 = 23; // D4 (左モーター方向)
const PIN_MOTOR2_DIR: u8 = 24; // D5 (右モーター方向)
const PIN_SPEAKER_EN: u8 = 20;

// MCUリセット時のウェイト
const MCU_RESET_LOW_MS: u64 = 20;
const MCU_RESET_HIGH_MS: u64 = 50;
const SERVO_POWEROFF_DELAY_MS: u64 = 100;

// タイマー設定レジスタ
const REG_PRESCALER_T0: u8 = 0x40;
const REG_PERIOD_T0: u8 = 0x44;
const TIMER_PERIOD: u16 = 4095; // 50Hz出力用ARR
const TIMER_PRESCALER: u16 = 351; // 50Hz出力用PSC
// モーター(P12, P13)はタイマー3を使う。サーボの50Hzは低すぎるので、公式の robot-hat と同じ
// プリスケーラ10(レジスタ値は1引く)にする。72MHz / (10 * 4096) = 約1.76kHz
const MOTOR_TIMER_INDEX: u8 = 3;
const MOTOR_TIMER_PRESCALER: u16 = 9;

// モーター速度 (-100 〜 100)
const MOTOR_SPEED_MIN: i32 = -100;
const MOTOR_SPEED_MAX: i32 = 100;
const PWM_MAX: f32 = 4095.0;

// サーボ角度 (-90° 〜 90°) とパルス幅 (500us 〜 2500us @ 周期20000us=50Hz)
const SERVO_ANGLE_MIN: i32 = -90;
const SERVO_ANGLE_MAX: i32 = 90;
const SERVO_PULSE_MIN_US: f32 = 500.0;
const SERVO_PULSE_RANGE_US: f32 = 2000.0; // 500us 〜 2500us の幅
const PWM_PERIOD_US: f32 = 20000.0; // 50Hz = 20ms周期

// バッテリー電圧測定 (ADCは1/3分圧、リファレンス電圧3.3V)
const ADC_REF_VOLTAGE: f64 = 3.3;
const BATTERY_VOLTAGE_DIVIDER: f64 = 3.0;
// 7.4V 2Sリチウムイオンバッテリーの一般的な電圧カーブ
const BATTERY_VOLTAGE_EMPTY: f64 = 6.8;
const BATTERY_VOLTAGE_FULL: f64 = 8.4;

// 起動時のノイズクリア用無音トーン
const WARMUP_TONE_FREQ_HZ: f32 = 440.0;
const WARMUP_TONE_DURATION_MS: u64 = 10;
const WARMUP_TONE_VOLUME: f32 = 0.0;

/// 舵角から左右の車輪の速度を決める。正の舵角は右折で、前進でも後退でも右が内側になる。
/// 後輪にデフがないので、左右が同じ速さだと車体が曲がりにくい。
/// 既定（`TurnPower::default`）の減速の割合は、公式の picarx と同じ `(100 - |舵角|) / 100`。
fn wheel_speeds(speed: i32, steer_angle: i32, turn: TurnPower) -> (i32, i32) {
    let angle = steer_angle.abs().min(100);
    let inner = speed * (10_000 - angle * turn.inner_slowdown) / 10_000;
    let outer = speed * (10_000 + angle * turn.outer_boost) / 10_000;
    let outer = outer.clamp(-MOTOR_SPEED_MAX, MOTOR_SPEED_MAX);
    match steer_angle {
        a if a > 0 => (outer, inner),
        a if a < 0 => (inner, outer),
        _ => (speed, speed),
    }
}

/// 曲がる時の、後輪の動力の配分。前輪の抵抗が大きい車では、内側を遅くするだけだと力が足りず、
/// 曲がる前に止まる（2026-12-29、舵30°・速さ60 で、内側を29まで遅くすると動かなかった）
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TurnPower {
    /// 内側を遅くする強さ（%）。100 で舵角と同じ割合だけ遅くし、0 なら遅くしない
    pub inner_slowdown: i32,
    /// 外側を速くする強さ（%）。100 で舵角と同じ割合だけ速くし、0 なら速くしない
    pub outer_boost: i32,
}

impl Default for TurnPower {
    fn default() -> Self {
        Self {
            inner_slowdown: 100,
            outer_boost: 0,
        }
    }
}

impl TurnPower {
    /// 環境変数 (.env) の `TURN_INNER_SLOWDOWN` と `TURN_OUTER_BOOST`。数でなければ既定の値
    fn load() -> Self {
        let read = |name: &str, default: i32, max: i32| {
            std::env::var(name)
                .ok()
                .and_then(|val| val.parse::<i32>().ok())
                .unwrap_or(default)
                .clamp(0, max)
        };
        let default = Self::default();
        let turn = Self {
            inner_slowdown: read("TURN_INNER_SLOWDOWN", default.inner_slowdown, 250),
            outer_boost: read("TURN_OUTER_BOOST", default.outer_boost, 250),
        };
        println!(
            "✓ Turn power: inner slowdown {}%, outer boost {}%",
            turn.inner_slowdown, turn.outer_boost
        );
        turn
    }
}

/// 左右の後輪の回る速さの差を補正する値の上限（%）
const MOTOR_BALANCE_MAX: i32 = 30;

/// 左右の後輪の速さの差を補正する。`balance` が正なら右輪を、負なら左輪をその % だけ遅くする。
/// 正は右へ寄せる向き（`DIR_SERVO_OFFSET` と同じ）。舵0でも左へ曲がる車は正にする
fn balance_wheels(left: i32, right: i32, balance: i32) -> (i32, i32) {
    let balance = balance.clamp(-MOTOR_BALANCE_MAX, MOTOR_BALANCE_MAX);
    if balance > 0 {
        (left, right * (100 - balance) / 100)
    } else {
        (left * (100 + balance) / 100, right)
    }
}

/// カメラを左右に向けるサーボへ渡す角度。`angle` は正が右だが、このサーボは正の値で左へ回るので
/// 符号を逆にする。`offset`（校正ファイルの `CAM_PAN_OFFSET`）は中心の位置なので、逆にしない
fn pan_servo_angle(angle: i32, offset: i32) -> i32 {
    offset - angle
}

fn timer_prescaler(timer_index: u8) -> u16 {
    if timer_index == MOTOR_TIMER_INDEX {
        MOTOR_TIMER_PRESCALER
    } else {
        TIMER_PRESCALER
    }
}

pub struct Picarx {
    i2c: I2c,
    _servo_en: OutputPin,
    _mcu_rst: OutputPin,
    _speaker_en: OutputPin,
    pub dir_angle: i32,
    pub pan_angle: i32,
    pub tilt_angle: i32,
    pub dir_offset: i32,
    pub pan_offset: i32,
    pub tilt_offset: i32,

    // ラズパイの物理GPIOから直接伸びている方向制御ピン (D4, D5)
    motor1_dir_pin: OutputPin, // 左モーター方向 (D4 -> BCM 23)
    motor2_dir_pin: OutputPin, // 右モーター方向 (D5 -> BCM 24)

    // モーター反転設定（Python仕様に準拠）
    left_reverse: bool,
    right_reverse: bool,
    /// 左右の後輪の速さの差の補正（%）。`MOTOR_BALANCE` で設定する
    pub motor_balance: i32,
    pub turn_power: TurnPower,

    // GPIOのみを使う。測定中にI2C(モーター)を止めないようロックを分ける
    ultrasonic: Arc<Mutex<Ultrasonic>>,
    _audio_sink: MixerDeviceSink,
    audio_player: Player,

    // レジスタごとの直近書き込み値。同じ値の再送を避けてI2Cバス負荷を抑える
    last_written: HashMap<u8, u16>,
}

impl Picarx {
    pub fn new() -> Result<Self, Box<dyn std::error::Error>> {
        let gpio = Gpio::new()?;

        // MCU物理リセット
        let mut mcu_rst = gpio.get(PIN_MCU_RST)?.into_output();
        mcu_rst.set_low();
        thread::sleep(Duration::from_millis(MCU_RESET_LOW_MS));
        mcu_rst.set_high();
        thread::sleep(Duration::from_millis(MCU_RESET_HIGH_MS));

        // サーボ物理電源ON (High)
        let mut servo_en = gpio.get(PIN_SERVO_EN)?.into_output();
        servo_en.set_high();

        // モーターの方向ピン (D4=GPIO23, D5=GPIO24) を初期化
        let motor1_dir_pin = gpio.get(PIN_MOTOR1_DIR)?.into_output();
        let motor2_dir_pin = gpio.get(PIN_MOTOR2_DIR)?.into_output();

        // アンプスピーカーを初期化 (OFF)
        let mut speaker_en = gpio.get(PIN_SPEAKER_EN)?.into_output();
        speaker_en.set_low();

        let audio_device = Self::find_audio_device()?;

        // rodio は 2048 に固定して頼むが、車の音の部品が受け付けるのは 1114〜1115 だけなので、
        // 大きさは機器に任せる（cpal 0.18 からは、範囲の外だと開けない。2026-12-29 に実機で確認）
        let builder =
            DeviceSinkBuilder::from_device(audio_device)?.with_buffer_size(BufferSize::Default);
        // rodio の表示だけでは「OS の理由で開けない」としか出ないので、元の理由も出す
        let mut audio_sink = builder
            .open_stream()
            .map_err(|e| format!("音の出力を開けません: {e} ({e:?})"))?;
        audio_sink.log_on_drop(false);
        let audio_player = Player::connect_new(audio_sink.mixer());

        let mut i2c = I2c::new()?;
        i2c.set_slave_address(HAT_ADDR)?;

        let (dir_offset, pan_offset, tilt_offset) = Self::load_calibration_offsets();

        let mut s = Self {
            i2c,
            _servo_en: servo_en,
            _mcu_rst: mcu_rst,
            _speaker_en: speaker_en,
            dir_angle: 0,
            pan_angle: 0,
            tilt_angle: 0,
            dir_offset,
            pan_offset,
            tilt_offset,
            motor1_dir_pin,
            motor2_dir_pin,
            // Pythonのデフォルト設定通り、右側だけを反転に
            left_reverse: false,
            right_reverse: true,
            motor_balance: Self::load_motor_balance(),
            turn_power: TurnPower::load(),
            // Picarx::new()側で既にMCUリセット済みのため、ここでは再リセットしない
            ultrasonic: Arc::new(Mutex::new(Ultrasonic::new(false)?)),
            _audio_sink: audio_sink,
            audio_player,
            last_written: HashMap::new(),
        };

        // スピーカーをONにし、無音を鳴らす (ノイズクリア)
        s._speaker_en.set_high();
        if let Err(e) = s.play_tone(
            WARMUP_TONE_FREQ_HZ,
            WARMUP_TONE_DURATION_MS,
            WARMUP_TONE_VOLUME,
        ) {
            eprintln!("⚠ 起動時のウォームアップトーン再生に失敗: {}", e);
        }

        // 4. タイマー初期化（50Hz, PERIOD=4095, PRESCALER=351）
        s.init_hat_timers()?;

        // 5. 起動時初期位置リセット
        s.stop();
        s.set_dir_servo_angle(0);
        s.set_cam_pan_angle(0);
        s.set_cam_tilt_angle(0);

        Ok(s)
    }

    fn find_audio_device() -> Result<Device, Box<dyn std::error::Error>> {
        let host = rodio::cpal::default_host();

        let device = host
            .output_devices()?
            .find(|d| {
                d.description()
                    .map(|desc| desc.name() == "robothat")
                    .unwrap_or(false)
            })
            .or_else(|| host.default_output_device());

        let device = device.ok_or("利用可能なオーディオデバイスが見つかりません")?;
        Ok(device)
    }

    fn init_hat_timers(&mut self) -> Result<(), Box<dyn std::error::Error>> {
        for i in 0..4 {
            self.write_word(REG_PRESCALER_T0 + i, timer_prescaler(i))?;
            thread::sleep(Duration::from_millis(1));
            self.write_word(REG_PERIOD_T0 + i, TIMER_PERIOD)?;
            thread::sleep(Duration::from_millis(1));
        }

        thread::sleep(Duration::from_millis(50));
        println!(
            "✓ Timers initialized (ARR={}, servo PSC={}, motor PSC={})",
            TIMER_PERIOD, TIMER_PRESCALER, MOTOR_TIMER_PRESCALER
        );
        Ok(())
    }

    fn write_word(&mut self, reg: u8, value: u16) -> Result<(), Box<dyn std::error::Error>> {
        // 直前と同じ値であれば、バス負荷を減らすため書き込みを省略する
        if self.last_written.get(&reg) == Some(&value) {
            return Ok(());
        }

        let high_byte = ((value >> 8) & 0xFF) as u8;
        let low_byte = (value & 0xFF) as u8;
        self.i2c.write(&[reg, high_byte, low_byte])?; // big endian
        self.last_written.insert(reg, value);
        Ok(())
    }

    fn read_adc_channel(&mut self, channel: u8) -> Result<u16, Box<dyn std::error::Error>> {
        // robot-hat 仕様準拠
        // channel 番号を反転させてレジスタを作る (chn = 7 - chn | 0x10)
        let inverted_chn = (7 - channel) | REG_ADC_BASE;

        // [channel, 0, 0] の3バイトをコマンドとして一度完全に書き込む
        self.i2c.write(&[inverted_chn, 0, 0])?;

        let mut buf = [0u8; 2];
        self.i2c.read(&mut buf)?;

        let value = ((buf[0] as u16) << 8) | (buf[1] as u16);
        Ok(value)
    }

    fn set_motor_speed(&mut self, motor_idx: u8, speed: i32) {
        if let Err(e) = self.try_set_motor_speed(motor_idx, speed) {
            eprintln!("⚠ モーターPWM書き込み失敗 (motor_idx={}): {}", motor_idx, e);
        }
    }

    fn try_set_motor_speed(
        &mut self,
        motor_idx: u8,
        speed: i32,
    ) -> Result<(), Box<dyn std::error::Error>> {
        let mut clamped_speed = speed.clamp(MOTOR_SPEED_MIN, MOTOR_SPEED_MAX);

        let is_left = motor_idx == 0;
        let is_reverse = if is_left {
            self.left_reverse
        } else {
            self.right_reverse
        };
        if is_reverse {
            clamped_speed = -clamped_speed;
        }

        let dir_signal = clamped_speed < 0;

        // ラズパイの物理GPIOへ「方向信号」を出力
        if is_left {
            if dir_signal {
                self.motor1_dir_pin.set_high();
            } else {
                self.motor1_dir_pin.set_low();
            }
        } else {
            if dir_signal {
                self.motor2_dir_pin.set_high();
            } else {
                self.motor2_dir_pin.set_low();
            }
        }

        // 速度を絶対値にしてI2CでPWM出力 (0 〜 4095)
        let abs_speed = clamped_speed.abs();
        let pwm_value = ((abs_speed as f32 / MOTOR_SPEED_MAX as f32) * PWM_MAX) as u16;
        let reg_pwm = if is_left {
            REG_MOTOR1_PWM
        } else {
            REG_MOTOR2_PWM
        };

        self.write_word(reg_pwm, pwm_value)
    }

    fn set_servo_angle(&mut self, reg: u8, angle: i32) {
        if let Err(e) = self.try_set_servo_angle(reg, angle) {
            eprintln!("⚠ サーボPWM書き込み失敗 (reg=0x{:02X}): {}", reg, e);
        }
    }

    fn try_set_servo_angle(
        &mut self,
        reg: u8,
        angle: i32,
    ) -> Result<(), Box<dyn std::error::Error>> {
        let clamped_angle = angle.clamp(SERVO_ANGLE_MIN, SERVO_ANGLE_MAX);
        // 角度（-90〜90）をパルス幅（500〜2500μs）にマッピング
        let ratio =
            (clamped_angle - SERVO_ANGLE_MIN) as f32 / (SERVO_ANGLE_MAX - SERVO_ANGLE_MIN) as f32;
        let pulse_us = SERVO_PULSE_MIN_US + (ratio * SERVO_PULSE_RANGE_US);
        // 周期20000μsに対する4095カウントの割合でDuty比を決定
        let pwm_value = (pulse_us * PWM_MAX) / PWM_PERIOD_US;

        self.write_word(reg, pwm_value as u16)
    }

    pub fn stop(&mut self) {
        self.set_motor_speed(0, 0);
        self.set_motor_speed(1, 0);
    }

    /// 両モーターへの書き込みを試み、失敗を呼び出し元へ返す。片方が失敗しても他方は止める。
    pub fn try_stop(&mut self) -> Result<(), Box<dyn std::error::Error>> {
        self.try_set_both(0)
    }

    /// `speed` が負なら後退する。現在の舵角に応じて内側の車輪を遅くする。失敗を呼び出し元へ返す。
    pub fn try_drive(&mut self, speed: i32) -> Result<(), Box<dyn std::error::Error>> {
        let (left, right) = wheel_speeds(speed, self.dir_angle, self.turn_power);
        let (left, right) = balance_wheels(left, right, self.motor_balance);
        self.try_set_wheels(left, right)
    }

    fn try_set_both(&mut self, speed: i32) -> Result<(), Box<dyn std::error::Error>> {
        self.try_set_wheels(speed, speed)
    }

    fn try_set_wheels(&mut self, left: i32, right: i32) -> Result<(), Box<dyn std::error::Error>> {
        let left = self.try_set_motor_speed(0, left);
        let right = self.try_set_motor_speed(1, right);
        left.and(right)
    }

    pub fn set_dir_servo_angle(&mut self, angle: i32) {
        self.dir_angle = angle;
        self.set_servo_angle(REG_PWM_CH2, angle + self.dir_offset);
    }

    /// カメラを左右に向ける（正が右）。失敗を呼び出し元へ返す。
    pub fn try_set_cam_pan_angle(&mut self, angle: i32) -> Result<(), Box<dyn std::error::Error>> {
        self.try_set_servo_angle(REG_PWM_CH0, pan_servo_angle(angle, self.pan_offset))?;
        self.pan_angle = angle;
        Ok(())
    }

    pub fn set_cam_pan_angle(&mut self, angle: i32) {
        self.pan_angle = angle;
        self.set_servo_angle(REG_PWM_CH0, pan_servo_angle(angle, self.pan_offset));
    }

    /// 今は 0（中心）でしか使わない。正の値で上と下のどちらを向くかは、実機で確かめていない
    pub fn set_cam_tilt_angle(&mut self, angle: i32) {
        self.tilt_angle = angle;
        self.set_servo_angle(REG_PWM_CH1, angle + self.tilt_offset);
    }

    fn load_calibration_offsets() -> (i32, i32, i32) {
        let mut dir_offset = 0;
        let mut pan_offset = 0;
        let mut tilt_offset = 0;

        let config_paths = ["/opt/picar-x/picar-x.conf", "/etc/picar-x/picar-x.conf"];

        let mut loaded = false;
        for path in &config_paths {
            if let Ok(content) = std::fs::read_to_string(path) {
                println!("✓ Calibration file found: {}", path);
                Self::parse_calibration_content(
                    &content,
                    &mut dir_offset,
                    &mut pan_offset,
                    &mut tilt_offset,
                );
                loaded = true;
                break;
            }
        }

        if !loaded && let Ok(home) = std::env::var("HOME") {
            let user_path = format!("{}/.config/picar-x/picar-x.conf", home);
            if let Ok(content) = std::fs::read_to_string(&user_path) {
                println!("✓ User calibration file found: {}", user_path);
                Self::parse_calibration_content(
                    &content,
                    &mut dir_offset,
                    &mut pan_offset,
                    &mut tilt_offset,
                );
            }
        }

        // 環境変数 (.env) からのオーバーライドに対応
        if let Ok(val) = std::env::var("DIR_SERVO_OFFSET")
            && let Ok(num) = val.parse::<i32>()
        {
            dir_offset = num;
        }
        if let Ok(val) = std::env::var("CAM_PAN_OFFSET")
            && let Ok(num) = val.parse::<i32>()
        {
            pan_offset = num;
        }
        if let Ok(val) = std::env::var("CAM_TILT_OFFSET")
            && let Ok(num) = val.parse::<i32>()
        {
            tilt_offset = num;
        }

        println!(
            "✓ Servo offsets applied: Dir={}, Pan={}, Tilt={}",
            dir_offset, pan_offset, tilt_offset
        );

        (dir_offset, pan_offset, tilt_offset)
    }

    /// 環境変数 (.env) の `MOTOR_BALANCE`。正なら右輪を遅くする（左へ寄っていく車を直す）
    fn load_motor_balance() -> i32 {
        let balance = std::env::var("MOTOR_BALANCE")
            .ok()
            .and_then(|val| val.parse::<i32>().ok())
            .unwrap_or(0)
            .clamp(-MOTOR_BALANCE_MAX, MOTOR_BALANCE_MAX);
        println!("✓ Motor balance applied: {balance}% (positive slows the right wheel)");
        balance
    }

    fn parse_calibration_content(
        content: &str,
        dir_offset: &mut i32,
        pan_offset: &mut i32,
        tilt_offset: &mut i32,
    ) {
        for line in content.lines() {
            let line = line.trim();
            if line.starts_with('#') || line.starts_with('[') || line.is_empty() {
                continue;
            }
            if let Some((k, v)) = line.split_once('=') {
                let key = k.trim().to_lowercase();
                let val_str = v.trim();
                if let Ok(val) = val_str.parse::<f32>() {
                    let rounded = val.round() as i32;
                    if key.contains("cam_pan") || key.contains("pan_servo") {
                        *pan_offset = rounded;
                    } else if key.contains("cam_tilt") || key.contains("tilt_servo") {
                        *tilt_offset = rounded;
                    } else if key.contains("dir_servo") || key.contains("direction") {
                        *dir_offset = rounded;
                    }
                }
            }
        }
    }

    pub fn get_grayscale_data(&mut self) -> Result<[u16; 3], Box<dyn std::error::Error>> {
        let a0 = self.read_adc_channel(0)?;
        let a1 = self.read_adc_channel(1)?;
        let a2 = self.read_adc_channel(2)?;

        // 実機では進行方向に向かって A0 が右、A2 が左。戻り値は [左, 中央, 右] に揃える
        Ok([a2 & ADC_MASK, a1 & ADC_MASK, a0 & ADC_MASK])
    }

    /// 超音波センサーへの参照。`Picarx` のロックを持たずに測定するために使う。
    pub fn ultrasonic_handle(&self) -> Arc<Mutex<Ultrasonic>> {
        Arc::clone(&self.ultrasonic)
    }

    /// バッテリーの実際の電圧(V)を取得する
    pub fn get_battery_voltage(&mut self) -> Result<f64, Box<dyn std::error::Error>> {
        // 1. バッテリー監視用のA4（チャンネル4）から生のADC値(0〜4095)を取得
        let raw_val = self.read_adc_channel(4)? & ADC_MASK;

        // 2. 生の値を、ADCピンの電圧（最大3.3V）に変換
        let adc_voltage = (raw_val as f64 / ADC_MASK as f64) * ADC_REF_VOLTAGE;

        // 3. 回路上で1/3に分圧されているため、3倍して元のバッテリー電圧に戻す
        let battery_voltage = adc_voltage * BATTERY_VOLTAGE_DIVIDER;

        // 4. 小数第2位で丸めて返す
        Ok((battery_voltage * 100.0).round() / 100.0)
    }

    /// バッテリーの電圧(V)と残量目安(%)を同時に取得する
    /// 返り値: Result<(電圧, パーセンテージ), Error>
    pub fn get_battery_status(&mut self) -> Result<(f64, i32), Box<dyn std::error::Error>> {
        let voltage = self.get_battery_voltage()?;

        // 7.4Vリチウムイオンバッテリー（2セル）の一般的な電圧カーブ
        let percentage = if voltage >= BATTERY_VOLTAGE_FULL {
            100
        } else if voltage <= BATTERY_VOLTAGE_EMPTY {
            0
        } else {
            // 放電限界〜満充電の間で線形マッピング
            ((voltage - BATTERY_VOLTAGE_EMPTY) / (BATTERY_VOLTAGE_FULL - BATTERY_VOLTAGE_EMPTY)
                * 100.0) as i32
        };

        // (電圧, %) のタプルで返す
        Ok((voltage, percentage))
    }

    /// 指定した周波数(Hz), 時間(ms), ボリューム[0.0, 1.0] で「ピーッ」という電子音を生成して鳴らす
    ///
    /// 再生はrodioの内部ミキサースレッドで行われるため、この関数は音の再生完了を待たずに
    /// 即座に返る（メインループ/入力処理をブロックしない）。
    pub fn play_tone(
        &mut self,
        frequency: f32,
        duration_ms: u64,
        volume: f32,
    ) -> Result<(), Box<dyn std::error::Error>> {
        let source = SineWave::new(frequency)
            .take_duration(Duration::from_millis(duration_ms))
            .amplify(volume);

        // 保持しているプレイヤーのキューに音源を追加する（非ブロッキング）
        self.audio_player.append(source);

        Ok(())
    }

    /// ラズパイ内にある音声ファイル (wav, mp3, ogg 等) を鳴らす
    ///
    /// 再生はrodioの内部ミキサースレッドで行われるため、この関数は音の再生完了を待たずに
    /// 即座に返る（メインループ/入力処理をブロックしない）。
    pub fn play_file<P: AsRef<Path>>(
        &mut self,
        file_path: P,
        volume: f32,
    ) -> Result<(), Box<dyn std::error::Error>> {
        let file = File::open(file_path)?;
        let reader = BufReader::new(file);

        let source = Decoder::new(reader)?.amplify(volume);

        // 保持しているプレイヤーのキューに音源を追加する（非ブロッキング）
        self.audio_player.append(source);

        Ok(())
    }

    /// 再生中の音と、キューに残っている音をすべて止める
    pub fn stop_audio(&mut self) {
        self.audio_player.stop();
    }

    /// 再生中またはキューに残っている音があるか
    pub fn is_playing_audio(&self) -> bool {
        !self.audio_player.empty()
    }
}

impl Drop for Picarx {
    fn drop(&mut self) {
        self.stop();
        self.set_dir_servo_angle(0);
        self.set_cam_pan_angle(0);
        self.set_cam_tilt_angle(0);

        // speaker off
        self._speaker_en.set_low();

        // servo off
        std::thread::sleep(std::time::Duration::from_millis(SERVO_POWEROFF_DELAY_MS));
        self._servo_en.set_low();
    }
}

#[cfg(test)]
mod tests {
    use super::{
        MOTOR_TIMER_INDEX, MOTOR_TIMER_PRESCALER, REG_MOTOR1_PWM, REG_MOTOR2_PWM, REG_PWM_CH0,
        REG_PWM_CH2, TIMER_PRESCALER, TurnPower, balance_wheels, pan_servo_angle, timer_prescaler,
        wheel_speeds,
    };

    /// robot-hat の割り当てと同じく、チャンネルを4で割った値がタイマー番号になる
    fn timer_of(pwm_register: u8) -> u8 {
        (pwm_register - REG_PWM_CH0) / 4
    }

    #[test]
    fn straight_driving_keeps_both_wheels_equal() {
        assert_eq!(wheel_speeds(50, 0, TurnPower::default()), (50, 50));
        assert_eq!(wheel_speeds(-50, 0, TurnPower::default()), (-50, -50));
    }

    #[test]
    fn the_inner_wheel_slows_down_when_steering() {
        assert_eq!(wheel_speeds(50, 30, TurnPower::default()), (50, 35));
        assert_eq!(wheel_speeds(50, -30, TurnPower::default()), (35, 50));
    }

    #[test]
    fn the_inner_wheel_is_the_same_side_when_reversing() {
        assert_eq!(wheel_speeds(-50, 30, TurnPower::default()), (-50, -35));
        assert_eq!(wheel_speeds(-50, -30, TurnPower::default()), (-35, -50));
    }

    #[test]
    fn the_outer_wheel_can_be_made_stronger_only_while_turning() {
        let turn = TurnPower {
            inner_slowdown: 0,
            outer_boost: 150,
        };
        assert_eq!(wheel_speeds(60, 30, turn), (87, 60));
        assert_eq!(wheel_speeds(60, -30, turn), (60, 87));
        assert_eq!(wheel_speeds(-60, 30, turn), (-87, -60));
        assert_eq!(wheel_speeds(60, 0, turn), (60, 60));
        assert_eq!(wheel_speeds(0, 30, turn), (0, 0));
    }

    #[test]
    fn turn_power_never_exceeds_the_motor_range_or_reverses_a_wheel_by_default() {
        let strong = TurnPower {
            inner_slowdown: 100,
            outer_boost: 250,
        };
        assert_eq!(wheel_speeds(100, 35, strong), (100, 65));
        assert_eq!(wheel_speeds(-100, 35, strong), (-100, -65));
        for angle in 0..=35 {
            let (outer, inner) = wheel_speeds(50, angle, TurnPower::default());
            assert!(inner > 0 && outer == 50);
        }
    }

    /// 2026-12-29 に実機で、右へ20°の指示でカメラが左へ約20°動いた。中心の補正は −20
    #[test]
    fn the_pan_servo_turns_the_opposite_way_around_the_same_center() {
        assert_eq!(pan_servo_angle(0, -20), -20);
        assert_eq!(pan_servo_angle(50, -20), -70);
        assert_eq!(pan_servo_angle(-50, -20), 30);
    }

    #[test]
    fn balance_zero_leaves_the_wheels_alone() {
        assert_eq!(balance_wheels(50, 50, 0), (50, 50));
        assert_eq!(balance_wheels(-50, -35, 0), (-50, -35));
    }

    #[test]
    fn positive_balance_slows_the_right_wheel_and_negative_the_left() {
        assert_eq!(balance_wheels(50, 50, 10), (50, 45));
        assert_eq!(balance_wheels(50, 50, -10), (45, 50));
        // 後退でも同じ側を遅くする
        assert_eq!(balance_wheels(-50, -50, 10), (-50, -45));
    }

    #[test]
    fn balance_is_limited() {
        assert_eq!(balance_wheels(100, 100, 90), (100, 70));
        assert_eq!(balance_wheels(100, 100, -90), (70, 100));
    }

    #[test]
    fn motors_get_the_fast_timer_and_servos_keep_50hz() {
        assert_eq!(timer_of(REG_MOTOR1_PWM), MOTOR_TIMER_INDEX);
        assert_eq!(timer_of(REG_MOTOR2_PWM), MOTOR_TIMER_INDEX);
        assert_eq!(timer_prescaler(MOTOR_TIMER_INDEX), MOTOR_TIMER_PRESCALER);

        for servo in REG_PWM_CH0..=REG_PWM_CH2 {
            assert_eq!(timer_prescaler(timer_of(servo)), TIMER_PRESCALER);
        }
    }
}
