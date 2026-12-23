//! GY-521（MPU-6050）と互換品から、向きの変わる速さを読む

/// センサーのレジスタの読み書き。実機では I2C、試験では仮のセンサーになる
pub trait Registers {
    fn write(&mut self, register: u8, value: u8) -> Result<(), String>;
    fn read(&mut self, register: u8, buffer: &mut [u8]) -> Result<(), String>;
}

pub const ADDRESS: u16 = 0x68;

const SMPLRT_DIV: u8 = 0x19;
const CONFIG: u8 = 0x1A;
const GYRO_CONFIG: u8 = 0x1B;
const ACCEL_ZOUT_H: u8 = 0x3F;
const GYRO_ZOUT_H: u8 = 0x47;
const PWR_MGMT_1: u8 = 0x6B;
const WHO_AM_I: u8 = 0x75;

/// 起こして、内蔵の時計にジャイロを使う
const WAKE: u8 = 0x01;
/// 約42Hz より速い揺れ（モーターの振動）を消す
const LOW_PASS_42HZ: u8 = 0x03;
/// 1kHz を 10 で割って 100Hz にする
const RATE_100HZ: u8 = 9;
/// ±500°/s。車が曲がる速さ（最大で毎秒 100° ほど）に余裕を持たせる
const RANGE_500_DPS: u8 = 0x08;
const COUNTS_PER_DPS: f64 = 65.5;
const COUNTS_PER_G: f64 = 16384.0;

/// 基板が水平に付いているとみなす、重力の最小の値（g）。約35°より傾いていれば使わない
const MIN_LEVEL_G: f64 = 0.8;

/// 正規品と、中身の分かっている互換品（MPU-6500、MPU-9250、MPU-9255）
const KNOWN_IDS: [u8; 4] = [0x68, 0x70, 0x71, 0x73];

pub struct Mpu6050<R> {
    registers: R,
    /// 部品の面が上なら 1、下なら -1
    up: f64,
}

impl<R: Registers> Mpu6050<R> {
    /// 設定を書き、基板の向きを調べる。`warn` は、使えるが型番が違う時の知らせ
    pub fn open(
        mut registers: R,
        settle: impl FnOnce(),
        warn: impl FnOnce(String),
    ) -> Result<Self, String> {
        let mut id = [0u8];
        registers.read(WHO_AM_I, &mut id)?;
        if matches!(id[0], 0x00 | 0xFF) {
            return Err(format!("型番が読めません（0x{:02X}）", id[0]));
        }
        if !KNOWN_IDS.contains(&id[0]) {
            warn(format!("知らない型番です（0x{:02X}）", id[0]));
        }
        for (register, value) in [
            (PWR_MGMT_1, WAKE),
            (CONFIG, LOW_PASS_42HZ),
            (SMPLRT_DIV, RATE_100HZ),
            (GYRO_CONFIG, RANGE_500_DPS),
        ] {
            registers.write(register, value)?;
        }
        settle();
        let gravity = read_i16(&mut registers, ACCEL_ZOUT_H)? / COUNTS_PER_G;
        if gravity.abs() < MIN_LEVEL_G {
            return Err(format!("基板が水平ではありません（重力 {gravity:.2}g）"));
        }
        Ok(Self {
            registers,
            up: gravity.signum(),
        })
    }

    /// 向きの変わる速さ（°/s）。舵と同じく、右へ曲がる向きが正
    pub fn turn_rate(&mut self) -> Result<f64, String> {
        // センサーの値は、部品の面の側から見て左回りが正
        Ok(-self.up * read_i16(&mut self.registers, GYRO_ZOUT_H)? / COUNTS_PER_DPS)
    }
}

fn read_i16(registers: &mut impl Registers, register: u8) -> Result<f64, String> {
    let mut bytes = [0u8; 2];
    registers.read(register, &mut bytes)?;
    Ok(f64::from(i16::from_be_bytes(bytes)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    /// 仮のセンサー
    struct FakeRegisters {
        written: HashMap<u8, u8>,
        id: u8,
        accel_z: i16,
        gyro_z: i16,
    }

    impl Default for FakeRegisters {
        fn default() -> Self {
            Self {
                written: HashMap::new(),
                id: 0x68,
                accel_z: 16384,
                gyro_z: 0,
            }
        }
    }

    impl Registers for FakeRegisters {
        fn write(&mut self, register: u8, value: u8) -> Result<(), String> {
            self.written.insert(register, value);
            Ok(())
        }
        fn read(&mut self, register: u8, buffer: &mut [u8]) -> Result<(), String> {
            match register {
                WHO_AM_I => buffer[0] = self.id,
                ACCEL_ZOUT_H => buffer.copy_from_slice(&self.accel_z.to_be_bytes()),
                GYRO_ZOUT_H => buffer.copy_from_slice(&self.gyro_z.to_be_bytes()),
                other => return Err(format!("0x{other:02X} は読まない")),
            }
            Ok(())
        }
    }

    fn open(registers: FakeRegisters) -> Result<Mpu6050<FakeRegisters>, String> {
        Mpu6050::open(registers, || {}, |message| panic!("{message}"))
    }

    #[test]
    fn it_is_woken_and_a_right_turn_is_positive() {
        let mut gyro = open(FakeRegisters {
            gyro_z: -655,
            ..Default::default()
        })
        .unwrap();
        assert_eq!(gyro.registers.written[&PWR_MGMT_1], WAKE);
        assert_eq!(gyro.registers.written[&GYRO_CONFIG], RANGE_500_DPS);
        assert!((gyro.turn_rate().unwrap() - 10.0).abs() < 1e-9);
    }

    #[test]
    fn a_board_mounted_upside_down_still_reads_a_right_turn_as_positive() {
        let mut gyro = open(FakeRegisters {
            accel_z: -16000,
            gyro_z: 655,
            ..Default::default()
        })
        .unwrap();
        assert!((gyro.turn_rate().unwrap() - 10.0).abs() < 1e-9);
    }

    #[test]
    fn a_tilted_board_and_a_silent_bus_are_refused() {
        for registers in [
            FakeRegisters {
                accel_z: 3000,
                ..Default::default()
            },
            FakeRegisters {
                id: 0xFF,
                ..Default::default()
            },
        ] {
            assert!(open(registers).is_err());
        }
    }

    #[test]
    fn an_unknown_part_is_used_with_a_warning() {
        let mut warned = None;
        let registers = FakeRegisters {
            id: 0x98,
            ..Default::default()
        };
        assert!(Mpu6050::open(registers, || {}, |message| warned = Some(message)).is_ok());
        assert!(warned.unwrap().contains("0x98"));
    }
}
