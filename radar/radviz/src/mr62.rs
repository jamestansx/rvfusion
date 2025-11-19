use std::f32::consts::PI;

const BODY_LEN: usize = 8;

#[derive(Debug, PartialEq, Copy, Clone)]
pub enum MsgId {
    RadarStatus,
    TargetInfo,
    TargetStatus,
    WriteCmd(u16),
}

impl From<u16> for MsgId {
    fn from(value: u16) -> Self {
        match value {
            0x60A => MsgId::RadarStatus,
            0x70B => MsgId::TargetStatus,
            0x70C => MsgId::TargetInfo,
            s => MsgId::WriteCmd(s),
        }
    }
}

impl From<MsgId> for u16 {
    fn from(val: MsgId) -> Self {
        match val {
            MsgId::RadarStatus => 0x60A,
            MsgId::TargetStatus => 0x70B,
            MsgId::TargetInfo => 0x70C,
            MsgId::WriteCmd(s) => s,
        }
    }
}

#[derive(Debug)]
pub enum VehicleType {
    Pedestrian,
    Car,
    Truck,
    Motorcycle,
}

impl From<u8> for VehicleType {
    fn from(value: u8) -> Self {
        match value {
            0 => Self::Pedestrian,
            1 => Self::Car,
            2 => Self::Truck,
            3 => Self::Motorcycle,
            _ => unreachable!(),
        }
    }
}

/// Communication Protocol:
/// Signal Name Bit    Resolution Type Comment
/// Index       0..7   1          u8   目标 ID
/// AzimuthH    8..15  1          u8   目标方位角高 8 位
/// RangeH      16..23 1m         u8   目标距离高 8 位
/// RangeL      24..31 1m         u8   目标距离低 8 位
/// AzimuthL    32..39 1          u8   目标方位角低 8 位
/// VrelH       40..42 1m/s       u3   目标速度高 3 位
/// Flag        43..45 1          u3   目标类型
/// Rsvd1       46..47 -          u2   -
/// VrelL       48..55 1m/s       u8   目标速度低 8 位-
/// RateNum     56..58 1          u3   车道号
/// SNR         59..63 1m/s       u5   车长
///
/// Calculation:
/// - Range = (RangeHValue*256 + RangeLValue)*0.01 (meter)
/// - Azimuth = (AzimuthH*256 + AzimuthL)*0.01 - 90 (degree)
/// - Vrel = (VrelH *256 + VrelL)*0.05-35 (m/s)
/// - SNR = Value / 8
/// - Flag = 目标类型 0 为人，1 为小型车，2 为大型车，3 为摩 托车/自行车
#[derive(Debug)]
pub struct TargetInfo {
    pub id: u8,
    pub azimuth: f32,
    pub range: f32,
    pub velocity: f32,
    pub snr: u8,
    pub flag: VehicleType,
    lane_count: u8, // not sure what's the usecase :)
}

impl TargetInfo {
    // TODO: Proper parsing logic that can handle any errors
    pub fn parse(buf: &[u8; BODY_LEN]) -> Self {
        let id = buf[0];
        let azimuth_h = buf[1] as u16;
        let azimuth_l = buf[4] as u16;
        let range_h = buf[2] as u16;
        let range_l = buf[3] as u16;

        let byte = buf[5];
        let vel_h = (byte & 0b111) as u16;
        let flag = (byte >> 3) & 0b111;

        let vel_l = buf[6] as u16;

        let byte = buf[7];
        let rate_num = byte & 0b111;
        let snr = (byte >> 3) & 0b11111;

        TargetInfo {
            id,
            range: ((range_h << 8) + range_l) as f32 * 0.01,
            azimuth: ((azimuth_h << 8) + azimuth_l) as f32 * 0.01 - 90.0,
            velocity: ((vel_h << 8) + vel_l) as f32 * 0.05 - 35.0,
            flag: VehicleType::from(flag),
            snr,
            lane_count: rate_num,
        }
    }

    /// .    x axis 
    /// .      ^     r
    /// .      |    #
    /// .      |   /
    /// .      |a /
    /// .      | /
    /// .    --+-------->y axis
    /// .    origin
    pub fn state(&self) -> Vec<f32> {
        vec![self.x_coord(), self.y_coord(), self.vx(), self.vy()]
    }

    pub fn rad(&self) -> f32 {
        let angle = self.azimuth * PI / 180.0;

        f32::atan2(angle.sin(), angle.cos())
    }

    pub fn x_coord(&self) -> f32 {
        self.range * self.rad().cos()
    }

    pub fn y_coord(&self) -> f32 {
        self.range * self.rad().sin()
    }

    pub fn vy(&self) -> f32 {
        self.velocity * self.rad().sin()
    }

    pub fn vx(&self) -> f32 {
        self.velocity * self.rad().cos()
    }
}

#[derive(Debug)]
pub struct RadarInfo {
    pub timestamp: jiff::Timestamp,
    pub targets: Vec<TargetInfo>,
}

impl RadarInfo {
    pub fn new(timestamp: jiff::Timestamp, count: u8) -> Self {
        RadarInfo {
            timestamp,
            targets: Vec::with_capacity(count.into()),
        }
    }
}

#[derive(Debug)]
pub struct Frame {
    pub timestamp: jiff::Timestamp,
    pub msg_id: MsgId,
    pub raw_buf: [u8; BODY_LEN],
}

#[derive(Debug)]
pub struct FrameError;
impl Frame {
    pub fn to_bytes(str: &str) -> Result<[u8; BODY_LEN], FrameError> {
        if let Ok(frame) = TryInto::<[u8; BODY_LEN]>::try_into(
            str.split(" ")
                .map(|v| u8::from_str_radix(v, 16).unwrap())
                .collect::<Vec<u8>>(),
        ) {
            return Ok(frame);
        }
        Err(FrameError)
    }
}
