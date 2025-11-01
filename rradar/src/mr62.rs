#[allow(unused)]
pub const MSGID_LEN: usize = 2;
#[allow(unused)]
pub const FRAME_LEN: usize = MSGID_LEN + BODY_LEN + 4;
pub const BODY_LEN: usize = 8;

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
