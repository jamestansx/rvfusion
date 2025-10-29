 use alloc::format;

use esp_hal::{
    Async,
    uart::Uart,
    rtc_cntl::Rtc,
};
use jiff::Timestamp;

use crate::mr62::*;
use crate::TIMEZONE;

pub struct Frame {
    pub timestamp: jiff::Zoned,
    pub msg_id: MsgId,
    pub payload: [u8; BODY_LEN],
}

impl core::fmt::Display for Frame {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(
            f,
            "{} | {:<12?} | {}",
            self.timestamp.microsecond(),
            self.msg_id,
            self.payload.map(|v| format!("{:02X}", v)).join(" "),
        )
    }
}

#[derive(Copy, Clone)]
pub enum ParseState {
    Start,
    Header,
    MsgId(bool),
    Payload(usize),
    Footer(bool),
    Finished,
    // XXX: Do we need a failure state? Since we just restart the state
    // when we encounter a malformed or corrupted frame
    // Failure,
}

pub struct FrameParser {
    state: ParseState,
    payload: [u8; BODY_LEN],
    msgid: u16,
}

impl FrameParser {
    fn new() -> Self {
        FrameParser {
            state: ParseState::Start,
            payload: [0u8; BODY_LEN],
            msgid: 0,
        }
    }

    fn get_parsed_data(&self, usec: u64) -> Option<Frame> {
        if let ParseState::Finished = self.state {
            let timestamp = Timestamp::from_microsecond(usec as i64)
                .unwrap()
                .to_zoned(TIMEZONE);
            return Some(Frame {
                timestamp,
                msg_id: MsgId::from(self.msgid),
                payload: self.payload,
            });
        }

        None
    }

    fn parse(&mut self, byte: u8) -> ParseState {
        match self.state {
            ParseState::Start => {
                if byte == 0xAA {
                    self.state = ParseState::Header;
                }
            }
            ParseState::Header => {
                self.state = if byte == 0xAA {
                    ParseState::MsgId(false)
                } else {
                    ParseState::Start
                };
            }
            ParseState::MsgId(ref mut lsb) => {
                if !*lsb {
                    self.msgid = byte as u16;
                    *lsb = true;
                } else {
                    self.msgid |= (byte as u16) << 8;

                    self.state = if MsgId::try_from(self.msgid).is_ok() {
                        ParseState::Payload(0)
                    } else {
                        ParseState::Start
                    };
                }
            }
            ParseState::Payload(ref mut idx) => {
                if (*idx as usize) < BODY_LEN {
                    self.payload[*idx] = byte;
                    *idx += 1;
                }

                if (*idx as usize) == BODY_LEN {
                    self.state = ParseState::Footer(false);
                }
            }
            ParseState::Footer(ref mut end) => {
                if byte == 0x55 {
                    if *end {
                        self.state = ParseState::Finished;
                    } else {
                        *end = true;
                    }
                } else {
                    self.state = ParseState::Start;
                }
            }
            ParseState::Finished => {}
        }

        self.state
    }
}

#[embassy_executor::task]
pub async fn radar_reader(
    mut uart: Uart<'static, Async>,
    rtc: &'static Rtc<'static>,
) {
    let mut buf = [0u8; 1];
    loop {
        let mut parser = FrameParser::new();

        loop {
            let r = uart.read_async(&mut buf).await;
            if r.is_err() {
                esp_println::println!("Something went wrong: {}", r.err().unwrap());
                continue;
            }

            if let ParseState::Finished = parser.parse(buf[0]) {
                esp_println::println!(
                    "{}",
                    parser.get_parsed_data(rtc.current_time_us()).unwrap()
                );
                break;
            }
        }
    }
}
