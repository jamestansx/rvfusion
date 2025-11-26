use std::{
    fs::File,
    io::{BufRead, BufReader, BufWriter, Write},
};

use crate::mr62::*;

enum State {
    RadarStatus,
    TargetStatus,
    TargetInfo(u8),
}

pub struct Parser {
    state: State,
    roll_count: u8,
    pub outputs: Vec<RadarInfo>,
    frames: Vec<Frame>,
}

impl Parser {
    pub fn new() -> Self {
        Self {
            state: State::TargetStatus,
            roll_count: 0,
            outputs: vec![],
            frames: vec![],
        }
    }

    pub fn lex(&mut self, reader: BufReader<File>) -> &mut Self {
        for line in reader.lines().map_while(Result::ok) {
            let line = line.split('|').map(|v| v.trim()).collect::<Vec<&str>>();

            let time = line.first().unwrap();
            let msg_id = line.get(2).unwrap();
            let body = line.get(3).unwrap();

            let msg_id = MsgId::from(u16::from_str_radix(msg_id, 16).unwrap());

            self.frames.push(Frame {
                timestamp: time.parse().unwrap(),
                msg_id,
                raw_buf: Frame::to_bytes(body).unwrap(),
            });
        }

        self
    }

    // TODO: Refactor it to consume a single frame at a time (non-blocking).
    // For now, I just simply move this logic from main function.
    pub fn parse(&mut self) {
        let mut iter = self.frames.iter();
        while let Some(frame) = iter.next() {
            match self.state {
                State::TargetStatus => {
                    self.state = if frame.msg_id != MsgId::TargetStatus {
                        continue;
                    } else {
                        let count = frame.raw_buf[0];
                        self.roll_count = frame.raw_buf[1] & 0b11;
                        if count > 0 {
                            self.outputs.push(RadarInfo::new(frame.timestamp, count));
                            State::TargetInfo(count)
                        } else {
                            State::RadarStatus
                        }
                    };
                }
                State::TargetInfo(ref mut count) => {
                    let mut i = 0;
                    let mut frame = frame;
                    let info = self.outputs.last_mut().unwrap();
                    while *count > 0 {
                        i += 1;
                        if frame.msg_id != MsgId::TargetInfo {
                            break;
                        }
                        info.targets.push(TargetInfo::parse(&frame.raw_buf));
                        *count -= 1;

                        if *count > 0 {
                            frame = if let Some(frame) = iter.next() {
                                frame
                            } else {
                                break;
                            };
                        }
                    }
                    self.state = State::RadarStatus;
                }
                State::RadarStatus => {
                    let count = frame.raw_buf[1] & 0b11;
                    if count != self.roll_count { /* ignore */ }
                    if frame.msg_id != MsgId::RadarStatus { /* ignore */ }

                    self.state = State::TargetStatus;
                }
            }
        }
    }

    pub fn save_measurements(&self, filename: &str) -> std::io::Result<()> {
        let file = File::create(filename)?;
        let mut writer = BufWriter::new(file);
        writer.write_all("timestamp,id,x,y,range,azimuth,velocity\n".as_bytes())?;

        for info in &self.outputs {
            for target in &info.targets {
                writer.write_all(
                    format!(
                        "{:.6},{},{:.2},{:.2},{:.2},{:.2},{:.2},{:?}\n",
                        info.timestamp,
                        target.id,
                        target.x_coord(),
                        target.y_coord(),
                        target.range,
                        target.azimuth,
                        target.velocity,
                        target.flag,
                    )
                    .as_bytes(),
                )?;
            }
        }

        Ok(())
    }
}
