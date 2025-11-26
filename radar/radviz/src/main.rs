use std::{
    fs::File,
    io::{BufRead as _, BufReader},
};

use crate::{mr62::RadarInfo, parser::*};

mod gui;
mod mr62;
mod parser;

fn main() -> std::io::Result<()> {
    let filename = "./frames_2025-11-08T18:09:54.277212381.log";
    let fp = File::open(filename)?;
    let reader = BufReader::new(fp);

    let mut parser = Parser::new();

    parser.lex(reader).parse();
    parser.save_measurements("./frames_latest_3.csv")?;

    return Ok(());

    //// TEST ///////////////

    let mut detections = parser.outputs;

    // Frame start: 3339 2025-11-08T18:06:04.670515
    // Frame end: 3717 2025-11-08T18:06:12.231515
    let ts: jiff::Timestamp = "2025-11-08T18:06:04.652515Z".parse().unwrap();
    let end: jiff::Timestamp = "2025-11-08T18:06:12.231515Z".parse().unwrap();
    let dt = 1.0;
    let mut meas: Vec<RadarInfo> = vec![];
    for t in ts
        .series(format!("{dt}s").parse().unwrap())
        .take_while(|&v| v <= end)
    {
        if !detections.iter().any(|v| v.timestamp == t) {
            meas.push(RadarInfo::new(t, 0));
        }
    }

    let fp = File::open("./times.log")?;
    let reader = BufReader::new(fp);

    let mut times: Vec<RadarInfo> = reader
        .lines()
        .map_while(Result::ok)
        .map(|v| v.parse().unwrap())
        .map(|v| RadarInfo::new(v, 0))
        .collect();
    times.sort_by(|a, b| a.timestamp.cmp(&b.timestamp));

    detections.retain(|v| {
        v.timestamp >= times.first().unwrap().timestamp
            && v.timestamp <= times.last().unwrap().timestamp
    });
    detections.extend(times);
    detections.sort_by(|a, b| a.timestamp.cmp(&b.timestamp));

    // Keep id: 159 (manually inspect)
    detections.iter_mut().for_each(|v| {
        v.targets.retain(|v| v.id == 159);
    });

    println!("timestamp,range,azimuth,velocity");
    for detect in &detections {
        print!("{:.6},", detect.timestamp);
        if let Some(state) = detect.targets.first() {
            println!(
                "{:.3},{:.3},{:.3}",
                state.range, state.azimuth, state.velocity
            );
        } else {
            println!();
        }
    }

    Ok(())
}
