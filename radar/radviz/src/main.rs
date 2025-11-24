use std::{
    fs::File,
    io::{BufRead as _, BufReader},
};

use kalman_filters::{ExtendedKalmanFilterBuilder, NonlinearSystem};

use crate::{mr62::RadarInfo, parser::*};

mod gui;
mod mr62;
mod parser;

struct CVRadarModel;

#[rustfmt::skip]
impl NonlinearSystem<f32> for CVRadarModel {
    fn state_transition(&self, state: &[f32], _: Option<&[f32]>, dt: f32) -> Vec<f32> {
        let x = state[0];
        let y = state[1];
        let vx = state[2];
        let vy = state[3];

        vec![
            x + dt * vx,
            y + dt * vy,
            vx,
            vy,
        ]
    }

    fn measurement(&self, state: &[f32]) -> Vec<f32> {
        let x = state[0];
        let y = state[1];
        let vx = state[2];
        let vy = state[3];

        let r = f32::sqrt(x.powi(2) + y.powi(2));
        vec![
            r,
            f32::atan2(y, x),
            (x * vx + y * vy) / r,
        ]
    }

    fn state_jacobian(&self, _: &[f32], _: Option<&[f32]>, dt: f32) -> Vec<f32> {
        vec![
            1.0, 0.0, dt,  0.0,
            0.0, 1.0, 0.0, dt,
            0.0, 0.0, 1.0, 0.0,
            0.0, 0.0, 0.0, 1.0,
        ]
    }

    fn measurement_jacobian(&self, state: &[f32]) -> Vec<f32> {
        let x = state[0];
        let y = state[1];
        let vx = state[2];
        let vy = state[3];

        let r2 = x.powi(2) + y.powi(2);
        let r = f32::sqrt(r2);

        vec![
            x/r,                     y/r,                     0.0, 0.0,
            -y/r2,                   x/r2,                    0.0, 0.0,
            y*(y*vx-x*vy)/r.powi(3), x*(x*vy-vx*y)/r.powi(3), x/r, y/r,
        ]
    }

    fn state_dim(&self) -> usize {
        4
    }

    fn measurement_dim(&self) -> usize {
        3
    }
}

#[rustfmt::skip]
fn process_noise(ax: f32, ay: f32, dt: f32) -> Vec<f32> {
    let dt4 = dt.powi(4) / 4.0;
    let dt3 = dt.powi(3) / 2.0;
    let dt2 = dt.powi(2);

    let ax = ax.powi(2);
    let ay = ay.powi(2);

    vec![
        dt4*ax, 0.0, dt3*ax, 0.0,
        0.0, dt4*ay, 0.0, dt3*ay,
        dt3*ax, 0.0, dt2*ax, 0.0,
        0.0, dt3*ay, 0.0, dt2*ay,
    ]
}

fn main() -> std::io::Result<()> {
    let filename = "./frames_2025-11-08T18:09:54.277212381.log";
    let fp = File::open(filename)?;
    let reader = BufReader::new(fp);

    let mut parser = Parser::new();

    parser.lex(reader).parse();
    parser.save_measurements("./frames_latest.csv")?;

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

    #[rustfmt::skip]
    let r = vec![
        0.05_f32.powi(2), 0.0, 0.0,
        0.0, 0.01_f32.powi(2), 0.0,
        0.0, 0.0, 0.01_f32.powi(2),
    ];

    #[rustfmt::skip]
    let p = vec![
        1.0, 0.0, 0.0, 0.0,
        0.0, 1.0, 0.0, 0.0,
        0.0, 0.0, 1.0, 0.0,
        0.0, 0.0, 0.0, 1.0,
    ];

    assert!(!detections.is_empty());
    let mut iter = detections
        .into_iter()
        .skip_while(|v| v.targets.is_empty())
        .peekable();

    let init_target = iter.next().unwrap();
    let state = init_target.targets.first().unwrap().state();
    let dt = (iter.peek().unwrap().timestamp.as_duration() - init_target.timestamp.as_duration())
        .as_secs_f32();

    let mut kf = ExtendedKalmanFilterBuilder::new(CVRadarModel)
        .initial_state(state)
        .process_noise(process_noise(0.01, 0.4, 1.0))
        .measurement_noise(r)
        .initial_covariance(p)
        .dt(dt)
        .build()
        .unwrap();

    let mut last_timestamp = init_target.timestamp;
    for meas in iter {
        let dt = (meas.timestamp.as_duration() - last_timestamp.as_duration()).as_secs_f32();
        last_timestamp = meas.timestamp;

        kf.dt = dt;
        kf.Q = process_noise(0.1, 0.4, dt);
        kf.predict();

        if !meas.targets.is_empty() {
            // Indicate measurement, do update too
            let s = meas.targets.first().unwrap();
            kf.update(&[s.range, s.rad(), s.velocity]).unwrap();
        }

        if meas.targets.is_empty() {
            println!("{:.6}: {:?}", meas.timestamp, kf.state());
        }
    }
    Ok(())
}
