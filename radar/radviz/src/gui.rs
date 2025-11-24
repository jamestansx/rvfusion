use std::collections::VecDeque;

use eframe::egui;
use egui_plot::{Plot, PlotBounds, Points};

use crate::mr62::RadarInfo;

struct RadViz {
    time: jiff::Timestamp,
    radar_infos: VecDeque<RadarInfo>,
}

impl RadViz {
    fn new(infos: Vec<RadarInfo>) -> Self {
        Self {
            time: infos.first().unwrap().timestamp,
            radar_infos: infos.into(),
        }
    }
}

impl Default for RadViz {
    fn default() -> Self {
        Self {
            time: jiff::Timestamp::now(),
            radar_infos: VecDeque::new(),
        }
    }
}

impl eframe::App for RadViz {
    fn update(&mut self, ctx: &eframe::egui::Context, frame: &mut eframe::Frame) {
        let info = self.radar_infos.front();
        egui::CentralPanel::default().show(ctx, |ui| {
            if let Some(info) = info {
                ctx.request_repaint();
                // let dt = ctx.input(|i| i.unstable_dt);
                // let dt = jiff::SignedDuration::from_str(format!("{dt}s").as_str()).unwrap();
                // self.time += dt;
                let x: Vec<Points> = info.targets.iter().map(|v| {
                    Points::new("coordinates", vec![[v.x_coord() as f64, v.y_coord() as f64]])
                }).collect();

                let plot = Plot::new("radar_viz");
                plot.show(ui, |plot_ui| {
                    plot_ui.set_plot_bounds(PlotBounds::from_min_max([-15.0, 15.0], [10.0, 100.0]));
                    for v in x {
                        plot_ui.points(v);
                    }
                });
            }
        });
        self.radar_infos.pop_front();
    }
}



pub fn main_egui(infos: Vec<RadarInfo>) -> eframe::Result {
    let options = eframe::NativeOptions {
        ..Default::default()
    };

    eframe::run_native(
        "Radar Visualizer",
        options,
        Box::new(|_| Ok(Box::new(RadViz::new(infos)))),
    )
}

