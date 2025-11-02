#![allow(dead_code, unused)]

use std::{
    fs::File,
    io::{BufReader, BufWriter, Write},
};

use crate::{mr62::RadarInfo, parser::*};

mod gui;
mod mr62;
mod parser;

const FILENAME: &str = "./log.rradar.20251031172351.txt";

fn save_measurements(infos: Vec<RadarInfo>) -> std::io::Result<()> {
    let file = File::create("./measurement.csv")?;
    let mut writer = BufWriter::new(file);
    writer.write_all("timestamp,id,range,azimuth,velocity,flag,snr\n".as_bytes())?;

    for info in infos {
        for target in info.targets {
            writer.write_all(
                format!(
                    "{:.6},{},{:.2},{:.2},{:.2},{:?},{}\n",
                    info.timestamp,
                    target.id,
                    target.range,
                    target.azimuth,
                    target.velocity,
                    target.flag,
                    target.snr
                )
                .as_bytes(),
            )?;
        }
    }

    Ok(())
}

fn main() -> std::io::Result<()> {
    let fp = File::open(FILENAME)?;
    let reader = BufReader::new(fp);

    let mut parser = Parser::new();

    parser.lex(reader);
    parser.parse();

    for info in &parser.outputs {
        println!("{info:#?}");
    }

    // let _ = main_egui(parser.outputs);

    Ok(())
}
