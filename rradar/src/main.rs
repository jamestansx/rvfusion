#![no_std]
#![no_main]

extern crate alloc;

use embassy_executor::Spawner;
use embassy_sync::{
    blocking_mutex::raw::CriticalSectionRawMutex,
    signal::Signal,
};
use esp_alloc as _;
use esp_backtrace as _;
use esp_hal::{
    clock::CpuClock,
    ram,
    rng::Rng,
    rtc_cntl::Rtc,
    timer::timg::TimerGroup,
    uart::{Config, Uart},
};

use crate::ntp::*;
use crate::parser::*;
use crate::wifi::*;

mod ntp;
mod mr62;
mod parser;
mod wifi;

#[macro_export]
macro_rules! mk_static {
    ($t:ty,$val:expr) => {{
        static STATIC_CELL: static_cell::StaticCell<$t> = static_cell::StaticCell::new();
        #[deny(unused_attributes)]
        let x = STATIC_CELL.uninit().write(($val));
        x
    }};
}

esp_bootloader_esp_idf::esp_app_desc!();

const SSID: &str = env!("SSID");
const PASSWORD: Option<&'static str> = option_env!("PASSWORD");
const NTP_SERVER: &str = env!("NTP_SERVER");

#[esp_rtos::main]
async fn main(spawner: Spawner) {
    esp_alloc::heap_allocator!(size: 64_000);
    esp_alloc::heap_allocator!(#[ram(reclaimed)] size: 64_000);

    let config = esp_hal::Config::default().with_cpu_clock(CpuClock::max());
    let pp = esp_hal::init(config);

    let timg0 = TimerGroup::new(pp.TIMG0);
    esp_rtos::start(timg0.timer0);

    let rng = Rng::new();
    let rtc = &*mk_static!(Rtc<'static>, Rtc::new(pp.LPWR));
    let stack = init_wifi(spawner, pp.WIFI, rng).await;

    init_ntp(spawner, stack, rtc).await;

    let (tx2, rx2) = (pp.GPIO17, pp.GPIO16);
    let conf = Config::default().with_baudrate(115200);
    let uart2 = Uart::new(pp.UART2, conf)
        .unwrap()
        .with_tx(tx2)
        .with_rx(rx2)
        .into_async();

    let signal = mk_static!(
        Signal<CriticalSectionRawMutex, ()>,
        Signal::<CriticalSectionRawMutex, ()>::new()
    );

    spawner.spawn(radar_reader(uart2, rtc)).ok();
    signal.signal(());
}
