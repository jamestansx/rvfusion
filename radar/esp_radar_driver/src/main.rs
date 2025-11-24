#![no_std]
#![no_main]

extern crate alloc;

use embassy_executor::Spawner;
use embassy_sync::{blocking_mutex::raw::CriticalSectionRawMutex, signal::Signal};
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

mod mr62;
mod ntp;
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
    #[cfg(feature = "esp32c3")]
    let sw_init = esp_hal::interrupt::software::SoftwareInterruptControl::new(pp.SW_INTERRUPT);

    esp_rtos::start(
        timg0.timer0,
        #[cfg(feature = "esp32c3")]
        sw_init.software_interrupt0,
    );

    let rng = Rng::new();
    let rtc = &*mk_static!(Rtc<'static>, Rtc::new(pp.LPWR));
    // let stack = init_wifi(spawner, pp.WIFI, rng).await;

    // spawner.spawn(tcp_task(stack)).ok();

    // init_ntp(spawner, stack, rtc).await;

    cfg_if::cfg_if! {
        if #[cfg(feature = "esp32")] {
            let (tx, rx) = (pp.GPIO17, pp.GPIO16);
            let port = pp.UART2;
        } else if #[cfg(feature = "esp32c3")] {
            let (tx, rx) = (pp.GPIO21, pp.GPIO20);
            let port = pp.UART0;
        }
    }

    let conf = Config::default().with_baudrate(115200);
    let uart = Uart::new(port, conf)
        .unwrap()
        .with_tx(tx)
        .with_rx(rx)
        .into_async();

    let signal = mk_static!(
        Signal<CriticalSectionRawMutex, ()>,
        Signal::<CriticalSectionRawMutex, ()>::new()
    );

    spawner.spawn(radar_reader(uart, rtc)).ok();
    signal.signal(());
}
