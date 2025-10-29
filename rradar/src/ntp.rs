use core::net::{
    IpAddr,
    SocketAddr,
};

use embassy_net::{
    dns::DnsQueryType,
    udp::{
        PacketMetadata,
        UdpSocket,
    },
};
use embassy_time::{Duration, Timer};
use esp_hal::rtc_cntl::Rtc;
use esp_println::println;
use sntpc::{
    get_time,
    NtpContext,
    NtpTimestampGenerator,
};

use crate::{
    NTP_SERVER,
    mk_static,
};

/// Microseconds in a second
const USEC_IN_SEC: u64 = 1_000_000;

pub const TIMEZONE: jiff::tz::TimeZone = jiff::tz::get!("UTC");

#[derive(Clone, Copy)]
struct Timestamp<'a> {
    rtc: &'a Rtc<'a>,
    current_time_us: u64,
}

impl NtpTimestampGenerator for Timestamp<'_> {
    fn init(&mut self) {
        self.current_time_us = self.rtc.current_time_us();
    }

    fn timestamp_sec(&self) -> u64 {
        self.current_time_us / 1_000_000
    }

    fn timestamp_subsec_micros(&self) -> u32 {
        (self.current_time_us % 1_000_000) as u32
    }
}

pub async fn init_ntp(
    spawner: embassy_executor::Spawner,
    stack: embassy_net::Stack<'static>,
    rtc: &'static Rtc<'static>,
) {
    let ntp_addrs = stack.dns_query(NTP_SERVER, DnsQueryType::A).await.unwrap();
    assert!(!ntp_addrs.is_empty());

    let mut socket = UdpSocket::new(
        stack,
        mk_static!([PacketMetadata; 16], [PacketMetadata::EMPTY; 16]),
        mk_static!([u8; 4096], [0; 4096]),
        mk_static!([PacketMetadata; 16], [PacketMetadata::EMPTY; 16]),
        mk_static!([u8; 4096], [0; 4096]),
    );

    socket.bind(123).unwrap();

    spawner.spawn(sync_time(ntp_addrs[0], socket, rtc)).ok();
}

#[embassy_executor::task]
async fn sync_time(
    ntp_address: embassy_net::IpAddress,
    socket: UdpSocket<'static>,
    rtc: &'static Rtc<'static>,
) {
    let addr: IpAddr = ntp_address.into();

    loop {
        let result = get_time(
            SocketAddr::from((addr, 123)),
            &socket,
            NtpContext::new(Timestamp {
                rtc: &rtc,
                current_time_us: 0,
            }),
        )
            .await;

        match result {
            Ok(time) => {
                rtc.set_current_time_us(
                    (time.sec() as u64 * USEC_IN_SEC)
                    + ((time.sec_fraction() as u64 * USEC_IN_SEC) >> 32),
                );
            }
            Err(e) => {
                println!("Error getting time: {e:?}");
            }
        }

        Timer::after(Duration::from_secs(10)).await;
    }
}
