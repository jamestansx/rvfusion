use alloc::format;
use embassy_net::{tcp::TcpSocket, IpListenEndpoint, Runner, StackResources};
use embassy_time::{Duration, Timer};
use esp_hal::{peripherals, rng::Rng};
use esp_println::println;
use esp_radio::wifi::{
    ClientConfig, ModeConfig, WifiController, WifiDevice, WifiEvent, WifiStaState,
};

use embedded_io_async::Write;

use crate::{PASSWORD, SSID, mk_static};

pub async fn init_wifi(
    spawner: embassy_executor::Spawner,
    wifi: peripherals::WIFI<'static>,
    rng: Rng,
) -> embassy_net::Stack<'static> {
    let radio = &*mk_static!(esp_radio::Controller<'static>, esp_radio::init().unwrap());
    let (controller, interfaces) = esp_radio::wifi::new(radio, wifi, Default::default()).unwrap();

    let device = interfaces.sta;
    let config = embassy_net::Config::dhcpv4(Default::default());
    let seed = (rng.random() as u64) << 32 | rng.random() as u64;

    let (stack, runner) = embassy_net::new(
        device,
        config,
        mk_static!(StackResources<3>, StackResources::<3>::new()),
        seed,
    );

    spawner.spawn(net_task(runner)).ok();
    spawner.spawn(connection(controller)).ok();

    loop {
        if stack.is_link_up() {
            break;
        }
        Timer::after(Duration::from_millis(500)).await;
    }

    loop {
        if let Some(config) = stack.config_v4() {
            println!("Got IP: {}", config.address);
            break;
        }
        Timer::after(Duration::from_millis(500)).await;
    }

    stack
}

#[embassy_executor::task]
pub async fn tcp_task(stack: embassy_net::Stack<'static>) {
    let mut rx_buffer = [0; 4096];
    let mut tx_buffer = [0; 4096];

    loop {
        if stack.is_link_up() {
            break;
        }
        Timer::after(Duration::from_millis(500)).await;
    }
    while !stack.is_config_up() {
        Timer::after(Duration::from_millis(100)).await
    }
    stack
        .config_v4()
        .inspect(|c| println!("ipv4 config: {c:?}"));


    let mut sock = TcpSocket::new(stack, &mut rx_buffer, &mut tx_buffer);
    loop {
        let r = sock
            .accept(IpListenEndpoint {
                addr: None,
                port: 8080,
            })
            .await;
        if let Err(e) = r {
            println!("ERROR: {:?}", e);
            continue;
        }

        let r = sock
            .write(
                b"HTTP/1.1 200 OK\r\n\
                  cache-control: no-cache\r\n\
                  access-control-allow-origin: *\r\n\
                  access-control-expose-headers: *\r\n\
                  \r\n",
            )
            .await;

        let mut i = 0;
        loop {
            sock.write(format!("Hello World {i}\n").as_bytes()).await;
            i += 1;
            sock.flush().await;
        }

    }
}

#[embassy_executor::task]
async fn connection(mut controller: WifiController<'static>) {
    loop {
        if esp_radio::wifi::sta_state() == WifiStaState::Connected {
            controller.wait_for_event(WifiEvent::StaDisconnected).await;
            Timer::after(Duration::from_millis(5000)).await
        }
        if !matches!(controller.is_started(), Ok(true)) {
            let config = ClientConfig::default();
            let config = config.with_ssid(SSID.into());

            let config = if let Some(password) = PASSWORD {
                config.with_password(password.into())
            } else {
                config.with_auth_method(esp_radio::wifi::AuthMethod::None)
            };

            controller.set_config(&ModeConfig::Client(config)).unwrap();
            controller.start_async().await.unwrap();
        }

        match controller.connect_async().await {
            Ok(_) => println!("Wifi connected!"),
            Err(e) => {
                println!("Failed to connect to wifi: {e:?}");
                Timer::after(Duration::from_millis(5000)).await
            }
        }
    }
}

#[embassy_executor::task]
async fn net_task(mut runner: Runner<'static, WifiDevice<'static>>) {
    runner.run().await
}
