use crate::config_loader::ConfigLoader;
use crate::gpu_handler::GpuHandler;

pub mod vulkan_helper;
pub mod wrappers;
pub mod config_loader;
pub mod gpu_handler;
pub mod assets_loader;
mod macros;

#[doc(hidden)]
pub mod __private {
    pub use bytemuck;
    pub use include_bytes_aligned;
}

pub const APP_VERSION: (u32, u32, u32, u32) = (0, 1, 0, 0);

fn main() {
    let mut app = App::new();
    app.main_loop();
    app.clean();
}

struct App {
    config_loader: ConfigLoader,
    gpu_handler: GpuHandler,
}

impl App {
    fn new() -> Self {
        let config_loader = ConfigLoader::new();
        let gpu_handler = GpuHandler::create(&config_loader);
        Self {
            config_loader,
            gpu_handler,
        }
    }

    fn main_loop(&mut self) {
        while !self.gpu_handler.should_close() {
            self.gpu_handler.pull_events();
            self.gpu_handler.render();
        }
    }

    fn clean(&mut self) {
        self.gpu_handler.clean();
    }
}

