use crate::config_loader::ConfigLoader;
use crate::render_handler::RenderHandler;

pub mod vulkan_helper;
pub mod wrappers;
pub mod config_loader;
pub mod render_handler;
pub mod assets_loader;
mod macros;
pub mod GpuHandler;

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
    render_handler: RenderHandler,
}

impl App {
    fn new() -> Self {
        let config_loader = ConfigLoader::new();
        let r = RenderHandler::create(&config_loader);
        if let Err(e) = r {
            panic!("Error creating render handler: {:?}", e);
        }
        let render_handler = r.unwrap();
        Self {
            config_loader,
            render_handler,
        }
    }

    fn main_loop(&mut self) {
        while !self.render_handler.should_close() {
            self.render_handler.pull_events();
            self.render_handler.render();
        }
    }

    fn clean(&mut self) {
        self.render_handler.clean();
    }
}

