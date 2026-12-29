#[derive(Debug)]
pub struct ConfigLoader {
    pub enable_sampler_anisotropy: bool,
    pub use_graphics_queue_compute: bool,
    pub max_particle_count: u32,
}

impl ConfigLoader {
    pub fn new() -> Self {
        Self {
            enable_sampler_anisotropy: true,
            use_graphics_queue_compute: false,
            max_particle_count: 2621440,
        }
    }
}

impl Default for ConfigLoader {
    fn default() -> Self {
        Self::new()
    }
}
