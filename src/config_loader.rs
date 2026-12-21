#[derive(Debug)]
pub struct ConfigLoader {
    pub enable_sampler_anisotropy: bool,
    pub max_particle_count: u32,
}

impl ConfigLoader {
    pub fn new() -> Self {
        Self {
            enable_sampler_anisotropy: true,
            max_particle_count: 262144
        }
    }
}

impl Default for ConfigLoader {
    fn default() -> Self {
        Self::new()
    }
}
