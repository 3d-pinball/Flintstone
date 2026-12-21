#[derive(Debug)]
pub struct ConfigLoader {
    pub enable_sampler_anisotropy: bool,
}

impl ConfigLoader {
    pub fn new() -> Self {
        Self {
            enable_sampler_anisotropy: true,
        }
    }
}

impl Default for ConfigLoader {
    fn default() -> Self {
        Self::new()
    }
}
