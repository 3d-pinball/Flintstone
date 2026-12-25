struct Particle {
    float4 pos_radius;
    float4 color;
}

[[vk::binding(0, 0)]]
StructuredBuffer<Particle> particles;

[[vk::binding(0, 1)]]
RWStructuredBuffer<uint64_t> particle_depth;

[[vk::binding(0, 2)]]
RWTexture2D color;

