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

[compute]
[numthreads(8, 8, 1)]
void main(uint3 thread_id: SV_DispatchThreadID) {
    uint width, height;
    color.GetDimensions(width, height);
    if (thread_id.x < width && thread_id.y < height) {
        uint64_t data = particle_depth[thread_id.y * width + thread_id.x];
        if (data != 0xFFFFFFFF_FFFFFFFF) {
            uint id = uint(data);
            color[uint2(thread_id.x, thread_id.y)] = particles[id].color;
        }
    }
}