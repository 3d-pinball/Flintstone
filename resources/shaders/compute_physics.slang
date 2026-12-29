struct Particle {
    float4 pos_radius;
    float4 color;
}

[[vk::binding(0, 0)]]
StructuredBuffer<Particle> particles;

[[vk::binding(0, 1)]] //set 1 bind 0
ConstantBuffer<uint> particle_count;

[[vk::binding(0, 2)]]
RWStructuredBuffer<Particle> particles_output;

[compute]
[numthreads(64, 1, 1)]
void main(uint3 thread_id: SV_DispatchThreadID) {
    if (thread_id.x < particle_count) {
        Particle particle = particles[thread_id.x];
        particles_output[thread_id.x] = particle;
    }
}