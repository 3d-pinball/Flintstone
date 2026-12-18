struct Particle {
    float3 pos;
    float radius;
}

[[vk::binding(0, 0)]]
ConstantBuffer<float4x4> vp;

[[vk::binding(0, 1)]] //set 1 bind 0
RWTexture2D color;

// StructuredBuffer<Particle> particles;

[compute]
[numthreads(64, 1, 1)]
void main(uint3 thread_id: SV_DispatchThreadID) {
    
}