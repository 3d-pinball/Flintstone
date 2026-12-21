struct PushData {
    uint particle_count;
}

[[vk::push_constant]]
ConstantBuffer<PushData> push_data;

[[vk::binding(0, 0)]]
ConstantBuffer<float4x4> vp;

[[vk::binding(0, 1)]] //set 1 bind 0
RWTexture2D depth;

[[vk::binding(0, 2)]]
RWTexture2D color;

[[vk::binding(0, 3)]]
StructuredBuffer<float4> particles; // xyz+radius

[compute]
[numthreads(64, 1, 1)]
void main(uint3 thread_id: SV_DispatchThreadID) {
    if (thread_id.x < push_data.particle_count) {
        float4 p = mul(vp, float4(particles[thread_id.x].xyz, 1.0));
        if (p.w > 0.0) {
            float3 pos = p.xyz / p.w;
            if (pos.x >= -1.0 && pos.x <= 1.0 && pos.y >= -1.0 && pos.y <= 1.0 && pos.z >= 0.1) {
                 uint width, height;
                 color.GetDimensions(width, height);
                 uint x = min(uint((pos.x * 0.5 + 0.5) * width), width - 1);
                 uint y = min(uint((pos.y * 0.5 + 0.5) * height), height - 1);
                 color[uint2(x, y)] = float4(1.0);
            }
        }
    }
}