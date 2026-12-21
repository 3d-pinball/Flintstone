[[vk::binding(0, 0)]]
ConstantBuffer<float4x4> vp;

[[vk::binding(0, 1)]] //set 1 bind 0
RWTexture2D depth;

[[vk::binding(0, 2)]]
RWTexture2D color;

[[vk::binding(0, 3)]]
StructuredBuffer<float4> particles; // xyz+radius

[compute]
[numthreads(8, 8, 1)]
void main(uint3 thread_id: SV_DispatchThreadID) {
    float z = 0.99999;
    if (z < depth[thread_id.xy].r) {
        color[thread_id.xy].r = 1.0;
    }
}