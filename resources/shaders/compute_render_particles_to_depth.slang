struct PushData {
    uint particle_count;
}

struct UniformVP {
    float4x4 view;
    float4x4 proj;
    float4x4 vp_inv;
}

struct Particle {
    float4 pos_radius;
    float4 color;
}

[[vk::push_constant]]
ConstantBuffer<PushData> push_data;

[[vk::binding(0, 0)]]
ConstantBuffer<UniformVP> vp;

[[vk::binding(0, 1)]] //set 1 bind 0
RWTexture2D depth;

[[vk::binding(0, 2)]]
RWTexture2D color;

[[vk::binding(0, 3)]]
StructuredBuffer<Particle> particles;

[[vk::binding(0, 4)]]
RWStructuredBuffer<uint64_t> particle_depth;

static const float NEAR = 0.01;
static const float FAR = 1;

[compute]
[numthreads(64, 1, 1)]
void main(uint3 thread_id: SV_DispatchThreadID) {
    if (thread_id.x < push_data.particle_count) {
        Particle particle = particles[thread_id.x];
        float3 pos = particle.pos_radius.xyz;
        float radius = particle.pos_radius.w;
        float4x4 model = float4x4(
            radius, 0.0, 0.0, pos.x,
            0.0, radius, 0.0, pos.y,
            0.0, 0.0, radius, pos.z,
            0.0, 0.0, 0.0, 1.0
        );
        float4x4 m = mul(vp.proj, mul(vp.view, model));
        float a = dotd(m[3], m[3]);
        if (a < 0.0 && m[3].w > 0.0) {
            float bx = dotd(m[0], m[3]);
            float cx = dotd(m[0], m[0]);
            float disc_x = sqrt(bx * bx - a * cx);
            float2 x_bounds = (bx + float2(disc_x, -disc_x)) / a;
            float by = dotd(m[1], m[3]);
            float cy = dotd(m[1], m[1]);
            float disc_y = sqrt(by * by - a * cy);
            float2 y_bounds = (by + float2(disc_y, -disc_y)) / a;

            uint width, height;
            color.GetDimensions(width, height);
            uint x_min = min(uint((x_bounds.x * 0.5 + 0.5) * width), width - 1);
            uint x_max = min(uint((x_bounds.y * 0.5 + 0.5) * width), width - 1);
            uint y_min = min(uint((y_bounds.x * 0.5 + 0.5) * height), height - 1);
            uint y_max = min(uint((y_bounds.y * 0.5 + 0.5) * height), height - 1);
            for (uint i = x_min; i <= x_max; i++) {
                for (uint j = y_min; j <= y_max; j++) {
                    float ndc_x = (float(i) + 0.5) / float(width) * 2.0 - 1.0;
                    float ndc_y = (float(j) + 0.5) / float(height) * 2.0 - 1.0;
                    float4 near4 = mul(vp.vp_inv, float4(ndc_x, ndc_y, NEAR, 1.0));
                    float4 far4 = mul(vp.vp_inv, float4(ndc_x, ndc_y, FAR, 1.0));
                    float3 near = near4.xyz / near4.w;
                    float3 far = far4.xyz / far4.w;
                    float3 near_pos = (near - pos) / radius;
                    float3 dir = normalize(far - near);

                    float b = dot(near_pos, dir);
                    float c = dot(near_pos, near_pos) - 1.0;
                    float disc = b * b - c;
                    if (disc >= 0) {
                        float t = -b -sqrt(disc);
                        if (t >= 0.0) {
                            float3 hit = near_pos + t * dir;
                            float ndc_z = dot(m[2], float4(hit, 1.0)) / dot(m[3], float4(hit, 1.0));
                            if (ndc_z <= depth[uint2(i, j)].x) {
                                uint64_t p = (uint64_t(asuint(ndc_z)) << 32) | uint64_t(thread_id.x);
                                InterlockedMin(particle_depth[j * width + i], p);
                                color[uint2(i, j)] = particle.color;
                            }
                        }
                    }
                }
            }
        }
    }
}

float dotd(float4 a, float4 b) {
    return dot(a.xyz, b.xyz) - a.w * b.w;
}