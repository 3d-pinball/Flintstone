use crate::config_loader::ConfigLoader;
use crate::create_shader_module;
use crate::vulkan_helper::CallbackCollector;
use crate::wrappers::allocated_buffer::AllocatedBuffer;
use crate::wrappers::pods::{Particle, Pos3Norm3Tan4Tex2, UniformVP};
use crate::wrappers::vi_buffer::VIBuffer;
use crate::wrappers::viewed_image::ViewedImage;
use ash::Device;
use ash::vk::{
    BlendFactor, BlendOp, BorderColor, BufferUsageFlags, ColorComponentFlags, CommandBuffer,
    CompareOp, ComponentMapping, ComputePipelineCreateInfo, CullModeFlags, DescriptorBufferInfo,
    DescriptorImageInfo, DescriptorPool, DescriptorPoolCreateFlags, DescriptorPoolCreateInfo,
    DescriptorPoolInlineUniformBlockCreateInfo, DescriptorPoolSize, DescriptorSet,
    DescriptorSetAllocateInfo, DescriptorSetLayout, DescriptorSetLayoutBinding,
    DescriptorSetLayoutCreateFlags, DescriptorSetLayoutCreateInfo, DescriptorType, DeviceSize,
    DynamicState, Extent2D, Filter, Format, FrontFace, GraphicsPipelineCreateInfo, Image,
    ImageAspectFlags, ImageLayout, ImageSubresourceRange, ImageUsageFlags, ImageView,
    ImageViewCreateFlags, ImageViewCreateInfo, ImageViewType, ImageViewUsageCreateInfo, LogicOp,
    PhysicalDeviceProperties, Pipeline, PipelineCache, PipelineColorBlendAttachmentState,
    PipelineColorBlendStateCreateFlags, PipelineColorBlendStateCreateInfo, PipelineCreateFlags,
    PipelineDepthStencilStateCreateFlags, PipelineDepthStencilStateCreateInfo,
    PipelineDynamicStateCreateFlags, PipelineDynamicStateCreateInfo,
    PipelineInputAssemblyStateCreateFlags, PipelineInputAssemblyStateCreateInfo, PipelineLayout,
    PipelineLayoutCreateInfo, PipelineMultisampleStateCreateFlags,
    PipelineMultisampleStateCreateInfo, PipelineRasterizationStateCreateFlags,
    PipelineRasterizationStateCreateInfo, PipelineRenderingCreateInfo,
    PipelineShaderStageCreateFlags, PipelineShaderStageCreateInfo,
    PipelineVertexInputStateCreateFlags, PipelineVertexInputStateCreateInfo,
    PipelineViewportStateCreateFlags, PipelineViewportStateCreateInfo, PolygonMode,
    PrimitiveTopology, PushConstantRange, SampleCountFlags, Sampler, SamplerAddressMode,
    SamplerCreateFlags, SamplerCreateInfo, SamplerMipmapMode, ShaderStageFlags,
    VertexInputAttributeDescription, VertexInputBindingDescription, VertexInputRate,
    WriteDescriptorSet, WriteDescriptorSetInlineUniformBlock,
};
use gpu_allocator::MemoryLocation;
use gpu_allocator::vulkan::Allocator;
use include_bytes_aligned::include_bytes_aligned;
use rand::RngExt;
use std::array;
use std::mem::offset_of;

pub struct AssetsLoader {
    pub desc_layout_vp: DescriptorSetLayout,
    pub desc_layout_material: DescriptorSetLayout,
    pub desc_layout_compute_vp: DescriptorSetLayout,
    pub desc_layout_compute_depth: DescriptorSetLayout,
    pub desc_layout_compute_color: DescriptorSetLayout,
    pub desc_layout_compute_particles: DescriptorSetLayout,
    pub desc_layout_compute_particle_count: DescriptorSetLayout,
    pub desc_layout_compute_particle_depth: DescriptorSetLayout,
    pub pipeline_layout_pbr: PipelineLayout,
    pub pipeline_layout_compute_physics: PipelineLayout,
    pub pipeline_layout_compute_render_particles_to_depth: PipelineLayout,
    pub pipeline_layout_compute_render_particles: PipelineLayout,
    pub pipeline_pbr: Pipeline,
    pub pipeline_compute_physics: Pipeline,
    pub pipeline_compute_render_particles_to_depth: Pipeline,
    pub pipeline_compute_render_particles: Pipeline,
    pub sampler: Sampler,
    pub desc_pool: DescriptorPool,
    pub uniform_bufs_vp: [AllocatedBuffer; 2],
    pub uniform_storage_bufs_particle_count: [AllocatedBuffer; 2],
    pub swapchain_image_views_storage: Vec<ImageView>,
    pub storage_bufs_particles: [AllocatedBuffer; 2],
    pub storage_bufs_particle_depth: [AllocatedBuffer; 2],
    pub image_white: ViewedImage,
    pub image_black: ViewedImage,
    pub image_normal_default: ViewedImage,
    pub desc_material_default: DescriptorSet,
    pub vi_cube: VIBuffer,
    pub vi_square: VIBuffer,
    pub image_uv: ViewedImage,
    pub desc_material_ground: DescriptorSet,
    pub desc_uniform_bufs_vp: [DescriptorSet; 2],
    pub desc_compute_uniform_bufs_vp: [DescriptorSet; 2],
    pub desc_compute_uniform_bufs_particle_count: [DescriptorSet; 2],
    pub desc_compute_swapchain_images: Vec<DescriptorSet>,
    pub desc_compute_depth_images: [DescriptorSet; 2],
    pub desc_compute_storage_bufs_particles: [DescriptorSet; 2],
    pub desc_compute_storage_bufs_particle_depth: [DescriptorSet; 2],
}

impl AssetsLoader {
    pub fn new(
        config: &ConfigLoader,
        props: &PhysicalDeviceProperties,
        device: &Device,
        cmd: CommandBuffer,
        allocator: &mut Allocator,
        on_finish: &mut CallbackCollector,
        swapchain_images: &[Image],
        depth_image_views: &[ImageView],
        swapchain_extend: Extent2D,
    ) -> Self {
        let desc_layout_vp = unsafe {
            device
                .create_descriptor_set_layout(
                    &DescriptorSetLayoutCreateInfo::default()
                        .flags(DescriptorSetLayoutCreateFlags::empty())
                        .bindings(&[DescriptorSetLayoutBinding::default()
                            .binding(0)
                            .descriptor_type(DescriptorType::UNIFORM_BUFFER)
                            .descriptor_count(1)
                            .stage_flags(ShaderStageFlags::VERTEX)]),
                    None,
                )
                .unwrap()
        };
        let desc_layout_material = unsafe {
            device
                .create_descriptor_set_layout(
                    &DescriptorSetLayoutCreateInfo::default()
                        .flags(DescriptorSetLayoutCreateFlags::empty())
                        .bindings(&[
                            DescriptorSetLayoutBinding::default()
                                .binding(0)
                                .descriptor_type(DescriptorType::COMBINED_IMAGE_SAMPLER)
                                .descriptor_count(1)
                                .stage_flags(ShaderStageFlags::FRAGMENT),
                            DescriptorSetLayoutBinding::default()
                                .binding(1)
                                .descriptor_type(DescriptorType::COMBINED_IMAGE_SAMPLER)
                                .descriptor_count(1)
                                .stage_flags(ShaderStageFlags::FRAGMENT),
                            DescriptorSetLayoutBinding::default()
                                .binding(2)
                                .descriptor_type(DescriptorType::COMBINED_IMAGE_SAMPLER)
                                .descriptor_count(1)
                                .stage_flags(ShaderStageFlags::FRAGMENT),
                            DescriptorSetLayoutBinding::default()
                                .binding(3)
                                .descriptor_type(DescriptorType::COMBINED_IMAGE_SAMPLER)
                                .descriptor_count(1)
                                .stage_flags(ShaderStageFlags::FRAGMENT),
                            DescriptorSetLayoutBinding::default()
                                .binding(4)
                                .descriptor_type(DescriptorType::COMBINED_IMAGE_SAMPLER)
                                .descriptor_count(1)
                                .stage_flags(ShaderStageFlags::FRAGMENT),
                            DescriptorSetLayoutBinding::default()
                                .binding(5)
                                .descriptor_type(DescriptorType::INLINE_UNIFORM_BLOCK)
                                .descriptor_count(16)
                                .stage_flags(ShaderStageFlags::FRAGMENT),
                            DescriptorSetLayoutBinding::default()
                                .binding(6)
                                .descriptor_type(DescriptorType::INLINE_UNIFORM_BLOCK)
                                .descriptor_count(8)
                                .stage_flags(ShaderStageFlags::FRAGMENT),
                            DescriptorSetLayoutBinding::default()
                                .binding(7)
                                .descriptor_type(DescriptorType::INLINE_UNIFORM_BLOCK)
                                .descriptor_count(4)
                                .stage_flags(ShaderStageFlags::FRAGMENT),
                            DescriptorSetLayoutBinding::default()
                                .binding(8)
                                .descriptor_type(DescriptorType::INLINE_UNIFORM_BLOCK)
                                .descriptor_count(4)
                                .stage_flags(ShaderStageFlags::FRAGMENT),
                        ]),
                    None,
                )
                .unwrap()
        };
        let desc_layout_compute_vp = unsafe {
            device
                .create_descriptor_set_layout(
                    &DescriptorSetLayoutCreateInfo::default()
                        .flags(DescriptorSetLayoutCreateFlags::empty())
                        .bindings(&[DescriptorSetLayoutBinding::default()
                            .binding(0)
                            .descriptor_type(DescriptorType::UNIFORM_BUFFER)
                            .descriptor_count(1)
                            .stage_flags(ShaderStageFlags::COMPUTE)]),
                    None,
                )
                .unwrap()
        };
        let desc_layout_compute_depth = unsafe {
            device
                .create_descriptor_set_layout(
                    &DescriptorSetLayoutCreateInfo::default()
                        .flags(DescriptorSetLayoutCreateFlags::empty())
                        .bindings(&[DescriptorSetLayoutBinding::default()
                            .binding(0)
                            .descriptor_type(DescriptorType::SAMPLED_IMAGE)
                            .descriptor_count(1)
                            .stage_flags(ShaderStageFlags::COMPUTE)]),
                    None,
                )
                .unwrap()
        };
        let desc_layout_compute_color = unsafe {
            device
                .create_descriptor_set_layout(
                    &DescriptorSetLayoutCreateInfo::default()
                        .flags(DescriptorSetLayoutCreateFlags::empty())
                        .bindings(&[DescriptorSetLayoutBinding::default()
                            .binding(0)
                            .descriptor_type(DescriptorType::STORAGE_IMAGE)
                            .descriptor_count(1)
                            .stage_flags(ShaderStageFlags::COMPUTE)]),
                    None,
                )
                .unwrap()
        };
        let desc_layout_compute_particles = unsafe {
            device
                .create_descriptor_set_layout(
                    &DescriptorSetLayoutCreateInfo::default()
                        .flags(DescriptorSetLayoutCreateFlags::empty())
                        .bindings(&[DescriptorSetLayoutBinding::default()
                            .binding(0)
                            .descriptor_type(DescriptorType::STORAGE_BUFFER)
                            .descriptor_count(1)
                            .stage_flags(ShaderStageFlags::COMPUTE)]),
                    None,
                )
                .unwrap()
        };
        let desc_layout_compute_particle_count = unsafe {
            device
                .create_descriptor_set_layout(
                    &DescriptorSetLayoutCreateInfo::default()
                        .flags(DescriptorSetLayoutCreateFlags::empty())
                        .bindings(&[DescriptorSetLayoutBinding::default()
                            .binding(0)
                            .descriptor_type(DescriptorType::UNIFORM_BUFFER)
                            .descriptor_count(1)
                            .stage_flags(ShaderStageFlags::COMPUTE)]),
                    None,
                )
                .unwrap()
        };
        let desc_layout_compute_particle_depth = unsafe {
            device
                .create_descriptor_set_layout(
                    &DescriptorSetLayoutCreateInfo::default()
                        .flags(DescriptorSetLayoutCreateFlags::empty())
                        .bindings(&[DescriptorSetLayoutBinding::default()
                            .binding(0)
                            .descriptor_type(DescriptorType::STORAGE_BUFFER)
                            .descriptor_count(1)
                            .stage_flags(ShaderStageFlags::COMPUTE)]),
                    None,
                )
                .unwrap()
        };
        let module_pbr = create_shader_module!(&device, "pbr");
        let module_compute_physics = create_shader_module!(&device, "compute_physics");
        let module_compute_render_particles_to_depth =
            create_shader_module!(&device, "compute_render_particles_to_depth");
        let module_compute_render_particles =
            create_shader_module!(&device, "compute_render_particles");
        let pipeline_layout_pbr = unsafe {
            device
                .create_pipeline_layout(
                    &PipelineLayoutCreateInfo::default()
                        .set_layouts(&[desc_layout_vp, desc_layout_material])
                        .push_constant_ranges(&[PushConstantRange::default()
                            .stage_flags(ShaderStageFlags::VERTEX)
                            .offset(0)
                            .size(size_of::<[f32; 16]>() as u32)]),
                    None,
                )
                .unwrap()
        };
        let pipeline_layout_compute_physics = unsafe {
            device
                .create_pipeline_layout(
                    &PipelineLayoutCreateInfo::default()
                        .set_layouts(&[
                            desc_layout_compute_particles,
                            desc_layout_compute_particle_count,
                            desc_layout_compute_particles,
                        ])
                        .push_constant_ranges(&[]),
                    None,
                )
                .unwrap()
        };
        let pipeline_layout_compute_render_particles_to_depth = unsafe {
            device
                .create_pipeline_layout(
                    &PipelineLayoutCreateInfo::default()
                        .set_layouts(&[
                            desc_layout_compute_vp,
                            desc_layout_compute_particles,
                            desc_layout_compute_particle_count,
                            desc_layout_compute_depth,
                            desc_layout_compute_particle_depth,
                        ])
                        .push_constant_ranges(&[]),
                    None,
                )
                .unwrap()
        };
        let pipeline_layout_compute_render_particles = unsafe {
            device
                .create_pipeline_layout(
                    &PipelineLayoutCreateInfo::default()
                        .set_layouts(&[
                            desc_layout_compute_particles,
                            desc_layout_compute_particle_depth,
                            desc_layout_compute_color,
                        ])
                        .push_constant_ranges(&[]),
                    None,
                )
                .unwrap()
        };
        let graphics_pipelines = unsafe {
            device
                .create_graphics_pipelines(
                    PipelineCache::null(),
                    &[GraphicsPipelineCreateInfo::default()
                        .flags(PipelineCreateFlags::empty())
                        .stages(&[
                            PipelineShaderStageCreateInfo::default()
                                .flags(PipelineShaderStageCreateFlags::empty())
                                .stage(ShaderStageFlags::VERTEX)
                                .module(module_pbr)
                                .name(c"vertMain"),
                            PipelineShaderStageCreateInfo::default()
                                .flags(PipelineShaderStageCreateFlags::empty())
                                .stage(ShaderStageFlags::FRAGMENT)
                                .module(module_pbr)
                                .name(c"fragMain"),
                        ])
                        .vertex_input_state(
                            &PipelineVertexInputStateCreateInfo::default()
                                .flags(PipelineVertexInputStateCreateFlags::empty())
                                .vertex_binding_descriptions(&[
                                    VertexInputBindingDescription::default()
                                        .binding(0)
                                        .stride(size_of::<Pos3Norm3Tan4Tex2>() as u32)
                                        .input_rate(VertexInputRate::VERTEX),
                                ])
                                .vertex_attribute_descriptions(&[
                                    VertexInputAttributeDescription::default()
                                        .location(0)
                                        .binding(0)
                                        .format(Format::R32G32B32_SFLOAT)
                                        .offset(offset_of!(Pos3Norm3Tan4Tex2, pos) as u32),
                                    VertexInputAttributeDescription::default()
                                        .location(1)
                                        .binding(0)
                                        .format(Format::R32G32B32_SFLOAT)
                                        .offset(offset_of!(Pos3Norm3Tan4Tex2, normal) as u32),
                                    VertexInputAttributeDescription::default()
                                        .location(2)
                                        .binding(0)
                                        .format(Format::R32G32B32A32_SFLOAT)
                                        .offset(offset_of!(Pos3Norm3Tan4Tex2, tangent) as u32),
                                    VertexInputAttributeDescription::default()
                                        .location(3)
                                        .binding(0)
                                        .format(Format::R32G32_SFLOAT)
                                        .offset(offset_of!(Pos3Norm3Tan4Tex2, tex) as u32),
                                ]),
                        )
                        .input_assembly_state(
                            &PipelineInputAssemblyStateCreateInfo::default()
                                .flags(PipelineInputAssemblyStateCreateFlags::empty())
                                .topology(PrimitiveTopology::TRIANGLE_LIST)
                                .primitive_restart_enable(false),
                        )
                        .viewport_state(
                            &PipelineViewportStateCreateInfo::default()
                                .flags(PipelineViewportStateCreateFlags::empty())
                                .viewport_count(1)
                                .scissor_count(1),
                        )
                        .rasterization_state(
                            &PipelineRasterizationStateCreateInfo::default()
                                .flags(PipelineRasterizationStateCreateFlags::empty())
                                .depth_clamp_enable(false)
                                .rasterizer_discard_enable(false)
                                .polygon_mode(PolygonMode::FILL)
                                .cull_mode(CullModeFlags::BACK)
                                .front_face(FrontFace::COUNTER_CLOCKWISE)
                                .depth_bias_enable(false)
                                .line_width(1.0),
                        )
                        .multisample_state(
                            &PipelineMultisampleStateCreateInfo::default()
                                .flags(PipelineMultisampleStateCreateFlags::empty())
                                .rasterization_samples(SampleCountFlags::TYPE_1)
                                .sample_shading_enable(false),
                        )
                        .depth_stencil_state(
                            &PipelineDepthStencilStateCreateInfo::default()
                                .flags(PipelineDepthStencilStateCreateFlags::empty())
                                .depth_test_enable(true)
                                .depth_write_enable(true)
                                .depth_compare_op(CompareOp::LESS)
                                .depth_bounds_test_enable(false)
                                .stencil_test_enable(false),
                        )
                        .color_blend_state(
                            &PipelineColorBlendStateCreateInfo::default()
                                .flags(PipelineColorBlendStateCreateFlags::empty())
                                .logic_op_enable(false)
                                .logic_op(LogicOp::CLEAR)
                                .attachments(&[PipelineColorBlendAttachmentState::default()
                                    .blend_enable(false)
                                    .src_color_blend_factor(BlendFactor::SRC_ALPHA)
                                    .dst_color_blend_factor(BlendFactor::ONE_MINUS_SRC_ALPHA)
                                    .color_blend_op(BlendOp::ADD)
                                    .src_alpha_blend_factor(BlendFactor::ONE)
                                    .dst_alpha_blend_factor(BlendFactor::ONE_MINUS_SRC_ALPHA)
                                    .alpha_blend_op(BlendOp::ADD)
                                    .color_write_mask(ColorComponentFlags::RGBA)]),
                        )
                        .dynamic_state(
                            &PipelineDynamicStateCreateInfo::default()
                                .flags(PipelineDynamicStateCreateFlags::empty())
                                .dynamic_states(&[DynamicState::VIEWPORT, DynamicState::SCISSOR]),
                        )
                        .layout(pipeline_layout_pbr)
                        .push_next(
                            &mut PipelineRenderingCreateInfo::default()
                                .color_attachment_formats(&[Format::R8G8B8A8_SRGB])
                                .depth_attachment_format(Format::D32_SFLOAT),
                        )],
                    None,
                )
                .unwrap()
        };
        let pipeline_pbr = graphics_pipelines[0];
        let compute_pipelines = unsafe {
            device
                .create_compute_pipelines(
                    PipelineCache::null(),
                    &[
                        ComputePipelineCreateInfo::default()
                            .flags(PipelineCreateFlags::empty())
                            .stage(
                                PipelineShaderStageCreateInfo::default()
                                    .flags(PipelineShaderStageCreateFlags::empty())
                                    .stage(ShaderStageFlags::COMPUTE)
                                    .module(module_compute_physics)
                                    .name(c"main"),
                            )
                            .layout(pipeline_layout_compute_physics),
                        ComputePipelineCreateInfo::default()
                            .flags(PipelineCreateFlags::empty())
                            .stage(
                                PipelineShaderStageCreateInfo::default()
                                    .flags(PipelineShaderStageCreateFlags::empty())
                                    .stage(ShaderStageFlags::COMPUTE)
                                    .module(module_compute_render_particles_to_depth)
                                    .name(c"main"),
                            )
                            .layout(pipeline_layout_compute_render_particles_to_depth),
                        ComputePipelineCreateInfo::default()
                            .flags(PipelineCreateFlags::empty())
                            .stage(
                                PipelineShaderStageCreateInfo::default()
                                    .flags(PipelineShaderStageCreateFlags::empty())
                                    .stage(ShaderStageFlags::COMPUTE)
                                    .module(module_compute_render_particles)
                                    .name(c"main"),
                            )
                            .layout(pipeline_layout_compute_render_particles),
                    ],
                    None,
                )
                .unwrap()
        };
        let pipeline_compute_physics = compute_pipelines[0];
        let pipeline_compute_render_particles_to_depth = compute_pipelines[1];
        let pipeline_compute_render_particles = compute_pipelines[2];
        unsafe {
            device.destroy_shader_module(module_pbr, None);
            device.destroy_shader_module(module_compute_physics, None);
            device.destroy_shader_module(module_compute_render_particles_to_depth, None);
            device.destroy_shader_module(module_compute_render_particles, None);
        };
        let sampler = unsafe {
            device
                .create_sampler(
                    &SamplerCreateInfo::default()
                        .flags(SamplerCreateFlags::empty())
                        .mag_filter(Filter::LINEAR)
                        .min_filter(Filter::LINEAR)
                        .mipmap_mode(SamplerMipmapMode::LINEAR)
                        .address_mode_u(SamplerAddressMode::REPEAT)
                        .address_mode_v(SamplerAddressMode::REPEAT)
                        .address_mode_w(SamplerAddressMode::REPEAT)
                        .mip_lod_bias(0.0)
                        .anisotropy_enable(config.enable_sampler_anisotropy)
                        .max_anisotropy(props.limits.max_sampler_anisotropy)
                        .compare_enable(false)
                        .compare_op(CompareOp::ALWAYS)
                        .min_lod(0.0)
                        .max_lod(0.0)
                        .border_color(BorderColor::INT_OPAQUE_WHITE)
                        .unnormalized_coordinates(false),
                    None,
                )
                .unwrap()
        };
        let desc_pool = unsafe {
            device
                .create_descriptor_pool(
                    &DescriptorPoolCreateInfo::default()
                        .flags(DescriptorPoolCreateFlags::empty())
                        // .max_sets(render_preset.max_flight_frames + 2)
                        .max_sets(1024)
                        .pool_sizes(&[
                            DescriptorPoolSize::default()
                                .ty(DescriptorType::UNIFORM_BUFFER)
                                .descriptor_count(1024),
                            DescriptorPoolSize::default()
                                .ty(DescriptorType::COMBINED_IMAGE_SAMPLER)
                                // .descriptor_count(2),
                                .descriptor_count(1024),
                            DescriptorPoolSize::default()
                                .ty(DescriptorType::INLINE_UNIFORM_BLOCK)
                                .descriptor_count(1024),
                            DescriptorPoolSize::default()
                                .ty(DescriptorType::SAMPLED_IMAGE)
                                .descriptor_count(1024),
                            DescriptorPoolSize::default()
                                .ty(DescriptorType::STORAGE_BUFFER)
                                .descriptor_count(1024),
                            DescriptorPoolSize::default()
                                .ty(DescriptorType::STORAGE_IMAGE)
                                .descriptor_count(1024),
                        ])
                        .push_next(
                            &mut DescriptorPoolInlineUniformBlockCreateInfo::default()
                                .max_inline_uniform_block_bindings(1024),
                        ),
                    None,
                )
                .unwrap()
        };
        let uniform_bufs_vp = array::from_fn(|_| {
            AllocatedBuffer::new(
                device,
                allocator,
                size_of::<UniformVP>() as DeviceSize,
                BufferUsageFlags::UNIFORM_BUFFER,
                MemoryLocation::CpuToGpu,
                true,
            )
        });
        let mut swapchain_image_views_storage = Vec::with_capacity(swapchain_images.len());
        for image in swapchain_images {
            swapchain_image_views_storage.push(unsafe {
                device
                    .create_image_view(
                        &ImageViewCreateInfo::default()
                            .flags(ImageViewCreateFlags::empty())
                            .image(*image)
                            .view_type(ImageViewType::TYPE_2D)
                            .format(Format::R8G8B8A8_UNORM)
                            .components(ComponentMapping::default())
                            .subresource_range(
                                ImageSubresourceRange::default()
                                    .aspect_mask(ImageAspectFlags::COLOR)
                                    .base_mip_level(0)
                                    .level_count(1)
                                    .base_array_layer(0)
                                    .layer_count(1),
                            )
                            .push_next(
                                &mut ImageViewUsageCreateInfo::default()
                                    .usage(ImageUsageFlags::STORAGE),
                            ),
                        None,
                    )
                    .unwrap()
            });
        }
        let mut storage_bufs_particles = array::from_fn(|_| {
            AllocatedBuffer::new(
                device,
                allocator,
                (config.max_particle_count * size_of::<Particle>() as u32) as DeviceSize,
                BufferUsageFlags::STORAGE_BUFFER | BufferUsageFlags::TRANSFER_DST,
                MemoryLocation::GpuOnly,
                false,
            )
        });
        let mut rng = rand::rng();
        let particles = Vec::from_fn(config.max_particle_count as usize, |i| Particle {
            pos_radius: [
                (i % 64) as f32 * 0.1,
                (i % 4096 / 64) as f32 * 0.1 - 0.5,
                (i / 4096) as f32 * 0.1,
                rng.random_range(0.01..0.03),
            ],
            color: [
                rng.random_range(0.0..1.0),
                rng.random_range(0.0..1.0),
                rng.random_range(0.0..1.0),
                1.0,
            ],
        });
        storage_bufs_particles[0].send_data_to_gpu(
            device,
            cmd,
            allocator,
            on_finish,
            bytemuck::cast_slice(&particles),
            0,
        );
        let mut uniform_storage_bufs_particle_count = array::from_fn(|_| {
            AllocatedBuffer::new(
                device,
                allocator,
                size_of::<u32>() as DeviceSize,
                BufferUsageFlags::STORAGE_BUFFER
                    | BufferUsageFlags::UNIFORM_BUFFER
                    | BufferUsageFlags::TRANSFER_DST,
                MemoryLocation::GpuOnly,
                false,
            )
        });
        uniform_storage_bufs_particle_count[0].send_data_to_gpu(
            device,
            cmd,
            allocator,
            on_finish,
            bytemuck::cast_slice(&[config.max_particle_count]),
            0,
        );
        let storage_bufs_particle_depth = array::from_fn(|_| {
            AllocatedBuffer::new(
                device,
                allocator,
                (swapchain_extend.width * swapchain_extend.height * 8) as DeviceSize,
                BufferUsageFlags::STORAGE_BUFFER | BufferUsageFlags::TRANSFER_DST,
                MemoryLocation::GpuOnly,
                false,
            )
        });
        let image_white = ViewedImage::from_mono_color(
            &device,
            cmd,
            allocator,
            on_finish,
            &[255, 255, 255, 255],
            ImageUsageFlags::TRANSFER_DST | ImageUsageFlags::SAMPLED,
            Format::R8G8B8A8_UNORM,
        );
        let image_black = ViewedImage::from_mono_color(
            &device,
            cmd,
            allocator,
            on_finish,
            &[0, 0, 0, 0],
            ImageUsageFlags::TRANSFER_DST | ImageUsageFlags::SAMPLED,
            Format::R8G8B8A8_UNORM,
        );
        let image_normal_default = ViewedImage::from_mono_color(
            &device,
            cmd,
            allocator,
            on_finish,
            &[128, 128, 255, 255],
            ImageUsageFlags::TRANSFER_DST | ImageUsageFlags::SAMPLED,
            Format::R8G8B8A8_UNORM,
        );
        let desc_material_default = unsafe {
            device
                .allocate_descriptor_sets(
                    &DescriptorSetAllocateInfo::default()
                        .descriptor_pool(desc_pool)
                        .set_layouts(&[desc_layout_material]),
                )
                .unwrap()[0]
        };
        unsafe {
            device.update_descriptor_sets(
                &[
                    WriteDescriptorSet::default()
                        .dst_set(desc_material_default)
                        .dst_binding(0)
                        .dst_array_element(0)
                        .descriptor_type(DescriptorType::COMBINED_IMAGE_SAMPLER)
                        .image_info(&[DescriptorImageInfo::default()
                            .sampler(sampler)
                            .image_view(image_white.view())
                            .image_layout(ImageLayout::SHADER_READ_ONLY_OPTIMAL)]),
                    WriteDescriptorSet::default()
                        .dst_set(desc_material_default)
                        .dst_binding(1)
                        .dst_array_element(0)
                        .descriptor_type(DescriptorType::COMBINED_IMAGE_SAMPLER)
                        .image_info(&[DescriptorImageInfo::default()
                            .sampler(sampler)
                            .image_view(image_white.view())
                            .image_layout(ImageLayout::SHADER_READ_ONLY_OPTIMAL)]),
                    WriteDescriptorSet::default()
                        .dst_set(desc_material_default)
                        .dst_binding(2)
                        .dst_array_element(0)
                        .descriptor_type(DescriptorType::COMBINED_IMAGE_SAMPLER)
                        .image_info(&[DescriptorImageInfo::default()
                            .sampler(sampler)
                            .image_view(image_normal_default.view())
                            .image_layout(ImageLayout::SHADER_READ_ONLY_OPTIMAL)]),
                    WriteDescriptorSet::default()
                        .dst_set(desc_material_default)
                        .dst_binding(3)
                        .dst_array_element(0)
                        .descriptor_type(DescriptorType::COMBINED_IMAGE_SAMPLER)
                        .image_info(&[DescriptorImageInfo::default()
                            .sampler(sampler)
                            .image_view(image_white.view())
                            .image_layout(ImageLayout::SHADER_READ_ONLY_OPTIMAL)]),
                    WriteDescriptorSet::default()
                        .dst_set(desc_material_default)
                        .dst_binding(4)
                        .dst_array_element(0)
                        .descriptor_type(DescriptorType::COMBINED_IMAGE_SAMPLER)
                        .image_info(&[DescriptorImageInfo::default()
                            .sampler(sampler)
                            .image_view(image_black.view())
                            .image_layout(ImageLayout::SHADER_READ_ONLY_OPTIMAL)]),
                    WriteDescriptorSet::default()
                        .dst_set(desc_material_default)
                        .dst_binding(5)
                        .dst_array_element(0)
                        .descriptor_count(16)
                        .descriptor_type(DescriptorType::INLINE_UNIFORM_BLOCK)
                        .push_next(
                            &mut WriteDescriptorSetInlineUniformBlock::default()
                                .data(bytemuck::cast_slice(&[1.0f32, 1.0, 1.0, 1.0])),
                        ),
                    WriteDescriptorSet::default()
                        .dst_set(desc_material_default)
                        .dst_binding(6)
                        .dst_array_element(0)
                        .descriptor_count(8)
                        .descriptor_type(DescriptorType::INLINE_UNIFORM_BLOCK)
                        .push_next(
                            &mut WriteDescriptorSetInlineUniformBlock::default()
                                .data(bytemuck::cast_slice(&[1.0f32, 1.0])),
                        ),
                    WriteDescriptorSet::default()
                        .dst_set(desc_material_default)
                        .dst_binding(7)
                        .dst_array_element(0)
                        .descriptor_count(4)
                        .descriptor_type(DescriptorType::INLINE_UNIFORM_BLOCK)
                        .push_next(
                            &mut WriteDescriptorSetInlineUniformBlock::default()
                                .data(bytemuck::cast_slice(&[1.0f32])),
                        ),
                    WriteDescriptorSet::default()
                        .dst_set(desc_material_default)
                        .dst_binding(8)
                        .dst_array_element(0)
                        .descriptor_count(4)
                        .descriptor_type(DescriptorType::INLINE_UNIFORM_BLOCK)
                        .push_next(
                            &mut WriteDescriptorSetInlineUniformBlock::default()
                                .data(bytemuck::cast_slice(&[1.0f32])),
                        ),
                ],
                &[],
            );
        }
        let vertices = [
            Pos3Norm3Tan4Tex2::new(-0.5, -0.5, -0.5),
            Pos3Norm3Tan4Tex2::new(0.5, -0.5, -0.5),
            Pos3Norm3Tan4Tex2::new(-0.5, -0.5, 0.5),
            Pos3Norm3Tan4Tex2::new(0.5, -0.5, 0.5),
            Pos3Norm3Tan4Tex2::new(-0.5, 0.5, -0.5),
            Pos3Norm3Tan4Tex2::new(0.5, 0.5, -0.5),
            Pos3Norm3Tan4Tex2::new(-0.5, 0.5, 0.5),
            Pos3Norm3Tan4Tex2::new(0.5, 0.5, 0.5),
        ];
        let indices = [
            2, 0, 3, 0, 1, 3, 6, 2, 7, 2, 3, 7, 4, 0, 6, 0, 2, 6, 7, 3, 5, 3, 1, 5, 5, 1, 4, 1, 0,
            4, 4, 6, 5, 6, 7, 5,
        ];
        let vi_cube = VIBuffer::new(
            device,
            cmd,
            allocator,
            on_finish,
            bytemuck::cast_slice(&vertices),
            &indices,
            false,
        );
        let vertices = [
            Pos3Norm3Tan4Tex2::from_pos_tex(-0.5, 0.0, -0.5, 0.0, 0.0),
            Pos3Norm3Tan4Tex2::from_pos_tex(0.5, 0.0, -0.5, 1.0, 0.0),
            Pos3Norm3Tan4Tex2::from_pos_tex(-0.5, 0.0, 0.5, 0.0, 1.0),
            Pos3Norm3Tan4Tex2::from_pos_tex(0.5, 0.0, 0.5, 1.0, 1.0),
        ];
        let indices = [0, 2, 1, 2, 3, 1];
        let vi_square = VIBuffer::new(
            device,
            cmd,
            allocator,
            on_finish,
            bytemuck::cast_slice(&vertices),
            &indices,
            false,
        );
        let image_uv = ViewedImage::from_bc_bytes(
            &device,
            cmd,
            allocator,
            on_finish,
            include_bytes_aligned!(4, concat!(env!("OUT_DIR"), "/uv.bc7")),
            ImageUsageFlags::TRANSFER_DST | ImageUsageFlags::SAMPLED,
        );
        let desc_material_ground = unsafe {
            device
                .allocate_descriptor_sets(
                    &DescriptorSetAllocateInfo::default()
                        .descriptor_pool(desc_pool)
                        .set_layouts(&[desc_layout_material]),
                )
                .unwrap()[0]
        };
        let v = unsafe {
            device
                .allocate_descriptor_sets(
                    &DescriptorSetAllocateInfo::default()
                        .descriptor_pool(desc_pool)
                        .set_layouts(&[desc_layout_vp; 2]),
                )
                .unwrap()
        };
        let desc_uniform_bufs_vp = [v[0], v[1]];
        let v = unsafe {
            device
                .allocate_descriptor_sets(
                    &DescriptorSetAllocateInfo::default()
                        .descriptor_pool(desc_pool)
                        .set_layouts(&[desc_layout_compute_vp; 2]),
                )
                .unwrap()
        };
        let desc_compute_uniform_bufs_vp = [v[0], v[1]];
        let v = unsafe {
            device
                .allocate_descriptor_sets(
                    &DescriptorSetAllocateInfo::default()
                        .descriptor_pool(desc_pool)
                        .set_layouts(&[desc_layout_compute_particle_count; 2]),
                )
                .unwrap()
        };
        let desc_compute_uniform_bufs_particle_count = [v[0], v[1]];
        let desc_compute_swapchain_images = unsafe {
            device
                .allocate_descriptor_sets(
                    &DescriptorSetAllocateInfo::default()
                        .descriptor_pool(desc_pool)
                        .set_layouts(&vec![desc_layout_compute_color; swapchain_images.len()]),
                )
                .unwrap()
        };
        let v = unsafe {
            device
                .allocate_descriptor_sets(
                    &DescriptorSetAllocateInfo::default()
                        .descriptor_pool(desc_pool)
                        .set_layouts(&[desc_layout_compute_depth; 2]),
                )
                .unwrap()
        };
        let desc_compute_depth_images = [v[0], v[1]];
        let v = unsafe {
            device
                .allocate_descriptor_sets(
                    &DescriptorSetAllocateInfo::default()
                        .descriptor_pool(desc_pool)
                        .set_layouts(&[desc_layout_compute_particles; 2]),
                )
                .unwrap()
        };
        let desc_compute_storage_bufs_particles = [v[0], v[1]];
        let v = unsafe {
            device
                .allocate_descriptor_sets(
                    &DescriptorSetAllocateInfo::default()
                        .descriptor_pool(desc_pool)
                        .set_layouts(&[desc_layout_compute_particle_depth; 2]),
                )
                .unwrap()
        };
        let desc_compute_storage_bufs_particle_depth = [v[0], v[1]];
        unsafe {
            device.update_descriptor_sets(
                &[
                    WriteDescriptorSet::default()
                        .dst_set(desc_material_ground)
                        .dst_binding(0)
                        .dst_array_element(0)
                        .descriptor_type(DescriptorType::COMBINED_IMAGE_SAMPLER)
                        .image_info(&[DescriptorImageInfo::default()
                            .sampler(sampler)
                            .image_view(image_uv.view())
                            .image_layout(ImageLayout::SHADER_READ_ONLY_OPTIMAL)]),
                    WriteDescriptorSet::default()
                        .dst_set(desc_material_ground)
                        .dst_binding(1)
                        .dst_array_element(0)
                        .descriptor_type(DescriptorType::COMBINED_IMAGE_SAMPLER)
                        .image_info(&[DescriptorImageInfo::default()
                            .sampler(sampler)
                            .image_view(image_white.view())
                            .image_layout(ImageLayout::SHADER_READ_ONLY_OPTIMAL)]),
                    WriteDescriptorSet::default()
                        .dst_set(desc_material_ground)
                        .dst_binding(2)
                        .dst_array_element(0)
                        .descriptor_type(DescriptorType::COMBINED_IMAGE_SAMPLER)
                        .image_info(&[DescriptorImageInfo::default()
                            .sampler(sampler)
                            .image_view(image_normal_default.view())
                            .image_layout(ImageLayout::SHADER_READ_ONLY_OPTIMAL)]),
                    WriteDescriptorSet::default()
                        .dst_set(desc_material_ground)
                        .dst_binding(3)
                        .dst_array_element(0)
                        .descriptor_type(DescriptorType::COMBINED_IMAGE_SAMPLER)
                        .image_info(&[DescriptorImageInfo::default()
                            .sampler(sampler)
                            .image_view(image_white.view())
                            .image_layout(ImageLayout::SHADER_READ_ONLY_OPTIMAL)]),
                    WriteDescriptorSet::default()
                        .dst_set(desc_material_ground)
                        .dst_binding(4)
                        .dst_array_element(0)
                        .descriptor_type(DescriptorType::COMBINED_IMAGE_SAMPLER)
                        .image_info(&[DescriptorImageInfo::default()
                            .sampler(sampler)
                            .image_view(image_black.view())
                            .image_layout(ImageLayout::SHADER_READ_ONLY_OPTIMAL)]),
                    WriteDescriptorSet::default()
                        .dst_set(desc_material_ground)
                        .dst_binding(5)
                        .dst_array_element(0)
                        .descriptor_count(16)
                        .descriptor_type(DescriptorType::INLINE_UNIFORM_BLOCK)
                        .push_next(
                            &mut WriteDescriptorSetInlineUniformBlock::default()
                                .data(bytemuck::cast_slice(&[1.0f32, 1.0, 1.0, 1.0])),
                        ),
                    WriteDescriptorSet::default()
                        .dst_set(desc_material_ground)
                        .dst_binding(6)
                        .dst_array_element(0)
                        .descriptor_count(8)
                        .descriptor_type(DescriptorType::INLINE_UNIFORM_BLOCK)
                        .push_next(
                            &mut WriteDescriptorSetInlineUniformBlock::default()
                                .data(bytemuck::cast_slice(&[1.0f32, 1.0])),
                        ),
                    WriteDescriptorSet::default()
                        .dst_set(desc_material_ground)
                        .dst_binding(7)
                        .dst_array_element(0)
                        .descriptor_count(4)
                        .descriptor_type(DescriptorType::INLINE_UNIFORM_BLOCK)
                        .push_next(
                            &mut WriteDescriptorSetInlineUniformBlock::default()
                                .data(bytemuck::cast_slice(&[1.0f32])),
                        ),
                    WriteDescriptorSet::default()
                        .dst_set(desc_material_ground)
                        .dst_binding(8)
                        .dst_array_element(0)
                        .descriptor_count(4)
                        .descriptor_type(DescriptorType::INLINE_UNIFORM_BLOCK)
                        .push_next(
                            &mut WriteDescriptorSetInlineUniformBlock::default()
                                .data(bytemuck::cast_slice(&[1.0f32])),
                        ),
                ],
                &[],
            );
            for i in 0..2 {
                device.update_descriptor_sets(
                    &[
                        WriteDescriptorSet::default()
                            .dst_set(desc_uniform_bufs_vp[i])
                            .dst_binding(0)
                            .dst_array_element(0)
                            .descriptor_type(DescriptorType::UNIFORM_BUFFER)
                            .buffer_info(&[DescriptorBufferInfo::default()
                                .buffer(uniform_bufs_vp[i].buffer())
                                .offset(0)
                                .range(size_of::<UniformVP>() as DeviceSize)]),
                        WriteDescriptorSet::default()
                            .dst_set(desc_compute_uniform_bufs_vp[i])
                            .dst_binding(0)
                            .dst_array_element(0)
                            .descriptor_type(DescriptorType::UNIFORM_BUFFER)
                            .buffer_info(&[DescriptorBufferInfo::default()
                                .buffer(uniform_bufs_vp[i].buffer())
                                .offset(0)
                                .range(size_of::<UniformVP>() as DeviceSize)]),
                        WriteDescriptorSet::default()
                            .dst_set(desc_compute_uniform_bufs_particle_count[i])
                            .dst_binding(0)
                            .dst_array_element(0)
                            .descriptor_type(DescriptorType::UNIFORM_BUFFER)
                            .buffer_info(&[DescriptorBufferInfo::default()
                                .buffer(uniform_storage_bufs_particle_count[i].buffer())
                                .offset(0)
                                .range(size_of::<u32>() as DeviceSize)]),
                        WriteDescriptorSet::default()
                            .dst_set(desc_compute_depth_images[i])
                            .dst_binding(0)
                            .dst_array_element(0)
                            .descriptor_type(DescriptorType::SAMPLED_IMAGE)
                            .image_info(&[DescriptorImageInfo::default()
                                .sampler(sampler)
                                .image_view(depth_image_views[i])
                                .image_layout(ImageLayout::SHADER_READ_ONLY_OPTIMAL)]),
                        WriteDescriptorSet::default()
                            .dst_set(desc_compute_storage_bufs_particles[i])
                            .dst_binding(0)
                            .dst_array_element(0)
                            .descriptor_type(DescriptorType::STORAGE_BUFFER)
                            .buffer_info(&[DescriptorBufferInfo::default()
                                .buffer(storage_bufs_particles[i].buffer())
                                .offset(0)
                                .range(
                                    (config.max_particle_count * size_of::<Particle>() as u32)
                                        as DeviceSize,
                                )]),
                        WriteDescriptorSet::default()
                            .dst_set(desc_compute_storage_bufs_particle_depth[i])
                            .dst_binding(0)
                            .dst_array_element(0)
                            .descriptor_type(DescriptorType::STORAGE_BUFFER)
                            .buffer_info(&[DescriptorBufferInfo::default()
                                .buffer(storage_bufs_particle_depth[i].buffer())
                                .offset(0)
                                .range(
                                    (swapchain_extend.width * swapchain_extend.height * 8)
                                        as DeviceSize,
                                )]),
                    ],
                    &[],
                );
            }
            for i in 0..swapchain_images.len() {
                device.update_descriptor_sets(
                    &[WriteDescriptorSet::default()
                        .dst_set(desc_compute_swapchain_images[i])
                        .dst_binding(0)
                        .dst_array_element(0)
                        .descriptor_type(DescriptorType::STORAGE_IMAGE)
                        .image_info(&[DescriptorImageInfo::default()
                            .sampler(sampler)
                            .image_view(swapchain_image_views_storage[i])
                            .image_layout(ImageLayout::GENERAL)])],
                    &[],
                );
            }
        }
        Self {
            desc_layout_vp,
            desc_layout_material,
            desc_layout_compute_vp,
            desc_layout_compute_depth,
            desc_layout_compute_color,
            desc_layout_compute_particles,
            desc_layout_compute_particle_count,
            desc_layout_compute_particle_depth,
            pipeline_layout_pbr,
            pipeline_layout_compute_physics,
            pipeline_layout_compute_render_particles_to_depth,
            pipeline_layout_compute_render_particles,
            pipeline_pbr,
            pipeline_compute_physics,
            pipeline_compute_render_particles_to_depth,
            pipeline_compute_render_particles,
            sampler,
            desc_pool,
            uniform_bufs_vp,
            uniform_storage_bufs_particle_count,
            swapchain_image_views_storage,
            storage_bufs_particles,
            storage_bufs_particle_depth,
            image_white,
            image_black,
            image_normal_default,
            desc_material_default,
            vi_cube,
            vi_square,
            image_uv,
            desc_material_ground,
            desc_uniform_bufs_vp,
            desc_compute_uniform_bufs_vp,
            desc_compute_uniform_bufs_particle_count,
            desc_compute_swapchain_images,
            desc_compute_depth_images,
            desc_compute_storage_bufs_particles,
            desc_compute_storage_bufs_particle_depth,
        }
    }

    pub fn clean(&mut self, device: &Device, allocator: &mut Allocator) {
        self.image_white.destroy(device, allocator);
        self.image_black.destroy(device, allocator);
        self.image_normal_default.destroy(device, allocator);
        self.vi_cube.destroy(device, allocator);
        self.vi_square.destroy(device, allocator);
        self.image_uv.destroy(device, allocator);

        for e in &mut self.uniform_bufs_vp {
            e.destroy(device, allocator);
        }
        for e in &mut self.uniform_storage_bufs_particle_count {
            e.destroy(device, allocator);
        }
        unsafe {
            for e in &self.swapchain_image_views_storage {
                device.destroy_image_view(*e, None);
            }
        }
        for e in &mut self.storage_bufs_particles {
            e.destroy(device, allocator);
        }
        for e in &mut self.storage_bufs_particle_depth {
            e.destroy(device, allocator);
        }

        unsafe {
            device.destroy_descriptor_pool(self.desc_pool, None);
            device.destroy_sampler(self.sampler, None);
            device.destroy_pipeline(self.pipeline_pbr, None);
            device.destroy_pipeline(self.pipeline_compute_physics, None);
            device.destroy_pipeline(self.pipeline_compute_render_particles_to_depth, None);
            device.destroy_pipeline(self.pipeline_compute_render_particles, None);
            device.destroy_pipeline_layout(self.pipeline_layout_pbr, None);
            device.destroy_pipeline_layout(self.pipeline_layout_compute_physics, None);
            device.destroy_pipeline_layout(
                self.pipeline_layout_compute_render_particles_to_depth,
                None,
            );
            device.destroy_pipeline_layout(self.pipeline_layout_compute_render_particles, None);
            device.destroy_descriptor_set_layout(self.desc_layout_vp, None);
            device.destroy_descriptor_set_layout(self.desc_layout_material, None);
            device.destroy_descriptor_set_layout(self.desc_layout_compute_vp, None);
            device.destroy_descriptor_set_layout(self.desc_layout_compute_depth, None);
            device.destroy_descriptor_set_layout(self.desc_layout_compute_color, None);
            device.destroy_descriptor_set_layout(self.desc_layout_compute_particles, None);
            device.destroy_descriptor_set_layout(self.desc_layout_compute_particle_count, None);
            device.destroy_descriptor_set_layout(self.desc_layout_compute_particle_depth, None);
        }
    }
}
