use crate::assets_loader::AssetsLoader;
use crate::config_loader::ConfigLoader;
use crate::vulkan_helper;
use crate::vulkan_helper::CallbackCollector;
use crate::wrappers::gpu_image::GpuImage;
use crate::wrappers::pods::PushDataModelTarget;
use ash::vk::{
    AccessFlags2, AttachmentLoadOp, AttachmentStoreOp, ClearColorValue, ClearDepthStencilValue,
    ClearValue, CommandBuffer, CommandBufferAllocateInfo, CommandBufferBeginInfo,
    CommandBufferLevel, CommandBufferSubmitInfo, CommandBufferUsageFlags, CommandPool,
    CommandPoolCreateFlags, CommandPoolCreateInfo, DependencyFlags, DependencyInfo, Extent2D,
    Fence, FenceCreateFlags, FenceCreateInfo, Image, ImageAspectFlags, ImageLayout,
    ImageMemoryBarrier2, ImageSubresourceRange, ImageView, Offset2D, PhysicalDevice,
    PhysicalDeviceProperties, PipelineBindPoint, PipelineStageFlags2, PresentInfoKHR, Queue,
    Rect2D, RenderingAttachmentInfo, RenderingInfo, Semaphore, SemaphoreCreateFlags,
    SemaphoreCreateInfo, SemaphoreSubmitInfo, ShaderStageFlags, SubmitFlags, SubmitInfo2,
    SurfaceFormatKHR, SurfaceKHR, SwapchainKHR, Viewport,
};
use ash::{Device, khr, vk};
use glam::camera::rh;
use glam::{Mat4, Vec3};
use glfw::{
    ClientApiHint, Glfw, GlfwReceiver, PWindow, WindowEvent, WindowHint, WindowMode, fail_on_errors,
};
use gpu_allocator::vulkan::Allocator;
use std::error::Error;
use std::mem::offset_of;

pub const MIN_WIDTH: u32 = 640;
pub const MIN_HEIGHT: u32 = 480;

pub struct GpuHandler {
    glfw: Glfw,
    window: PWindow,
    event_handle: GlfwReceiver<(f64, WindowEvent)>,
    vulkan: ash::Instance,
    surface: SurfaceKHR,
    surface_loader: khr::surface::Instance,
    phy_dev: PhysicalDevice,
    phy_dev_props: PhysicalDeviceProperties,
    device: Device,
    graphics_queue: Queue,
    present_queue: Queue,
    compute_queue: Queue,
    graphics_queue_family: u32,
    present_queue_family: u32,
    compute_queue_family: u32,
    swapchain: SwapchainKHR,
    swapchain_device: khr::swapchain::Device,
    swapchain_extent: Extent2D,
    surface_format: SurfaceFormatKHR,
    swapchain_images: Vec<Image>,
    swapchain_image_views: Vec<ImageView>,
    cmd_pool: CommandPool,
    cmd_buf_bootstrap: CommandBuffer,
    cmd_bufs_physics: Vec<CommandBuffer>,
    cmd_bufs_render_terrain: Vec<CommandBuffer>,
    cmd_bufs_render_particles: Vec<CommandBuffer>,
    sems_ready_for_render: Vec<Semaphore>,
    sems_physics_complete: Vec<Semaphore>,
    sems_render_terrain_complete: Vec<Semaphore>,
    sems_image_ready_for_present: Vec<Semaphore>,
    fences_draw_complete: Vec<Fence>,
    allocator: Option<Allocator>,
    depth_images: Vec<GpuImage>,
    depth_image_views: Vec<ImageView>,
    should_recreate_swapchain: bool,
    flight_frame_index: usize,
    assets_loader: AssetsLoader,
    frame_count: u64,
    last_frame_time: f32,
    camera_pos: Vec3,
    camera_pitch: f32,
    camera_yaw: f32,
    last_mouse_x: f32,
    last_mouse_y: f32,
}

impl GpuHandler {
    pub fn create(config: &ConfigLoader) -> Self {
        let mut glfw = glfw::init(fail_on_errors!()).expect("Failed to init Glfw");
        glfw.window_hint(WindowHint::Visible(true));
        glfw.window_hint(WindowHint::ClientApi(ClientApiHint::NoApi));
        let (mut window, event_handle) = glfw.with_primary_monitor(|glfw, monitor| {
            glfw.create_window(
                MIN_WIDTH,
                MIN_HEIGHT,
                "Flintstone",
                monitor.map_or(WindowMode::Windowed, |monitor| {
                    WindowMode::FullScreen(monitor)
                }),
            )
            .expect("Failed to create GLFW window.")
        });
        window.set_size_limits(Some(MIN_WIDTH), Some(MIN_HEIGHT), None, None);
        window.set_framebuffer_size_polling(true);
        window.set_key_polling(true);
        window.set_cursor_mode(glfw::CursorMode::Disabled);

        let (vulkan, surface, surface_loader) =
            vulkan_helper::create_vulkan(&window, c"Flintstone", crate::APP_VERSION)
                .expect("Failed to create Vulkan instance");
        let (phy_dev, phy_dev_props) = vulkan_helper::choose_physical_device(&vulkan)
            .expect("Failed to choose physical device");
        let (
            device,
            (graphics_queue, graphics_queue_family),
            (present_queue, present_queue_family),
            _,
            compute,
        ) = vulkan_helper::create_device(&vulkan, phy_dev, &surface_loader, surface, false, true)
            .expect("Failed to create device");
        let (compute_queue, compute_queue_family) = compute.unwrap();
        let (
            swapchain,
            swapchain_device,
            swapchain_extent,
            surface_format,
            swapchain_images,
            swapchain_image_views,
        ) = vulkan_helper::create_swapchain(
            &vulkan,
            phy_dev,
            &device,
            &surface_loader,
            surface,
            &window,
        )
        .expect("Failed to create swapchain");
        let cmd_pool = unsafe {
            device
                .create_command_pool(
                    &CommandPoolCreateInfo::default()
                        .flags(
                            CommandPoolCreateFlags::TRANSIENT
                                | CommandPoolCreateFlags::RESET_COMMAND_BUFFER,
                        )
                        .queue_family_index(graphics_queue_family),
                    None,
                )
                .unwrap()
        };
        let mut cmd_bufs = unsafe {
            device
                .allocate_command_buffers(
                    &CommandBufferAllocateInfo::default()
                        .command_pool(cmd_pool)
                        .level(CommandBufferLevel::PRIMARY)
                        .command_buffer_count(config.max_flight_frames * 3 + 1),
                )
                .unwrap()
        };
        let cmd_buf_bootstrap = cmd_bufs.pop().unwrap();
        let mut it = cmd_bufs.into_iter();
        let cmd_bufs_physics = it.by_ref().take(3).collect::<Vec<_>>();
        let cmd_bufs_render_terrain = it.by_ref().take(3).collect::<Vec<_>>();
        let cmd_bufs_render_particles = it.by_ref().take(3).collect::<Vec<_>>();

        let mut sems_ready_for_render = Vec::with_capacity(config.max_flight_frames as usize);
        let mut sems_physics_complete = Vec::with_capacity(config.max_flight_frames as usize);
        let mut sems_render_terrain_complete =
            Vec::with_capacity(config.max_flight_frames as usize);
        let mut sems_image_ready_for_present = Vec::with_capacity(swapchain_images.len());
        let mut fences_draw_complete = Vec::with_capacity(config.max_flight_frames as usize);
        for _ in 0..config.max_flight_frames {
            sems_ready_for_render.push(unsafe {
                device
                    .create_semaphore(
                        &SemaphoreCreateInfo::default().flags(SemaphoreCreateFlags::empty()),
                        None,
                    )
                    .unwrap()
            });
            sems_physics_complete.push(unsafe {
                device
                    .create_semaphore(
                        &SemaphoreCreateInfo::default().flags(SemaphoreCreateFlags::empty()),
                        None,
                    )
                    .unwrap()
            });
            sems_render_terrain_complete.push(unsafe {
                device
                    .create_semaphore(
                        &SemaphoreCreateInfo::default().flags(SemaphoreCreateFlags::empty()),
                        None,
                    )
                    .unwrap()
            });
            fences_draw_complete.push(unsafe {
                device
                    .create_fence(
                        &FenceCreateInfo::default().flags(FenceCreateFlags::SIGNALED),
                        None,
                    )
                    .unwrap()
            });
        }
        for _ in 0..swapchain_images.len() {
            sems_image_ready_for_present.push(unsafe {
                device
                    .create_semaphore(
                        &SemaphoreCreateInfo::default().flags(SemaphoreCreateFlags::empty()),
                        None,
                    )
                    .unwrap()
            });
        }
        let mut allocator =
            vulkan_helper::create_allocator(vulkan.clone(), device.clone(), phy_dev).unwrap();
        let mut depth_images = Vec::with_capacity(config.max_flight_frames as usize);
        let mut depth_image_views = Vec::with_capacity(config.max_flight_frames as usize);
        for _ in 0..config.max_flight_frames {
            let (image, image_view) = vulkan_helper::create_depth_image(
                &device,
                &mut allocator,
                swapchain_extent.width,
                swapchain_extent.height,
            )
            .unwrap();
            depth_images.push(image);
            depth_image_views.push(image_view);
        }
        unsafe {
            device
                .begin_command_buffer(
                    cmd_buf_bootstrap,
                    &CommandBufferBeginInfo::default()
                        .flags(CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                )
                .unwrap();
        }
        let mut on_finish = CallbackCollector::new();
        let assets_loader = AssetsLoader::new(
            config,
            &phy_dev_props,
            &device,
            cmd_buf_bootstrap,
            &mut allocator,
            &mut on_finish,
            surface_format.format,
        );
        unsafe {
            device.end_command_buffer(cmd_buf_bootstrap).unwrap();
            device
                .queue_submit2(
                    graphics_queue,
                    &[SubmitInfo2::default()
                        .wait_semaphore_infos(&[])
                        .command_buffer_infos(&[CommandBufferSubmitInfo::default()
                            .command_buffer(cmd_buf_bootstrap)
                            .device_mask(0)])
                        .signal_semaphore_infos(&[])],
                    Fence::null(),
                )
                .unwrap();
            device.device_wait_idle().unwrap();
        }
        on_finish.run_callbacks(&device, &mut allocator);
        let (mouse_x, mouse_y) = window.get_cursor_pos();
        Self {
            glfw,
            window,
            event_handle,
            vulkan,
            surface,
            surface_loader,
            phy_dev,
            phy_dev_props,
            device,
            graphics_queue,
            present_queue,
            compute_queue,
            graphics_queue_family,
            present_queue_family,
            compute_queue_family,
            swapchain,
            swapchain_device,
            swapchain_extent,
            surface_format,
            swapchain_images,
            swapchain_image_views,
            cmd_pool,
            cmd_buf_bootstrap,
            cmd_bufs_physics,
            cmd_bufs_render_terrain,
            cmd_bufs_render_particles,
            sems_ready_for_render,
            sems_physics_complete,
            sems_render_terrain_complete,
            sems_image_ready_for_present,
            fences_draw_complete,
            allocator: None,
            depth_images,
            depth_image_views,
            should_recreate_swapchain: false,
            flight_frame_index: 0,
            assets_loader,
            frame_count: 0,
            last_frame_time: 0.0,
            camera_pos: Vec3::new(0.0, 1.0, 2.0),
            camera_pitch: -26.5,
            camera_yaw: 0.0,
            last_mouse_x: mouse_x as f32,
            last_mouse_y: mouse_y as f32,
        }
    }

    pub fn render(&mut self) {
        unsafe {
            self.device
                .wait_for_fences(
                    &[self.fences_draw_complete[self.flight_frame_index]],
                    true,
                    u64::MAX,
                )
                .unwrap();
        };
        let result = unsafe {
            self.swapchain_device.acquire_next_image(
                self.swapchain,
                u64::MAX,
                self.sems_ready_for_render[self.flight_frame_index],
                Fence::null(),
            )
        };
        if result == Err(vk::Result::ERROR_OUT_OF_DATE_KHR) {
            if let Err(e) = self.recreate_swapchain() {
                panic!("Failed to recreate swapchain: {:?}", e);
            }
            return self.render();
        }
        unsafe {
            self.device
                .reset_fences(&[self.fences_draw_complete[self.flight_frame_index]])
                .unwrap();
        }

        let (image_index, suboptimal) = result.unwrap();
        if suboptimal {
            self.should_recreate_swapchain = true;
        }
        let cmd_render_terrain = self.cmd_bufs_render_terrain[self.flight_frame_index];
        unsafe {
            self.device
                .begin_command_buffer(
                    cmd_render_terrain,
                    &CommandBufferBeginInfo::default()
                        .flags(CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                )
                .unwrap();
        }
        self.render_terrain(cmd_render_terrain, image_index);
        unsafe {
            self.device.end_command_buffer(cmd_render_terrain).unwrap();
            self.device
                .queue_submit2(
                    self.graphics_queue,
                    &[SubmitInfo2::default()
                        .flags(SubmitFlags::empty())
                        .wait_semaphore_infos(&[SemaphoreSubmitInfo::default()
                            .semaphore(self.sems_ready_for_render[self.flight_frame_index])
                            .value(0)
                            .stage_mask(PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT)
                            .device_index(0)])
                        .command_buffer_infos(&[CommandBufferSubmitInfo::default()
                            .command_buffer(cmd_render_terrain)
                            .device_mask(0)])
                        .signal_semaphore_infos(&[SemaphoreSubmitInfo::default()
                            .semaphore(self.sems_image_ready_for_present[image_index as usize])
                            .value(0)
                            .stage_mask(PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT)])],
                    self.fences_draw_complete[self.flight_frame_index],
                )
                .unwrap();
            let result = unsafe {
                self.swapchain_device.queue_present(
                    self.present_queue,
                    &PresentInfoKHR::default()
                        .wait_semaphores(&[self.sems_image_ready_for_present[image_index as usize]])
                        .swapchains(&[self.swapchain])
                        .image_indices(&[image_index]),
                )
            };
            self.flight_frame_index =
                (self.flight_frame_index + 1) % self.cmd_bufs_render_terrain.len();
            self.frame_count += 1;

            if result == Err(vk::Result::ERROR_OUT_OF_DATE_KHR)
                || result.unwrap()
                || self.should_recreate_swapchain
            {
                if let Err(e) = self.recreate_swapchain() {
                    panic!("Failed to recreate swapchain: {:?}", e);
                }
            }
        }
    }

    fn recreate_swapchain(&mut self) -> Result<(), Box<dyn Error>> {
        self.should_recreate_swapchain = false;
        println!("Recreate swapchain");
        unsafe {
            self.device.device_wait_idle()?;
            for image_view in &self.swapchain_image_views {
                self.device.destroy_image_view(*image_view, None);
            }
            self.swapchain_device
                .destroy_swapchain(self.swapchain, None);
        }
        (
            self.swapchain,
            self.swapchain_device,
            self.swapchain_extent,
            self.surface_format,
            self.swapchain_images,
            self.swapchain_image_views,
        ) = vulkan_helper::create_swapchain(
            &self.vulkan,
            self.phy_dev,
            &self.device,
            &self.surface_loader,
            self.surface,
            &self.window,
        )?;
        let i = self.swapchain_images.len() as i32 - self.sems_image_ready_for_present.len() as i32;
        if i > 0 {
            for _ in 0..i {
                self.sems_image_ready_for_present.push(unsafe {
                    self.device.create_semaphore(
                        &SemaphoreCreateInfo::default().flags(SemaphoreCreateFlags::empty()),
                        None,
                    )
                }?);
            }
        } else if i < 0 {
            for _ in 0..(-i) {
                unsafe {
                    self.device
                        .destroy_semaphore(self.sems_image_ready_for_present.pop().unwrap(), None)
                };
            }
        }
        self.depth_images
            .drain(..)
            .for_each(|mut image| image.destroy(&self.device, self.allocator.as_mut().unwrap()));
        self.depth_image_views
            .drain(..)
            .for_each(|image_view| unsafe {
                self.device.destroy_image_view(image_view, None);
            });
        for _ in 0..self.cmd_bufs_render_terrain.len() {
            let (image, image_view) = vulkan_helper::create_depth_image(
                &self.device,
                self.allocator.as_mut().unwrap(),
                self.swapchain_extent.width,
                self.swapchain_extent.height,
            )
            .unwrap();
            self.depth_images.push(image);
            self.depth_image_views.push(image_view);
        }
        Ok(())
    }

    pub fn render_terrain(&mut self, cmd: CommandBuffer, image_index: u32) {
        unsafe {
            self.device.cmd_pipeline_barrier2(
                cmd,
                &DependencyInfo::default()
                    .dependency_flags(DependencyFlags::empty())
                    .image_memory_barriers(&[
                        ImageMemoryBarrier2::default()
                            .src_stage_mask(PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT)
                            .src_access_mask(AccessFlags2::empty())
                            .dst_stage_mask(PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT)
                            .dst_access_mask(AccessFlags2::COLOR_ATTACHMENT_WRITE)
                            .old_layout(ImageLayout::UNDEFINED)
                            .new_layout(ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                            .src_queue_family_index(
                                if self.graphics_queue_family == self.present_queue_family {
                                    vk::QUEUE_FAMILY_IGNORED
                                } else {
                                    self.present_queue_family
                                },
                            )
                            .dst_queue_family_index(
                                if self.graphics_queue_family == self.present_queue_family {
                                    vk::QUEUE_FAMILY_IGNORED
                                } else {
                                    self.graphics_queue_family
                                },
                            )
                            .image(self.swapchain_images[image_index as usize])
                            .subresource_range(
                                ImageSubresourceRange::default()
                                    .aspect_mask(ImageAspectFlags::COLOR)
                                    .base_mip_level(0)
                                    .level_count(1)
                                    .base_array_layer(0)
                                    .layer_count(1),
                            ),
                        ImageMemoryBarrier2::default()
                            .src_stage_mask(
                                PipelineStageFlags2::EARLY_FRAGMENT_TESTS
                                    | PipelineStageFlags2::LATE_FRAGMENT_TESTS,
                            )
                            .src_access_mask(AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE)
                            .dst_stage_mask(
                                PipelineStageFlags2::EARLY_FRAGMENT_TESTS
                                    | PipelineStageFlags2::LATE_FRAGMENT_TESTS,
                            )
                            .dst_access_mask(AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE)
                            .old_layout(ImageLayout::UNDEFINED)
                            .new_layout(ImageLayout::DEPTH_ATTACHMENT_OPTIMAL)
                            .src_queue_family_index(
                                if self.graphics_queue_family == self.present_queue_family {
                                    vk::QUEUE_FAMILY_IGNORED
                                } else {
                                    self.present_queue_family
                                },
                            )
                            .dst_queue_family_index(
                                if self.graphics_queue_family == self.present_queue_family {
                                    vk::QUEUE_FAMILY_IGNORED
                                } else {
                                    self.graphics_queue_family
                                },
                            )
                            .image(self.depth_images[self.flight_frame_index].image())
                            .subresource_range(
                                ImageSubresourceRange::default()
                                    .aspect_mask(ImageAspectFlags::DEPTH)
                                    .base_mip_level(0)
                                    .level_count(1)
                                    .base_array_layer(0)
                                    .layer_count(1),
                            ),
                    ]),
            );
            self.device.cmd_begin_rendering(
                cmd,
                &RenderingInfo::default()
                    .render_area(Rect2D {
                        offset: Offset2D { x: 0, y: 0 },
                        extent: self.swapchain_extent,
                    })
                    .layer_count(1)
                    .color_attachments(&[RenderingAttachmentInfo::default()
                        .image_view(self.swapchain_image_views[image_index as usize])
                        .image_layout(ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                        .load_op(AttachmentLoadOp::CLEAR)
                        .store_op(AttachmentStoreOp::STORE)
                        .clear_value(ClearValue {
                            color: ClearColorValue {
                                float32: [0.0, 0.0, 0.0, 1.0],
                            },
                        })])
                    .depth_attachment(
                        &RenderingAttachmentInfo::default()
                            .image_view(self.depth_image_views[self.flight_frame_index])
                            .image_layout(ImageLayout::DEPTH_ATTACHMENT_OPTIMAL)
                            .load_op(AttachmentLoadOp::CLEAR)
                            .store_op(AttachmentStoreOp::DONT_CARE)
                            .clear_value(ClearValue {
                                depth_stencil: ClearDepthStencilValue {
                                    depth: 1.0,
                                    stencil: 0,
                                },
                            }),
                    ),
            );
            self.device.cmd_bind_pipeline(
                cmd,
                PipelineBindPoint::GRAPHICS,
                self.assets_loader.pipeline_pbr_pos3norm3tan4tex2,
            );
            self.device.cmd_set_viewport(
                cmd,
                0,
                &[Viewport {
                    x: 0.0,
                    y: 0.0,
                    width: self.swapchain_extent.width as f32,
                    height: self.swapchain_extent.height as f32,
                    min_depth: 0.0,
                    max_depth: 1.0,
                }],
            );
            self.device.cmd_set_scissor(
                cmd,
                0,
                &[Rect2D {
                    offset: Offset2D { x: 0, y: 0 },
                    extent: self.swapchain_extent,
                }],
            );
        }
        let model = Mat4::from_translation(Vec3::new(0.0, 0.0, 0.0));
        let view_dir = Vec3::new(0.0, 0.0, -1.0)
            .rotate_x(self.camera_pitch.to_radians())
            .rotate_y(self.camera_yaw.to_radians());
        let view = rh::view::look_to_mat4(self.camera_pos, view_dir, Vec3::new(0.0, 1.0, 0.0));
        let proj = rh::proj::vulkan::perspective(
            45.0,
            self.swapchain_extent.width as f32 / self.swapchain_extent.height as f32,
            0.1,
            10.0,
        );
        let uniform_buf = &mut self.assets_loader.uniform_bufs[self.flight_frame_index];
        uniform_buf.send_data(bytemuck::cast_slice(&(proj * view).to_cols_array()), 0);
        unsafe {
            self.device.cmd_bind_descriptor_sets(
                cmd,
                PipelineBindPoint::GRAPHICS,
                self.assets_loader.pipeline_layout,
                0,
                &[uniform_buf.desc()],
                &[],
            );

            self.assets_loader.vi_square.bind(&self.device, cmd);
            self.device.cmd_bind_descriptor_sets(
                cmd,
                PipelineBindPoint::GRAPHICS,
                self.assets_loader.pipeline_layout,
                1,
                &[self.assets_loader.desc_material_ground],
                &[],
            );
            let model = model
                * Mat4::from_translation(Vec3::new(0.0, 0.0, 0.0))
                * Mat4::from_scale(Vec3::splat(4.0));
            self.device.cmd_push_constants(
                cmd,
                self.assets_loader.pipeline_layout,
                ShaderStageFlags::VERTEX,
                offset_of!(PushDataModelTarget, model) as u32,
                bytemuck::cast_slice(&model.to_cols_array()),
            );
            self.device.cmd_draw_indexed(
                cmd,
                self.assets_loader.vi_square.indices_count(),
                1,
                0,
                0,
                0,
            );

            self.device.cmd_end_rendering(cmd);
            self.device.cmd_pipeline_barrier2(
                cmd,
                &DependencyInfo::default()
                    .dependency_flags(DependencyFlags::empty())
                    .image_memory_barriers(&[ImageMemoryBarrier2::default()
                        .src_stage_mask(PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT)
                        .src_access_mask(AccessFlags2::COLOR_ATTACHMENT_WRITE)
                        .dst_stage_mask(PipelineStageFlags2::COMPUTE_SHADER)
                        .dst_access_mask(AccessFlags2::SHADER_STORAGE_WRITE)
                        .old_layout(ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                        .new_layout(ImageLayout::GENERAL)
                        .src_queue_family_index(
                            if self.graphics_queue_family == self.compute_queue_family {
                                vk::QUEUE_FAMILY_IGNORED
                            } else {
                                self.graphics_queue_family
                            },
                        )
                        .dst_queue_family_index(
                            if self.graphics_queue_family == self.compute_queue_family {
                                vk::QUEUE_FAMILY_IGNORED
                            } else {
                                self.compute_queue_family
                            },
                        )
                        .image(self.swapchain_images[image_index as usize])
                        .subresource_range(
                            ImageSubresourceRange::default()
                                .aspect_mask(ImageAspectFlags::COLOR)
                                .base_mip_level(0)
                                .level_count(1)
                                .base_array_layer(0)
                                .layer_count(1),
                        )]),
            );
        }
    }
}
