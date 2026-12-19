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
    Action, ClientApiHint, Glfw, GlfwReceiver, Key, PWindow, WindowEvent, WindowHint, WindowMode,
    fail_on_errors,
};
use gpu_allocator::vulkan::Allocator;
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
    swapchain_images: Vec<Image>,
    swapchain_image_views: Vec<ImageView>,
    cmd_pool_graphics: CommandPool,
    cmd_pool_compute: Option<CommandPool>,
    cmd_pool_present: Option<CommandPool>,
    cmd_bufs_physics: Vec<CommandBuffer>,
    cmd_bufs_render_terrain: Vec<CommandBuffer>,
    cmd_bufs_render_particles: Vec<CommandBuffer>,
    cmd_bufs_transfer_layout_to_present: Vec<CommandBuffer>,
    sems_ready_for_render: Vec<Semaphore>,
    sems_physics_complete: Vec<Semaphore>,
    sems_render_terrain_complete: Vec<Semaphore>,
    sems_render_particles_complete: Vec<Semaphore>,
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
            vulkan_helper::create_vulkan(&window, c"Flintstone", crate::APP_VERSION);
        let (phy_dev, phy_dev_props) = vulkan_helper::choose_physical_device(&vulkan);
        let (
            device,
            (graphics_queue, graphics_queue_family),
            (present_queue, present_queue_family),
            _,
            compute,
        ) = vulkan_helper::create_device(&vulkan, phy_dev, &surface_loader, surface, false, true);
        let (compute_queue, compute_queue_family) = compute.unwrap();
        let (
            swapchain,
            swapchain_device,
            swapchain_extent,
            swapchain_images,
            swapchain_image_views,
        ) = vulkan_helper::create_swapchain(
            &vulkan,
            phy_dev,
            &device,
            &surface_loader,
            surface,
            &window,
        );
        let cmd_pool_graphics = unsafe {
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
        let cmd_pool_compute = if compute_queue_family != graphics_queue_family {
            Some(unsafe {
                device
                    .create_command_pool(
                        &CommandPoolCreateInfo::default()
                            .flags(
                                CommandPoolCreateFlags::TRANSIENT
                                    | CommandPoolCreateFlags::RESET_COMMAND_BUFFER,
                            )
                            .queue_family_index(compute_queue_family),
                        None,
                    )
                    .unwrap()
            })
        } else {
            None
        };
        let cmd_pool_present = if present_queue_family != graphics_queue_family {
            Some(unsafe {
                device
                    .create_command_pool(
                        &CommandPoolCreateInfo::default()
                            .flags(
                                CommandPoolCreateFlags::TRANSIENT
                                    | CommandPoolCreateFlags::RESET_COMMAND_BUFFER,
                            )
                            .queue_family_index(present_queue_family),
                        None,
                    )
                    .unwrap()
            })
        } else {
            None
        };
        let mut cmd_bufs_graphics = unsafe {
            device
                .allocate_command_buffers(
                    &CommandBufferAllocateInfo::default()
                        .command_pool(cmd_pool_graphics)
                        .level(CommandBufferLevel::PRIMARY)
                        .command_buffer_count({
                            let mut count = config.max_flight_frames * 2;
                            if compute_queue_family == graphics_queue_family {
                                count += config.max_flight_frames;
                            }
                            if present_queue_family != compute_queue_family
                                && present_queue_family == graphics_queue_family
                            {
                                count += config.max_flight_frames;
                            }
                            count
                        }),
                )
                .unwrap()
        };
        let mut it = cmd_bufs_graphics.into_iter();
        let cmd_bufs_physics = it
            .by_ref()
            .take(config.max_flight_frames as usize)
            .collect::<Vec<_>>();
        let cmd_bufs_render_terrain = it
            .by_ref()
            .take(config.max_flight_frames as usize)
            .collect::<Vec<_>>();
        let cmd_bufs_render_particles = if compute_queue_family != graphics_queue_family {
            let cmd_bufs_compute = unsafe {
                device
                    .allocate_command_buffers(
                        &CommandBufferAllocateInfo::default()
                            .command_pool(cmd_pool_compute.unwrap())
                            .level(CommandBufferLevel::PRIMARY)
                            .command_buffer_count(config.max_flight_frames),
                    )
                    .unwrap()
            };
            cmd_bufs_compute
        } else {
            it.by_ref()
                .take(config.max_flight_frames as usize)
                .collect::<Vec<_>>()
        };
        let cmd_bufs_transfer_layout_to_present = if present_queue_family != compute_queue_family {
            if present_queue_family != graphics_queue_family {
                let cmd_bufs_present = unsafe {
                    device
                        .allocate_command_buffers(
                            &CommandBufferAllocateInfo::default()
                                .command_pool(cmd_pool_present.unwrap())
                                .level(CommandBufferLevel::PRIMARY)
                                .command_buffer_count(config.max_flight_frames),
                        )
                        .unwrap()
                };
                cmd_bufs_present
            } else {
                it.by_ref()
                    .take(config.max_flight_frames as usize)
                    .collect::<Vec<_>>()
            }
        } else {
            Vec::new()
        };

        let mut sems_ready_for_render = Vec::with_capacity(config.max_flight_frames as usize);
        let mut sems_physics_complete = Vec::with_capacity(config.max_flight_frames as usize);
        let mut sems_render_terrain_complete =
            Vec::with_capacity(config.max_flight_frames as usize);
        let mut sems_render_particles_complete = Vec::new();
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
            if compute_queue_family != present_queue_family {
                sems_render_particles_complete.push(unsafe {
                    device
                        .create_semaphore(
                            &SemaphoreCreateInfo::default().flags(SemaphoreCreateFlags::empty()),
                            None,
                        )
                        .unwrap()
                });
            }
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
            vulkan_helper::create_allocator(vulkan.clone(), device.clone(), phy_dev);
        let mut depth_images = Vec::with_capacity(config.max_flight_frames as usize);
        let mut depth_image_views = Vec::with_capacity(config.max_flight_frames as usize);
        for _ in 0..config.max_flight_frames {
            let (image, image_view) = vulkan_helper::create_depth_image(
                &device,
                &mut allocator,
                swapchain_extent.width,
                swapchain_extent.height,
            );
            depth_images.push(image);
            depth_image_views.push(image_view);
        }

        let cmd_pool_bootstrap = unsafe {
            device
                .create_command_pool(
                    &CommandPoolCreateInfo::default()
                        .flags(CommandPoolCreateFlags::TRANSIENT)
                        .queue_family_index(graphics_queue_family),
                    None,
                )
                .unwrap()
        };
        let cmd_buf_bootstrap = unsafe {
            device
                .allocate_command_buffers(
                    &CommandBufferAllocateInfo::default()
                        .command_pool(cmd_pool_bootstrap)
                        .level(CommandBufferLevel::PRIMARY)
                        .command_buffer_count(1),
                )
                .unwrap()[0]
        };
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
            &swapchain_images,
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
            device.destroy_command_pool(cmd_pool_bootstrap, None);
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
            swapchain_images,
            swapchain_image_views,
            cmd_pool_graphics,
            cmd_pool_compute,
            cmd_pool_present,
            cmd_bufs_physics,
            cmd_bufs_render_terrain,
            cmd_bufs_render_particles,
            cmd_bufs_transfer_layout_to_present,
            sems_ready_for_render,
            sems_physics_complete,
            sems_render_terrain_complete,
            sems_render_particles_complete,
            sems_image_ready_for_present,
            fences_draw_complete,
            allocator: Some(allocator),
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
            self.recreate_swapchain();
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
                            // .stage_mask(PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT)
                            .stage_mask(PipelineStageFlags2::ALL_COMMANDS)
                            .device_index(0)])
                        .command_buffer_infos(&[CommandBufferSubmitInfo::default()
                            .command_buffer(cmd_render_terrain)
                            .device_mask(0)])
                        .signal_semaphore_infos(&[SemaphoreSubmitInfo::default()
                            .semaphore(self.sems_render_terrain_complete[self.flight_frame_index])
                            .value(0)
                            // .stage_mask(PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT)
                            .stage_mask(PipelineStageFlags2::ALL_COMMANDS)])],
                    Fence::null(),
                )
                .unwrap();
        }

        let cmd_render_particles = self.cmd_bufs_render_particles[self.flight_frame_index];
        unsafe {
            self.device
                .begin_command_buffer(
                    cmd_render_particles,
                    &CommandBufferBeginInfo::default()
                        .flags(CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                )
                .unwrap();
        }
        self.render_particles(cmd_render_particles, image_index);
        unsafe {
            self.device
                .end_command_buffer(cmd_render_particles)
                .unwrap();
            self.device
                .queue_submit2(
                    self.compute_queue,
                    &[SubmitInfo2::default()
                        .flags(SubmitFlags::empty())
                        .wait_semaphore_infos(&[SemaphoreSubmitInfo::default()
                            .semaphore(self.sems_render_terrain_complete[self.flight_frame_index])
                            .value(0)
                            // .stage_mask(PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT)
                            .stage_mask(PipelineStageFlags2::ALL_COMMANDS)
                            .device_index(0)])
                        .command_buffer_infos(&[CommandBufferSubmitInfo::default()
                            .command_buffer(cmd_render_particles)
                            .device_mask(0)])
                        .signal_semaphore_infos(&[SemaphoreSubmitInfo::default()
                            .semaphore(if self.compute_queue_family != self.present_queue_family {
                                self.sems_render_particles_complete[self.flight_frame_index]
                            } else {
                                self.sems_image_ready_for_present[image_index as usize]
                            })
                            .value(0)
                            // .stage_mask(PipelineStageFlags2::COMPUTE_SHADER)
                            .stage_mask(PipelineStageFlags2::ALL_COMMANDS)])],
                    if self.compute_queue_family != self.present_queue_family {
                        Fence::null()
                    } else {
                        self.fences_draw_complete[self.flight_frame_index]
                    },
                )
                .unwrap();
        }
        if self.compute_queue_family != self.present_queue_family {
            let cmd_transfer_layout_to_present =
                self.cmd_bufs_transfer_layout_to_present[self.flight_frame_index];
            unsafe {
                self.device
                    .begin_command_buffer(
                        cmd_transfer_layout_to_present,
                        &CommandBufferBeginInfo::default()
                            .flags(CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                    )
                    .unwrap();
            }
            self.transfer_layout_to_present(cmd_transfer_layout_to_present, image_index);
            unsafe {
                self.device
                    .end_command_buffer(cmd_transfer_layout_to_present)
                    .unwrap();
                self.device
                    .queue_submit2(
                        self.present_queue,
                        &[SubmitInfo2::default()
                            .flags(SubmitFlags::empty())
                            .wait_semaphore_infos(&[SemaphoreSubmitInfo::default()
                                .semaphore(
                                    self.sems_render_particles_complete[self.flight_frame_index],
                                )
                                .value(0)
                                // .stage_mask(PipelineStageFlags2::COMPUTE_SHADER)
                                .stage_mask(PipelineStageFlags2::ALL_COMMANDS)
                                .device_index(0)])
                            .command_buffer_infos(&[CommandBufferSubmitInfo::default()
                                .command_buffer(cmd_transfer_layout_to_present)
                                .device_mask(0)])
                            .signal_semaphore_infos(&[SemaphoreSubmitInfo::default()
                                .semaphore(self.sems_image_ready_for_present[image_index as usize])
                                .value(0)
                                .stage_mask(PipelineStageFlags2::ALL_COMMANDS)])],
                        self.fences_draw_complete[self.flight_frame_index],
                    )
                    .unwrap();
            }
        }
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
            self.recreate_swapchain();
        }
    }

    fn recreate_swapchain(&mut self) {
        self.should_recreate_swapchain = false;
        println!("Recreate swapchain");
        unsafe {
            self.device.device_wait_idle().unwrap();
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
            self.swapchain_images,
            self.swapchain_image_views,
        ) = vulkan_helper::create_swapchain(
            &self.vulkan,
            self.phy_dev,
            &self.device,
            &self.surface_loader,
            self.surface,
            &self.window,
        );
        let i = self.swapchain_images.len() as i32 - self.sems_image_ready_for_present.len() as i32;
        if i > 0 {
            for _ in 0..i {
                self.sems_image_ready_for_present.push(
                    unsafe {
                        self.device.create_semaphore(
                            &SemaphoreCreateInfo::default().flags(SemaphoreCreateFlags::empty()),
                            None,
                        )
                    }
                    .unwrap(),
                );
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
            );
            self.depth_images.push(image);
            self.depth_image_views.push(image_view);
        }
    }

    pub fn render_terrain(&mut self, cmd: CommandBuffer, image_index: u32) {
        unsafe {
            self.device.cmd_pipeline_barrier2(
                cmd,
                &DependencyInfo::default()
                    .dependency_flags(DependencyFlags::empty())
                    .image_memory_barriers(&[
                        ImageMemoryBarrier2::default()
                            .src_stage_mask(PipelineStageFlags2::TOP_OF_PIPE)
                            .src_access_mask(AccessFlags2::NONE)
                            .dst_stage_mask(PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT)
                            .dst_access_mask(AccessFlags2::COLOR_ATTACHMENT_WRITE)
                            .old_layout(ImageLayout::UNDEFINED)
                            .new_layout(ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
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
                            .src_stage_mask(PipelineStageFlags2::TOP_OF_PIPE)
                            .src_access_mask(AccessFlags2::NONE)
                            .dst_stage_mask(
                                PipelineStageFlags2::EARLY_FRAGMENT_TESTS
                                    | PipelineStageFlags2::LATE_FRAGMENT_TESTS,
                            )
                            .dst_access_mask(AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE)
                            .old_layout(ImageLayout::UNDEFINED)
                            .new_layout(ImageLayout::DEPTH_ATTACHMENT_OPTIMAL)
                            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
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
                            .store_op(AttachmentStoreOp::STORE)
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
                self.assets_loader.pipeline_pbr,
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
        let uniform_buf = &mut self.assets_loader.uniform_bufs_vp[self.flight_frame_index];
        uniform_buf.send_data(bytemuck::cast_slice(&(proj * view).to_cols_array()), 0);
        unsafe {
            self.device.cmd_bind_descriptor_sets(
                cmd,
                PipelineBindPoint::GRAPHICS,
                self.assets_loader.pipeline_layout_pbr,
                0,
                &[self.assets_loader.desc_uniform_bufs_vp[self.flight_frame_index]],
                &[],
            );

            self.assets_loader.vi_square.bind(&self.device, cmd);
            self.device.cmd_bind_descriptor_sets(
                cmd,
                PipelineBindPoint::GRAPHICS,
                self.assets_loader.pipeline_layout_pbr,
                1,
                &[self.assets_loader.desc_material_ground],
                &[],
            );
            let model = model
                * Mat4::from_translation(Vec3::new(0.0, 0.0, 0.0))
                * Mat4::from_scale(Vec3::splat(4.0));
            self.device.cmd_push_constants(
                cmd,
                self.assets_loader.pipeline_layout_pbr,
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
            if self.graphics_queue_family != self.compute_queue_family {
                self.device.cmd_pipeline_barrier2(
                    cmd,
                    &DependencyInfo::default()
                        .dependency_flags(DependencyFlags::empty())
                        .image_memory_barriers(&[
                            ImageMemoryBarrier2::default()
                                .src_stage_mask(PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT)
                                .src_access_mask(AccessFlags2::COLOR_ATTACHMENT_WRITE)
                                .dst_stage_mask(PipelineStageFlags2::NONE)
                                .dst_access_mask(AccessFlags2::NONE)
                                .old_layout(ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                                .new_layout(ImageLayout::GENERAL)
                                .src_queue_family_index(self.graphics_queue_family)
                                .dst_queue_family_index(self.compute_queue_family)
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
                                .dst_stage_mask(PipelineStageFlags2::NONE)
                                .dst_access_mask(AccessFlags2::NONE)
                                .old_layout(ImageLayout::DEPTH_ATTACHMENT_OPTIMAL)
                                .new_layout(ImageLayout::GENERAL)
                                .src_queue_family_index(self.graphics_queue_family)
                                .dst_queue_family_index(self.compute_queue_family)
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
            }
        }
    }

    pub fn render_particles(&mut self, cmd: CommandBuffer, image_index: u32) {
        if self.graphics_queue_family != self.compute_queue_family {
            unsafe {
                self.device.cmd_pipeline_barrier2(
                    cmd,
                    &DependencyInfo::default()
                        .dependency_flags(DependencyFlags::empty())
                        .image_memory_barriers(&[
                            ImageMemoryBarrier2::default()
                                .src_stage_mask(PipelineStageFlags2::NONE)
                                .src_access_mask(AccessFlags2::NONE)
                                .dst_stage_mask(PipelineStageFlags2::COMPUTE_SHADER)
                                .dst_access_mask(AccessFlags2::SHADER_STORAGE_WRITE)
                                .old_layout(ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                                .new_layout(ImageLayout::GENERAL)
                                .src_queue_family_index(self.graphics_queue_family)
                                .dst_queue_family_index(self.compute_queue_family)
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
                                .src_stage_mask(PipelineStageFlags2::NONE)
                                .src_access_mask(AccessFlags2::NONE)
                                .dst_stage_mask(PipelineStageFlags2::COMPUTE_SHADER)
                                .dst_access_mask(AccessFlags2::SHADER_STORAGE_WRITE)
                                .old_layout(ImageLayout::DEPTH_ATTACHMENT_OPTIMAL)
                                .new_layout(ImageLayout::GENERAL)
                                .src_queue_family_index(self.graphics_queue_family)
                                .dst_queue_family_index(self.compute_queue_family)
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
            }
        } else {
            unsafe {
                self.device.cmd_pipeline_barrier2(
                    cmd,
                    &DependencyInfo::default()
                        .dependency_flags(DependencyFlags::empty())
                        .image_memory_barriers(&[
                            ImageMemoryBarrier2::default()
                                .src_stage_mask(PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT)
                                .src_access_mask(AccessFlags2::COLOR_ATTACHMENT_WRITE)
                                .dst_stage_mask(PipelineStageFlags2::COMPUTE_SHADER)
                                .dst_access_mask(AccessFlags2::SHADER_STORAGE_WRITE)
                                .old_layout(ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                                .new_layout(ImageLayout::GENERAL)
                                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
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
                                .old_layout(ImageLayout::DEPTH_ATTACHMENT_OPTIMAL)
                                .new_layout(ImageLayout::DEPTH_ATTACHMENT_OPTIMAL)
                                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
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
            }
        }

        // TODO
        unsafe {
            self.device.cmd_bind_pipeline(
                cmd,
                PipelineBindPoint::COMPUTE,
                self.assets_loader
                    .pipeline_compute_render_particles_to_depth,
            );
            self.device.cmd_bind_descriptor_sets(
                cmd,
                PipelineBindPoint::COMPUTE,
                self.assets_loader
                    .pipeline_layout_compute_render_particles_to_depth,
                0,
                &[
                    self.assets_loader.desc_compute_uniform_bufs_vp[self.flight_frame_index],
                    self.assets_loader.desc_compute_swapchain_images[image_index as usize],
                ],
                &[],
            );
            self.device.cmd_dispatch(cmd, 1, 1, 1);
        }

        if self.compute_queue_family != self.present_queue_family {
            unsafe {
                self.device.cmd_pipeline_barrier2(
                    cmd,
                    &DependencyInfo::default()
                        .dependency_flags(DependencyFlags::empty())
                        .image_memory_barriers(&[ImageMemoryBarrier2::default()
                            .src_stage_mask(PipelineStageFlags2::COMPUTE_SHADER)
                            .src_access_mask(AccessFlags2::SHADER_STORAGE_WRITE)
                            .dst_stage_mask(PipelineStageFlags2::NONE)
                            .dst_access_mask(AccessFlags2::NONE)
                            .old_layout(ImageLayout::GENERAL)
                            .new_layout(ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                            .src_queue_family_index(self.compute_queue_family)
                            .dst_queue_family_index(self.present_queue_family)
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
        } else {
            unsafe {
                self.device.cmd_pipeline_barrier2(
                    cmd,
                    &DependencyInfo::default()
                        .dependency_flags(DependencyFlags::empty())
                        .image_memory_barriers(&[ImageMemoryBarrier2::default()
                            .src_stage_mask(PipelineStageFlags2::COMPUTE_SHADER)
                            .src_access_mask(AccessFlags2::SHADER_STORAGE_WRITE)
                            .dst_stage_mask(PipelineStageFlags2::BOTTOM_OF_PIPE)
                            .dst_access_mask(AccessFlags2::NONE)
                            .old_layout(ImageLayout::GENERAL)
                            .new_layout(ImageLayout::PRESENT_SRC_KHR)
                            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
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

    pub fn transfer_layout_to_present(&mut self, cmd: CommandBuffer, image_index: u32) {
        unsafe {
            self.device.cmd_pipeline_barrier2(
                cmd,
                &DependencyInfo::default()
                    .dependency_flags(DependencyFlags::empty())
                    .image_memory_barriers(&[ImageMemoryBarrier2::default()
                        .src_stage_mask(PipelineStageFlags2::NONE)
                        .src_access_mask(AccessFlags2::NONE)
                        .dst_stage_mask(PipelineStageFlags2::BOTTOM_OF_PIPE)
                        .dst_access_mask(AccessFlags2::NONE)
                        .old_layout(ImageLayout::GENERAL)
                        .new_layout(ImageLayout::PRESENT_SRC_KHR)
                        .src_queue_family_index(self.compute_queue_family)
                        .dst_queue_family_index(self.present_queue_family)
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
    pub fn clean(&mut self) {
        unsafe {
            self.device.device_wait_idle().unwrap();
        }
        self.assets_loader
            .clean(&self.device, self.allocator.as_mut().unwrap());
        unsafe {
            for e in &self.depth_image_views {
                self.device.destroy_image_view(*e, None);
            }
        }
        for e in &mut self.depth_images {
            e.destroy(&self.device, self.allocator.as_mut().unwrap());
        }
        drop(self.allocator.take());
        unsafe {
            for e in &self.sems_ready_for_render {
                self.device.destroy_semaphore(*e, None);
            }
            for e in &self.sems_physics_complete {
                self.device.destroy_semaphore(*e, None);
            }
            for e in &self.sems_render_terrain_complete {
                self.device.destroy_semaphore(*e, None);
            }
            for e in &self.sems_render_particles_complete {
                self.device.destroy_semaphore(*e, None);
            }
            for e in &self.sems_image_ready_for_present {
                self.device.destroy_semaphore(*e, None);
            }
            for e in &self.fences_draw_complete {
                self.device.destroy_fence(*e, None);
            }
            self.device
                .destroy_command_pool(self.cmd_pool_graphics, None);
            if let Some(pool) = self.cmd_pool_compute {
                self.device.destroy_command_pool(pool, None);
            }
            if let Some(pool) = self.cmd_pool_present {
                self.device.destroy_command_pool(pool, None);
            }
            for image_view in &self.swapchain_image_views {
                self.device.destroy_image_view(*image_view, None);
            }
            self.swapchain_device
                .destroy_swapchain(self.swapchain, None);
            self.device.destroy_device(None);
            self.surface_loader.destroy_surface(self.surface, None);
            self.vulkan.destroy_instance(None);
        }
    }

    pub fn should_close(&self) -> bool {
        self.window.should_close()
    }

    pub fn pull_events(&mut self) {
        let time = self.glfw.get_time() as f32;
        let delta_time = time - self.last_frame_time;
        self.last_frame_time = time;
        self.glfw.poll_events();
        for (event_time, event) in glfw::flush_messages(&self.event_handle) {
            dbg!((event_time, &event));
            match event {
                WindowEvent::FramebufferSize(_width, _height) => {
                    self.should_recreate_swapchain = true;
                }
                WindowEvent::Key(key, scancode, action, mods) => match (key, action) {
                    (Key::Escape, Action::Press) => {
                        self.window.set_should_close(true);
                    }
                    _ => {}
                },
                _ => {}
            }
        }
        let mut m = Vec3::splat(0.0);
        if self.window.get_key(Key::W) == Action::Press {
            m += Vec3::new(0.0, 0.0, -1.0);
        }
        if self.window.get_key(Key::S) == Action::Press {
            m += Vec3::new(0.0, 0.0, 1.0);
        }
        if self.window.get_key(Key::A) == Action::Press {
            m += Vec3::new(-1.0, 0.0, 0.0);
        }
        if self.window.get_key(Key::D) == Action::Press {
            m += Vec3::new(1.0, 0.0, 0.0);
        }
        if self.window.get_key(Key::LeftShift) == Action::Press {
            m += Vec3::new(0.0, -1.0, 0.0);
        }
        if self.window.get_key(Key::Space) == Action::Press {
            m += Vec3::new(0.0, 1.0, 0.0);
        }
        self.camera_pos +=
            m.rotate_y(self.camera_yaw.to_radians()).normalize_or_zero() * delta_time * 2.5;
        let mouse_pos = self.window.get_cursor_pos();
        let mouse_x = mouse_pos.0 as f32;
        let mouse_y = mouse_pos.1 as f32;
        let mouse_motion_x = mouse_x - self.last_mouse_x;
        let mouse_motion_y = mouse_y - self.last_mouse_y;
        self.last_mouse_x = mouse_x;
        self.last_mouse_y = mouse_y;

        self.camera_yaw = (self.camera_yaw - mouse_motion_x * 0.1) % 360.0;
        self.camera_pitch = (self.camera_pitch - mouse_motion_y * 0.1).clamp(-89.0, 89.0);
    }
}
