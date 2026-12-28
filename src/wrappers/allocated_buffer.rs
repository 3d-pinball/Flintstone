use crate::vulkan_helper::CallbackCollector;
use ash::Device;
use ash::vk::{
    BindBufferMemoryInfo, Buffer, BufferCopy2, BufferCreateInfo, BufferMemoryRequirementsInfo2,
    BufferUsageFlags, CommandBuffer, CopyBufferInfo2, DeviceSize, MemoryRequirements2, SharingMode,
};
use gpu_allocator::MemoryLocation;
use gpu_allocator::vulkan::{Allocation, AllocationCreateDesc, AllocationScheme, Allocator};
use std::ptr;

#[derive(Debug)]
pub struct AllocatedBuffer {
    buffer: Buffer,
    allocation: Option<Allocation>,
}

impl AllocatedBuffer {
    pub fn new(
        device: &Device,
        allocator: &mut Allocator,
        size: DeviceSize,
        usage: BufferUsageFlags,
        location: MemoryLocation,
        linear: bool,
    ) -> AllocatedBuffer {
        let buffer = unsafe {
            device
                .create_buffer(
                    &BufferCreateInfo::default()
                        .size(size)
                        .usage(usage)
                        .sharing_mode(SharingMode::EXCLUSIVE),
                    None,
                )
                .unwrap()
        };
        let mut requirement = MemoryRequirements2::default();
        unsafe {
            device.get_buffer_memory_requirements2(
                &BufferMemoryRequirementsInfo2::default().buffer(buffer),
                &mut requirement,
            )
        }
        let allocation = allocator
            .allocate(&AllocationCreateDesc {
                name: "",
                requirements: requirement.memory_requirements,
                location,
                linear,
                allocation_scheme: AllocationScheme::GpuAllocatorManaged,
            })
            .unwrap();
        unsafe {
            device
                .bind_buffer_memory2(&[BindBufferMemoryInfo::default()
                    .buffer(buffer)
                    .memory(allocation.memory())
                    .memory_offset(allocation.offset())])
                .unwrap();
        }
        AllocatedBuffer {
            buffer,
            allocation: Some(allocation),
        }
    }

    pub fn send_data(&mut self, data: &[u8], dst_offset: usize) {
        //Should only be used on CpuToGpu buffer
        debug_assert!(dst_offset % 4 == 0);
        let mut p_dst = self
            .allocation
            .as_ref()
            .unwrap()
            .mapped_ptr()
            .unwrap()
            .as_ptr() as *mut u8;
        unsafe {
            if dst_offset > 0 {
                p_dst = p_dst.add(dst_offset);
            }
            ptr::copy_nonoverlapping(data.as_ptr(), p_dst, data.len());
        }
    }

    pub fn send_data_to_gpu(
        &mut self,
        device: &Device,
        cmd: CommandBuffer,
        allocator: &mut Allocator,
        on_finish: &mut CallbackCollector,
        data: &[u8],
        dst_offset: usize,
    ) {
        let mut temp = AllocatedBuffer::new(
            device,
            allocator,
            data.len() as DeviceSize,
            BufferUsageFlags::TRANSFER_SRC,
            MemoryLocation::CpuToGpu,
            true,
        );
        temp.send_data(data, dst_offset);
        unsafe {
            device.cmd_copy_buffer2(
                cmd,
                &CopyBufferInfo2::default()
                    .src_buffer(temp.buffer())
                    .dst_buffer(self.buffer)
                    .regions(&[BufferCopy2::default()
                        .src_offset(dst_offset as DeviceSize)
                        .dst_offset(dst_offset as DeviceSize)
                        .size(data.len() as DeviceSize)]),
            )
        };
        on_finish.push(Box::new(
            move |device: &Device, allocator: &mut Allocator| {
                temp.destroy(device, allocator);
            },
        ));
    }

    pub fn destroy(&mut self, device: &Device, allocator: &mut Allocator) {
        unsafe {
            device.destroy_buffer(self.buffer, None);
        }
        allocator.free(self.allocation.take().unwrap()).unwrap();
    }

    pub fn buffer(&self) -> Buffer {
        self.buffer
    }
}
