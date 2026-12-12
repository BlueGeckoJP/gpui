use anyhow::{Context as _, Result};
use ash::{ext, khr, vk};
use gpui::{DmaBufCapabilities, DmaBufFormat, DmaBufPixelFormat, DmaBufSurface};
use std::path::PathBuf;

const FOURCC_AR24: u32 = u32::from_le_bytes(*b"AR24");
const FOURCC_XR24: u32 = u32::from_le_bytes(*b"XR24");
const FOURCC_AB24: u32 = u32::from_le_bytes(*b"AB24");
const FOURCC_XB24: u32 = u32::from_le_bytes(*b"XB24");

const FORMAT_CANDIDATES: [(vk::Format, u32); 4] = [
    (vk::Format::B8G8R8A8_UNORM, FOURCC_XR24),
    (vk::Format::R8G8B8A8_UNORM, FOURCC_XB24),
    (vk::Format::B8G8R8A8_UNORM, FOURCC_AR24),
    (vk::Format::R8G8B8A8_UNORM, FOURCC_AB24),
];

/// Queries the active Vulkan adapter/device for Linux DMA-BUF import capabilities.
pub fn query_dmabuf_capabilities(device: &wgpu::Device) -> Option<DmaBufCapabilities> {
    let hal_device = unsafe { device.as_hal::<wgpu::hal::api::Vulkan>() }?;

    let enabled = hal_device.enabled_device_extensions();
    if !enabled.contains(&khr::external_memory_fd::NAME)
        || !enabled.contains(&ext::external_memory_dma_buf::NAME)
        || !enabled.contains(&ext::image_drm_format_modifier::NAME)
    {
        return None;
    }

    let shared_instance = hal_device.shared_instance();
    if shared_instance.instance_api_version() < vk::API_VERSION_1_1 {
        return None;
    }
    let raw_instance = shared_instance.raw_instance();
    let phd = hal_device.raw_physical_device();
    let phd_props = unsafe { raw_instance.get_physical_device_properties(phd) };
    if phd_props.api_version < vk::API_VERSION_1_1 {
        return None;
    }

    let render_node = query_render_node(raw_instance, phd);
    let mut formats = Vec::new();
    let required_features =
        vk::FormatFeatureFlags::SAMPLED_IMAGE | vk::FormatFeatureFlags::SAMPLED_IMAGE_FILTER_LINEAR;

    for (vk_format, fourcc) in FORMAT_CANDIDATES {
        let mut count_list = vk::DrmFormatModifierPropertiesListEXT::default();
        let mut fmt_props = vk::FormatProperties2::default().push_next(&mut count_list);
        unsafe {
            raw_instance.get_physical_device_format_properties2(phd, vk_format, &mut fmt_props)
        };

        let count = count_list.drm_format_modifier_count as usize;
        if count == 0 {
            continue;
        }

        let mut modifier_props = vec![vk::DrmFormatModifierPropertiesEXT::default(); count];
        let mut modifier_list = vk::DrmFormatModifierPropertiesListEXT::default()
            .drm_format_modifier_properties(&mut modifier_props);
        let mut fmt_props = vk::FormatProperties2::default().push_next(&mut modifier_list);
        unsafe {
            raw_instance.get_physical_device_format_properties2(phd, vk_format, &mut fmt_props)
        };

        for prop in modifier_props {
            if prop.drm_format_modifier_plane_count != 1
                || !prop
                    .drm_format_modifier_tiling_features
                    .contains(required_features)
            {
                continue;
            }
            if is_dmabuf_importable(raw_instance, phd, vk_format, prop.drm_format_modifier) {
                formats.push(DmaBufFormat {
                    fourcc,
                    modifier: prop.drm_format_modifier,
                });
            }
        }
    }

    (!formats.is_empty()).then_some(DmaBufCapabilities {
        render_node,
        formats,
    })
}

fn query_render_node(raw_instance: &ash::Instance, phd: vk::PhysicalDevice) -> Option<PathBuf> {
    let has_drm_ext = unsafe { raw_instance.enumerate_device_extension_properties(phd) }
        .map(|exts| {
            exts.iter().any(|ext_prop| {
                ext_prop.extension_name_as_c_str().ok() == Some(ext::physical_device_drm::NAME)
            })
        })
        .unwrap_or(false);
    if !has_drm_ext {
        return None;
    }

    let mut drm_props = vk::PhysicalDeviceDrmPropertiesEXT::default();
    let mut props2 = vk::PhysicalDeviceProperties2::default().push_next(&mut drm_props);
    unsafe { raw_instance.get_physical_device_properties2(phd, &mut props2) };
    if drm_props.has_render == 0 {
        return None;
    }

    let path = PathBuf::from(format!("/dev/dri/renderD{}", drm_props.render_minor));
    path.exists().then_some(path)
}

fn is_dmabuf_importable(
    raw_instance: &ash::Instance,
    phd: vk::PhysicalDevice,
    vk_format: vk::Format,
    drm_modifier: u64,
) -> bool {
    let mut drm_mod_info = vk::PhysicalDeviceImageDrmFormatModifierInfoEXT::default()
        .drm_format_modifier(drm_modifier)
        .sharing_mode(vk::SharingMode::EXCLUSIVE);
    let mut ext_fmt_info = vk::PhysicalDeviceExternalImageFormatInfo::default()
        .handle_type(vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT);
    let format_info = vk::PhysicalDeviceImageFormatInfo2::default()
        .format(vk_format)
        .ty(vk::ImageType::TYPE_2D)
        .tiling(vk::ImageTiling::DRM_FORMAT_MODIFIER_EXT)
        .usage(vk::ImageUsageFlags::SAMPLED)
        .push_next(&mut drm_mod_info)
        .push_next(&mut ext_fmt_info);

    let mut ext_props = vk::ExternalImageFormatProperties::default();
    let mut image_props = vk::ImageFormatProperties2::default().push_next(&mut ext_props);

    let result = unsafe {
        raw_instance.get_physical_device_image_format_properties2(
            phd,
            &format_info,
            &mut image_props,
        )
    };
    result.is_ok()
        && ext_props
            .external_memory_properties
            .external_memory_features
            .contains(vk::ExternalMemoryFeatureFlags::IMPORTABLE)
}

/// Imports a single-plane Linux DMA-BUF surface as a `wgpu::Texture` without copying pixels,
/// returning the texture along with the underlying `vk::Image` for external ownership acquisition.
pub fn import_dmabuf_texture(
    device: &wgpu::Device,
    surface: &DmaBufSurface,
) -> Result<(wgpu::Texture, vk::Image)> {
    anyhow::ensure!(
        surface.width() > 0 && surface.height() > 0,
        "invalid DMA-BUF surface dimensions {}x{}",
        surface.width(),
        surface.height()
    );

    let fd = surface
        .as_fd()
        .try_clone_to_owned()
        .context("failed to duplicate DMA-BUF file descriptor")?;

    let wgpu_format = match surface.format() {
        DmaBufPixelFormat::Bgra8Unorm | DmaBufPixelFormat::Bgrx8Unorm => {
            wgpu::TextureFormat::Bgra8Unorm
        }
        DmaBufPixelFormat::Rgba8Unorm | DmaBufPixelFormat::Rgbx8Unorm => {
            wgpu::TextureFormat::Rgba8Unorm
        }
    };

    let size = wgpu::Extent3d {
        width: surface.width(),
        height: surface.height(),
        depth_or_array_layers: 1,
    };

    let hal_desc = wgpu::hal::TextureDescriptor {
        label: Some("dmabuf_surface"),
        size,
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu_format,
        usage: wgpu::wgt::TextureUses::RESOURCE,
        memory_flags: wgpu::hal::MemoryFlags::empty(),
        texture_binding_view_dimension: Some(wgpu::TextureViewDimension::D2),
        view_formats: Vec::new(),
    };

    let (hal_texture, raw_image) = {
        let hal_device = unsafe { device.as_hal::<wgpu::hal::api::Vulkan>() }
            .context("wgpu device is not backed by Vulkan")?;
        let hal_texture = unsafe {
            hal_device.texture_from_dmabuf_fd(
                fd,
                &hal_desc,
                surface.drm_modifier(),
                surface.stride(),
                surface.offset(),
            )
        }
        .context("Vulkan failed to import DMA-BUF surface")?;
        let raw_image = unsafe { hal_texture.raw_handle() };
        (hal_texture, raw_image)
    };

    let wgpu_desc = wgpu::TextureDescriptor {
        label: Some("dmabuf_surface"),
        size,
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu_format,
        usage: wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
        texture_binding_view_dimension: None,
    };

    let texture = unsafe {
        device.create_texture_from_hal::<wgpu::hal::api::Vulkan>(
            hal_texture,
            &wgpu_desc,
            wgpu::wgt::TextureUses::RESOURCE,
            true,
        )
    };
    Ok((texture, raw_image))
}

/// Records queue-family ownership acquire barriers (`GENERAL -> SHADER_READ_ONLY_OPTIMAL`)
/// for newly imported DMA-BUF Vulkan images on a dedicated command encoder.
pub fn record_dmabuf_acquire_barriers(
    device: &wgpu::Device,
    images: &[vk::Image],
) -> Option<wgpu::CommandBuffer> {
    if images.is_empty() {
        return None;
    }

    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("dmabuf_acquire_encoder"),
    });
    let mut recorded = false;
    unsafe {
        encoder.as_hal_mut::<wgpu::hal::api::Vulkan, _, ()>(|hal_encoder| {
            let (Some(hal_encoder), Some(hal_device)) =
                (hal_encoder, device.as_hal::<wgpu::hal::api::Vulkan>())
            else {
                return;
            };
            let src_queue_family = if hal_device
                .enabled_device_extensions()
                .contains(&ext::queue_family_foreign::NAME)
            {
                vk::QUEUE_FAMILY_FOREIGN_EXT
            } else {
                vk::QUEUE_FAMILY_EXTERNAL
            };
            let dst_queue_family = hal_device.queue_family_index();
            let barriers: Vec<vk::ImageMemoryBarrier<'_>> = images
                .iter()
                .map(|&image| {
                    vk::ImageMemoryBarrier::default()
                        .src_access_mask(vk::AccessFlags::empty())
                        .dst_access_mask(vk::AccessFlags::SHADER_READ)
                        .old_layout(vk::ImageLayout::GENERAL)
                        .new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                        .src_queue_family_index(src_queue_family)
                        .dst_queue_family_index(dst_queue_family)
                        .image(image)
                        .subresource_range(vk::ImageSubresourceRange {
                            aspect_mask: vk::ImageAspectFlags::COLOR,
                            base_mip_level: 0,
                            level_count: 1,
                            base_array_layer: 0,
                            layer_count: 1,
                        })
                })
                .collect();
            let cmd = hal_encoder.raw_handle();
            hal_device.raw_device().cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::TOP_OF_PIPE,
                vk::PipelineStageFlags::FRAGMENT_SHADER,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &barriers,
            );
            recorded = true;
        });
    }
    recorded.then(|| encoder.finish())
}
