#pragma once

#include "VKDMA.h"
#include "VKRenderTargets.h"
#include "VKResourceManager.h"
#include "VKRenderPass.h"
#include "vkutils/image_helpers.h"

#include "../Common/texture_cache.h"
#include "../Common/tiled_dma_copy.hpp"
#include "../Utils/image_utils.hpp"

#include "util/asm.hpp" // vanillad1: fault fast path (X300.3): utils::get_tsc, utils::pause

#include <memory>
#include <vector>

namespace vk
{
	class cached_texture_section;
	class texture_cache;

	struct texture_cache_traits
	{
		using commandbuffer_type      = vk::command_buffer;
		using section_storage_type    = vk::cached_texture_section;
		using texture_cache_type      = vk::texture_cache;
		using texture_cache_base_type = rsx::texture_cache<texture_cache_type, texture_cache_traits>;
		using image_resource_type     = vk::image*;
		using image_view_type         = vk::image_view*;
		using image_storage_type      = vk::image;
		using texture_format          = VkFormat;
		using viewable_image_type     = vk::viewable_image*;
	};

	class cached_texture_section : public rsx::cached_texture_section<vk::cached_texture_section, vk::texture_cache_traits>
	{
		using baseclass = typename rsx::cached_texture_section<vk::cached_texture_section, vk::texture_cache_traits>;
		friend baseclass;

		std::unique_ptr<vk::viewable_image> managed_texture = nullptr;

		// DMA relevant data
		std::unique_ptr<vk::event> dma_fence;
		// vanillad1: staged readbacks (L20.2.1): private copy target when the DMA block is passthrough
		std::unique_ptr<vk::buffer> m_staging;
		void* m_staging_map = nullptr;
		utils::address_range32 m_staged_range{};
		vk::render_device* m_device = nullptr;
		vk::viewable_image* vram_texture = nullptr;
		// vanillad1: fault fast path (X300.3): vk::current_event_id() + 1 when the readback copy was recorded. The primary
		// command buffer is tagged (get_event_id) right before its submit and nothing else advances the counter, so once
		// current_event_id() reaches this, a copy recorded into the primary command buffer has been submitted
		u64 m_vd1_copy_eid = 0;

	public:
		// vanillad1: X515.1 (C, D): the bytes of a bigger replacement image this section holds (0 = none), counted in
		// rsx::vd1_texrepl::g_live_bytes until the section is destroyed
		u64 m_vd1_repl_bytes = 0;
		// vanillad1: X527.15 TEXREUSE: the pack replacement this section's image holds (0 = none or the guest's bytes) and the
		// create flags it was made with; set by upload_image_from_cpu, cleared whenever the image is handed new contents
		u64 m_vd1_reuse_key = 0;
		u32 m_vd1_reuse_flags = 0;

		using baseclass::cached_texture_section;

		void create(u16 w, u16 h, u16 depth, u16 mipmaps, vk::image* image, u32 rsx_pitch, bool managed, u32 gcm_format, bool pack_swap_bytes = false)
		{
			auto new_texture = static_cast<vk::viewable_image*>(image);
			ensure(!exists() || !is_managed() || vram_texture == new_texture);

			if (vram_texture != new_texture && !managed_texture && get_protection() == utils::protection::no)
			{
				// In-place image swap, still locked. Likely a color buffer that got rebound as depth buffer or vice-versa.
				vk::as_rtt(vram_texture)->on_swap_out();

				if (!managed)
				{
					// Incoming is also an external resource, reference it immediately
					vk::as_rtt(image)->on_swap_in(is_locked());
				}
			}

			vram_texture = new_texture;

			ensure(rsx_pitch);

			width = w;
			height = h;
			this->depth = depth;
			this->mipmaps = mipmaps;
			this->rsx_pitch = rsx_pitch;

			this->gcm_format = gcm_format;
			this->pack_unpack_swap_bytes = pack_swap_bytes;

			if (managed)
			{
				managed_texture.reset(vram_texture);
			}

			if (auto rtt = dynamic_cast<vk::render_target*>(image))
			{
				swizzled = (rtt->raster_type != rsx::surface_raster_type::linear);
			}

			if (synchronized)
			{
				// Even if we are managing the same vram section, we cannot guarantee contents are static
				// The create method is only invoked when a new managed session is required
				release_dma_resources();
				synchronized = false;
				flushed = false;
				sync_timestamp = 0ull;
			}

			// Notify baseclass
			baseclass::on_section_resources_created();
		}

		void create(u16 w, u16 h, u16 depth, u16 mipmaps, vk::image* image, u32 rsx_pitch, bool managed, const vk::render_target* surface)
		{
			u32 gcm_format;
			bool swap_bytes;

			if (surface->is_depth_surface())
			{
				gcm_format = (surface->get_surface_depth_format() != rsx::surface_depth_format::z16) ? CELL_GCM_TEXTURE_DEPTH16 : CELL_GCM_TEXTURE_DEPTH24_D8;
				swap_bytes = true;
			}
			else
			{
				auto info = get_compatible_gcm_format(surface->get_surface_color_format());
				gcm_format = info.first;
				swap_bytes = info.second;
			}

			create(w, h, depth, mipmaps, image, rsx_pitch, managed, gcm_format, swap_bytes);
		}

		void release_dma_resources()
		{
			if (dma_fence)
			{
				auto gc = vk::get_resource_manager();
				gc->dispose(dma_fence);
			}

			m_staged_range.invalidate(); // vanillad1: staged readbacks
		}

		void dma_abort() override
		{
			// Called if a reset occurs, usually via reprotect path after a bad prediction.
			// Discard the sync event, the next sync, if any, will properly recreate this.
			ensure(synchronized);
			ensure(!flushed);
			ensure(dma_fence);
			vk::get_resource_manager()->dispose(dma_fence);
		}

		void destroy()
		{
			if (!exists() && context != rsx::texture_upload_context::dma)
				return;

			m_tex_cache->on_section_destroyed(*this);

			vram_texture = nullptr;
			ensure(!managed_texture);
			release_dma_resources();

			if (m_staging) // vanillad1: staged readbacks
			{
				m_staging_map = nullptr;
				vk::get_resource_manager()->dispose(m_staging);
			}

			baseclass::on_section_resources_destroyed();
		}

		bool exists() const
		{
			return (vram_texture != nullptr);
		}

		bool is_managed() const
		{
			return !exists() || managed_texture;
		}

		vk::image_view* get_view(const rsx::texture_channel_remap_t& remap)
		{
			ensure(vram_texture != nullptr);
			return vram_texture->get_view(remap);
		}

		vk::image_view* get_raw_view()
		{
			ensure(vram_texture != nullptr);
			return vram_texture->get_view(rsx::default_remap_vector);
		}

		vk::viewable_image* get_raw_texture()
		{
			return managed_texture.get();
		}

		std::unique_ptr<vk::viewable_image>& get_texture()
		{
			return managed_texture;
		}

		vk::render_target* get_render_target() const
		{
			return vk::as_rtt(vram_texture);
		}

		VkFormat get_format() const
		{
			if (context == rsx::texture_upload_context::dma)
			{
				return VK_FORMAT_R32_UINT;
			}

			ensure(vram_texture != nullptr);
			return vram_texture->format();
		}

		bool is_flushed() const
		{
			//This memory section was flushable, but a flush has already removed protection
			return flushed;
		}

		// vanillad1: fault fast path (X300.3): the readback copy has finished on the GPU (its event is set). With wait_us, a
		// copy whose command buffer has been submitted is waited for up to wait_us; one not submitted yet is not (only the
		// RSX thread's flush would submit it: the caller takes the stock flush request). Under the texture cache's lock.
		bool vd1_copy_done(u64 wait_us) const
		{
			if (!synchronized || !dma_fence)
			{
				rsx::vd1_ff_why::bump(rsx::vd1_ff_why::cd_nofence); // vanillad1: X527
				return false;
			}

			if (dma_fence->status() == VK_EVENT_SET)
			{
				rsx::vd1_ff_why::bump(rsx::vd1_ff_why::cd_set);
				return true;
			}

			if (!wait_us || !m_vd1_copy_eid || vk::current_event_id() < m_vd1_copy_eid)
			{
				rsx::vd1_ff_why::bump(rsx::vd1_ff_why::cd_unsub);
				return false;
			}

			const u64 freq = utils::get_tsc_freq();
			const u64 limit = freq ? wait_us * (freq / 1'000'000) : wait_us * 3'000;
			const u64 t0 = utils::get_tsc();

			while (dma_fence->status() != VK_EVENT_SET)
			{
				if (utils::get_tsc() - t0 > limit)
				{
					rsx::vd1_ff_why::bump(rsx::vd1_ff_why::cd_timeout);
					return false;
				}

				// vanillad1: X527 EVBACK (live): <n> more pauses between polls; each poll is a driver call, and at 200 % the SPUs'
				// fault handlers spun here for 24,673 polls a frame (Frida, the plaza). 0 = one pause, as before
				for (u32 vd1_i = vd1::live(vd1::lf::EVBACK); vd1_i; vd1_i--)
				{
					utils::pause();
				}

				utils::pause();
			}

			rsx::vd1_ff_why::bump(rsx::vd1_ff_why::cd_done);
			return true;
		}

		// vanillad1: X301 (FFLOCK): vd1_copy_done without the wait, as a state: 1 finished on the GPU, 2 submitted and still
		// running (worth waiting for, outside the cache lock), 0 neither (not synchronized, no event, or not submitted yet:
		// only the RSX thread's flush would submit it, so the stock flush request). Under the texture cache's lock.
		int vd1_copy_state() const
		{
			if (!synchronized || !dma_fence)
			{
				return 0;
			}

			if (dma_fence->status() == VK_EVENT_SET)
			{
				return 1;
			}

			if (!m_vd1_copy_eid || vk::current_event_id() < m_vd1_copy_eid)
			{
				return 0;
			}

			return 2;
		}

		void dma_transfer(vk::command_buffer& cmd, vk::image* src, const areai& src_area, const utils::address_range32& valid_range, u32 pitch);

		void copy_texture(vk::command_buffer& cmd, bool miss)
		{
			ensure(exists());

			if (!miss) [[likely]]
			{
				ensure(!synchronized);
				baseclass::on_speculative_flush();
			}
			else
			{
				baseclass::on_miss();
			}

			if (m_device == nullptr)
			{
				m_device = &cmd.get_command_pool().get_owner();
			}

			vk::image* locked_resource = vram_texture;
			u32 transfer_width = width;
			u32 transfer_height = height;
			u32 transfer_x = 0, transfer_y = 0;

			// vanillad1: X527.14c DSHRINK (live SP1) where the readback really converts: the colour section over a hand-off (the
			// depth copy 0x445A3A80 read as BGRA8) still has to inherit the depth surface at the same memory, so its transfer_read
			// barrier below converts every host texel (render_target::memory_barrier -> blitter::scale_image ->
			// copy_image_typeless, D32S8 2048x1248 -> BGRA8 2048x1248, the census's eid 10596-10603) and the NEAREST blit to the
			// guest size keeps one in four. SP1=1: the barrier is left pending (a later consumer inherits as before) and the
			// readback shrinks the depth surface NEAREST first, then converts at the guest size (vk::vd1_dshrink_copy);
			// SP1=2: stock, then the two compared (vk::vd1_dshrink_check). Only one full-cover source of the same memory and host
			// size, both single-sampled, the source current (test()) and with nothing of its own to inherit.
			vk::render_target* vd1_ds_src = nullptr;
			const u32 vd1_ds_mode = vd1::live(vd1::lf::SP1);

			if (context == rsx::texture_upload_context::framebuffer_storage)
			{
				auto surface = vk::as_rtt(vram_texture);

				if (vd1_ds_mode && surface->old_contents.size() == 1 && surface->samples() == 1 &&
					surface->aspect() == VK_IMAGE_ASPECT_COLOR_BIT && rsx::vd1_handoff_nearest(get_section_range()) &&
					(width != surface->width() || height != surface->height()))
				{
					auto* s = static_cast<vk::render_target*>(surface->old_contents[0].source);
					if (s && s != surface && s->samples() == 1 && (s->aspect() & VK_IMAGE_ASPECT_DEPTH_BIT) &&
						s->width() == surface->width() && s->height() == surface->height() &&
						s->get_memory_range() == surface->get_memory_range() && s->old_contents.empty() && s->test())
					{
						vd1_ds_src = s;
					}
				}

				if (vd1_ds_src && vd1_ds_mode == 1)
				{
					vd1_ds_src->memory_barrier(cmd, rsx::surface_access::transfer_read);
				}
				else
				{
					rsx::vd1_rcb_in_readback = true; // vanillad1: RCB range (P13): the readback to guest memory is not a consuming read
					surface->memory_barrier(cmd, rsx::surface_access::transfer_read);
					rsx::vd1_rcb_in_readback = false;
				}
				locked_resource = surface->get_surface(rsx::surface_access::transfer_read);
				transfer_width *= surface->samples_x;
				transfer_height *= surface->samples_y;
			}

			vk::image* target = locked_resource;
			if (transfer_width != locked_resource->width() || transfer_height != locked_resource->height())
			{
				// TODO: Synchronize access to typeles textures
				target = vk::get_typeless_helper(vram_texture->format(), vram_texture->format_class(), transfer_width, transfer_height);
				target->change_layout(cmd, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);

				// Allow bilinear filtering on color textures where compatibility is likely
				// vanillad1: X467.2 p28 (c): VANILLAD1_HANDOFF_NEAREST: a hand-off range holds packed words, not colour: nearest
				const bool vd1_nearest = (target->aspect() == VK_IMAGE_ASPECT_COLOR_BIT) && rsx::vd1_handoff_nearest(get_section_range());
				if (vd1_nearest) rsx::g_vd1_rcb.hn_rb++;
				const auto filter = (target->aspect() == VK_IMAGE_ASPECT_COLOR_BIT && !vd1_nearest) ? VK_FILTER_LINEAR : VK_FILTER_NEAREST;

				// vanillad1: X527.14c DSHRINK (SP1, above): the rectangles the stock copy uses, on the depth source
				const coord3i vd1_src_rect = { 0, 0, 0, static_cast<s32>(locked_resource->width()), static_cast<s32>(locked_resource->height()), 1 };
				const coord3i vd1_dst_rect = { 0, 0, 0, static_cast<s32>(transfer_width), static_cast<s32>(transfer_height), 1 };
				bool vd1_done = false;

				if (vd1_ds_src && vd1_ds_mode == 1 && vd1_nearest)
				{
					vd1_done = vk::vd1_dshrink_copy(cmd, vd1_ds_src, target, vd1_src_rect, vd1_dst_rect);

					if (!vd1_done)
					{
						// Not recorded: the stock barrier the shortcut left pending, then the stock copy below
						auto surface = vk::as_rtt(vram_texture);
						rsx::vd1_rcb_in_readback = true;
						surface->memory_barrier(cmd, rsx::surface_access::transfer_read);
						rsx::vd1_rcb_in_readback = false;
						locked_resource = surface->get_surface(rsx::surface_access::transfer_read);
					}
				}
				else if (vd1_ds_src && vd1_ds_mode == 1)
				{
					// Not NEAREST after all: the stock barrier first
					auto surface = vk::as_rtt(vram_texture);
					rsx::vd1_rcb_in_readback = true;
					surface->memory_barrier(cmd, rsx::surface_access::transfer_read);
					rsx::vd1_rcb_in_readback = false;
					locked_resource = surface->get_surface(rsx::surface_access::transfer_read);
				}

				if (!vd1_done)
				{
					vk::copy_scaled_image(cmd, locked_resource, target,
						areai{ 0, 0, static_cast<s32>(locked_resource->width()), static_cast<s32>(locked_resource->height()) },
						areai{ 0, 0, static_cast<s32>(transfer_width), static_cast<s32>(transfer_height) },
						{}, true, filter);

					if (vd1_ds_src && vd1_ds_mode == 2 && vd1_nearest)
					{
						vk::vd1_dshrink_check(cmd, vd1_ds_src, target, vd1_src_rect, vd1_dst_rect);
					}
				}

				target->change_layout(cmd, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
			}

			const auto internal_bpp = vk::get_format_texel_width(vram_texture->format());
			const auto valid_range = get_confirmed_range();

			if (const auto section_range = get_section_range(); section_range != valid_range)
			{
				if (const auto offset = (valid_range.start - get_section_base()))
				{
					transfer_y = offset / rsx_pitch;
					transfer_x = (offset % rsx_pitch) / internal_bpp;

					ensure(transfer_width >= transfer_x);
					ensure(transfer_height >= transfer_y);
					transfer_width -= transfer_x;
					transfer_height -= transfer_y;
				}

				if (const auto tail = (section_range.end - valid_range.end))
				{
					const auto row_count = tail / rsx_pitch;

					ensure(transfer_height >= row_count);
					transfer_height -= row_count;
				}
			}

			areai src_area;
			src_area.x1 = static_cast<s32>(transfer_x);
			src_area.y1 = static_cast<s32>(transfer_y);
			src_area.x2 = s32(transfer_x + transfer_width);
			src_area.y2 = s32(transfer_y + transfer_height);
			dma_transfer(cmd, target, src_area, valid_range, rsx_pitch);
		}

		/**
		 * Flush
		 */
		void imp_flush() override
		{
			AUDIT(synchronized);

			// Synchronize, reset dma_fence after waiting
			vk::wait_for_event(dma_fence.get(), GENERAL_WAIT_TIMEOUT);

			// Calculate smallest range to flush - for framebuffers, the raster region is enough
			const auto range = (context == rsx::texture_upload_context::framebuffer_storage) ? get_section_range() : get_confirmed_range();
			auto flush_length = range.length();

			const auto tiled_region = rsx::get_current_renderer()->get_tiled_memory_region(range);
			if (tiled_region)
			{
				const auto available_tile_size = tiled_region.tile->size - (range.start - tiled_region.base_address);
				const auto max_content_size = tiled_region.tile->pitch * utils::align(height, 64);
				flush_length = std::min(max_content_size, available_tile_size);
			}

			// vanillad1: RCB changed (P13.2): VANILLAD1_RCB_TRACE: a readback flush into VANILLAD1_RCB_RANGE (which thread, which frame)
			if (const auto rsxthr = rsx::get_current_renderer();
				rsxthr && rsxthr->int_flip_index < rsx::g_vd1_rcb_trace_until.load() && rsx::vd1_rcb_covers(range))
			{
				rsx_log.notice("vanillad1: rcb trace f=%llu flush 0x%x+0x%x %s", rsxthr->int_flip_index, range.start, flush_length, thread_ctrl::get_name());
			}

			if (m_staged_range.valid()) // vanillad1: staged readbacks: exclusions apply
			{
				imp_flush_memcpy(m_staged_range.start, static_cast<u8*>(m_staging_map), m_staged_range.length());
			}
			else
			{
				vk::flush_dma(range.start, flush_length);
			}

#if DEBUG_DMA_TILING
			// Are we a tiled region?
			if (const auto tiled_region = rsx::get_current_renderer()->get_tiled_memory_region(range))
			{
				auto real_data = vm::get_super_ptr<u8>(range.start);
				auto out_data = rsx::simple_array<u8>(tiled_region.tile->size);
				rsx::tile_texel_data<u32>(
					out_data.data(),
					real_data,
					tiled_region.base_address,
					range.start - tiled_region.base_address,
					tiled_region.tile->size,
					tiled_region.tile->bank,
					tiled_region.tile->pitch,
					width,
					height
				);
				std::memcpy(real_data, out_data.data(), flush_length);
			}
#endif

			if (is_swizzled())
			{
				// This format is completely worthless to CPU processing algorithms where cache lines on die are linear.
				// If this is happening, usually it means it was not a planned readback (e.g shared pages situation)
				rsx_log.trace("[Performance warning] CPU readback of swizzled data");

				// Read-modify-write to avoid corrupting already resident memory outside texture region
				void* data = get_ptr(range.start);
				rsx::simple_array<u8> tmp_data(rsx_pitch * height);
				std::memcpy(tmp_data.data(), data, tmp_data.size());

				switch (gcm_format)
				{
				case CELL_GCM_TEXTURE_A8R8G8B8:
				case CELL_GCM_TEXTURE_DEPTH24_D8:
					rsx::convert_linear_swizzle<u32, false>(tmp_data.data(), data, width, height, rsx_pitch);
					break;
				case CELL_GCM_TEXTURE_R5G6B5:
				case CELL_GCM_TEXTURE_DEPTH16:
					rsx::convert_linear_swizzle<u16, false>(tmp_data.data(), data, width, height, rsx_pitch);
					break;
				default:
					rsx_log.error("Unexpected swizzled texture format 0x%x", gcm_format);
				}
			}
		}

		void* map_synchronized(u32, u32)
		{
			return nullptr;
		}

		void finish_flush()
		{
			// vanillad1: X467.2 p28 (d): VANILLAD1_RCB_FLUSH_RESYNC: imp_flush just wrote the surface to guest memory
			if (context == rsx::texture_upload_context::framebuffer_storage && rsx::vd1_rcb_flush_resync()) [[unlikely]]
			{
				vk::as_rtt(vram_texture)->vd1_flush_resync();
			}
		}

		/**
		 * Misc
		 */
		void set_unpack_swap_bytes(bool swap_bytes)
		{
			pack_unpack_swap_bytes = swap_bytes;
		}

		void set_rsx_pitch(u32 pitch)
		{
			ensure(!is_locked());
			rsx_pitch = pitch;
		}

		void sync_surface_memory(const rsx::simple_array<cached_texture_section*>& surfaces)
		{
			auto rtt = vk::as_rtt(vram_texture);
			rtt->sync_tag();

			for (auto& surface : surfaces)
			{
				rtt->inherit_surface_contents(vk::as_rtt(surface->vram_texture));
			}
		}

		bool has_compatible_format(vk::image* tex) const
		{
			return vram_texture->info.format == tex->info.format;
		}

		bool is_depth_texture() const
		{
			return !!(vram_texture->aspect() & VK_IMAGE_ASPECT_DEPTH_BIT);
		}
	};

	class texture_cache : public rsx::texture_cache<vk::texture_cache, vk::texture_cache_traits>
	{
	private:
		using baseclass = rsx::texture_cache<vk::texture_cache, vk::texture_cache_traits>;
		friend baseclass;

		struct cached_image_reference_t
		{
			std::unique_ptr<vk::viewable_image> data;
			texture_cache* parent;

			cached_image_reference_t(texture_cache* parent, std::unique_ptr<vk::viewable_image>& previous);
			~cached_image_reference_t();
		};

		struct cached_image_t
		{
			u64 key;
			std::unique_ptr<vk::viewable_image> data;

			cached_image_t() = default;
			cached_image_t(u64 key_, std::unique_ptr<vk::viewable_image>& data_) :
				key(key_), data(std::move(data_)) {}
		};

	public:
		enum texture_create_flags : u32
		{
			initialize_image_contents = 1,
			do_not_reuse = 2,
			shareable = 4,
			mutable_format = 8
		};

		void on_section_destroyed(cached_texture_section& tex) override;

	private:

		// Vulkan internals
		vk::render_device* m_device;
		vk::memory_type_mapping m_memory_types;
		vk::gpu_formats_support m_formats_support;
		VkQueue m_submit_queue;
		vk::data_heap* m_texture_upload_heap;

		// Stuff that has been dereferenced by the GPU goes into these
		const u32 max_cached_image_pool_size = 256;
		std::deque<cached_image_t> m_cached_images;
		atomic_t<u64> m_cached_memory_size = { 0 };
		shared_mutex m_cached_pool_lock;

		// Blocks some operations when exiting
		atomic_t<bool> m_cache_is_exiting = false;

		// vanillad1: X515.1 (C): the host image shape of the replacement create_new_texture is making (0 = the guest's shape)
		struct vd1_host_shape_t
		{
			u16 w = 0, h = 0, mips = 0;
			u64 bytes = 0;
		};
		vd1_host_shape_t m_vd1_host_shape{};

		// vanillad1: X527.15 TEXREUSE (live): the images of destroyed sections that held a pack replacement, kept with their
		// contents by the replacement's key (a bounded pool, newest first, under m_cached_pool_lock), handed back to the next
		// upload of the same replacement instead of a new image and a new upload
		struct vd1_reuse_entry_t
		{
			u64 key = 0;
			u32 flags = 0;
			std::unique_ptr<vk::viewable_image> image;
		};
		std::deque<vd1_reuse_entry_t> m_vd1_reuse_pool;
		u64 m_vd1_reuse_pool_bytes = 0;
		// one upload_image_from_cpu -> create_new_texture hand-off (RSX thread)
		u64 m_vd1_reuse_want = 0;
		u32 m_vd1_reuse_want_flags = 0;
		std::unique_ptr<vk::viewable_image> m_vd1_reuse_image;
		u32 m_vd1_reuse_got = 0; // 1 = this section's own image, 2 = the pool's
		struct vd1_reuse_stats_t
		{
			u32 asked = 0, hit_same = 0, hit_pool = 0, would_same = 0, would_pool = 0, put = 0, replaced = 0, evicted = 0, returned = 0, stale = 0;
			u64 skipped_bytes = 0, last_ms = 0;
		} m_vd1_reuse_stats{};
		void vd1_reuse_put(u64 key, u32 flags, std::unique_ptr<vk::viewable_image>& image);
		std::unique_ptr<vk::viewable_image> vd1_reuse_take(u64 key, u32 flags, bool peek_only);
		void vd1_reuse_drop_all(bool now);
		void vd1_reuse_frame();

		void clear();

		VkComponentMapping apply_component_mapping_flags(u32 gcm_format, rsx::component_order flags, const rsx::texture_channel_remap_t& remap_vector) const;

		void copy_transfer_regions_impl(vk::command_buffer& cmd, vk::image* dst, const rsx::simple_array<copy_region_descriptor>& sections_to_transfer) const;

		vk::image* get_template_from_collection_impl(const rsx::simple_array<copy_region_descriptor>& sections_to_transfer) const;

		std::unique_ptr<vk::viewable_image> find_cached_image(VkFormat format, u16 w, u16 h, u16 d, u16 mipmaps, VkImageType type, VkImageCreateFlags create_flags, VkImageUsageFlags usage, VkSharingMode sharing);

	protected:
		vk::image_view* create_temporary_subresource_view_impl(
			vk::command_buffer& cmd, vk::image* source, VkImageType image_type, VkImageViewType view_type,
			u32 gcm_format, u16 w, u16 h, u16 d, u8 mips, const rsx::texture_channel_remap_t& remap_vector,
			const copy_region_descriptor* copy = nullptr);

		vk::image_view* create_temporary_subresource_view(vk::command_buffer& cmd, const deferred_subresource& desc) override;

		vk::image_view* generate_cubemap_from_images(vk::command_buffer& cmd, const deferred_subresource& desc) override;

		vk::image_view* generate_3d_from_2d_images(vk::command_buffer& cmd, const deferred_subresource& desc) override;
		vk::image_view* generate_reinterpreted_from_surface(vk::command_buffer& cmd, const deferred_subresource& desc) override; // vanillad1: LUT on the GPU (X302)

		vk::image_view* generate_atlas_from_images(vk::command_buffer& cmd, const deferred_subresource& desc) override;

		vk::image_view* generate_2d_mipmaps_from_images(vk::command_buffer& cmd, const deferred_subresource& desc) override;

		void release_temporary_subresource(vk::image_view* view) override;
		u64 vd1_source_version(vk::image* src) const override; // vanillad1: X527.15 SP6-SP8

		void initialize_subresource_from_memory(vk::command_buffer& cmd, vk::image* dst, const deferred_subresource& desc, rsx::texture_dimension_extended type) const;

		void update_image_contents(vk::command_buffer& cmd, vk::image_view* dst_view, const deferred_subresource& desc) override;

		cached_texture_section* create_new_texture(vk::command_buffer& cmd, const utils::address_range32& rsx_range, u16 width, u16 height, u16 depth, u16 mipmaps, u32 pitch,
			u32 gcm_format, rsx::texture_upload_context context, rsx::texture_dimension_extended type, bool swizzled, rsx::component_order swizzle_flags, rsx::flags32_t flags) override;

		cached_texture_section* create_nul_section(vk::command_buffer& cmd, const utils::address_range32& rsx_range, const rsx::image_section_attributes_t& attrs,
			const rsx::GCM_tile_reference& tile, bool memory_load) override;

		cached_texture_section* upload_image_from_cpu(vk::command_buffer& cmd, const utils::address_range32& rsx_range, u16 width, u16 height, u16 depth, u16 mipmaps, u32 pitch, u32 gcm_format,
			rsx::texture_upload_context context, const std::vector<rsx::subresource_layout>& subresource_layout, rsx::texture_dimension_extended type, bool swizzled) override;

		void set_component_order(cached_texture_section& section, u32 gcm_format, rsx::component_order expected_flags) override;

		void insert_texture_barrier(vk::command_buffer& cmd, vk::image* tex, bool strong_ordering) override;

		bool render_target_format_is_compatible(vk::image* tex, u32 gcm_format) override;

		void prepare_for_dma_transfers(vk::command_buffer& cmd) override;

		void cleanup_after_dma_transfers(vk::command_buffer& cmd) override;

	public:
		using baseclass::texture_cache;

		void initialize(vk::render_device& device, VkQueue submit_queue, vk::data_heap& upload_heap);

		void destroy() override;

		std::unique_ptr<vk::viewable_image> create_temporary_subresource_storage(
			rsx::format_class format_class, VkFormat format,
			u16 width, u16 height, u16 depth, u16 layers, u8 mips,
			VkImageType image_type, VkFlags image_flags, VkFlags usage_flags);

		void dispose_reusable_image(std::unique_ptr<vk::viewable_image>& tex);

		bool is_depth_texture(u32 rsx_address, u32 rsx_size) override;

		void on_frame_end() override;

		vk::viewable_image* upload_image_simple(vk::command_buffer& cmd, VkFormat format, u32 address, u32 width, u32 height, u32 pitch);

		bool blit(const rsx::blit_src_info& src, const rsx::blit_dst_info& dst, bool interpolate, vk::surface_cache& m_rtts, vk::command_buffer& cmd);

		u32 get_unreleased_textures_count() const override;

		bool handle_memory_pressure(rsx::problem_severity severity) override;

		u64 get_temporary_memory_in_use() const;

		bool is_overallocated() const;

		// vanillad1: X527.14 TCWAIT (live): a fault whose sections all hold a readback copy already submitted to the GPU waits
		// for those copies here, in rounds ~20 us apart, under the cache's reader lock only for each look (stock flush_all waits
		// in imp_flush under the exclusive lock, so every other thread's fault queued behind the GPU: SPUs and PPU job #1 in
		// region_intersects_cache, X527 fight). Afterwards the stock flush_all finds the events set and holds its lock briefly.
		// limit_us = 0: look once (check mode). Returns 0 nothing to wait for (every copy done, or one the stock path must still
		// record or submit, or a flush_always section), 1 waited until every copy finished, 2 gave up (the cache changed or a
		// copy was dropped meanwhile), 3 a copy is still running (check mode: stock would wait under the lock), 4 timed out.
		// vanillad1: X527.14 HO2: a locked section (page-guarded or hashed) still covers the page holding addr
		bool vd1_page_locked(u32 addr)
		{
			const auto page = utils::address_range32::start_length(addr & ~0xfffu, 0x1000);
			reader_lock lock(m_cache_mutex);
			return m_storage.range_begin(page, rsx::section_bounds::locked_range, true) != m_storage.range_end();
		}

		// vanillad1: X527.14c: keep_on_retag = the cache tag moving does not end the wait (any thread's classification moves it,
		// so during a ~1.7 ms GPU wait it nearly always moved, and the pre-wait gave up into flush_all's slower re-classify path).
		// Each section's own state is read under the reader lock; the storage outlives the wait (only the RSX thread purges, under
		// the exclusive lock), and a dropped copy reads 0 and ends it.
		int vd1_tc_prewait(const thrashed_set& data, u64 limit_us, bool keep_on_retag = false)
		{
			if (data.sections_to_flush.empty())
			{
				return 0;
			}

			const u64 freq = utils::get_tsc_freq();
			const u64 per_us = freq ? freq / 1'000'000 : 3'000;
			const u64 t0 = utils::get_tsc();
			bool waited = false;

			for (;;)
			{
				{
					reader_lock lock(m_cache_mutex);

					if (m_cache_update_tag.load() != data.cache_tag && !(keep_on_retag && waited))
					{
						return waited ? 2 : 0;
					}

					bool pending = false;

					for (const auto* surface : data.sections_to_flush)
					{
						if (surface->get_memory_read_flags() == rsx::memory_read_flags::flush_always)
						{
							return waited ? 2 : 0;
						}

						const int state = surface->vd1_copy_state();

						if (state == 0)
						{
							return waited ? 2 : 0;
						}

						pending = pending || state == 2;
					}

					if (!pending)
					{
						return waited ? 1 : 0;
					}

					if (!limit_us)
					{
						return 3;
					}
				}

				if (utils::get_tsc() - t0 > limit_us * per_us)
				{
					return 4;
				}

				waited = true;
				const u64 tg = utils::get_tsc();

				while (utils::get_tsc() - tg < 20 * per_us)
				{
					utils::pause();
				}
			}
		}
	};
}
