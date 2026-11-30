#pragma once

// vanillad1: X527.18 round 3: TLFAST (live SP25), the 8-bit RGBA typeless conversion without the copy out.
// copy_image_typeless turns a B8G8R8A8 / R8G8B8A8 rectangle into a 16-bit-component format (R16G16_SFLOAT, R16G16B16A16_SFLOAT,
// ...: get_format_convert_flags {true, 2} against the source's {true, 4}) by copying the source to the scratch buffer, swapping
// the halves of every 32-bit word (cs_shuffle_32_16, bswap_u16_u32) and copying the buffer into the destination. The X527
// census (plaza, 200 %): eid 16232-16237, BGRA8 2048x1248 -> R16G16_FLOAT 2048x1248, 0.68 ms; eid 17853-17905, four BGRA8
// 2048x624 -> RGBA16F 1024x624 into a typeless helper (then the texture cache's NEAREST blit to 512x312), 1.5 ms with the blits.
// SP25=1: one compute pass reads the source as a sampled image (texelFetch of a UNORM8 texel, the byte back by round(x * 255):
// exact) and writes the swapped words: into the scratch buffer, then the stock copy into the destination (no copy out); or,
// when the destination was made with STORAGE and a mutable format (a typeless helper under VANILLAD1_TYPELESS_STORE=1,
// scratch.cpp), straight into it through an R32_UINT / R32G32_UINT view (no copy at all). The words land where the buffer's
// tightly packed rows put them (the n-th word of the source rectangle, row by row, is the n-th word of the destination's).
// SP25=2 = check mode: stock writes the destination; on one call in 30 the fast path also runs into a check image, both are
// read back and compared byte for byte when the GPU is done. 0 = stock. Line every 10 s: "vanillad1: TLFAST 10s".
// Header only, included by VKTexture.cpp alone.

#include "VKCompute.h"
#include "VKFormats.h"
#include "VKHelpers.h"
#include "VKResourceManager.h"
#include "vkutils/barriers.h"
#include "vkutils/buffer_object.h"
#include "vkutils/image.h"
#include "vkutils/sampler.h"
#include "vkutils/scratch.h"
#include "vkutils/sync.h"

#include "Emu/Cell/timers.hpp"
#include "Emu/vd1_live.h"

#include <array>
#include <atomic>
#include <mutex>

namespace vk
{
	namespace vd1_tlfast
	{
		static std::atomic<u32> g_eligible{0}, g_buf{0}, g_img{0}, g_other{0}, g_checks{0}, g_equal{0}, g_diff{0}, g_diff_bytes{0};
		static std::atomic<u64> g_last_log{0};

		// Mode 0: into the scratch buffer (binding 0 the buffer, 1 the source); 1 / 2: into the destination through an R32_UINT /
		// R32G32_UINT view (binding 0 the source, 1 the view). The bindings are 0 .. N-1 (the descriptor table needs no gap).
		template <int Mode>
		struct pass_t : compute_task
		{
			std::unique_ptr<vk::sampler> m_sampler;
			const vk::image_view* m_src_view = nullptr;   // (m_src is compute_task's shader text)
			const vk::image_view* m_out_view = nullptr;
			const vk::buffer* m_buf = nullptr;
			u32 m_buf_len = 0;
			std::array<u32, 12> m_pc{};   // src x, y, w, h; dst x, y, w, h; RGBA byte order; the buffer's word offset; -; -

			pass_t()
			{
				ssbo_count = Mode == 0 ? 1 : 0;
				use_push_constants = true;
				push_constants_size = 48;
				create();

				m_src = R"(
#version 450
layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;
layout(push_constant) uniform pc_t { uint sx, sy, sw, sh, dx, dy, dw, dh, rgba, off, pad0, pad1; };
#define MODE %mode
#if MODE == 0
layout(set = 0, binding = 0, std430) buffer ssbo0 { uint data[]; };
layout(set = 0, binding = 1) uniform sampler2D src;
#elif MODE == 1
layout(set = 0, binding = 0) uniform sampler2D src;
layout(set = 0, binding = 1, r32ui) uniform writeonly uimage2D dst;
#else
layout(set = 0, binding = 0) uniform sampler2D src;
layout(set = 0, binding = 1, rg32ui) uniform writeonly uimage2D dst;
#endif

// the n-th 32-bit word copy_image_to_buffer writes for the source rectangle (one texel a word), its halves swapped
uint word_at(uint n)
{
	const vec4 c = texelFetch(src, ivec2(int(sx + n % sw), int(sy + n / sw)), 0);
	const uvec4 b = uvec4(round(clamp(c, 0.0, 1.0) * 255.0));
	const uint w = rgba != 0u ? (b.r | (b.g << 8) | (b.b << 16) | (b.a << 24)) : (b.b | (b.g << 8) | (b.r << 16) | (b.a << 24));
	return (w << 16) | (w >> 16);
}

void main()
{
	const uint i = (gl_WorkGroupID.y * gl_NumWorkGroups.x + gl_WorkGroupID.x) * 64u + gl_LocalInvocationID.x;
#if MODE == 0
	if (i >= sw * sh) return;
	data[off + i] = word_at(i);
#else
	if (i >= dw * dh) return;
	const ivec2 p = ivec2(int(dx + i % dw), int(dy + i / dw));
#if MODE == 1
	imageStore(dst, p, uvec4(word_at(i), 0u, 0u, 0u));
#else
	imageStore(dst, p, uvec4(word_at(i * 2u), word_at(i * 2u + 1u), 0u, 0u));
#endif
#endif
}
)";
				const std::pair<std::string_view, std::string> syntax_replace[] = { { "%mode", std::to_string(Mode) } };
				m_src = fmt::replace_all(m_src, syntax_replace);
			}

			std::vector<glsl::program_input> get_inputs() override
			{
				auto result = compute_task::get_inputs();
				const u32 tex = Mode == 0 ? 1u : 0u;
				result.push_back(glsl::program_input::make(::glsl::glsl_compute_program, "src", vk::glsl::input_type_texture, 0, tex));
				if constexpr (Mode != 0)
				{
					result.push_back(glsl::program_input::make(::glsl::glsl_compute_program, "dst", vk::glsl::input_type_storage_texture, 0, 1));
				}
				return result;
			}

			void bind_resources(const vk::command_buffer& cmd) override
			{
				if (!m_sampler)
				{
					m_sampler = std::make_unique<vk::sampler>(*vk::get_current_renderer(),
						VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
						VK_FALSE, 0.f, 1.f, 0.f, 0.f, VK_FILTER_NEAREST, VK_FILTER_NEAREST, VK_SAMPLER_MIPMAP_MODE_NEAREST, VK_BORDER_COLOR_FLOAT_OPAQUE_BLACK);
				}
				vkCmdPushConstants(cmd, m_program->layout(), VK_SHADER_STAGE_COMPUTE_BIT, 0, push_constants_size, m_pc.data());
				const vk::sampler& sampler = *m_sampler;
				if constexpr (Mode == 0)
				{
					m_program->bind_uniform({ *m_buf, 0, m_buf_len }, 0, 0);
					m_program->bind_uniform({ *m_src_view, sampler }, 0, 1);
				}
				else
				{
					m_program->bind_uniform({ *m_src_view, sampler }, 0, 0);
					m_program->bind_uniform({ *m_out_view }, 0, 1);
				}
			}
		};

		inline bool storable(const vk::image* img)
		{
			return (img->info.usage & VK_IMAGE_USAGE_STORAGE_BIT) && (img->info.flags & VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT) &&
				img->info.imageType == VK_IMAGE_TYPE_2D && img->samples() == 1;
		}

		// The conversion this path reproduces, and an image it can read: 0 = not this case
		inline vk::viewable_image* eligible(vk::image* src, vk::image* dst, const coord3i& src_rect, const coord3i& dst_rect,
			const rsx::image_copy_subresource_layers& mip_layers, VkImageAspectFlags src_mask, VkImageAspectFlags dst_mask)
		{
			const VkFormat sf = src->format();
			if (src == dst || (sf != VK_FORMAT_B8G8R8A8_UNORM && sf != VK_FORMAT_R8G8B8A8_UNORM) ||
				src->aspect() != VK_IMAGE_ASPECT_COLOR_BIT || dst->aspect() != VK_IMAGE_ASPECT_COLOR_BIT ||
				!(src_mask & VK_IMAGE_ASPECT_COLOR_BIT) || !(dst_mask & VK_IMAGE_ASPECT_COLOR_BIT))
			{
				return nullptr;
			}

			const auto dconv = get_format_convert_flags(dst->format());
			if (!dconv.first || dconv.second != 2)
			{
				return nullptr;   // not the halves swap (cs_shuffle_32_16)
			}

			g_eligible++;
			const u32 dst_bpp = vk::get_format_texel_width(dst->format());
			const u64 src_bytes = u64{4} * static_cast<u32>(src_rect.width) * static_cast<u32>(src_rect.height);
			const u64 dst_bytes = u64{dst_bpp} * static_cast<u32>(dst_rect.width) * static_cast<u32>(dst_rect.height);
			auto* view_src = dynamic_cast<vk::viewable_image*>(src);
			if (!view_src || !(src->info.usage & VK_IMAGE_USAGE_SAMPLED_BIT) || src->info.imageType != VK_IMAGE_TYPE_2D || src->samples() != 1 ||
				mip_layers.mipmap_count != 1 || mip_layers.layer_count != 1 || mip_layers.src_mip_level != 0 || mip_layers.src_layer != 0 ||
				src_rect.depth != 1 || dst_rect.depth != 1 || src_rect.z != 0 || dst_rect.z != 0 ||
				src_rect.width <= 0 || src_rect.height <= 0 || dst_rect.width <= 0 || dst_rect.height <= 0 ||
				(dst_bpp != 4 && dst_bpp != 8) || src_bytes != dst_bytes)
			{
				g_other++;
				return nullptr;
			}
			return view_src;
		}

		// The fast conversion of src_rect into out at out_rect (out: the destination or the check image). It records
		// everything, including the layouts it needs; true = done
		inline bool convert(const vk::command_buffer& cmd, vk::viewable_image* src, vk::image* out, const coord3i& src_rect, const coord3i& out_rect,
			const rsx::image_copy_subresource_layers& mip_layers, bool count)
		{
			if (vk::is_renderpass_open(cmd))
			{
				vk::end_renderpass(cmd);
			}

			const u32 out_bpp = vk::get_format_texel_width(out->format());
			const bool direct = storable(out) && mip_layers.dst_mip_level == 0 && mip_layers.dst_layer == 0;
			const u32 sw = static_cast<u32>(src_rect.width), sh = static_cast<u32>(src_rect.height);
			const u32 dw = static_cast<u32>(out_rect.width), dh = static_cast<u32>(out_rect.height);
			const u32 rgba = src->format() == VK_FORMAT_R8G8B8A8_UNORM ? 1u : 0u;
			const std::array<u32, 12> pc = { static_cast<u32>(src_rect.x), static_cast<u32>(src_rect.y), sw, sh,
				static_cast<u32>(out_rect.x), static_cast<u32>(out_rect.y), dw, dh, rgba, 0u, 0u, 0u };

			// The source sampled (its own GENERAL kept, an active render target's); the global barriers bring the compute stage
			// in (a SHADER_READ_ONLY transition waits for the fragment / vertex stages only), as vd1_area_shrink.h does
			src->push_layout(cmd, src->current_layout == VK_IMAGE_LAYOUT_GENERAL ? VK_IMAGE_LAYOUT_GENERAL : VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
			const vk::image_view* sv = src->get_view(rsx::default_remap_vector.with_encoding(VK_REMAP_IDENTITY));

			if (direct)
			{
				out->push_layout(cmd, VK_IMAGE_LAYOUT_GENERAL);
				vk::insert_global_memory_barrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
					VK_ACCESS_MEMORY_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);

				const VkComponentMapping identity = { VK_COMPONENT_SWIZZLE_IDENTITY, VK_COMPONENT_SWIZZLE_IDENTITY, VK_COMPONENT_SWIZZLE_IDENTITY, VK_COMPONENT_SWIZZLE_IDENTITY };
				const VkImageSubresourceRange range = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
				auto view = std::make_unique<vk::image_view>(*vk::get_current_renderer(), out, out_bpp == 8 ? VK_FORMAT_R32G32_UINT : VK_FORMAT_R32_UINT,
					VK_IMAGE_VIEW_TYPE_2D, identity, range);
				const u32 groups = (dw * dh + 63) / 64;
				if (out_bpp == 8)
				{
					auto* t = vk::get_compute_task<pass_t<2>>();
					t->m_src_view = sv; t->m_out_view = view.get(); t->m_pc = pc;
					t->run(cmd, groups);
				}
				else
				{
					auto* t = vk::get_compute_task<pass_t<1>>();
					t->m_src_view = sv; t->m_out_view = view.get(); t->m_pc = pc;
					t->run(cmd, groups);
				}

				vk::insert_global_memory_barrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
					VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT);
				out->pop_layout(cmd);
				src->pop_layout(cmd);
				vk::get_resource_manager()->dispose(view);
				if (count) g_img++;
				return true;
			}

			// Into the scratch buffer at word 0 (as stock), then the stock copy into the destination
			const u32 len = sw * sh * 4;
			vk::buffer* scratch = vk::get_scratch_buffer(cmd, calculate_working_buffer_size(len, src->aspect() | out->aspect()),
				VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT);
			vk::insert_global_memory_barrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
				VK_ACCESS_MEMORY_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT);

			auto* t = vk::get_compute_task<pass_t<0>>();
			t->m_src_view = sv; t->m_buf = scratch; t->m_buf_len = len; t->m_pc = pc;
			t->run(cmd, (sw * sh + 63) / 64);

			vk::insert_buffer_memory_barrier(cmd, scratch->value, 0, len, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
				VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT);
			vk::insert_global_memory_barrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_VERTEX_SHADER_BIT, 0, 0);
			src->pop_layout(cmd);

			VkBufferImageCopy dst_copy{};
			dst_copy.imageExtent = { dw, dh, 1 };
			dst_copy.imageOffset = { out_rect.x, out_rect.y, 0 };
			dst_copy.imageSubresource = { out->aspect(), mip_layers.dst_mip_level, mip_layers.dst_layer, 1 };
			out->push_layout(cmd, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
			vk::copy_buffer_to_image(cmd, scratch, out, dst_copy);
			out->pop_layout(cmd);
			if (count) g_buf++;
			return true;
		}

		inline void log()
		{
			const u64 now = get_system_time() / 1000;
			u64 last = g_last_log.load();
			if (now - last < 10'000 || !g_last_log.compare_exchange_strong(last, now))
			{
				return;
			}

			rsx_log.notice("vanillad1: TLFAST 10s: SP25=%u 8-bit RGBA -> 16-bit-component typeless copies %u: fast into the buffer %u, straight into the "
				"destination %u, not this shape %u; check: compared %u, equal %u, different %u (differing bytes in the last %u)",
				vd1::live(vd1::lf::SP25), g_eligible.exchange(0), g_buf.exchange(0), g_img.exchange(0), g_other.exchange(0), g_checks.exchange(0),
				g_equal.exchange(0), g_diff.exchange(0), g_diff_bytes.load());
		}

		struct check_t
		{
			std::mutex mtx;
			std::unique_ptr<vk::image> img;     // the fast path's result in check mode
			std::unique_ptr<vk::buffer> buf;    // host-visible: [stock | fast]
			std::unique_ptr<vk::event> done;
			u32 bytes = 0;                      // of one half
			u32 calls = 0;
		};

		inline check_t& check()
		{
			static check_t s;
			return s;
		}

		// Check mode, after stock wrote dst: compare a finished check, then (one call in 30, none pending) run the fast path into
		// the check image (made storable, so the direct form is checked when dst is storable, else the buffer form) and queue both
		// readbacks
		inline void run_check(const vk::command_buffer& cmd, vk::viewable_image* src, vk::image* dst, const coord3i& src_rect, const coord3i& dst_rect,
			const rsx::image_copy_subresource_layers& mip_layers)
		{
			auto& c = check();
			std::lock_guard lock(c.mtx);

			if (c.done)
			{
				if (c.done->status() != VK_EVENT_SET)
				{
					return;
				}

				const u8* p = static_cast<const u8*>(c.buf->map(0, u64{c.bytes} * 2));
				u32 diff = 0;
				for (u32 i = 0; i < c.bytes; i++)
				{
					diff += p[i] != p[c.bytes + i];
				}
				c.buf->unmap();
				g_checks++;
				(diff ? g_diff : g_equal)++;
				g_diff_bytes.store(diff);
				vk::get_resource_manager()->dispose(c.done);
			}

			if ((c.calls++ % 30) != 0)
			{
				return;
			}

			const u32 dw = static_cast<u32>(dst_rect.width), dh = static_cast<u32>(dst_rect.height);
			const u32 bytes = dw * dh * vk::get_format_texel_width(dst->format());
			const auto& dev = *vk::get_current_renderer();
			const bool want_direct = storable(dst) && mip_layers.dst_mip_level == 0 && mip_layers.dst_layer == 0;
			const VkImageUsageFlags usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | (want_direct ? VK_IMAGE_USAGE_STORAGE_BIT : 0);
			const VkImageCreateFlags flags = want_direct ? (VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT | VK_IMAGE_CREATE_EXTENDED_USAGE_BIT) : 0;

			if (!c.img || c.img->width() < dw || c.img->height() < dh || c.img->format() != dst->format() || c.img->info.usage != usage)
			{
				if (c.img) vk::get_resource_manager()->dispose(c.img);
				c.img.reset(new vk::image(dev, dev.get_memory_mapping().device_local, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
					VK_IMAGE_TYPE_2D, dst->format(), utils::align(dw, 256u), utils::align(dh, 256u), 1, 1, 1, VK_SAMPLE_COUNT_1_BIT, VK_IMAGE_LAYOUT_UNDEFINED,
					VK_IMAGE_TILING_OPTIMAL, usage, flags, VMM_ALLOCATION_POOL_SCRATCH, dst->format_class()));
				c.img->change_layout(cmd, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
			}

			if (!c.buf || c.buf->size() < u64{bytes} * 2)
			{
				if (c.buf) vk::get_resource_manager()->dispose(c.buf);
				c.buf = std::make_unique<vk::buffer>(dev, u64{bytes} * 2, dev.get_memory_mapping().host_visible_coherent,
					VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, VK_BUFFER_USAGE_TRANSFER_DST_BIT, 0, VMM_ALLOCATION_POOL_UNDEFINED);
			}

			rsx::image_copy_subresource_layers layers{};
			convert(cmd, src, c.img.get(), src_rect, { 0, 0, 0, dst_rect.width, dst_rect.height, 1 }, layers, false);

			VkBufferImageCopy r{};
			r.imageExtent = { dw, dh, 1 };

			dst->push_layout(cmd, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
			r.bufferOffset = 0;
			r.imageOffset = { dst_rect.x, dst_rect.y, 0 };
			r.imageSubresource = { dst->aspect(), mip_layers.dst_mip_level, mip_layers.dst_layer, 1 };
			vkCmdCopyImageToBuffer(cmd, dst->value, dst->current_layout, c.buf->value, 1, &r);
			dst->pop_layout(cmd);

			c.img->push_layout(cmd, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
			r.bufferOffset = bytes;
			r.imageOffset = { 0, 0, 0 };
			r.imageSubresource = { c.img->aspect(), 0, 0, 1 };
			vkCmdCopyImageToBuffer(cmd, c.img->value, c.img->current_layout, c.buf->value, 1, &r);
			c.img->pop_layout(cmd);

			VkBufferMemoryBarrier2KHR barrier =
			{
				.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2_KHR,
				.srcStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT_KHR,
				.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT_KHR,
				.dstStageMask = VK_PIPELINE_STAGE_2_HOST_BIT_KHR,
				.dstAccessMask = VK_ACCESS_2_HOST_READ_BIT_KHR,
				.buffer = c.buf->value,
				.offset = 0,
				.size = u64{bytes} * 2
			};

			c.done = std::make_unique<vk::event>(dev, sync_domain::host);
			c.done->signal(cmd,
			{
				.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
				.bufferMemoryBarrierCount = 1,
				.pBufferMemoryBarriers = &barrier
			});
			c.bytes = bytes;
		}
	}
}
