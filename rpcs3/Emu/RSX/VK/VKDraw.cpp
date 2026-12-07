#include "stdafx.h"
#include "Emu/vd1_live.h"
#include "Emu/Cell/timers.hpp" // vanillad1: X527.14c SP3
#include "Emu/Memory/vm.h"     // vanillad1: X527.14m RMEMO
#include <algorithm>
#include <unordered_map>
#include "../Common/BufferUtils.h"
#include "../Program/GLSLCommon.h"
#include "../rsx_methods.h"
#include "Emu/RSX/vd1_halves.h" // vanillad1: X548.3 S1 G1: rsx::back_regs()
#include "../vd1_offscreen.h" // vanillad1: X527.21 OFFSCREEN (SP48)

#include "VKAsyncScheduler.h"
#include "VKGSRender.h"
#include "vd1_shadow_scaled.h" // vanillad1: X515.2
#include "vd1_vxenv.h" // vanillad1: X536 build 2 geometry (SP63)
#include "vkutils/buffer_object.h"
#include "vkutils/chip_class.h"
#include <vulkan/vulkan_core.h>
#include "util/tsc.hpp"     // vanillad1: X527.17f PSTAGE
#include "util/sysinfo.hpp"

namespace
{
	// vanillad1: X527.17f PSTAGE (live SP20=1), counting only: per draw, the dirty bits that ran the program stage, its
	// cycles (analyse_current_rsx_pipeline + load_program), and whether the result changed. A 10-s line.
	struct vd1_pstage_stats
	{
		u64 draws = 0, ran = 0, same = 0;
		u64 fp_ucode = 0, vp_ucode = 0, fp_state = 0, vp_state = 0, config = 0, instancing = 0;
		u64 cycles = 0, cycles_same = 0, cycles_idle = 0;
		u64 last_us = 0;
	};
	vd1_pstage_stats s_vd1_ps;

	// vanillad1: X527.17g DRAWCLASS (live SP34=1), counting only: the cost of a draw a merge could absorb. A draw is "clean"
	// when it enters VKGSRender::end with no program, pipeline-config or texture dirty bit and no fragment texture marked
	// dirty: the same program, pipeline and textures as the draw before it, only constants, ranges, index address or
	// vertex offsets changed (draw_merge.md: ~70 % of a plaza frame by the capture). Per class: draws and end()'s cycles; a
	// clean draw right after another draw is "absorbable" (it would join the previous draw's merged run). A 10-s line.
	// X527.17h fix: build 83e2d805 read "clean 0" on every draw. The texture test looked at all 16 units' m_textures_dirty,
	// but load_texture_env clears only the units the fragment program references: a unit written once and never sampled
	// stays dirty for good. Now only the referenced units count, and each reason a draw is not clean is counted on its own
	// (the line names them), so a bit that is set on every draw shows.
	enum vd1_dc_reason : u32
	{
		dc_fp_ucode, dc_vp_ucode, dc_fp_state, dc_vp_state, dc_instancing, dc_config, dc_ftex_state, dc_vtex_state, dc_samplers,
		dc_texture, dc_reasons
	};

	struct vd1_drawclass_stats
	{
		u64 draws = 0, clean = 0, absorbable = 0, cycles = 0, cycles_clean = 0, cycles_absorbable = 0;
		u64 why[dc_reasons] = {};
		u64 last_us = 0;
		bool prev_drawn = false;
	};
	vd1_drawclass_stats s_vd1_dc;

	void vd1_drawclass_note(bool clean, u64 cycles)
	{
		auto& s = s_vd1_dc;
		s.draws++;
		s.cycles += cycles;
		if (clean)
		{
			s.clean++;
			s.cycles_clean += cycles;
			if (s.prev_drawn)
			{
				s.absorbable++;
				s.cycles_absorbable += cycles;
			}
		}
		s.prev_drawn = true;
		if (s.draws & 1023)
		{
			return;
		}
		const u64 now = get_system_time();
		if (!s.last_us)
		{
			s.last_us = now;
			return;
		}
		if (now - s.last_us < 10'000'000)
		{
			return;
		}
		const double ms_per_cycle = 1000.0 / static_cast<double>(std::max<u64>(utils::get_tsc_freq(), 1));
		const double us_clean = s.clean ? static_cast<double>(s.cycles_clean) * ms_per_cycle * 1000.0 / static_cast<double>(s.clean) : 0.0;
		const double us_other = (s.draws > s.clean) ? static_cast<double>(s.cycles - s.cycles_clean) * ms_per_cycle * 1000.0 /
			static_cast<double>(s.draws - s.clean) : 0.0;
		rsx_log.notice("vanillad1: DRAWCLASS 10s: draws %llu, clean %llu (absorbable %llu); end() %.1f ms in all, clean draws %.1f ms "
			"(%.2f us each), absorbable %.1f ms, the others %.2f us each; not clean by (a draw can have several): fp ucode %llu, "
			"vp ucode %llu, fp state %llu, vp state %llu, instancing %llu, pipeline config %llu, fragment texture state %llu, "
			"vertex texture state %llu, samplers %llu, a referenced texture %llu",
			s.draws, s.clean, s.absorbable, static_cast<double>(s.cycles) * ms_per_cycle, static_cast<double>(s.cycles_clean) * ms_per_cycle,
			us_clean, static_cast<double>(s.cycles_absorbable) * ms_per_cycle, us_other,
			s.why[dc_fp_ucode], s.why[dc_vp_ucode], s.why[dc_fp_state], s.why[dc_vp_state], s.why[dc_instancing], s.why[dc_config],
			s.why[dc_ftex_state], s.why[dc_vtex_state], s.why[dc_samplers], s.why[dc_texture]);
		const bool prev = s.prev_drawn;
		s = {};
		s.last_us = now;
		s.prev_drawn = prev;
	}

	struct vd1_drawclass_guard
	{
		bool on = false;
		bool clean = false;
		u64 t0 = 0;

		~vd1_drawclass_guard()
		{
			if (on)
			{
				vd1_drawclass_note(clean, utils::get_tsc() - t0);
			}
		}
	};

	// vanillad1: X527.14p PHASE (live SP47=1), counting only: where end() spends a draw, for clean draws (DRAWCLASS's
	// definition) and the others, and the others again by four of their reasons (a draw with several counts in each). Per
	// row: draws and tsc ticks per phase; the inner steps come from VKGSRender::m_vd1_ph_inner and the program cache's
	// search ticks. A draw end() leaves early (no program, an offscreen skip) is counted apart. One 10-s line in us per draw.
	namespace vd1_phase
	{
		enum : u32 { analyse, textures, program, env, barriers, bind, geometry, rest, top_count };
		enum : u32 { in_resolve, in_get, in_lookup, in_compile, in_vertex, in_bind, in_search, inner_count };
		enum : u32 { row_clean, row_other, row_fp_ucode, row_fp_state, row_texture, row_config, row_count };

		struct row_t
		{
			u64 draws = 0;
			u64 top[top_count] = {};
			u64 inner[inner_count] = {};
		};

		struct stats_t
		{
			row_t rows[row_count];
			u64 early = 0;
			u64 last_us = 0;
			u64 draws = 0;
		};
		stats_t s_stats;

		std::string row_text(const char* name, const row_t& r, double us_per_tick)
		{
			if (!r.draws)
			{
				return fmt::format(" | %s 0", name);
			}
			const double k = us_per_tick / static_cast<double>(r.draws);
			u64 total = 0;
			for (u64 v : r.top) total += v;
			return fmt::format(" | %s %llu draws: analyse %.2f, textures %.2f (resolve %.2f), program %.2f (get %.2f, searches %.2f, lookup %.2f, "
				"compile %.2f), env %.2f, barriers %.2f, bind %.2f, geometry %.2f (vertex upload %.2f, program bind %.2f), rest %.2f, total %.2f",
				name, r.draws, r.top[analyse] * k, r.top[textures] * k, r.inner[in_resolve] * k, r.top[program] * k, r.inner[in_get] * k,
				r.inner[in_search] * k, r.inner[in_lookup] * k, r.inner[in_compile] * k, r.top[env] * k, r.top[barriers] * k, r.top[bind] * k,
				r.top[geometry] * k, r.inner[in_vertex] * k, r.inner[in_bind] * k, r.top[rest] * k, total * k);
		}

		void tick()
		{
			auto& s = s_stats;
			if (++s.draws & 1023)
			{
				return;
			}
			const u64 now = get_system_time();
			if (!s.last_us)
			{
				s.last_us = now;
				return;
			}
			if (now - s.last_us < 10'000'000)
			{
				return;
			}
			const double us_per_tick = 1'000'000.0 / static_cast<double>(std::max<u64>(utils::get_tsc_freq(), 1));
			std::string text = fmt::format("vanillad1: PHASE 10s: SP47=%u us per draw; draws left early %llu", vd1::live(vd1::lf::SP47), s.early);
			static constexpr const char* names[row_count] = { "clean", "not clean", "fp ucode", "fp state", "a referenced texture", "pipeline config" };
			for (u32 r = 0; r < row_count; r++)
			{
				text += row_text(names[r], s.rows[r], us_per_tick);
			}
			rsx_log.notice("%s", text);
			s = {};
			s.last_us = now;
		}
	}

	void vd1_pstage_note(u32 bits, u64 cycles, bool same)
	{
		auto& s = s_vd1_ps;
		s.draws++;
		s.cycles += cycles;
		constexpr u32 stage_bits = rsx::pipeline_state::invalidate_pipeline_bits | rsx::pipeline_state::pipeline_config_dirty;
		if (bits & stage_bits)
		{
			s.ran++;
			s.fp_ucode += !!(bits & rsx::pipeline_state::fragment_program_ucode_dirty);
			s.vp_ucode += !!(bits & rsx::pipeline_state::vertex_program_ucode_dirty);
			s.fp_state += !!(bits & rsx::pipeline_state::fragment_program_state_dirty);
			s.vp_state += !!(bits & rsx::pipeline_state::vertex_program_state_dirty);
			s.config += !!(bits & rsx::pipeline_state::pipeline_config_dirty);
			s.instancing += !!(bits & rsx::pipeline_state::xform_instancing_state_dirty);
			if (same)
			{
				s.same++;
				s.cycles_same += cycles;
			}
		}
		else
		{
			s.cycles_idle += cycles;
		}
		if (s.draws & 1023)
		{
			return;
		}
		const u64 now = get_system_time();
		if (!s.last_us)
		{
			s.last_us = now;
			return;
		}
		if (now - s.last_us < 10'000'000)
		{
			return;
		}
		const double ms_per_cycle = 1000.0 / static_cast<double>(std::max<u64>(utils::get_tsc_freq(), 1));
		rsx_log.notice("vanillad1: PSTAGE 10s: draws %llu, the stage ran %llu (fragment ucode %llu, vertex ucode %llu, fragment state %llu, "
			"vertex state %llu, pipeline config %llu, instancing %llu), of them with the same pipeline and programs after %llu; stage time "
			"%.1f ms, of it in runs that changed nothing %.1f ms, in draws with no stage bit %.1f ms",
			s.draws, s.ran, s.fp_ucode, s.vp_ucode, s.fp_state, s.vp_state, s.config, s.instancing, s.same,
			static_cast<double>(s.cycles) * ms_per_cycle, static_cast<double>(s.cycles_same) * ms_per_cycle,
			static_cast<double>(s.cycles_idle) * ms_per_cycle);
		s = {};
		s.last_us = now;
	}

	// vanillad1: X467.3 VANILLAD1_AF_WORLD: the config's Anisotropic Filter Override only where the world needs it (the stock
	// override on every sampler turns Destiny's HUD text into blocks). 0 / unset = stock; 1 = only samplers that filter
	// linearly over a mip chain; 2 = 1, and only in draws with the depth test on (3D geometry, not the HUD's 2D draws).
	// Elsewhere the sampler keeps the game's own register value. Read once, logged.
	u32 vd1_af_world_mode()
	{
		static const u32 s_mode = []()
		{
			const char* env = std::getenv("VANILLAD1_AF_WORLD");
			const u32 m = (env && *env) ? static_cast<u32>(std::strtoul(env, nullptr, 10)) : 0u;
			if (m)
			{
				rsx_log.success("vanillad1: VANILLAD1_AF_WORLD=%u: the anisotropic override %s", m,
					m >= 2 ? "only on linear mipmapped samplers in depth-tested draws" : "only on linear mipmapped samplers");
			}
			return m;
		}();
		return s_mode;
	}

	bool s_vd1_af_last_depth = false;

	// vanillad1: X515.1 (C): per fragment unit, the LOD shift its sampler was built for
	std::array<u8, rsx::limits::fragment_textures_count> s_vd1_texrepl_shift{};

	// vanillad1: X515.1 (C): s = log2(image width / bind width) for a bigger texture replacement (a 2D DXT shader_read image
	// wider than its bind, only with VANILLAD1_TEXREPL's pack loaded; such an image is never made otherwise), else 0
	u8 vd1_texrepl_lod_shift(const vk::texture_cache::sampled_image_descriptor& desc, const rsx::fragment_texture& tex)
	{
		if (!desc.image_handle || desc.upload_context != rsx::texture_upload_context::shader_read ||
			desc.image_type != rsx::texture_dimension_extended::texture_dimension_2d || !rsx::vd1_texrepl::repl_on())
		{
			return 0;
		}

		if (!rsx::vd1_texrepl::block_bytes(tex.format() & ~(CELL_GCM_TEXTURE_LN | CELL_GCM_TEXTURE_UN)))
		{
			return 0;
		}

		const u32 image_w = desc.image_handle->image()->width();
		const u32 bind_w = tex.width();
		if (!bind_w || image_w <= bind_w || (image_w % bind_w) != 0)
		{
			return 0;
		}

		return static_cast<u8>(std::countr_zero(image_w / bind_w));
	}
}

namespace vk
{
	VkImageViewType get_view_type(rsx::texture_dimension_extended type)
	{
		switch (type)
		{
		case rsx::texture_dimension_extended::texture_dimension_1d:
			return VK_IMAGE_VIEW_TYPE_1D;
		case rsx::texture_dimension_extended::texture_dimension_2d:
			return VK_IMAGE_VIEW_TYPE_2D;
		case rsx::texture_dimension_extended::texture_dimension_cubemap:
			return VK_IMAGE_VIEW_TYPE_CUBE;
		case rsx::texture_dimension_extended::texture_dimension_3d:
			return VK_IMAGE_VIEW_TYPE_3D;
		default: fmt::throw_exception("Unreachable");
		}
	}

	VkCompareOp get_compare_func(rsx::comparison_function op, bool reverse_direction = false)
	{
		switch (op)
		{
		case rsx::comparison_function::never: return VK_COMPARE_OP_NEVER;
		case rsx::comparison_function::greater: return reverse_direction ? VK_COMPARE_OP_LESS: VK_COMPARE_OP_GREATER;
		case rsx::comparison_function::less: return reverse_direction ? VK_COMPARE_OP_GREATER: VK_COMPARE_OP_LESS;
		case rsx::comparison_function::less_or_equal: return reverse_direction ? VK_COMPARE_OP_GREATER_OR_EQUAL: VK_COMPARE_OP_LESS_OR_EQUAL;
		case rsx::comparison_function::greater_or_equal: return reverse_direction ? VK_COMPARE_OP_LESS_OR_EQUAL: VK_COMPARE_OP_GREATER_OR_EQUAL;
		case rsx::comparison_function::equal: return VK_COMPARE_OP_EQUAL;
		case rsx::comparison_function::not_equal: return VK_COMPARE_OP_NOT_EQUAL;
		case rsx::comparison_function::always: return VK_COMPARE_OP_ALWAYS;
		default:
			fmt::throw_exception("Unknown compare op: 0x%x", static_cast<u32>(op));
		}
	}

	void validate_image_layout_for_read_access(
		vk::command_buffer& cmd,
		vk::image_view* view,
		VkPipelineStageFlags dst_stage,
		const rsx::sampled_image_descriptor_base* sampler_state)
	{
		switch (auto raw = view->image(); +raw->current_layout)
		{
		default:
			//case VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL:
			break;
		case VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL:
			//ensure(sampler_state->upload_context == rsx::texture_upload_context::blit_engine_dst);
			raw->change_layout(cmd, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
			break;
		case VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL:
			ensure(sampler_state->upload_context == rsx::texture_upload_context::blit_engine_src);
			raw->change_layout(cmd, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
			break;
		case VK_IMAGE_LAYOUT_GENERAL:
		case VK_IMAGE_LAYOUT_ATTACHMENT_FEEDBACK_LOOP_OPTIMAL_EXT:
			ensure(sampler_state->upload_context == rsx::texture_upload_context::framebuffer_storage);
			if (sampler_state->is_cyclic_reference) [[ unlikely ]]
			{
				// Nothing to do
				break;
			}

			// This was used in a cyclic ref before, but is missing a barrier
			// No need for a full stall, use a custom barrier instead
			VkPipelineStageFlags src_stage;
			VkAccessFlags src_access, dst_access;
			if (raw->aspect() == VK_IMAGE_ASPECT_COLOR_BIT)
			{
				src_stage = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
				src_access = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
				dst_access = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_READ_BIT;
				dst_stage |= VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
			}
			else
			{
				src_stage = VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT;
				src_access = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
				dst_access = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT;
				dst_stage |= VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT;
			}

			vk::insert_image_memory_barrier(
				cmd,
				raw->value,
				raw->current_layout, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
				src_stage, dst_stage,
				src_access, dst_access,
				{ raw->aspect(), 0, 1, 0, 1 });

			raw->current_layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
			break;
		case VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL:
		case VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL:
			ensure(sampler_state->upload_context == rsx::texture_upload_context::framebuffer_storage);
			if (!sampler_state->is_cyclic_reference) [[ likely ]]
			{
				// Standard pre-read barrier.
				raw->change_layout(cmd, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
				break;
			}

			// Normally this shouldn't happen. But that is only guaranteed if the attachment state never changes outside of RTT rebind interrupts.
			// If the shader changes between binds to "disable" the cyclic nature, we could end up here.
			// Draw 1 (cyllic) -> texture_barrier -> Draw 2 (no textures) -> attachment_optimal -> Draw 3 (cylic again, no new data) -> incorrect layout.
			vk::as_rtt(raw)->texture_barrier(cmd);
			break;
		}
	}
}

void VKGSRender::begin_render_pass()
{
	vk::begin_renderpass(
		*m_current_command_buffer,
		get_render_pass(),
		m_draw_fbo->value,
		{ positionu{0u, 0u}, sizeu{m_draw_fbo->width(), m_draw_fbo->height()} });
}

void VKGSRender::close_render_pass()
{
	vk::end_renderpass(*m_current_command_buffer);
}

VkRenderPass VKGSRender::get_render_pass()
{
	if (!m_cached_renderpass)
	{
		m_cached_renderpass = vk::get_renderpass(*m_device, m_current_renderpass_key);
	}

	return m_cached_renderpass;
}

void VKGSRender::invalidate_render_pass()
{
	// Regenerate renderpass key for the next draw call
	std::vector<u8> input_attachments{};
	if (current_fragment_program.ctrl & RSX_SHADER_CONTROL_PROGRAMMABLE_BLENDING)
	{
		input_attachments.resize(m_draw_buffers.size());
		std::iota(input_attachments.begin(), input_attachments.end(), 0);
	}

	if (const auto key = vk::get_renderpass_key(m_fbo_images, m_current_renderpass_key, input_attachments);
		key != m_current_renderpass_key)
	{
		m_current_renderpass_key = key;
		m_cached_renderpass = VK_NULL_HANDLE;
	}
}

void VKGSRender::update_draw_state()
{
	auto& regs = rsx::back_regs(); // vanillad1: X548.3 S1 G1: the back half's register file
	m_profiler.start();

	// Update conditional dynamic state
	if (regs.current_draw_clause.primitive >= rsx::primitive_type::points &&   // AMD/AMDVLK driver does not like it if you render points without setting line width for some reason
		regs.current_draw_clause.primitive <= rsx::primitive_type::line_strip)
	{
		const float actual_line_width =
			m_device->get_wide_lines_support() ? regs.line_width() * resolution_scaling_config.scale_factor() : 1.f;
		vkCmdSetLineWidth(*m_current_command_buffer, actual_line_width);
	}

	// vanillad1: dynamic state cache (X302): stencil and blend calls only when a value changed. Anything that clobbers dynamic
	// state sets cb_reload_dynamic_state, a new command buffer clears the cache (clear_state_cache), and the off path
	// leaves it invalid so a later flip on can't trust old values.
	auto& vd1_dyn = m_current_command_buffer->vd1_dyn;
	const bool vd1_dyn_on = vd1::live(vd1::lf::E24) != 0;
	if (!vd1_dyn_on || (m_current_command_buffer->flags & vk::command_buffer::cb_reload_dynamic_state))
	{
		vd1_dyn.stencil_valid = false;
		vd1_dyn.blend_valid = false;
	}

	if (regs.blend_enabled_mask())
	{
		// Update blend constants
		auto blend_colors = rsx::get_constant_blend_colors();
		if (!vd1_dyn.blend_valid || std::memcmp(vd1_dyn.blend, blend_colors.data(), sizeof(vd1_dyn.blend)) != 0)
		{
			vkCmdSetBlendConstants(*m_current_command_buffer, blend_colors.data());
			std::memcpy(vd1_dyn.blend, blend_colors.data(), sizeof(vd1_dyn.blend));
			vd1_dyn.blend_valid = vd1_dyn_on;
		}
	}

	if (regs.stencil_test_enabled())
	{
		const bool two_sided_stencil = regs.two_sided_stencil_test_enabled();
		VkStencilFaceFlags face_flag = (two_sided_stencil) ? VK_STENCIL_FACE_FRONT_BIT : VK_STENCIL_FRONT_AND_BACK;

		// One-sided calls set both faces, so the six values below are the state either way
		const u32 vd1_stencil[6] =
		{
			regs.stencil_mask(),
			regs.stencil_func_mask(),
			regs.stencil_func_ref(),
			two_sided_stencil ? regs.back_stencil_mask() : regs.stencil_mask(),
			two_sided_stencil ? regs.back_stencil_func_mask() : regs.stencil_func_mask(),
			two_sided_stencil ? regs.back_stencil_func_ref() : regs.stencil_func_ref(),
		};

		if (!vd1_dyn.stencil_valid || std::memcmp(vd1_dyn.stencil, vd1_stencil, sizeof(vd1_stencil)) != 0)
		{
			vkCmdSetStencilWriteMask(*m_current_command_buffer, face_flag, regs.stencil_mask());
			vkCmdSetStencilCompareMask(*m_current_command_buffer, face_flag, regs.stencil_func_mask());
			vkCmdSetStencilReference(*m_current_command_buffer, face_flag, regs.stencil_func_ref());

			if (two_sided_stencil)
			{
				vkCmdSetStencilWriteMask(*m_current_command_buffer, VK_STENCIL_FACE_BACK_BIT, regs.back_stencil_mask());
				vkCmdSetStencilCompareMask(*m_current_command_buffer, VK_STENCIL_FACE_BACK_BIT, regs.back_stencil_func_mask());
				vkCmdSetStencilReference(*m_current_command_buffer, VK_STENCIL_FACE_BACK_BIT, regs.back_stencil_func_ref());
			}

			std::memcpy(vd1_dyn.stencil, vd1_stencil, sizeof(vd1_stencil));
			vd1_dyn.stencil_valid = vd1_dyn_on;
		}
	}

	// The remaining dynamic state should only be set once and we have signals to enable/disable mid-renderpass
	if (!(m_current_command_buffer->flags & vk::command_buffer::cb_reload_dynamic_state))
	{
		// Dynamic state already set
		m_frame_stats.setup_time += m_profiler.duration();
		return;
	}

	if (regs.poly_offset_fill_enabled())
	{
		// offset_bias is the constant factor, multiplied by the implementation factor R
		// offst_scale is the slope factor, multiplied by the triangle slope factor M
		// R is implementation dependent and has to be derived empirically for supported implementations.
		// Lucky for us, only NVIDIA currently supports fixed-point 24-bit depth buffers.

		const auto polygon_offset_scale = regs.poly_offset_scale();
		auto polygon_offset_bias = regs.poly_offset_bias();

		if (m_draw_fbo->depth_format() == VK_FORMAT_D24_UNORM_S8_UINT && is_NVIDIA(vk::get_chip_family()))
		{
			// Empirically derived to be 0.5 * (2^24 - 1) for fixed type on Pascal. The same seems to apply for other NVIDIA GPUs.
			// RSX seems to be using 2^24 - 1 instead making the biases twice as large when using fixed type Z-buffer on NVIDIA.
			// Note, that the formula for floating point is complicated, but actually works out for us.
			// Since the exponent range for a polygon is around 0, and we have 23 (+1) mantissa bits, R just works out to the same range by chance \o/.
			polygon_offset_bias *= 0.5f;
		}

		vkCmdSetDepthBias(*m_current_command_buffer, polygon_offset_bias, 0.f, polygon_offset_scale);
	}
	else
	{
		// Zero bias value - disables depth bias
		vkCmdSetDepthBias(*m_current_command_buffer, 0.f, 0.f, 0.f);
	}

	if (m_device->get_depth_bounds_support())
	{
		f32 bounds_min, bounds_max;
		if (regs.depth_bounds_test_enabled())
		{
			// Update depth bounds min/max
			bounds_min = regs.depth_bounds_min();
			bounds_max = regs.depth_bounds_max();
		}
		else
		{
			// Avoid special case where min=max and depth bounds (incorrectly) fails
			bounds_min = std::min(0.f, regs.clip_min());
			bounds_max = std::max(1.f, regs.clip_max());
		}

		if (!m_device->get_unrestricted_depth_range_support())
		{
			bounds_min = std::clamp(bounds_min, 0.f, 1.f);
			bounds_max = std::clamp(bounds_max, 0.f, 1.f);
		}

		vkCmdSetDepthBounds(*m_current_command_buffer, bounds_min, bounds_max);
	}

	bind_viewport();

	m_current_command_buffer->flags &= ~vk::command_buffer::cb_reload_dynamic_state;
	m_graphics_state.clear(rsx::pipeline_state::polygon_offset_state_dirty | rsx::pipeline_state::depth_bounds_state_dirty);
	m_frame_stats.setup_time += m_profiler.duration();
}

// vanillad1: texture bind memo (X302): per slot, the last few plain uploads this frame by their registers. Only shader_read
// descriptors with an image; emptied whenever m_samplers_dirty is seen (faults, blits, every frame).
struct vd1_texture_memo_entry
{
	u32 regs[9];
	vk::texture_cache::sampled_image_descriptor desc;
};

struct vd1_texture_memo_slot
{
	std::array<vd1_texture_memo_entry, 4> entries;
	u32 used = 0;
	u32 next = 0;
};

static std::array<vd1_texture_memo_slot, rsx::limits::fragment_textures_count>& vd1_texture_memo()
{
	static auto* s_memo = new std::array<vd1_texture_memo_slot, rsx::limits::fragment_textures_count>();
	return *s_memo;
}

// vanillad1: X527.14e TEXU (live SP31, counts only): the fragment units' work in load_texture_env. RSX thread only.
namespace vd1_texu
{
	enum : u32
	{
		draws, units, skipped, by_samplers, by_regs, by_expired, uploads, memo_hits, same_image, same_sampler, same_both,
		sampler_kept, sampler_matched, sampler_looked_up,
		rm_hits, rm_old_cache, rm_old_surf, rm_miss, rm_stored, rm_inelig, rm_compared, rm_different, // X527.14i RMEMO
		rm_old_block, rd_img, rd_ref, rd_ctx, rd_cls, rd_cyc, rd_xf, rd_smp, rd_sh, // X527.14j
		rm_empties, rm_dropped, rm_evicted, // X527.14l
		rm_old_bytes, // X527.14m
		xb_kept, xb_hits, xb_compared, xb_different, sdm_draws, sdm_empties, // vanillad1: X536 build 2 texture (SP61)
		// vanillad1: X536 build 2 texture (SP61=3 shadow, re/notes/X536/deep_re_rmemo.md): the narrower rule, counted only
		sh_found, sh_ctag, sh_stag, sh_rejected, sh_would_ctag, sh_would_stag, sh_would_other,
		sh_fail_x302, sh_fail_btag, sh_fail_bound, sh_fail_io, sh_fail_bytes,
		sh_compared, sh_different, sh_cpu_upload, sh_stock_x302, sh_stored, sh_stored_x302,
		count
	};

	static u64 g[count]{};
	static u64 s_last_us = 0;
	// vanillad1: X536 build 2 texture (SP61): per source (VKGSRender::vd1_sdm_t), the draws that saw the samplers marked dirty and
	// the RMEMO emptyings those marks caused (a draw counts every source marked since the previous one)
	static u64 g_sdm_seen[vd1_sdm_count]{};
	static u64 g_sdm_emptied[vd1_sdm_count]{};

	static void tick()
	{
		const u64 now = get_system_time();
		if (now - s_last_us < 10'000'000)
		{
			return;
		}

		s_last_us = now;
		rsx_log.notice("vanillad1: TEXU 10s: SP31=%u draws %llu, referenced units %llu: unchanged (stock skip) %llu; resolved again %llu "
			"(samplers dirty %llu, registers written %llu, descriptor expired %llu): texture cache lookups %llu, bind memo hits %llu; "
			"ended on the same image %llu, the same sampler %llu, both %llu; sampler: kept as is %llu, matched %llu, looked up %llu",
			vd1::live(vd1::lf::SP31), g[draws], g[units], g[skipped], g[by_samplers] + g[by_regs] + g[by_expired], g[by_samplers], g[by_regs],
			g[by_expired], g[uploads], g[memo_hits], g[same_image], g[same_sampler], g[same_both], g[sampler_kept], g[sampler_matched],
			g[sampler_looked_up]);
		if (vd1::live(vd1::lf::SP31) >= 2) // vanillad1: X527.14i RMEMO
		{
			rsx_log.notice("vanillad1: RMEMO 10s: SP31=%u resolves looked up %llu: hits %llu, misses: cache tag moved %llu, surface tag moved %llu, "
				"block epoch moved %llu, not held %llu; stored %llu, not storable %llu; check: compared %llu, different %llu "
				"(image view %llu, address %llu, context %llu, format class %llu, cyclic %llu, texcoord transform %llu, sampler %llu, LOD shift %llu); "
				"table emptied %llu times (%llu entries dropped), stores that evicted another key %llu; under-8192-texel texture bytes changed %llu",
				vd1::live(vd1::lf::SP31), g[rm_hits] + g[rm_old_cache] + g[rm_old_surf] + g[rm_old_block] + g[rm_old_bytes] + g[rm_miss] + g[rm_compared], g[rm_hits],
				g[rm_old_cache], g[rm_old_surf], g[rm_old_block], g[rm_miss], g[rm_stored], g[rm_inelig], g[rm_compared], g[rm_different],
				g[rd_img], g[rd_ref], g[rd_ctx], g[rd_cls], g[rd_cyc], g[rd_xf], g[rd_smp], g[rd_sh],
				g[rm_empties], g[rm_dropped], g[rm_evicted], g[rm_old_bytes]);

			// vanillad1: X536 build 2 texture (SP61): what marks the samplers dirty, and what empties the memo, by source
			static constexpr const char* s_sdm_names[vd1_sdm_count] = { "fault", "unmap", "memory pressure", "tile unbound",
				"fault write-back", "RB32", "blit", "GPU light", "sdsm", "stale replacement", "rung change", "flip", "unattributed" };
			std::string seen, emptied;
			for (u32 s = 0; s < vd1_sdm_count; s++)
			{
				fmt::append(seen, "%s%s %llu", s ? ", " : "", s_sdm_names[s], g_sdm_seen[s]);
				fmt::append(emptied, "%s%s %llu", s ? ", " : "", s_sdm_names[s], g_sdm_emptied[s]);
			}
			rsx_log.notice("vanillad1: RMEMO 10s: SP61=%u draws that saw the samplers marked dirty %llu, by source (a draw counts every "
				"source marked since the previous one): %s; the memo emptied by those marks %llu times, by source: %s; blit-only marks "
				"that kept the memo %llu; hits on entries kept across a blit %llu; check (SP61=2): compared %llu, different %llu",
				vd1::live(vd1::lf::SP61), g[sdm_draws], seen, g[sdm_empties], emptied, g[xb_kept], g[xb_hits], g[xb_compared],
				g[xb_different]);

			// vanillad1: X536 build 2 texture (SP61=3 shadow, re/notes/X536/build2_texture.md "Shadow"): the narrower rule, counted
			if (const u32 sp61 = vd1::live(vd1::lf::SP61); sp61 >= 3)
			{
				const u32 maps = rsx::g_vd1_io_maps.exchange(0, std::memory_order_relaxed);
				const u32 unmaps = rsx::g_vd1_io_unmaps.exchange(0, std::memory_order_relaxed);
				rsx_log.notice("vanillad1: RMEMO shadow 10s: SP61=%u entries found %llu: cache tag moved %llu, surface tag moved %llu (each "
					"counted on its own); rejected by today's rule %llu: would-be hits of the narrower rule %llu (today rejected on the "
					"cache tag %llu, the surface tag %llu, other %llu); narrower rule refused: X302-sourced %llu, block epoch %llu, address "
					"bound as a target %llu, IO address %llu, bytes %llu; would-be hits compared with stock %llu, different %llu, stock "
					"took the CPU upload path %llu (must be 0), the unit ended on an X302 memo hit %llu; stored %llu, of them from an X302 "
					"memo hit %llu; sys_rsx IO maps %u, unmaps %u",
					sp61, g[sh_found], g[sh_ctag], g[sh_stag], g[sh_rejected], g[sh_would_ctag] + g[sh_would_stag] + g[sh_would_other],
					g[sh_would_ctag], g[sh_would_stag], g[sh_would_other], g[sh_fail_x302], g[sh_fail_btag], g[sh_fail_bound],
					g[sh_fail_io], g[sh_fail_bytes], g[sh_compared], g[sh_different], g[sh_cpu_upload], g[sh_stock_x302], g[sh_stored],
					g[sh_stored_x302], maps, unmaps);
			}
		}
		for (auto& v : g) v = 0;
		for (auto& v : g_sdm_seen) v = 0;    // vanillad1: X536 build 2 texture (SP61)
		for (auto& v : g_sdm_emptied) v = 0;
	}
}

// vanillad1: X536 LADDER's finer rungs (re/notes/X536/design.md, builder2.md): end() reads SP57 once a draw and hands the
// rung to the step it stops inside, so the step and end() always agree (a second read of the live flag could see another
// value: a step stopped half way and an end() that goes on to bind would bind what was never written). Set by end() right
// before the call and reset right after; 0 = stock. No header member (the headers are another lane's). RSX thread only.
namespace vd1_rung_in
{
	static u32 s_tex = 0; // 31 or 32: load_texture_env stops every referenced unit there
	static u32 s_geo = 0; // 61-64: emit_geometry stops every pass there
}

void VKGSRender::load_texture_env()
{
	auto& regs = rsx::back_regs(); // vanillad1: X548.3 S1 G1: the back half's register file
	const u32 vd1_rung_tex = vd1_rung_in::s_tex; // vanillad1: X536 LADDER (0, 31 or 32)

	if (vd1::live(vd1::lf::SP31)) // vanillad1: X527.14e TEXU
	{
		vd1_texu::g[vd1_texu::draws]++;
		vd1_texu::tick();
	}

	// vanillad1: X536 build 2 texture (SP61): a blit's mark held apart from m_samplers_dirty (VKGSRender::scaled_image_from_memory,
	// SP61 >= 1). Everything stock does with the mark reads the two together (vd1_blit_sd below: the X302 memo, TEXU, every unit's
	// skip test; end()'s DRAWCLASS and PHASE rows); only RMEMO's emptying reads m_samplers_dirty alone. Cleared with
	// m_samplers_dirty at the end of this step.
	const bool vd1_blit_sd = m_vd1_blit_dirty;
	const u32 vd1_sp61 = vd1::live(vd1::lf::SP61);
	u32 vd1_sdm_bits = 0;
	if (m_samplers_dirty || vd1_blit_sd)
	{
		// The sources since the last draw that saw a mark (counted only). The flip has no bit (VKPresent.cpp is not touched): a
		// moved flip index stands for it; a mark with no bit at all is unattributed (the start, or a setter not listed)
		static u64 s_vd1_flip_seen = 0; // RSX thread only
		vd1_sdm_bits = m_vd1_sdm_src.exchange(0);
		if (int_flip_index != s_vd1_flip_seen)
		{
			s_vd1_flip_seen = int_flip_index;
			vd1_sdm_bits |= 1u << vd1_sdm_flip;
		}
		if (!vd1_sdm_bits)
		{
			vd1_sdm_bits = 1u << vd1_sdm_unattributed;
		}
		if (vd1::live(vd1::lf::SP31))
		{
			vd1_texu::g[vd1_texu::sdm_draws]++;
			for (u32 s = 0; s < vd1_sdm_count; s++)
			{
				if (vd1_sdm_bits & (1u << s)) vd1_texu::g_sdm_seen[s]++;
			}
		}
	}

	// vanillad1: texture bind memo (X302)
	const bool vd1_memo_on = vd1::live(vd1::lf::E6) != 0;
	auto& vd1_memo = vd1_texture_memo();
	if (!vd1_memo_on || m_samplers_dirty || vd1_blit_sd) // vanillad1: X536 build 2 texture (SP61): a held blit mark empties it too
	{
		for (auto& slot : vd1_memo)
		{
			slot.used = 0;
			slot.next = 0;
		}
	}

	// vanillad1: X527.14i RMEMO (SP31 >= 2): emptied when the samplers are dirty (faults, blits, every frame) or when off; the
	// entries' sampler references are given back
	// vanillad1: X536 build 2 texture (SP61 >= 1): a blit's mark alone (held in vd1_blit_sd) keeps the memo; the generation moves
	// so a later hit on an entry stored before it is known (counted; SP61=2 checks it against stock)
	const u32 vd1_rm_mode = vd1::live(vd1::lf::SP31);
	if (m_vd1_rmemo_any && vd1_rm_mode >= 2 && vd1_blit_sd && !m_samplers_dirty)
	{
		m_vd1_rm_blit_gen++;
		vd1_texu::g[vd1_texu::xb_kept]++;
	}
	if (m_vd1_rmemo_any && (vd1_rm_mode < 2 || m_samplers_dirty))
	{
		m_vd1_rmemo_any = false;
		vd1_texu::g[vd1_texu::rm_empties]++; // X527.14l
		if (vd1_rm_mode >= 2) // vanillad1: X536 build 2 texture (SP61): by the sources of the mark that emptied it
		{
			vd1_texu::g[vd1_texu::sdm_empties]++;
			for (u32 s = 0; s < vd1_sdm_count; s++)
			{
				if (vd1_sdm_bits & (1u << s)) vd1_texu::g_sdm_emptied[s]++;
			}
		}
		for (auto& e : m_vd1_rmemo)
		{
			if (e.valid) vd1_texu::g[vd1_texu::rm_dropped]++;
			if (e.smp)
			{
				static_cast<vk::cached_sampler_object_t*>(e.smp)->release();
				e.smp = nullptr;
			}
			e.valid = false;
		}
	}

	// Load textures
	bool check_for_cyclic_refs = false;
	auto check_surface_cache_sampler_valid = [&](auto descriptor, const auto& tex)
	{
		if (!m_texture_cache.test_if_descriptor_expired(*m_current_command_buffer, m_rtts, descriptor, tex))
		{
			check_for_cyclic_refs |= descriptor->is_cyclic_reference;
			return true;
		}

		return false;
	};

	auto get_border_color = [&](const rsx::Texture auto& tex, bool remap_colorspace)
	{
		return m_device->get_custom_border_color_support().require_border_color_remap
			? tex.remapped_border_color(remap_colorspace)
			: rsx::decode_border_color(tex.border_color(remap_colorspace));
	};

	std::lock_guard lock(m_sampler_mutex);

	// vanillad1: X467.3: with VANILLAD1_AF_WORLD=2 a sampler depends on the draw's depth test: a flip rebuilds them
	const u32 vd1_af_mode = vd1_af_world_mode();
	const bool vd1_af_on = vd1_af_mode && !g_cfg.video.strict_rendering_mode && g_cfg.video.anisotropic_level_override > 0;
	const bool vd1_depth_on = regs.depth_test_enabled();
	if (vd1_af_on && vd1_af_mode >= 2 && vd1_depth_on != s_vd1_af_last_depth)
	{
		s_vd1_af_last_depth = vd1_depth_on;
		m_textures_dirty.fill(true);
	}

	for (u32 textures_ref = current_fp_metadata.referenced_textures_mask, i = 0; textures_ref; textures_ref >>= 1, ++i)
	{
		if (!(textures_ref & 1))
		{
			continue;
		}

		if (!fs_sampler_state[i])
		{
			fs_sampler_state[i] = std::make_unique<vk::texture_cache::sampled_image_descriptor>();
			m_vd1_prec_unit_marks = static_cast<u16>(m_vd1_prec_unit_marks | (1u << i)); // vanillad1: X536 merge: no descriptor -> an empty one (the skip test may keep it)
		}

		auto sampler_state = static_cast<vk::texture_cache::sampled_image_descriptor*>(fs_sampler_state[i].get());
		const auto& tex = regs.fragment_textures[i];
		const auto previous_format_class = fs_sampler_state[i]->format_class;
		const bool vd1_cyc_before = sampler_state->is_cyclic_reference; // vanillad1: X536 merge (the skip test's own change, below)

		// vanillad1: X527.14e TEXU (live SP31, counts only): why each referenced unit is resolved again, and whether the
		// resolve ended where it started (the same image view, address, context and sampler object: work that changed nothing)
		const bool vd1_tu = vd1::live(vd1::lf::SP31) != 0;
		const bool vd1_tu_samplers = vd1_tu && (m_samplers_dirty || vd1_blit_sd); // vanillad1: X536 build 2 texture (SP61)
		const bool vd1_tu_regs = vd1_tu && m_textures_dirty[i];
		if (vd1_tu) vd1_texu::g[vd1_texu::units]++;

		if (!(m_samplers_dirty || vd1_blit_sd) && // vanillad1: X536 build 2 texture (SP61): a held blit mark resolves every unit, as stock's
			!m_textures_dirty[i] &&
			check_surface_cache_sampler_valid(sampler_state, tex))
		{
			// vanillad1: X536 merge: a kept descriptor is not resolved, but test_if_descriptor_expired -> is_expired rewrites a
			// render target's is_cyclic_reference in place (texture_cache.h, "Image was written to since last bind"), a field the
			// program record's unit identity reads: marked when it moved. Its other in-place writes (the surface tag, the
			// deferred copy, image_handle on the strict-MSAA path, the RCB memo) are not read by the record.
			if (sampler_state->is_cyclic_reference != vd1_cyc_before)
			{
				m_vd1_prec_unit_marks = static_cast<u16>(m_vd1_prec_unit_marks | (1u << i));
			}
			if (vd1_tu) vd1_texu::g[vd1_texu::skipped]++;
			continue;
		}

		// vanillad1: X536 merge: the unit is resolved from here (PREC's unit mark, read by vd1_prec_unit_ids). Every way on
		// rewrites the descriptor or none of what the record reads: the disabled unit's empty descriptor, rung 31's emptied
		// render target and rung 32's format_ex, RMEMO's hit, the X302 memo's copy, upload_texture, the view swap and format_ex
		// below. The mark is set before all of them, so none is missed (one mark too many costs one 96-byte compare).
		m_vd1_prec_unit_marks = static_cast<u16>(m_vd1_prec_unit_marks | (1u << i));

		struct vd1_tu_scope_t
		{
			bool on;
			const vk::texture_cache::sampled_image_descriptor* desc;
			vk::sampler* const* handle;
			vk::image_view* img;
			u32 ref;
			u32 ctx;
			const vk::sampler* smp;

			~vd1_tu_scope_t()
			{
				if (!on) return;
				const bool same_img = desc->image_handle == img && desc->ref_address == ref && static_cast<u32>(desc->upload_context) == ctx;
				const bool same_smp = *handle == smp;
				if (same_img) vd1_texu::g[vd1_texu::same_image]++;
				if (same_smp) vd1_texu::g[vd1_texu::same_sampler]++;
				if (same_img && same_smp) vd1_texu::g[vd1_texu::same_both]++;
			}
		} vd1_tu_scope{ vd1_tu, sampler_state, &fs_sampler_handles[i], sampler_state->image_handle, sampler_state->ref_address,
			static_cast<u32>(sampler_state->upload_context), fs_sampler_handles[i] };

		if (vd1_tu)
		{
			vd1_texu::g[vd1_tu_samplers ? vd1_texu::by_samplers : vd1_tu_regs ? vd1_texu::by_regs : vd1_texu::by_expired]++;
		}

		const bool is_sampler_dirty = m_textures_dirty[i];
		m_textures_dirty[i] = false;

		if (!tex.enabled())
		{
			*sampler_state = {};
			vk::vd1_shadow::clear(i); // vanillad1: X515.2
			continue;
		}

		// vanillad1: X536 LADDER rung 31: the unit's tests are done (the skip test, the dirty mark cleared, the enabled test);
		// the search (RMEMO, the X302 bind memo, upload_texture) and the sampler build are not run. The unit keeps the
		// descriptor it had, except one that names a render target: test_if_descriptor_expired dereferences such a
		// descriptor's image (is_expired), and with the samplers marked clean at the end of this step a freed surface would be
		// read at the next draw's skip test. It becomes the empty descriptor a disabled unit gets (shader_read, no address,
		// no image), which no test dereferences. A kept shader_read descriptor is only compared by its address. Nothing binds
		// either: every draw stops at this rung, and a change of rung marks every unit dirty.
		if (vd1_rung_tex == 31) [[unlikely]]
		{
			if (sampler_state->upload_context == rsx::texture_upload_context::framebuffer_storage)
			{
				*sampler_state = {};
			}
			continue;
		}

		// vanillad1: X527.14i RMEMO (live SP31 = 2, 3 = check mode): the unit's whole resolve remembered by its 9 registers (the
		// address, format, size, wrap, filters, LOD, border and pitch words) and the AF override's inputs: the finished descriptor
		// (after the sRGB / SNORM view swap and format_ex) and its sampler. TEXU at the plaza (100 %): 675,401 of 681,772 resolves
		// per 10 s are units whose registers changed, ~70 distinct textures a frame over ~2,900 unit references. A hit holds while
		// the texture cache's update tag (any classification, flush, lock or new section moves it) and the surface store's cache
		// tag (any render target set-up) are those it was stored with, and the memo is emptied whenever the samplers are dirty,
		// as the X302 bind memo is. Only shader_read, non-cyclic results of at least 8,192 texels (no hash-guarded section: stock
		// guards a section under 4 KiB by hash, which raises no fault), not a TINYTEX hot one, and whose memory no bound render
		// target overlaps. A hit skips upload_texture, the view swap, the sampler build and get_sampler; the per-unit side
		// effects (X515.2's shadow note, the LOD shift record, the format-class dirty bit) still run.
		VKGSRender::vd1_rmemo_t* vd1_rm_e = nullptr;
		bool vd1_rm_would = false;
		bool vd1_rm_xb = false; // vanillad1: X536 build 2 texture (SP61): a would-be hit on an entry that outlived a blit
		bool vd1_rm_shadow = false; // vanillad1: X536 build 2 texture (SP61=3): a would-be hit of the narrower rule (a miss today)
		bool vd1_rm_x302 = false;   // vanillad1: X536 build 2 texture: the unit ended on an X302 bind memo hit (set below, read by the store)
		u32 r9[9]{};
		u32 vd1_rm_flags = 0;

		// X527.14o (SP31 = 4 / 5): a texture under 8,192 texels whose section is under 4 KiB (stock guards it by a hash of its
		// bytes) has its bytes copied here, BEFORE stock's lookup and upload, so the copy is never newer than the uploaded
		// image; the store below refuses it when the bytes moved meanwhile. Its address and length are stock's own:
		// rsx::get_address(offset, location) and get_texture_size, as upload_texture's shader_read range.
		std::array<u8, 4096> vd1_rm_pre;
		u32 vd1_rm_pre_addr = 0, vd1_rm_pre_len = 0;
		bool vd1_rm_pre_ok = false; // under 8,192 texels and storable by its bytes (or by its tags, at 4 KiB or more)
		if (vd1_rm_mode >= 2)
		{
			std::memcpy(r9, &regs.registers[NV4097_SET_TEXTURE_OFFSET + (i * 8)], 8 * sizeof(u32));
			r9[8] = regs.registers[NV4097_SET_TEXTURE_CONTROL3 + i];
			// X527.14j: + the fragment program's bx2 read of this unit: stock's sRGB / SNORM view swap (and format_ex) is skipped
			// when the program expands the unit's reads itself, so the same registers end on another view in another program
			const u32 flags = (vd1_af_on ? 1u : 0u) | (vd1_af_mode << 1) | (vd1_depth_on ? 0x100u : 0u) |
				(((current_fp_metadata.bx2_texture_reads_mask >> i) & 1u) << 9);
			vd1_rm_flags = flags;
			u64 h = 0xcbf29ce484222325ull;
			for (u32 w : r9) h = (h ^ w) * 0x100000001b3ull;
			// X527.14l: 128 sets of 4 ways (512 entries; was 256 direct-mapped). The way: the one holding this key, else a free
			// one, else the set's next in turn (that store then evicts another key: counted)
			const u32 vd1_set = static_cast<u32>((h ^ (h >> 32)) & 127);
			VKGSRender::vd1_rmemo_t* vd1_free = nullptr;
			vd1_rm_e = nullptr;
			for (u32 w = 0; w < 4; w++)
			{
				auto& c = m_vd1_rmemo[vd1_set * 4 + w];
				if (c.valid && c.flags == flags && std::memcmp(c.regs, r9, sizeof(r9)) == 0)
				{
					vd1_rm_e = &c;
					break;
				}
				if (!c.valid && !vd1_free) vd1_free = &c;
			}

			if (vd1_rm_e)
			{
				if (vd1_rm_e->ctag != m_texture_cache.vd1_cache_tag()) vd1_texu::g[vd1_texu::rm_old_cache]++;
				else if (vd1_rm_e->stag != m_rtts.cache_tag) vd1_texu::g[vd1_texu::rm_old_surf]++;
				else if (vd1_rm_e->btag != m_texture_cache.vd1_block_epoch(vd1_rm_e->desc.ref_address)) vd1_texu::g[vd1_texu::rm_old_block]++;
				// X527.14m (SP31 = 4 / 5): a texture under 8,192 texels may sit in a hash-guarded section (stock: under 4 KiB, no
				// fault on a write, its bytes compared at each lookup): its entry holds the 4 KiB from its address, compared here
				// X527.14o: only the texture's own bytes (its section's length, under 4 KiB), and only while they are still mapped
				// (an unmapping elsewhere moves neither tag): never a read past the range proven readable
				else if (!vd1_rm_e->bytes.empty() &&
					(!vm::check_addr(vd1_rm_e->desc.ref_address, vm::page_readable, ::size32(vd1_rm_e->bytes)) ||
					std::memcmp(vd1_rm_e->bytes.data(), vm::get_super_ptr<u8>(vd1_rm_e->desc.ref_address), vd1_rm_e->bytes.size()) != 0))
					vd1_texu::g[vd1_texu::rm_old_bytes]++;
				else vd1_rm_would = true;

				// vanillad1: X536 build 2 texture (SP61=3 shadow, re/notes/X536/deep_re_rmemo.md): today's rule is unchanged. A
				// found entry it rejects is tried against the narrower rule (no cache tag: the block epoch with the dirty bump in
				// set_dirty; no surface tag: the address not bound as a target, compressed formats untested; the IO address as
				// stored; no entry that came from an X302 memo hit; the small-texture bytes as today). A would-be hit is counted
				// by what today's rule rejected it on; stock still resolves the unit, and the scope compares the result
				if (vd1_sp61 >= 3)
				{
					namespace t = vd1_texu;
					const bool c_bad = vd1_rm_e->ctag != m_texture_cache.vd1_cache_tag();
					const bool s_bad = vd1_rm_e->stag != m_rtts.cache_tag;
					t::g[t::sh_found]++;
					if (c_bad) t::g[t::sh_ctag]++;
					if (s_bad) t::g[t::sh_stag]++; // counted on its own (the else-if chain above hides it behind the cache tag)
					if (!vd1_rm_would)
					{
						t::g[t::sh_rejected]++;
						const u32 ref = vd1_rm_e->desc.ref_address;
						const bool compressed = rsx::texture_cache_helpers::is_compressed_gcm_format(tex.format() & ~(CELL_GCM_TEXTURE_LN | CELL_GCM_TEXTURE_UN));
						if (vd1_rm_e->x302) t::g[t::sh_fail_x302]++;
						else if (vd1_rm_e->btag != m_texture_cache.vd1_block_epoch(ref)) t::g[t::sh_fail_btag]++;
						else if (!compressed && (!ref || m_rtts.address_is_bound(ref))) t::g[t::sh_fail_bound]++;
						else if (!vd1_rm_e->ioaddr || rsx::get_address(tex.offset(), tex.location()) != vd1_rm_e->ioaddr) t::g[t::sh_fail_io]++;
						else if (!vd1_rm_e->bytes.empty() &&
							(!vm::check_addr(ref, vm::page_readable, ::size32(vd1_rm_e->bytes)) ||
							std::memcmp(vd1_rm_e->bytes.data(), vm::get_super_ptr<u8>(ref), vd1_rm_e->bytes.size()) != 0))
							t::g[t::sh_fail_bytes]++;
						else
						{
							vd1_rm_shadow = true;
							t::g[c_bad ? t::sh_would_ctag : s_bad ? t::sh_would_stag : t::sh_would_other]++;
						}
					}
				}
			}
			else
			{
				vd1_texu::g[vd1_texu::rm_miss]++;
				vd1_rm_e = vd1_free ? vd1_free : &m_vd1_rmemo[vd1_set * 4 + (m_vd1_rmemo_way[vd1_set]++ & 3)];
			}

			// vanillad1: X536 build 2 texture (SP61): a hit on an entry stored before a blit-only mark kept the memo. By part 1's
			// proof there is none (every such blit moved the cache tag, so the entry fails the tag test above); counted, and with
			// SP61=2 not taken: stock resolves the unit and the scope below compares it with the entry
			vd1_rm_xb = vd1_rm_would && vd1_rm_e->bgen != m_vd1_rm_blit_gen;
			if (vd1_rm_would && (vd1_rm_mode == 2 || vd1_rm_mode == 4) && !(vd1_rm_xb && vd1_sp61 == 2))
			{
				vd1_texu::g[vd1_texu::rm_hits]++;
				if (vd1_rm_xb) vd1_texu::g[vd1_texu::xb_hits]++; // vanillad1: X536 build 2 texture (SP61)
				*sampler_state = vd1_rm_e->desc;
				if (vk::vd1_shadow::on() && vk::vd1_shadow::note(i, *sampler_state, tex))
				{
					m_graphics_state |= rsx::pipeline_state::fragment_program_state_dirty | rsx::pipeline_state::fragment_constants_dirty;
				}
				s_vd1_texrepl_shift[i] = vd1_rm_e->lod_shift;
				if (!is_sampler_dirty && sampler_state->format_class != previous_format_class)
				{
					m_graphics_state |= rsx::fragment_program_state_dirty;
				}
				if (fs_sampler_handles[i] != vd1_rm_e->smp)
				{
					if (fs_sampler_handles[i])
					{
						auto* prev = static_cast<vk::cached_sampler_object_t*>(fs_sampler_handles[i]);
						ensure(prev->has_refs());
						prev->release();
					}
					static_cast<vk::cached_sampler_object_t*>(vd1_rm_e->smp)->add_ref();
					fs_sampler_handles[i] = vd1_rm_e->smp;
				}
				continue;
			}

			// X527.14j: a miss no longer clears the slot: only a storable result replaces it (below), so the 197,200 resolves
			// per 10 s that are not storable (render targets, small textures) stop evicting the ones that are
		}

		// X527.14o: the copy (see vd1_rm_pre above), after the memo's own hit has returned and before stock's lookup below
		if (vd1_rm_mode >= 4 && vd1_rm_e && !vd1_rm_would && u64{tex.width()} * tex.height() < 8192)
		{
			const u32 len = static_cast<u32>(rsx::get_texture_size(tex));
			vd1_rm_pre_addr = rsx::get_address(tex.offset(), tex.location());
			if (len >= 4096)
			{
				vd1_rm_pre_ok = true; // page-guarded: a CPU write faults and moves the cache tag
			}
			else if (len && vd1_rm_pre_addr && vm::check_addr(vd1_rm_pre_addr, vm::page_readable, len))
			{
				std::memcpy(vd1_rm_pre.data(), vm::get_super_ptr<u8>(vd1_rm_pre_addr), len);
				vd1_rm_pre_len = len;
				vd1_rm_pre_ok = true;
			}
		}

		// Stored (or, check mode, compared) at every exit of this unit's resolve: the descriptor and sampler stock ended on
		struct vd1_rm_scope_t
		{
			VKGSRender* self;
			VKGSRender::vd1_rmemo_t* e;
			bool would;
			u32 mode;
			u32 unit;
			const vk::texture_cache::sampled_image_descriptor* desc;
			const rsx::fragment_texture* tex;
			const u32* regs;
			u32 flags;
			const u8* pre;   // X527.14o: the bytes copied before stock's lookup
			u32 pre_addr;
			u32 pre_len;     // 0 = no copy (a section of 4 KiB or more, or none taken)
			bool pre_ok;
			bool xblit;      // vanillad1: X536 build 2 texture (SP61=2): a would-be hit on an entry that outlived a blit
			bool shadow;     // vanillad1: X536 build 2 texture (SP61=3): the narrower rule's would-be hit: compared before the store
			const bool* x302; // vanillad1: X536 build 2 texture: the unit took an X302 memo hit (declared before the scope: alive here)
			u32 misses0;     // vanillad1: X536 build 2 texture (SP61=3): the texture cache's CPU upload count before stock's lookup

			~vd1_rm_scope_t()
			{
				if (!e) return;
				vk::sampler* smp = self->fs_sampler_handles[unit];
				const u8 shift = s_vd1_texrepl_shift[unit];

				// vanillad1: X536 build 2 texture: the entry against what stock ended on, field by field (RMEMO's check, made a lambda so
				// the SP61=3 shadow compares the same way; fields = count each differing field, as the check modes do)
				auto differs = [&](bool fields) -> bool
				{
					namespace t = vd1_texu;
					const bool d_img = e->desc.image_handle != desc->image_handle;
					const bool d_ref = e->desc.ref_address != desc->ref_address;
					const bool d_ctx = e->desc.upload_context != desc->upload_context;
					const bool d_cls = e->desc.format_class != desc->format_class;
					const bool d_cyc = e->desc.is_cyclic_reference != desc->is_cyclic_reference;
					// X527.14k: the transform compared by what is used: scale, bias and the clamp flag, the clamp bounds only when it
					// is set. sampled_image_descriptor's constructor writes scale, bias and clamp = false but never clamp_min /
					// clamp_max, so an unclamped descriptor carries whatever bytes the temporary held: the whole-struct memcmp
					// counted those (build 8: all 8,925 differences of 261,633 were this field and nothing else)
					const auto& xa = e->desc.texcoord_xform;
					const auto& xb = desc->texcoord_xform;
					const bool d_xf = std::memcmp(xa.scale, xb.scale, sizeof(xa.scale)) != 0 || std::memcmp(xa.bias, xb.bias, sizeof(xa.bias)) != 0 ||
						xa.clamp != xb.clamp || (xa.clamp && (std::memcmp(xa.clamp_min, xb.clamp_min, sizeof(xa.clamp_min)) != 0 ||
							std::memcmp(xa.clamp_max, xb.clamp_max, sizeof(xa.clamp_max)) != 0));
					const bool d_smp = e->smp != smp;
					const bool d_sh = e->lod_shift != shift;
					if (fields)
					{
						if (d_img) t::g[t::rd_img]++;
						if (d_ref) t::g[t::rd_ref]++;
						if (d_ctx) t::g[t::rd_ctx]++;
						if (d_cls) t::g[t::rd_cls]++;
						if (d_cyc) t::g[t::rd_cyc]++;
						if (d_xf) t::g[t::rd_xf]++;
						if (d_smp) t::g[t::rd_smp]++;
						if (d_sh) t::g[t::rd_sh]++;
					}
					return d_img || d_ref || d_ctx || d_cls || d_cyc || d_xf || d_smp || d_sh;
				};

				// vanillad1: X536 build 2 texture (SP61=3 shadow): a would-be hit of the narrower rule is a miss today, so stock ran:
				// compared before the store below replaces the entry; also whether stock's lookup took the CPU upload path (a dirty
				// section re-uploaded, maybe into the same image and view: the failure a descriptor compare cannot see; must be 0),
				// and whether the unit ended on an X302 memo hit instead of stock's lookup (then the compare is against the memo)
				if (shadow)
				{
					namespace t = vd1_texu;
					t::g[t::sh_compared]++;
					if (differs(false)) t::g[t::sh_different]++;
					if (self->m_texture_cache.get_texture_upload_misses_this_frame() != misses0) t::g[t::sh_cpu_upload]++;
					if (*x302) t::g[t::sh_stock_x302]++;
				}

				if (would) // check mode: the entry against what stock ended on, field by field
				{
					namespace t = vd1_texu;
					t::g[xblit ? t::xb_compared : t::rm_compared]++; // vanillad1: X536 build 2 texture (SP61): its own count
					if (differs(true)) t::g[xblit ? t::xb_different : t::rm_different]++;
					return;
				}

				bool overlap = false;
				const u32 len = std::max<u32>(tex->pitch(), tex->width() * 16u) * std::max<u32>(tex->height(), 1u) * std::max<u32>(tex->depth(), 1u) * 6u;
				const auto range = utils::address_range32::start_length(desc->ref_address, std::max<u32>(len, 1u));
				for (const auto& rt : self->m_rtts.m_bound_render_targets)
				{
					if (auto s = std::get<1>(rt); s && s->get_memory_range().overlaps(range)) overlap = true;
				}
				if (auto ds = std::get<1>(self->m_rtts.m_bound_depth_stencil); ds && ds->get_memory_range().overlaps(range)) overlap = true;

				// X527.14o: SP31 = 4 / 5 also store a texture under 8,192 texels: by its tags when its section is 4 KiB or more
				// (page-guarded), else by the copy of its bytes taken before stock's lookup, refused when the address is another
				// or the bytes moved since (a write in that window would leave the copy newer than the uploaded image)
				const bool wide = mode >= 4;
				const bool under = u64{tex->width()} * tex->height() < 8192;
				bool bytes_ok = !under;
				if (under && wide && pre_ok && desc->ref_address == pre_addr)
				{
					bytes_ok = !pre_len || (vm::check_addr(pre_addr, vm::page_readable, pre_len) &&
						std::memcmp(pre, vm::get_super_ptr<u8>(pre_addr), pre_len) == 0);
				}
				const bool storable = smp && desc->image_handle && !desc->is_cyclic_reference &&
					desc->upload_context == rsx::texture_upload_context::shader_read &&
					bytes_ok && !overlap &&
					!(vd1::live(vd1::lf::TINYTEX) != 2 && rsx::vd1_tinytex::is_hot(desc->ref_address));
				if (!storable)
				{
					vd1_texu::g[vd1_texu::rm_inelig]++;
					return;
				}

				if (e->smp != smp)
				{
					if (e->smp) static_cast<vk::cached_sampler_object_t*>(e->smp)->release();
					static_cast<vk::cached_sampler_object_t*>(smp)->add_ref();
					e->smp = smp;
				}
				if (e->valid && (e->flags != flags || std::memcmp(e->regs, regs, sizeof(e->regs)) != 0))
				{
					vd1_texu::g[vd1_texu::rm_evicted]++; // X527.14l: a collision: another key's entry replaced
				}
				std::memcpy(e->regs, regs, sizeof(e->regs));
				e->flags = flags;
				e->desc = *desc;
				e->lod_shift = shift;
				e->bgen = self->m_vd1_rm_blit_gen; // vanillad1: X536 build 2 texture (SP61)
				// vanillad1: X536 build 2 texture: what the narrower rule needs (deep_re_rmemo.md): the X302 source (refused by it)
				// and, while the SP61=3 shadow runs, the IO address the registers named at the store
				e->x302 = *x302;
				e->ioaddr = 0;
				if (vd1::live(vd1::lf::SP61) >= 3)
				{
					e->ioaddr = rsx::get_address(tex->offset(), tex->location());
					vd1_texu::g[vd1_texu::sh_stored]++;
					if (e->x302) vd1_texu::g[vd1_texu::sh_stored_x302]++;
				}
				e->ctag = self->m_texture_cache.vd1_cache_tag();
				e->stag = self->m_rtts.cache_tag;
				e->btag = self->m_texture_cache.vd1_block_epoch(desc->ref_address); // X527.14j: the section's block (SP21's epoch)
				if (under && pre_len) // X527.14o: the section's own bytes, as copied before the lookup (and still equal)
				{
					e->bytes.assign(pre, pre + pre_len);
				}
				else
				{
					e->bytes.clear();
				}
				e->valid = true;
				self->m_vd1_rmemo_any = true;
				vd1_texu::g[vd1_texu::rm_stored]++;
			}
		} vd1_rm_scope{ this, vd1_rm_e, vd1_rm_would, vd1_rm_mode, i, sampler_state, &tex, r9, vd1_rm_flags,
			vd1_rm_pre.data(), vd1_rm_pre_addr, vd1_rm_pre_len, vd1_rm_pre_ok, vd1_rm_xb, vd1_rm_shadow, &vd1_rm_x302,
			vd1_rm_shadow ? m_texture_cache.get_texture_upload_misses_this_frame() : 0u };

		// vanillad1: texture bind memo (X302)
		bool vd1_memo_hit = false;
		u32 vd1_regs[9]{};
		if (vd1_memo_on)
		{
			std::memcpy(vd1_regs, &regs.registers[NV4097_SET_TEXTURE_OFFSET + (i * 8)], 8 * sizeof(u32));
			vd1_regs[8] = regs.registers[NV4097_SET_TEXTURE_CONTROL3 + i];
			auto& slot = vd1_memo[i];
			for (u32 n = 0; n < slot.used; n++)
			{
				if (std::memcmp(slot.entries[n].regs, vd1_regs, sizeof(vd1_regs)) == 0)
				{
					*sampler_state = slot.entries[n].desc;
					vd1_memo_hit = true;
					vd1_rm_x302 = true; // vanillad1: X536 build 2 texture: RMEMO's store records it (the narrower rule refuses such entries)
					if (vd1_tu) vd1_texu::g[vd1_texu::memo_hits]++; // vanillad1: X527.14e TEXU
					break;
				}
			}
		}

		if (!vd1_memo_hit)
		{
			const u64 vd1_ph_t = m_vd1_ph_on ? utils::get_tsc() : 0; // vanillad1: X527.14p PHASE
			*sampler_state = m_texture_cache.upload_texture(*m_current_command_buffer, tex, m_rtts);
			if (m_vd1_ph_on) m_vd1_ph_inner[0] += utils::get_tsc() - vd1_ph_t;
			if (vd1_tu) vd1_texu::g[vd1_texu::uploads]++; // vanillad1: X527.14e TEXU

			// vanillad1: X527.14 TINYTEX (not 2): a hash-guarded texture is never memoised (a CPU write to it marks nothing dirty)
			if (vd1_memo_on && sampler_state->image_handle && !sampler_state->is_cyclic_reference &&
				sampler_state->upload_context == rsx::texture_upload_context::shader_read &&
				!(vd1::live(vd1::lf::TINYTEX) != 2 && rsx::vd1_tinytex::is_hot(sampler_state->ref_address)))
			{
				auto& slot = vd1_memo[i];
				auto& entry = slot.entries[slot.next];
				std::memcpy(entry.regs, vd1_regs, sizeof(vd1_regs));
				entry.desc = *sampler_state;
				slot.next = (slot.next + 1) % ::size32(slot.entries);
				slot.used = std::max(slot.used, slot.next == 0 ? ::size32(slot.entries) : slot.next);
			}
		}

		// vanillad1: X536 LADDER rung 32: the search is done (RMEMO's lookup, the X302 memo, upload_texture: the descriptor is
		// this draw's own); the rest of the unit (the shadow note, the view swap, the LOD and filter work, the sampler) is not
		// run. format_ex is set as below, one assignment: test_if_descriptor_expired's strict-MSAA cyclic path ensures its
		// format bits. RMEMO (SP31 >= 2) still stores at the scope's exit, so its hits at this rung are what they are in stock
		// (else the rung would read every unit as a miss); the entry holds the unit's unrebuilt sampler beside this image,
		// harmless: a change of rung marks the samplers dirty and that empties the table before any drawn draw's lookup (its
		// check mode's sampler count is meaningless at this rung).
		if (vd1_rung_tex == 32) [[unlikely]]
		{
			sampler_state->format_ex = tex.format_ex();
			continue;
		}

		// vanillad1: X515.2: a resolution-scaled shadow depth read with UN coordinates is noted here; its texel constant and
		// coordinates move to the host size in load_program_env. A change re-reads the texture parameters and refills the constants
		if (vk::vd1_shadow::on() && vk::vd1_shadow::note(i, *sampler_state, tex))
		{
			m_graphics_state |= rsx::pipeline_state::fragment_program_state_dirty | rsx::pipeline_state::fragment_constants_dirty;
		}

		if (!sampler_state->validate())
		{
			continue;
		}

		if (sampler_state->is_cyclic_reference)
		{
			check_for_cyclic_refs |= true;
		}

		// vanillad1: X515.1 (C): a bigger replacement image needs its own LOD clamps; a change rebuilds the sampler
		const u8 vd1_lod_shift = vd1_texrepl_lod_shift(*sampler_state, tex);
		const bool vd1_shift_changed = vd1_lod_shift != s_vd1_texrepl_shift[i];
		s_vd1_texrepl_shift[i] = vd1_lod_shift;

		if (!is_sampler_dirty)
		{
			if (sampler_state->format_class != previous_format_class)
			{
				// Host details changed but RSX is not aware
				m_graphics_state |= rsx::fragment_program_state_dirty;
			}

			if (sampler_state->format_ex && !vd1_shift_changed)
			{
				// Nothing to change, use cached sampler
				if (vd1_tu) vd1_texu::g[vd1_texu::sampler_kept]++; // vanillad1: X527.14e TEXU
				continue;
			}
		}

		sampler_state->format_ex = tex.format_ex();

		if (sampler_state->format_ex.texel_remap_control &&
			sampler_state->image_handle &&
			sampler_state->upload_context == rsx::texture_upload_context::shader_read &&
			(current_fp_metadata.bx2_texture_reads_mask & (1u << i)) == 0 &&
			!g_cfg.video.disable_hardware_texel_remapping) [[ unlikely ]]
		{
			// Check if we need to override the view format
			const auto vk_format = sampler_state->image_handle->format();
			VkFormat format_override = vk_format;;
			rsx::flags32_t flags_to_erase = 0u;
			rsx::flags32_t host_flags_to_set = 0u;

			if (sampler_state->format_ex.hw_SNORM_possible())
			{
				format_override = vk::get_compatible_snorm_format(vk_format);
				flags_to_erase = rsx::texture_control_bits::SEXT_MASK;
				host_flags_to_set = rsx::RSX_HOST_FORMAT_FEATURE_SNORM;
			}
			else if (sampler_state->format_ex.hw_SRGB_possible())
			{
				format_override = vk::get_compatible_srgb_format(vk_format);
				flags_to_erase = rsx::texture_control_bits::GAMMA_CTRL_MASK;
				host_flags_to_set = rsx::RSX_HOST_FORMAT_FEATURE_SRGB;
			}

			if (format_override != VK_FORMAT_UNDEFINED && format_override != vk_format)
			{
				sampler_state->image_handle = sampler_state->image_handle->as(format_override);
				sampler_state->format_ex.texel_remap_control &= (~flags_to_erase);
				sampler_state->format_ex.host_features |= host_flags_to_set;
			}
		}

		VkFilter mag_filter;
		vk::minification_filter min_filter;
		f32 min_lod = 0.f, max_lod = 0.f;
		f32 lod_bias = 0.f;

		const u32 texture_format = sampler_state->format_ex.format();
		VkBool32 compare_enabled = VK_FALSE;
		VkCompareOp depth_compare_mode = VK_COMPARE_OP_NEVER;

		if (texture_format >= CELL_GCM_TEXTURE_DEPTH24_D8 && texture_format <= CELL_GCM_TEXTURE_DEPTH16_FLOAT)
		{
			compare_enabled = VK_TRUE;
			depth_compare_mode = vk::get_compare_func(tex.zfunc(), true);
		}

		const f32 af_level = vk::max_aniso(tex.max_aniso());
		const auto wrap_s = vk::vk_wrap_mode(tex.wrap_s());
		const auto wrap_t = vk::vk_wrap_mode(tex.wrap_t());
		const auto wrap_r = vk::vk_wrap_mode(tex.wrap_r());

		// NOTE: In vulkan, the border color can bypass the sample swizzle stage.
		// Check the device properties to determine whether to pre-swizzle the colors or not.
		const bool sext_conv_required = (sampler_state->format_ex.texel_remap_control & rsx::texture_control_bits::SEXT_MASK) != 0;
		vk::border_color_t border_color(VK_BORDER_COLOR_FLOAT_OPAQUE_BLACK);

		if (rsx::is_border_clamped_texture(tex))
		{
			auto color_value = get_border_color(tex, sext_conv_required);
			if (sampler_state->format_ex.host_snorm_format_active())
			{
				// Convert the border color in host space (2N - 1)
				// HW does the conversion in integer space as (x - 128) / 127 which introduces a biasing error.
				const float bias_v = 128.f / 255.f;
				const float scale_v = 255.f / 127.f;

				color4f scale{ 1.f }, bias{ 0.f };
				const auto snorm_mask = tex.argb_signed();
				if (snorm_mask & 1) { scale.a = scale_v; bias.a = -bias_v; }
				if (snorm_mask & 2) { scale.r = scale_v; bias.r = -bias_v; }
				if (snorm_mask & 4) { scale.g = scale_v; bias.g = -bias_v; }
				if (snorm_mask & 8) { scale.b = scale_v; bias.b = -bias_v; }
				color_value = (color_value + bias) * scale;
			}

			border_color = color_value;
		}

		// Check if non-point filtering can even be used on this format
		bool can_sample_linear;
		if (sampler_state->format_class == RSX_FORMAT_CLASS_COLOR) [[likely]]
		{
			// Most PS3-like formats can be linearly filtered without problem
			// Exclude textures that require SNORM conversion however
			can_sample_linear = !sext_conv_required;
		}
		else if (sampler_state->format_class != rsx::classify_format(texture_format) &&
			(texture_format == CELL_GCM_TEXTURE_A8R8G8B8 || texture_format == CELL_GCM_TEXTURE_D8R8G8B8))
		{
			// Depth format redirected to BGRA8 resample stage. Do not filter to avoid bits leaking
			can_sample_linear = false;
		}
		else
		{
			// Not all GPUs support linear filtering of depth formats
			const auto vk_format = sampler_state->image_handle ? sampler_state->image_handle->image()->format() :
				vk::get_compatible_sampler_format(m_device->get_formats_support(), sampler_state->external_subresource_desc.gcm_format);

			can_sample_linear = m_device->get_format_properties(vk_format).optimalTilingFeatures & VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT;
		}

		const auto mipmap_count = tex.get_exact_mipmap_count();
		min_filter = vk::get_min_filter(tex.min_filter());

		if (can_sample_linear)
		{
			mag_filter = vk::get_mag_filter(tex.mag_filter());
		}
		else
		{
			mag_filter = VK_FILTER_NEAREST;
			min_filter.filter = VK_FILTER_NEAREST;
			min_filter.mipmap_mode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
		}

		if (min_filter.sample_mipmaps && mipmap_count > 1)
		{
			f32 actual_mipmaps;
			if (sampler_state->upload_context == rsx::texture_upload_context::shader_read)
			{
				actual_mipmaps = static_cast<f32>(mipmap_count);
			}
			else if (sampler_state->external_subresource_desc.op != rsx::deferred_request_command::nop)
			{
				actual_mipmaps = sampler_state->external_subresource_desc.exact_mip_count();
			}
			else
			{
				actual_mipmaps = 1.f;
			}

			if (actual_mipmaps > 1.f)
			{
				min_lod = tex.min_lod();
				max_lod = tex.max_lod();
				lod_bias = tex.bias();

				min_lod = std::min(min_lod, actual_mipmaps - 1.f);
				max_lod = std::min(max_lod, actual_mipmaps - 1.f);

				if (min_filter.mipmap_mode == VK_SAMPLER_MIPMAP_MODE_NEAREST)
				{
					// Round to nearest 0.5 to work around some broken games
					// Unlike openGL, sampler parameters cannot be dynamically changed on vulkan, leading to many permutations
					lod_bias = std::floor(lod_bias * 2.f + 0.5f) * 0.5f;
				}
			}
			else
			{
				min_lod = max_lod = lod_bias = 0.f;
				min_filter.mipmap_mode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
			}
		}

		// vanillad1: X467.3: the override only on a linear, mipmapped sampler (and, at 2, in a depth-tested draw)
		f32 vd1_af_level = af_level;
		if (vd1_af_on)
		{
			const bool world = min_filter.filter == VK_FILTER_LINEAR && max_lod > min_lod &&
				(vd1_af_mode < 2 || vd1_depth_on);
			if (!world)
			{
				vd1_af_level = vk::max_aniso(tex.max_aniso_game());
			}
		}

		// vanillad1: X515.1 (C): the image is 2^s times the bind. The host's own derivatives already pick level k + s where the
		// guest picked k, so the clamps move by s: max always, min only when the guest set one; the bias never. A guest sampler
		// without mips (or a mip-less min filter) would minify the bigger level 0 with nothing below it: it gets the top s + 1
		// levels and a linear mip mode instead. After the AF test above, which reads the guest's values.
		if (vd1_lod_shift)
		{
			const f32 host_last = static_cast<f32>(sampler_state->image_handle->image()->mipmaps()) - 1.f;
			const bool guest_mips = min_filter.sample_mipmaps && mipmap_count > 1;
			max_lod = std::min(max_lod + vd1_lod_shift, host_last);
			if (min_lod > 0.f)
			{
				min_lod = std::min(min_lod + vd1_lod_shift, host_last);
			}
			if (!guest_mips && min_filter.filter == VK_FILTER_LINEAR)
			{
				min_filter.mipmap_mode = VK_SAMPLER_MIPMAP_MODE_LINEAR;
			}
		}

		if (fs_sampler_handles[i] &&
			fs_sampler_handles[i]->matches(wrap_s, wrap_t, wrap_r, false, lod_bias, vd1_af_level, min_lod, max_lod,
				min_filter.filter, mag_filter, min_filter.mipmap_mode, border_color, compare_enabled, depth_compare_mode))
		{
			if (vd1_tu) vd1_texu::g[vd1_texu::sampler_matched]++; // vanillad1: X527.14e TEXU
			continue;
		}

		if (vd1_tu) vd1_texu::g[vd1_texu::sampler_looked_up]++; // vanillad1: X527.14e TEXU

		// vanillad1: X527.14g SMEMO (live SP32): per fragment unit, the last 4 samplers it used, each held with a reference of
		// its own (so the pool keeps it), compared whole with vk::sampler::matches (the parameters get_sampler keys on). TEXU
		// at the plaza (100 %): 475,154 pool lookups per 10 s, 197,777 units matched their current sampler; a unit cycling
		// through a few textures misses that one-entry test and hashes the parameters into the pool every time. 1 = a hit
		// swaps the unit's reference to it (what get_sampler does: release the previous, add one to the found); 2 = check mode
		// (looked up, get_sampler used, a different object counted). 0 = stock.
		const u32 vd1_sm = vd1::live(vd1::lf::SP32);
		vk::sampler* vd1_sm_hit = nullptr;
		if (vd1_sm)
		{
			for (vk::sampler* e : m_vd1_smemo[i])
			{
				if (e && e->matches(wrap_s, wrap_t, wrap_r, false, lod_bias, vd1_af_level, min_lod, max_lod,
					min_filter.filter, mag_filter, min_filter.mipmap_mode, border_color, compare_enabled, depth_compare_mode))
				{
					vd1_sm_hit = e;
					break;
				}
			}
			m_vd1_smemo_stats[vd1_sm_hit ? 0 : 1]++;

			if (vd1_sm_hit && vd1_sm == 1)
			{
				if (fs_sampler_handles[i])
				{
					auto* prev = static_cast<vk::cached_sampler_object_t*>(fs_sampler_handles[i]);
					ensure(prev->has_refs());
					prev->release();
				}
				static_cast<vk::cached_sampler_object_t*>(vd1_sm_hit)->add_ref();
				fs_sampler_handles[i] = vd1_sm_hit;
				continue;
			}
		}

		fs_sampler_handles[i] = vk::get_resource_manager()->get_sampler(
			*m_device,
			fs_sampler_handles[i],
			wrap_s, wrap_t, wrap_r,
			false,
			lod_bias, vd1_af_level, min_lod, max_lod,
			min_filter.filter, mag_filter, min_filter.mipmap_mode,
			border_color, compare_enabled, depth_compare_mode);

		if (vd1_sm) // vanillad1: X527.14g SMEMO: check, then remember the pool's object (a reference of the memo's own)
		{
			if (vd1_sm_hit && vd1_sm_hit != fs_sampler_handles[i]) m_vd1_smemo_stats[2]++;

			auto& slot = m_vd1_smemo[i];
			if (vk::sampler* got = fs_sampler_handles[i]; got && std::find(slot.begin(), slot.end(), got) == slot.end())
			{
				auto& victim = slot[m_vd1_smemo_next[i]++ & 3];
				if (victim)
				{
					static_cast<vk::cached_sampler_object_t*>(victim)->release();
				}
				static_cast<vk::cached_sampler_object_t*>(got)->add_ref();
				victim = got;
			}
		}
	}

	// vanillad1: X527.14g SMEMO: its 10-s line
	if (const u32 vd1_sm = vd1::live(vd1::lf::SP32))
	{
		static u64 s_sm_last_us = 0;
		if (const u64 now = get_system_time(); now - s_sm_last_us >= 10'000'000)
		{
			s_sm_last_us = now;
			rsx_log.notice("vanillad1: SMEMO 10s: SP32=%u sampler lookups past the current-sampler test %u, memo hits %u, misses %u, check mismatches %u",
				vd1_sm, m_vd1_smemo_stats[0] + m_vd1_smemo_stats[1], m_vd1_smemo_stats[0], m_vd1_smemo_stats[1], m_vd1_smemo_stats[2]);
			m_vd1_smemo_stats[0] = m_vd1_smemo_stats[1] = m_vd1_smemo_stats[2] = 0;
		}
	}

	for (u32 textures_ref = current_vp_metadata.referenced_textures_mask, i = 0; textures_ref; textures_ref >>= 1, ++i)
	{
		if (!(textures_ref & 1))
		{
			continue;
		}

		if (!vs_sampler_state[i])
		{
			vs_sampler_state[i] = std::make_unique<vk::texture_cache::sampled_image_descriptor>();
		}

		auto sampler_state = static_cast<vk::texture_cache::sampled_image_descriptor*>(vs_sampler_state[i].get());
		const auto& tex = regs.vertex_textures[i];
		const auto previous_format_class = sampler_state->format_class;

		if (!(m_samplers_dirty || vd1_blit_sd) && // vanillad1: X536 build 2 texture (SP61): as in the fragment loop
			!m_vertex_textures_dirty[i] &&
			check_surface_cache_sampler_valid(sampler_state, tex))
		{
			continue;
		}

		const bool is_sampler_dirty = m_vertex_textures_dirty[i];
		m_vertex_textures_dirty[i] = false;

		if (!regs.vertex_textures[i].enabled())
		{
			*sampler_state = {};
			continue;
		}

		// vanillad1: X536 LADDER rung 31 (as in the fragment loop above): a render target's descriptor is emptied, the rest kept
		if (vd1_rung_tex == 31) [[unlikely]]
		{
			if (sampler_state->upload_context == rsx::texture_upload_context::framebuffer_storage)
			{
				*sampler_state = {};
			}
			continue;
		}

		*sampler_state = m_texture_cache.upload_texture(*m_current_command_buffer, tex, m_rtts);

		// vanillad1: X536 LADDER rung 32: the descriptor is this draw's own; the sampler is not built (stock sets no format_ex
		// on a vertex unit)
		if (vd1_rung_tex == 32) [[unlikely]]
		{
			continue;
		}

		if (!sampler_state->validate())
		{
			continue;
		}

		if (sampler_state->is_cyclic_reference || sampler_state->external_subresource_desc.do_not_cache)
		{
			check_for_cyclic_refs |= true;
		}

		if (!is_sampler_dirty)
		{
			if (sampler_state->format_class != previous_format_class)
			{
				// Host details changed but RSX is not aware
				m_graphics_state |= rsx::vertex_program_state_dirty;
			}

			if (vs_sampler_handles[i])
			{
				continue;
			}
		}

		const VkBool32 unnormalized_coords = !!(tex.format() & CELL_GCM_TEXTURE_UN);
		const auto min_lod = tex.min_lod();
		const auto max_lod = tex.max_lod();
		const auto wrap_s = vk::vk_wrap_mode(tex.wrap_s());
		const auto wrap_t = vk::vk_wrap_mode(tex.wrap_t());

		// NOTE: In vulkan, the border color can bypass the sample swizzle stage.
		// Check the device properties to determine whether to pre-swizzle the colors or not.
		const auto border_color = is_border_clamped_texture(tex)
			? vk::border_color_t(get_border_color(tex, false))
			: vk::border_color_t(VK_BORDER_COLOR_FLOAT_OPAQUE_BLACK);

		if (vs_sampler_handles[i] &&
			vs_sampler_handles[i]->matches(wrap_s, wrap_t, VK_SAMPLER_ADDRESS_MODE_REPEAT,
				unnormalized_coords, 0.f, 1.f, min_lod, max_lod, VK_FILTER_NEAREST, VK_FILTER_NEAREST, VK_SAMPLER_MIPMAP_MODE_NEAREST, border_color))
		{
			continue;
		}

		vs_sampler_handles[i] = vk::get_resource_manager()->get_sampler(
			*m_device,
			vs_sampler_handles[i],
			wrap_s, wrap_t, VK_SAMPLER_ADDRESS_MODE_REPEAT,
			unnormalized_coords,
			0.f, 1.f, min_lod, max_lod,
			VK_FILTER_NEAREST, VK_FILTER_NEAREST, VK_SAMPLER_MIPMAP_MODE_NEAREST, border_color);
	}

	m_samplers_dirty.store(false);
	m_vd1_blit_dirty = false; // vanillad1: X536 build 2 texture (SP61): the held blit mark, consumed with stock's

	// vanillad1: X536 LADDER rungs 31 / 32: the samplers are marked clean as stock does (else every later draw would resolve
	// every unit and the rung would read more than stock's per-unit work); what follows is rung 3's side and is not run:
	// the replacement's stale take (it stays pending to the first full draw), the depth-compare texture barrier, the render
	// pass key, the async-compute wait. end() drops the draw before the write barriers (barriers_done false), as at rung 3.
	if (vd1_rung_tex) [[unlikely]]
	{
		return;
	}

	// vanillad1: X515.1 (C): a bigger replacement whose guest bytes changed before the protect: this draw shows it once, then
	// its section goes as after a CPU write and every unit re-resolves at the next draw
	if (u32 vd1_start = 0, vd1_length = 0; rsx::vd1_texrepl::take_stale(vd1_start, vd1_length))
	{
		m_texture_cache.invalidate_range(*m_current_command_buffer, utils::address_range32::start_length(vd1_start, vd1_length), rsx::invalidation_cause::write);
		vd1_sdm(vd1_sdm_stale); // vanillad1: X536 build 2 texture (SP61): the mark's source, counted
		m_samplers_dirty.store(true);
	}

	if (current_fragment_program.ctrl & RSX_SHADER_CONTROL_EMULATE_DEPTH_COMPARE)
	{
		// Transition our FBO to a loop-friendly format.
		// We can also convert it into an input attachment, but for now this is easier.
		auto ds = ensure(m_rtts.m_bound_depth_stencil.second, "Invalid FS export configuration.");
		ds->texture_barrier(*m_current_command_buffer);

		check_for_cyclic_refs = true;
	}

	if (check_for_cyclic_refs)
	{
		// Regenerate renderpass key
		invalidate_render_pass();
	}

	if (backend_config.supports_asynchronous_compute)
	{
		// We have to do this here, because we have to assume the CB will be dumped
		auto async_task_scheduler = g_fxo->try_get<vk::AsyncTaskScheduler>();

		if (async_task_scheduler &&
			async_task_scheduler->is_recording() &&
			!async_task_scheduler->is_host_mode())
		{
			// Sync any async scheduler tasks
			if (auto ev = async_task_scheduler->get_primary_sync_label())
			{
				ev->gpu_wait(*m_current_command_buffer, m_async_compute_dependency_info);
			}
		}
	}
}

bool VKGSRender::bind_texture_env()
{
	auto& regs = rsx::back_regs(); // vanillad1: X548.3 S1 G1: the back half's register file
	bool out_of_memory = false;

	for (u32 textures_ref = current_fp_metadata.referenced_textures_mask, i = 0; textures_ref; textures_ref >>= 1, ++i)
	{
		if (!(textures_ref & 1))
		{
			// Unused TIU
			continue;
		}

		if (m_fs_binding_table->ftex_location[i] == umax)
		{
			// Corrupt shader table
			break;
		}

		vk::image_view* view = nullptr;
		auto sampler_state = static_cast<vk::texture_cache::sampled_image_descriptor*>(fs_sampler_state[i].get());

		if (regs.fragment_textures[i].enabled() &&
			sampler_state->validate())
		{
			if (view = sampler_state->image_handle; !view)
			{
				//Requires update, copy subresource
				if (!(view = m_texture_cache.create_temporary_subresource(*m_current_command_buffer, sampler_state->external_subresource_desc)))
				{
					out_of_memory = true;
				}
			}
			else
			{
				validate_image_layout_for_read_access(*m_current_command_buffer, view, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, sampler_state);
			}
		}

		if (view) [[likely]]
		{
			m_program->bind_uniform({ *view, *fs_sampler_handles[i] },
				vk::glsl::binding_set_index_fragment,
				m_fs_binding_table->ftex_location[i]);

			if (current_fragment_program.texture_state.redirected_textures & (1 << i))
			{
				// Stencil mirror required
				auto root_image = static_cast<vk::viewable_image*>(view->image());
				auto stencil_view = root_image->get_view(rsx::default_remap_vector, VK_IMAGE_ASPECT_STENCIL_BIT);

				if (!m_stencil_mirror_sampler)
				{
					m_stencil_mirror_sampler = std::make_unique<vk::sampler>(*m_device,
						VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER,
						VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER,
						VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER,
						VK_FALSE, 0.f, 1.f, 0.f, 0.f,
						VK_FILTER_NEAREST, VK_FILTER_NEAREST, VK_SAMPLER_MIPMAP_MODE_NEAREST,
						VK_BORDER_COLOR_INT_OPAQUE_BLACK);
				}

				m_program->bind_uniform({ *stencil_view, *m_stencil_mirror_sampler },
					vk::glsl::binding_set_index_fragment,
					m_fs_binding_table->ftex_stencil_location[i]);
			}
		}
		else
		{
			const VkImageViewType view_type = vk::get_view_type(current_fragment_program.get_texture_dimension(i));
			const VkDescriptorImageInfoEx desc = { *vk::null_image_view(*m_current_command_buffer, view_type), vk::null_sampler() };
			m_program->bind_uniform(desc,
				vk::glsl::binding_set_index_fragment,
				m_fs_binding_table->ftex_location[i]);

			if (current_fragment_program.texture_state.redirected_textures & (1 << i))
			{
				m_program->bind_uniform(desc,
					vk::glsl::binding_set_index_fragment,
					m_fs_binding_table->ftex_stencil_location[i]);
			}
		}
	}

	for (u32 textures_ref = current_vp_metadata.referenced_textures_mask, i = 0; textures_ref; textures_ref >>= 1, ++i)
	{
		if (!(textures_ref & 1))
		{
			// Unused TIU
			continue;
		}

		if (m_vs_binding_table->vtex_location[i] == umax)
		{
			// Corrupt shader
			break;
		}

		if (!regs.vertex_textures[i].enabled())
		{
			const auto view_type = vk::get_view_type(current_vertex_program.get_texture_dimension(i));
			m_program->bind_uniform({ *vk::null_image_view(*m_current_command_buffer, view_type), vk::null_sampler() },
				vk::glsl::binding_set_index_vertex,
				m_vs_binding_table->vtex_location[i]);

			continue;
		}

		auto sampler_state = static_cast<vk::texture_cache::sampled_image_descriptor*>(vs_sampler_state[i].get());
		auto image_ptr = sampler_state->image_handle;

		if (!image_ptr && sampler_state->validate())
		{
			if (!(image_ptr = m_texture_cache.create_temporary_subresource(*m_current_command_buffer, sampler_state->external_subresource_desc)))
			{
				out_of_memory = true;
			}
		}

		if (!image_ptr)
		{
			rsx_log.error("Texture upload failed to vtexture index %d. Binding null sampler.", i);
			const auto view_type = vk::get_view_type(current_vertex_program.get_texture_dimension(i));

			m_program->bind_uniform({ *vk::null_image_view(*m_current_command_buffer, view_type), vk::null_sampler() },
				vk::glsl::binding_set_index_vertex,
				m_vs_binding_table->vtex_location[i]);

			continue;
		}

		validate_image_layout_for_read_access(*m_current_command_buffer, image_ptr, VK_PIPELINE_STAGE_VERTEX_SHADER_BIT, sampler_state);

		m_program->bind_uniform({ *image_ptr, *vs_sampler_handles[i] },
			vk::glsl::binding_set_index_vertex,
			m_vs_binding_table->vtex_location[i]);
	}

	if (current_fragment_program.ctrl & RSX_SHADER_CONTROL_EMULATE_DEPTH_COMPARE)
	{
		auto ds = ensure(m_rtts.m_bound_depth_stencil.second);
		auto view = ds->get_view(rsx::default_remap_vector, VK_IMAGE_ASPECT_DEPTH_BIT);
		m_program->bind_uniform({ *view, vk::null_sampler() }, vk::glsl::binding_set_index_fragment, m_fs_binding_table->frag_depth_input_location);
	}

	if (current_fragment_program.ctrl & RSX_SHADER_CONTROL_PROGRAMMABLE_BLENDING)
	{
		ensure(current_fragment_program.mrt_buffers_count == m_draw_buffers.size());
		const auto remap = rsx::default_remap_vector.with_encoding(vk::VK_REMAP_IDENTITY);

		for (u32 i = 0; i < current_fragment_program.mrt_buffers_count; ++i)
		{
			auto viewable = static_cast<vk::viewable_image*>(m_fbo_images[i]);
			const auto view = viewable->get_view(remap);
			m_program->bind_uniform(*view, vk::glsl::binding_set_index_fragment, m_fs_binding_table->frag_src_location[i]);
		}
	}

	return out_of_memory;
}

bool VKGSRender::bind_interpreter_texture_env()
{
	auto& regs = rsx::back_regs(); // vanillad1: X548.3 S1 G1: the back half's register file
	if (current_fp_metadata.referenced_textures_mask == 0)
	{
		// Nothing to do
		return false;
	}

	std::array<VkDescriptorImageInfoEx, 68> texture_env;
	VkDescriptorImageInfoEx fallback =
	{
		*vk::null_image_view(*m_current_command_buffer, VK_IMAGE_VIEW_TYPE_1D),
		vk::null_sampler()
	};

	auto start = texture_env.begin();
	auto end = start;

	// Fill default values
	// 1D
	std::advance(end, 16);
	std::fill(start, end, fallback);
	// 2D
	start = end;
	fallback.imageView = vk::null_image_view(*m_current_command_buffer, VK_IMAGE_VIEW_TYPE_2D)->value;
	std::advance(end, 16);
	std::fill(start, end, fallback);
	// 3D
	start = end;
	fallback.imageView = vk::null_image_view(*m_current_command_buffer, VK_IMAGE_VIEW_TYPE_3D)->value;
	std::advance(end, 16);
	std::fill(start, end, fallback);
	// CUBE
	start = end;
	fallback.imageView = vk::null_image_view(*m_current_command_buffer, VK_IMAGE_VIEW_TYPE_CUBE)->value;
	std::advance(end, 16);
	std::fill(start, end, fallback);

	bool out_of_memory = false;

	auto decay_view_for_interpreter = [&](
		const rsx::image_section_attributes_t& attr,
		vk::texture_cache::sampled_image_descriptor* desc,
		vk::image_view* base,
		const rsx::texture_channel_remap_t& decoded_remap,
		bool is_msaa,
		bool is_redirected) -> vk::image_view*
	{
		if (!is_msaa && !is_redirected)
		{
			return base;
		}

		if (is_redirected && desc->image_type > rsx::texture_dimension_extended::texture_dimension_2d)
		{
			// Cannot handle redirect on 3D or cubemap with the interpreter.
			auto view_type = vk::get_view_type(desc->image_type);
			return vk::null_image_view(*m_current_command_buffer, view_type);
		}

		using deferred_subresource_t = vk::texture_cache::deferred_subresource;
		auto image = static_cast<vk::viewable_image*>(base->image());
		auto rtt = vk::try_as_rtt(base->image());

		if (is_msaa)
		{
			// MSAA resolve
			ensure(rtt);
			rtt->memory_barrier(*m_current_command_buffer, rsx::surface_access::transfer_read);
			image = rtt->get_surface(rsx::surface_access::transfer_read);
		}

		if (is_redirected)
		{
			// Force bitcast
			rsx::image_section_attributes_t flatten_attrs{};
			flatten_attrs.address = desc->ref_address;
			flatten_attrs.gcm_format = desc->format_ex.format();
			flatten_attrs.width = image->width();
			flatten_attrs.height = image->height();
			flatten_attrs.depth = 1;

			const coord3u flatten_rect = { 0, 0, 0, flatten_attrs.width, flatten_attrs.height, 1 };
			auto flatten_op = deferred_subresource_t::create_copy(
				image, flatten_attrs, flatten_rect, rsx::surface_transform::identity, decoded_remap, desc->is_cyclic_reference);

			ensure(desc->ref_address);
			flatten_op.cache_range = rtt
				? rtt->get_memory_range()
				: utils::address_range32::start_length(desc->ref_address, attr.pitch * attr.height);

			return m_texture_cache.create_temporary_subresource(*m_current_command_buffer, flatten_op);
		}

		image->change_layout(*m_current_command_buffer, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
		return image->get_view(decoded_remap, base->info.subresourceRange.aspectMask);
	};

	for (u32 textures_ref = current_fp_metadata.referenced_textures_mask, i = 0; textures_ref; textures_ref >>= 1, ++i)
	{
		if (!(textures_ref & 1))
			continue;

		vk::image_view* view = nullptr;
		auto sampler_state = static_cast<vk::texture_cache::sampled_image_descriptor*>(fs_sampler_state[i].get());

		auto& tex = regs.fragment_textures[i];
		if (tex.enabled() && sampler_state->validate())
		{
			if (view = sampler_state->image_handle; !view)
			{
				//Requires update, copy subresource
				if (!(view = m_texture_cache.create_temporary_subresource(*m_current_command_buffer, sampler_state->external_subresource_desc)))
				{
					out_of_memory = true;
				}
			}
		}

		if (!view)
		{
			// OOM or disabled texture
			continue;
		}

		auto primary_view = view;

		// Flatten MSAA and DEPTH24S8 redirects
		if (view->image()->samples() > 1 || view->info.subresourceRange.aspectMask != VK_IMAGE_ASPECT_COLOR_BIT)
		{
			const auto mask = (1u << i);
			const bool is_redirected = !!(current_fragment_program.texture_state.redirected_textures & mask);
			const bool is_msaa = !!(current_fragment_program.texture_state.multisampled_textures & mask);
			if (is_redirected || is_msaa)
			{
				view = decay_view_for_interpreter(
					tex.attributes(),
					sampler_state,
					view,
					tex.decoded_remap(),
					is_msaa,
					is_redirected);

				if (!view)
				{
					// OOM
					out_of_memory = true;
					continue;
				}
			}
		}

		if (primary_view == view)
		{
			validate_image_layout_for_read_access(*m_current_command_buffer, view, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, sampler_state);
		}

		const int offsets[] = { 0, 16, 48, 32 };
		auto& sampled_image_info = texture_env[offsets[static_cast<u32>(sampler_state->image_type)] + i];
		sampled_image_info = { *view, *fs_sampler_handles[i] };
	}

	m_shader_interpreter.update_fragment_textures(texture_env);
	return out_of_memory;
}

// vanillad1: vertex layout reuse (X302): true if the registers analyse_inputs_interleaved reads match the last analysis.
// Always false for immediate and inlined draws, whose layout comes from the push buffers.
template <typename key_type, typename metadata_type>
static bool vd1_layout_unchanged(key_type& key, const metadata_type& vp_metadata)
{
	const auto& regs = rsx::back_regs(); // vanillad1: X548.3 S1 G1: the back half's register file
	const auto& clause = regs.current_draw_clause;

	if (!vd1::live(vd1::lf::E7) || clause.is_immediate_draw || clause.command == rsx::draw_command::inlined_array)
	{
		key.valid = false;
		return false;
	}

	const u32 input_mask = regs.vertex_attrib_input_mask() & vp_metadata.referenced_inputs_mask;
	const u32 frequency_mask = regs.frequency_divider_operation_mask();
	const u32* format = &regs.registers[NV4097_SET_VERTEX_DATA_ARRAY_FORMAT];
	const u32* offset = &regs.registers[NV4097_SET_VERTEX_DATA_ARRAY_OFFSET];

	u8 register_size[16];
	for (u32 i = 0; i < 16; i++)
	{
		register_size[i] = regs.register_vertex_info[i].size;
	}

	const bool same = key.valid && key.input_mask == input_mask && key.frequency_mask == frequency_mask &&
		std::memcmp(key.format, format, sizeof(key.format)) == 0 &&
		std::memcmp(key.offset, offset, sizeof(key.offset)) == 0 &&
		std::memcmp(key.register_size, register_size, sizeof(key.register_size)) == 0;

	if (!same)
	{
		key.valid = true;
		key.input_mask = input_mask;
		key.frequency_mask = frequency_mask;
		std::memcpy(key.format, format, sizeof(key.format));
		std::memcpy(key.offset, offset, sizeof(key.offset));
		std::memcpy(key.register_size, register_size, sizeof(key.register_size));
	}

	return same;
}

void VKGSRender::emit_geometry(u32 sub_index)
{
	auto& regs = rsx::back_regs(); // vanillad1: X548.3 S1 G1: the back half's register file
	auto &draw_call = regs.current_draw_clause;
	m_profiler.start();

	const rsx::flags32_t vertex_state_mask = rsx::vertex_base_changed | rsx::vertex_arrays_changed;
	rsx::flags32_t state_flags = (sub_index == 0) ? rsx::vertex_arrays_changed : draw_call.execute_pipeline_dependencies(rsx::back_ctx()); // vanillad1: X548.3 S1

	// vanillad1: vertex layout reuse (X302): half the draws leave the arrays alone; the rebase below still handles a moved base
	if (sub_index == 0 && vd1_layout_unchanged(m_vd1_layout_key, current_vp_metadata))
	{
		state_flags = rsx::vertex_base_changed;
	}

	if (state_flags & rsx::vertex_arrays_changed)
	{
		m_draw_processor.analyse_inputs_interleaved(m_vertex_layout, current_vp_metadata);
		if (sub_index != 0) m_vd1_layout_key.valid = false; // vanillad1: vertex layout reuse (X302): this layout isn't the key's
	}
	else if (state_flags & rsx::vertex_base_changed)
	{
		// Rebase vertex bases instead of
		for (auto& info : m_vertex_layout.interleaved_blocks)
		{
			info->vertex_range.second = 0;
			const auto vertex_base_offset = regs.vertex_data_base_offset();
			info->real_offset_address = rsx::get_address(rsx::get_vertex_offset_from_base(vertex_base_offset, info->base_offset), info->memory_location);
		}
	}
	else
	{
		// Discard cached results
		for (auto& info : m_vertex_layout.interleaved_blocks)
		{
			info->vertex_range.second = 0;
		}
	}

	if ((state_flags & vertex_state_mask) && !m_vertex_layout.validate())
	{
		// No vertex inputs enabled
		// Execute remainining pipeline barriers with NOP draw
		do
		{
			draw_call.execute_pipeline_dependencies(rsx::back_ctx()); // vanillad1: X548.3 S1
		}
		while (draw_call.next());

		draw_call.end();
		return;
	}

	// vanillad1: X536 LADDER rungs 61-64 (end() sets vd1_rung_in::s_geo before its pass loop): each pass of the clause stops
	// at the rung's point and returns as stock's own early exits above do; end()'s loop goes on to the next pass (whose
	// pipeline dependencies the top of this function runs, as stock), then end() drops the draw with the clause already
	// walked (no execute_nop_draw, which would apply the dependencies a second time). What each rung has taken, and why
	// leaving it is safe, is in re/notes/X536/builder2.md.
	// 61: after the layout analysis (or the rebase) and its validation. Nothing is taken: m_vertex_layout and the X302
	// layout key are this pass's, as stock leaves them for the next pass or draw.
	const u32 vd1_rung_geo = vd1_rung_in::s_geo;
	if (vd1_rung_geo == 61) [[unlikely]]
	{
		return;
	}

	// Programs data is dependent on vertex state
	const u64 vd1_ph_t0 = m_vd1_ph_on ? utils::get_tsc() : 0; // vanillad1: X527.14p PHASE
	auto upload_info = upload_vertex_data();
	if (m_vd1_ph_on) m_vd1_ph_inner[4] += utils::get_tsc() - vd1_ph_t0;
	if (!upload_info.vertex_draw_count)
	{
		// Malformed vertex setup; abort
		return;
	}

	m_frame_stats.vertex_upload_time += m_profiler.duration();

	// vanillad1: X536 LADDER rung 62: after upload_vertex_data. Taken: ring space in the attribute and index heaps (written,
	// and freed by the frame's fence like any draw's), maybe a new attribute view (the old one goes to dispose, as stock),
	// the vertex caches' entries (they name bytes this pass did write). m_vd1_vx_bind / m_vd1_ix_buffer are reset by the
	// next upload_vertex_data before anything reads them. The occlusion query below is not begun: the command buffer's
	// cb_load_occluson_task stays set for the next drawn draw, as for a nop draw.
	if (vd1_rung_geo == 62) [[unlikely]]
	{
		return;
	}

	// vanillad1: X536 build 2 geometry (SP63, vd1_vxenv.h): the pass's mode, read once here for this function and
	// update_vertex_env. A new mode starts the counts again (unprinted) and forgets the kept records: a record kept by the
	// check mode was never written whole into the ring, so the use mode must not take it as a repeat.
	auto& vd1_vx = vd1_vxenv::g_state;
	const u32 vd1_vx_mode = vd1::live(vd1::lf::SP63);
	if (vd1_vx_mode != vd1_vx.s.mode) [[unlikely]]
	{
		vd1_vx.s = {};
		vd1_vx.s.mode = vd1_vx_mode;
		vd1_vx.last_valid = false;
		vd1_vx.prev_valid = false;
		vd1_vx.prev_program = nullptr;
		for (auto& f : vd1_vx.recent_frame) f = umax;
		for (auto& slot : vd1_vx.layouts) slot = {};
	}
	vd1_vx.draw_mode = vd1_vx_mode;
	vd1_vx.single_pass = vd1_vx_mode != vd1_vxenv::mode_off && draw_call.pass_count() == 1 && !draw_call.vd1_dmerge;
	vd1_vx.deferred = false;
	const bool vd1_vx_measure = (vd1_vx_mode == vd1_vxenv::mode_measure);
	if (vd1_vx_measure) vd1_vx.t_mark = utils::get_tsc();

	// Faults are allowed during vertex upload. Ensure consistent CB state after uploads.
	// Queries are spawned and closed outside render pass scope for consistency reasons.
	if (m_current_command_buffer->flags & vk::command_buffer::cb_load_occluson_task)
	{
		if (vd1_vx_measure) vd1_vx.s.occlusion_begun++; // vanillad1: X536 build 2 geometry (SP63=4)
		u32 occlusion_id = m_occlusion_query_manager->allocate_query(*m_current_command_buffer);
		if (occlusion_id == umax)
		{
			// Force flush
			rsx_log.warning("[Performance Warning] Out of free occlusion slots. Forcing hard sync.");
			ZCULL_control::sync(this);

			occlusion_id = m_occlusion_query_manager->allocate_query(*m_current_command_buffer);
			if (occlusion_id == umax)
			{
				//rsx_log.error("Occlusion pool overflow");
				if (m_current_task) m_current_task->result = 1;
			}
		}

		// Before starting a query, we need to match RP scope (VK_1_0 rules).
		// We always want our queries to start outside a renderpass whenever possible.
		// We ignore this for performance reasons whenever possible of course and only do this for sensitive drivers.
		if (vk::use_strict_query_scopes() &&
			vk::is_renderpass_open(*m_current_command_buffer))
		{
			vk::end_renderpass(*m_current_command_buffer);
			emergency_query_cleanup(m_current_command_buffer);
		}

		// Begin query
		m_occlusion_query_manager->begin_query(*m_current_command_buffer, occlusion_id);

		auto& data = m_occlusion_map[m_active_query_info->driver_handle];
		data.indices.push_back(occlusion_id);
		data.set_sync_command_buffer(m_current_command_buffer);

		m_current_command_buffer->flags &= ~vk::command_buffer::cb_load_occluson_task;
		m_current_command_buffer->flags |= (vk::command_buffer::cb_has_occlusion_task | vk::command_buffer::cb_has_open_query);
	}
	if (vd1_vx_measure) vd1_vxenv::tick(vd1_vxenv::tk_occlusion); // vanillad1: X536 build 2 geometry (SP63=4)

	// vanillad1: X527.15 SP24: a draw whose persistent blocks were reused reads them from the slot buffer's view
	VkDescriptorBufferViewEx persistent_buffer = m_vd1_vx_bind ? *m_vd1_vx_bind :
		(m_persistent_attribute_storage ? *m_persistent_attribute_storage : *null_buffer_view);
	VkDescriptorBufferViewEx volatile_buffer = m_volatile_attribute_storage ? *m_volatile_attribute_storage : *null_buffer_view;
	bool update_descriptors = false;

	if (m_current_draw.subdraw_id == 0)
	{
		update_descriptors = true;

		// vanillad1: X536 build 2 geometry (SP63=1): a clause of one pass (not DMERGE) gets its record's ring space in
		// update_vertex_env instead, and none when its record repeats one written in this frame
		if (vd1_vx_mode == vd1_vxenv::mode_use && vd1_vx.single_pass)
		{
			vd1_vx.deferred = true;
		}
		else
		{
			// Allocate stream layout memory for this batch
			const u64 alloc_size = regs.current_draw_clause.pass_count() * 168;
			m_vertex_layout_dynamic_offset = m_vertex_layout_ring_info.alloc<8>(alloc_size);
		}
	}
	if (vd1_vx_measure) vd1_vxenv::tick(vd1_vxenv::tk_alloc); // vanillad1: X536 build 2 geometry (SP63=4)

	// Update vertex fetch parameters
	update_vertex_env(sub_index, upload_info);

	// vanillad1: X527.17j DMERGE review 1: in a clause SP40 built, each subdraw's upload can switch views (SP24's slot view for a
	// reused block, the ring view for a miss, a re-created ring view): bind again whenever a view differs from the one bound
	// (stock binds once a clause; its multi-subdraw clauses are rare)
	if (draw_call.vd1_dmerge && !update_descriptors &&
		(persistent_buffer.resourceId != m_vd1_dm_bound[0] || volatile_buffer.resourceId != m_vd1_dm_bound[1]))
	{
		update_descriptors = true;
	}

	if (update_descriptors)
	{
		m_vd1_dm_bound[0] = persistent_buffer.resourceId;
		m_vd1_dm_bound[1] = volatile_buffer.resourceId;
		const u64 vd1_ph_t1 = m_vd1_ph_on ? utils::get_tsc() : 0; // vanillad1: X527.14p PHASE
		// vanillad1: X536 build 2 geometry (SP63=4): whether each bind changed the program's slot (its BINDSKIP stamp moved)
		const u32 vd1_vx_loc = m_vs_binding_table->vertex_buffers_location;
		const u64 vd1_vx_st0 = vd1_vx_measure ? m_program->vd1_slot_stamp(vk::glsl::binding_set_index_vertex, vd1_vx_loc) : 0;
		const u64 vd1_vx_st1 = vd1_vx_measure ? m_program->vd1_slot_stamp(vk::glsl::binding_set_index_vertex, vd1_vx_loc + 1) : 0;
		m_program->bind_uniform(persistent_buffer, vk::glsl::binding_set_index_vertex, m_vs_binding_table->vertex_buffers_location);
		m_program->bind_uniform(volatile_buffer, vk::glsl::binding_set_index_vertex, m_vs_binding_table->vertex_buffers_location + 1);
		if (vd1_vx_measure)
		{
			if (m_program->vd1_slot_stamp(vk::glsl::binding_set_index_vertex, vd1_vx_loc) != vd1_vx_st0) vd1_vx.s.bind_changed[0]++;
			if (m_program->vd1_slot_stamp(vk::glsl::binding_set_index_vertex, vd1_vx_loc + 1) != vd1_vx_st1) vd1_vx.s.bind_changed[1]++;
		}
		if (m_vd1_ph_on) m_vd1_ph_inner[5] += utils::get_tsc() - vd1_ph_t1;
	}

	// vanillad1: X536 build 2 geometry (SP63=4): the binds piece ends here, one timed draw
	if (vd1_vx_measure)
	{
		vd1_vxenv::tick(vd1_vxenv::tk_binds);
		vd1_vx.s.timed++;
	}

	bool reload_state = (!m_current_draw.subdraw_id++);

	// vanillad1: X536 LADDER rung 63: after update_vertex_env and the two view binds (and stock's subdraw count, so a clause's
	// later passes allocate and bind as stock). Taken: the clause's 168-byte records in the layout ring (written, freed by the
	// fence), a vertex push constant recorded, the occlusion query begun if one was pending (it then counts no sample, as in
	// a frame that draws nothing). The two view binds wait in the program's slots (one per binding, overwritten, never a
	// list); nothing commits them while every draw stops here, and the first full draw rebinds both (its first pass always
	// binds) before its own commit.
	if (vd1_rung_geo == 63) [[unlikely]]
	{
		return;
	}

	vk::renderpass_op(*m_current_command_buffer, [&](const vk::command_buffer& cmd, VkRenderPass pass, VkFramebuffer fbo)
	{
		if (get_render_pass() == pass && m_draw_fbo->value == fbo)
		{
			// Nothing to do
			return;
		}

		if (pass)
		{
			// Subpass mismatch, end it before proceeding
			vk::end_renderpass(cmd);
		}

		// Starting a new renderpass should clobber dynamic state
		m_current_command_buffer->flags |= vk::command_buffer::cb_reload_dynamic_state;

		reload_state = true;
	});

	if (current_fragment_program.ctrl & RSX_SHADER_CONTROL_PROGRAMMABLE_BLENDING)
	{
		// Subpass inter-draw dependency for input attachment reads. Preserves open renderpasses.
		for (u32 i = 0; i < current_fragment_program.mrt_buffers_count; ++i)
		{
			vk::insert_image_memory_barrier(
				*m_current_command_buffer,
				m_fbo_images[i]->value,
				m_fbo_images[i]->current_layout,
				m_fbo_images[i]->current_layout,
				VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
				VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
				VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
				VK_ACCESS_INPUT_ATTACHMENT_READ_BIT,
				{ VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 },
				true,
				VK_DEPENDENCY_BY_REGION_BIT
			);
		}
	}

	// Bind both pipe and descriptors in one go
	// FIXME: We only need to rebind the pipeline when reload state is set. Flags?
	const u64 vd1_ph_t2 = m_vd1_ph_on ? utils::get_tsc() : 0; // vanillad1: X527.14p PHASE
	m_program->bind(*m_current_command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS);
	if (m_vd1_ph_on) m_vd1_ph_inner[5] += utils::get_tsc() - vd1_ph_t2;

	// vanillad1: X536 LADDER rung 64: after the pipeline and descriptor commit (m_program->bind: the set written from this
	// draw's own binds, bound with the pipeline; legal outside a render pass). Not run: the dynamic state, the render pass
	// begin, conditional rendering's begin (so end() has none to end), the draw. A render pass the op above ended stays
	// ended; cb_reload_dynamic_state stays set for the next drawn draw.
	if (vd1_rung_geo == 64) [[unlikely]]
	{
		return;
	}

	if (reload_state)
	{
		update_draw_state();
		begin_render_pass();

		if (cond_render_ctrl.hw_cond_active && m_device->get_conditional_render_support())
		{
			// It is inconvenient that conditional rendering breaks other things like compute dispatch
			// TODO: If this is heavy, add refactor the resources into global and add checks around compute dispatch
			VkConditionalRenderingBeginInfoEXT info{};
			info.sType = VK_STRUCTURE_TYPE_CONDITIONAL_RENDERING_BEGIN_INFO_EXT;
			info.buffer = m_cond_render_buffer->value;

			_vkCmdBeginConditionalRenderingEXT(*m_current_command_buffer, &info);
			m_current_command_buffer->flags |= vk::command_buffer::cb_has_conditional_render;
		}
	}

	// Bind the new set of descriptors for use with this draw call
	m_frame_stats.setup_time += m_profiler.duration();

	// vanillad1: draw parameters through the instance base (X302, upstream 8e26652)
	const u32 first_instance = vk::vd1_draw_id_from_base_instance() ? m_draw_parameters_index : 0;

	if (!upload_info.index_info)
	{
		if (draw_call.is_trivial_instanced_draw)
		{
			m_frame_stats.vd1_inst++;
			if (rsx::FIFO::vd1_flatten_log()) { static u32 s_n = 0; if (s_n++ < 300) rsx_log.notice("vanillad1 inst: passes=%u elements=%u", draw_call.pass_count(), upload_info.vertex_draw_count); } // vanillad1: flatten repeat draws (P8)
			vkCmdDraw(*m_current_command_buffer, upload_info.vertex_draw_count, draw_call.pass_count(), 0, first_instance);
		}
		else if (draw_call.is_single_draw())
		{
			vkCmdDraw(*m_current_command_buffer, upload_info.vertex_draw_count, 1, 0, first_instance);
		}
		else if (m_device->get_multidraw_support())
		{
			const auto subranges = draw_call.get_subranges();
			auto ptr = utils::bless<const VkMultiDrawInfoEXT>(& subranges.front().first);
			_vkCmdDrawMultiEXT(*m_current_command_buffer, ::size32(subranges), ptr, 1, first_instance, sizeof(rsx::draw_range_t));
		}
		else
		{
			u32 vertex_offset = 0;
			const auto subranges = draw_call.get_subranges();
			for (const auto &range : subranges)
			{
				vkCmdDraw(*m_current_command_buffer, range.count, 1, vertex_offset, first_instance);
				vertex_offset += range.count;
			}
		}
	}
	else
	{
		const VkIndexType index_type = std::get<1>(*upload_info.index_info);
		const VkDeviceSize offset = std::get<0>(*upload_info.index_info);

		// vanillad1: X527.15 SP23=3: an unchanged index list reused from the slot buffer
		vkCmdBindIndexBuffer(*m_current_command_buffer, m_vd1_ix_buffer ? m_vd1_ix_buffer : m_index_buffer_ring_info.heap->value, offset, index_type);

		if (draw_call.is_trivial_instanced_draw)
		{
			m_frame_stats.vd1_inst++;
			if (rsx::FIFO::vd1_flatten_log()) { static u32 s_n = 0; if (s_n++ < 300) rsx_log.notice("vanillad1 inst: passes=%u elements=%u", draw_call.pass_count(), upload_info.vertex_draw_count); } // vanillad1: flatten repeat draws (P8)
			vkCmdDrawIndexed(*m_current_command_buffer, upload_info.vertex_draw_count, draw_call.pass_count(), 0, 0, first_instance);
		}
		else if (regs.current_draw_clause.is_single_draw())
		{
			vkCmdDrawIndexed(*m_current_command_buffer, upload_info.vertex_draw_count, 1, 0, 0, first_instance);
		}
		else if (m_device->get_multidraw_support())
		{
			const auto subranges = draw_call.get_subranges();
			const auto subranges_count = ::size32(subranges);
			const auto allocation_size = subranges_count * sizeof(VkMultiDrawIndexedInfoEXT);

			m_multidraw_parameters_buffer.resize(allocation_size);
			auto base_ptr = utils::bless<VkMultiDrawIndexedInfoEXT>(m_multidraw_parameters_buffer.data());

			u32 vertex_offset = 0;
			auto _ptr = base_ptr;

			for (const auto& range : subranges)
			{
				const auto count = get_index_count(draw_call.primitive, range.count);
				_ptr->firstIndex = vertex_offset;
				_ptr->indexCount = count;
				_ptr->vertexOffset = 0;

				_ptr++;
				vertex_offset += count;
			}
			_vkCmdDrawMultiIndexedEXT(*m_current_command_buffer, subranges_count, base_ptr, 1, first_instance, sizeof(VkMultiDrawIndexedInfoEXT), nullptr);
		}
		else
		{
			u32 vertex_offset = 0;
			const auto subranges = draw_call.get_subranges();
			for (const auto &range : subranges)
			{
				const auto count = get_index_count(draw_call.primitive, range.count);
				vkCmdDrawIndexed(*m_current_command_buffer, count, 1, vertex_offset, 0, first_instance);
				vertex_offset += count;
			}
		}
	}

	m_frame_stats.draw_exec_time += m_profiler.duration();
}

void VKGSRender::begin()
{
	// Save shader state now before prefetch and loading happens
	m_interpreter_state = (m_graphics_state.load() & rsx::pipeline_state::invalidate_pipeline_bits);

	rsx::thread::begin();

	if (skip_current_frame ||
		swapchain_unavailable ||
		cond_render_ctrl.disable_rendering())
	{
		return;
	}

	// vanillad1: X527 SUBN=<n> (live): once the open primary command buffer holds n draws, submit it before this draw records
	// anything (the same flush a fault or a label makes between draws), so the GPU starts on a long pass while this thread is
	// still recording it. At 200 % the RSX thread waited ~3.5-4 ms a frame for the G-buffer at sdsm's start word (SDPRE) and
	// in the fault service: the pass reached the GPU only when its readback was asked for. 0 = stock.
	if (const u32 subn = vd1::live(vd1::lf::SUBN); subn && m_vd1_draws_in_cb >= subn) [[unlikely]]
	{
		m_vd1_flush_why = 'S'; // vanillad1: X527 SUBN
		flush_command_queue();
	}

	// vanillad1: X548.3 build W, SP69=<K> (live; the lead, 2026-12-07): the label-aware submit. At sdsm's label the RSX thread
	// runs SDPRE's flush of the depth copy and spins until the card has done every draw still in the open command buffer (up to
	// SUBN's 512): 1.6 ms a frame in the fight's view (re/notes/X548.3/STATE.md, the SUBN ladder). Here, K draws before the
	// label's draw count of the last frame, ONE submit by SUBN's path, once a frame, if 32 or more draws are pending: the card
	// starts on the depth pass earlier without SUBN's cost on every batch. A label earlier than predicted loses nothing (its
	// own flush is as today). 0 = off.
	if (const u32 vd1_k = vd1::live(vd1::lf::SP69); vd1_k && !m_vd1_lbl_early_done && m_vd1_lbl_draws > vd1_k &&
		m_vd1_frame_draws + vd1_k >= m_vd1_lbl_draws) [[unlikely]]
	{
		m_vd1_lbl_early_done = true;
		if (m_vd1_draws_in_cb >= 32)
		{
			m_vd1_flush_why = 'L';
			flush_command_queue();
		}
		else
		{
			m_vd1_lbl_small++;
		}
	}

	init_buffers(rsx::framebuffer_creation_context::context_draw);

	if (m_graphics_state & rsx::pipeline_state::invalidate_pipeline_bits)
	{
		// Shaders need to be reloaded.
		m_prev_program = m_program;
		m_program = nullptr;
	}
}

void VKGSRender::end()
{
	auto& regs = rsx::back_regs(); // vanillad1: X548.3 S1 G1: the back half's register file
	if (skip_current_frame || !m_graphics_state.test(rsx::rtt_config_valid) || swapchain_unavailable || cond_render_ctrl.disable_rendering())
	{
		execute_nop_draw();
		rsx::thread::end();
		return;
	}

	// vanillad1: X527.17g DRAWCLASS (live SP34=1): this draw's class and end()'s cycles, noted when end() returns
	vd1_drawclass_guard vd1_dc;
	if (vd1::live(vd1::lf::SP34) == 1) [[unlikely]]
	{
		const u32 bits = static_cast<u32>(m_graphics_state.load());
		bool tex = false;
		for (u32 mask = current_fp_metadata.referenced_textures_mask, i = 0; mask; mask >>= 1, ++i)
		{
			tex = tex || ((mask & 1) && m_textures_dirty[i]);
		}
		bool vtex = false;
		for (u32 mask = current_vp_metadata.referenced_textures_mask, i = 0; mask && i < 4; mask >>= 1, ++i)
		{
			vtex = vtex || ((mask & 1) && m_vertex_textures_dirty[i]);
		}
		const bool reason[dc_reasons] =
		{
			!!(bits & rsx::pipeline_state::fragment_program_ucode_dirty), !!(bits & rsx::pipeline_state::vertex_program_ucode_dirty),
			!!(bits & rsx::pipeline_state::fragment_program_state_dirty), !!(bits & rsx::pipeline_state::vertex_program_state_dirty),
			!!(bits & rsx::pipeline_state::xform_instancing_state_dirty), !!(bits & rsx::pipeline_state::pipeline_config_dirty),
			!!(bits & rsx::pipeline_state::fragment_texture_state_dirty),
			// X527.17k: build 12 read vertex_texture_state_dirty on every draw: no backend code clears that bit (only composite
			// masks set it). Now: a vertex texture unit the vertex program samples is marked dirty (m_vertex_textures_dirty,
			// which load_texture_env clears); a program that samples none never counts (a changed program counts as vp ucode)
			vtex,
			m_samplers_dirty.load() || m_vd1_blit_dirty, tex // vanillad1: X536 build 2 texture (SP61): a held blit mark counts as stock's
		};
		vd1_dc.on = true;
		vd1_dc.clean = true;
		for (u32 r = 0; r < dc_reasons; ++r)
		{
			s_vd1_dc.why[r] += reason[r];
			vd1_dc.clean = vd1_dc.clean && !reason[r];
		}
		vd1_dc.t0 = utils::get_tsc();
	}

	// vanillad1: X527.14p PHASE (live SP47=1, vd1_phase above): the draw's rows and its phase stamps; the guard adds them up
	// when end() returns (a draw that leaves before its geometry counts as "left early")
	struct vd1_ph_guard_t
	{
		VKGSRender* self = nullptr;
		u32 rows = 0;  // bit per vd1_phase row
		u64 st[9] = {};  // stamps: start, then the end of each of the first seven phases (0 = not reached)
		~vd1_ph_guard_t()
		{
			if (!self) return;
			namespace p = vd1_phase;
			self->m_vd1_ph_on = false;
			self->m_prog_buffer->m_vd1_ph_on = false;
			const u64 t_end = utils::get_tsc();
			if (!st[7])
			{
				p::s_stats.early++;
			}
			else
			{
				const u64 inner[p::inner_count] = { self->m_vd1_ph_inner[0], self->m_vd1_ph_inner[1], self->m_vd1_ph_inner[2], self->m_vd1_ph_inner[3],
					self->m_vd1_ph_inner[4], self->m_vd1_ph_inner[5], self->m_prog_buffer->m_vd1_ph_search };
				for (u32 r = 0; r < p::row_count; r++)
				{
					if (!(rows & (1u << r))) continue;
					auto& row = p::s_stats.rows[r];
					row.draws++;
					for (u32 k = 0; k < 7; k++) row.top[k] += st[k + 1] - st[k];
					row.top[p::rest] += t_end - st[7];
					for (u32 k = 0; k < p::inner_count; k++) row.inner[k] += inner[k];
				}
			}
			self->m_prog_buffer->m_vd1_ph_search = 0;
			p::tick();
		}
	} vd1_ph;
	if (vd1::live(vd1::lf::SP47) == 1) [[unlikely]]
	{
		const u32 bits = static_cast<u32>(m_graphics_state.load());
		bool tex = false;
		for (u32 mask = current_fp_metadata.referenced_textures_mask, i = 0; mask; mask >>= 1, ++i)
		{
			tex = tex || ((mask & 1) && m_textures_dirty[i]);
		}
		const bool fp_u = !!(bits & rsx::pipeline_state::fragment_program_ucode_dirty);
		const bool fp_s = !!(bits & rsx::pipeline_state::fragment_program_state_dirty);
		const bool cfg = !!(bits & rsx::pipeline_state::pipeline_config_dirty);
		const bool clean = !(bits & (rsx::pipeline_state::invalidate_pipeline_bits | rsx::pipeline_state::pipeline_config_dirty |
			rsx::pipeline_state::fragment_texture_state_dirty)) && !m_samplers_dirty.load() && !m_vd1_blit_dirty && !tex; // vanillad1: X536 build 2 texture (SP61)
		namespace p = vd1_phase;
		vd1_ph.rows = (clean ? 1u << p::row_clean : 1u << p::row_other) | (fp_u ? 1u << p::row_fp_ucode : 0u) |
			(fp_s ? 1u << p::row_fp_state : 0u) | (tex ? 1u << p::row_texture : 0u) | (cfg ? 1u << p::row_config : 0u);
		vd1_ph.self = this;
		m_vd1_ph_on = true;
		for (auto& v : m_vd1_ph_inner) v = 0;
		m_prog_buffer->m_vd1_ph_search = 0;
		vd1_ph.st[0] = utils::get_tsc();
	}

	m_profiler.start();

	// Check for frame resource status here because it is possible for an async flip to happen between begin/end
	if (m_current_frame->flags & frame_context_state::dirty) [[unlikely]]
	{
		check_present_status();

		if (m_current_frame->swap_command_buffer) [[unlikely]]
		{
			// Borrow time by using the auxilliary context
			m_aux_frame_context.grab_resources(*m_current_frame);
			m_current_frame = &m_aux_frame_context;
		}

		ensure(!m_current_frame->swap_command_buffer);

		m_current_frame->flags &= ~frame_context_state::dirty;
	}

	// vanillad1: X527.21 OFFSCREEN (live SP48; ../vd1_offscreen.h, VKVertexBuffers.cpp vd1_off_draw): is this draw provably
	// wholly outside its view? The prover's verdict for the draw's vertex program, then its position box through that
	// program with the draw's constants (two lines every 10 s). The renderer's own reasons not to skip a draw are found
	// here and counted there. 1 = such a draw is not drawn (below); 2 = counted only; 0 = stock: this one flag load.
	if (const u32 vd1_off = vd1::live(vd1::lf::SP48)) [[unlikely]]
	{
		const auto vd1_ds = std::get<1>(m_rtts.m_bound_depth_stencil);
		bool vd1_depth_only = vd1_ds != nullptr; // no colour target: a shadow or depth pre-pass (the line's split)
		bool vd1_inherits = vd1_ds && !vd1_ds->old_contents.empty();
		for (auto& rtt : m_rtts.m_bound_render_targets)
		{
			if (auto surface = std::get<1>(rtt))
			{
				vd1_depth_only = false;
				vd1_inherits = vd1_inherits || !surface->old_contents.empty();
			}
		}

		const auto& r = regs;
		u32 vd1_gate = rsx::vd1_off::g_none;
		if (capture_current_frame)
		{
			vd1_gate = rsx::vd1_off::g_capture;
		}
		else if (m_active_query_info ||
			(m_current_command_buffer->flags & (vk::command_buffer::cb_load_occluson_task | vk::command_buffer::cb_has_open_query)))
		{
			vd1_gate = rsx::vd1_off::g_query;
		}
		else if (vd1::live(vd1::lf::SP2) || vd1::live(vd1::lf::SP3))
		{
			vd1_gate = rsx::vd1_off::g_probe;
		}
		else if (m_graphics_state.test(rsx::zeta_address_cyclic_barrier))
		{
			vd1_gate = rsx::vd1_off::g_barrier;
		}
		else if (vd1_inherits)
		{
			vd1_gate = rsx::vd1_off::g_inherit;
		}
		else if (r.clip_planes_mask())
		{
			vd1_gate = rsx::vd1_off::g_clip_planes;
		}
		else if (r.current_draw_clause.classify_mode() != rsx::primitive_class::polygon ||
			r.polygon_mode_front() != rsx::polygon_mode::fill || r.polygon_mode_back() != rsx::polygon_mode::fill)
		{
			vd1_gate = rsx::vd1_off::g_polygon;
		}

		if (vd1_off_draw(vd1_off, vd1_gate, vd1_depth_only, m_texture_cache, *m_device, m_texbuffer_view_size) && vd1_off == 1)
		{
			// The skip. No fragment of this draw exists on the host, so nothing it would record is recorded: no texture or
			// program work, no environment, no bind, no geometry. Every dirty bit stays set: the next draw that is drawn loads
			// what this one would have, from the same registers. What a drawn draw leaves behind besides pixels is kept:
			//   - begin() dropped m_program when a pipeline bit was dirty; nothing reloads it here, so it is put back (the bits
			//     are still set: the next begin() drops it again, with m_prev_program as stock would have it);
			//   - the bound surfaces' write barriers (nothing to inherit and no cyclic barrier: the gates above) and their
			//     write marking, in stock's order around the subdraw bookkeeping of a draw that draws nothing
			//     (execute_nop_draw, as stock's own "program not ready" path).
			if (!m_program && (m_graphics_state & rsx::pipeline_state::invalidate_pipeline_bits))
			{
				m_program = m_prev_program;
			}

			if (vd1_ds)
			{
				vd1_ds->write_barrier(*m_current_command_buffer);
			}

			for (auto& rtt : m_rtts.m_bound_render_targets)
			{
				if (auto surface = std::get<1>(rtt))
				{
					surface->write_barrier(*m_current_command_buffer);
				}
			}

			execute_nop_draw();
			m_rtts.on_write(m_framebuffer_layout.color_write_enabled, m_framebuffer_layout.zeta_write_enabled);
			rsx::thread::end();
			return;
		}
	}

	// vanillad1: X535 LADDER (live SP57=N, 1-6; re/notes/X535/design.md, a test build's switch that breaks the picture on
	// purpose): every draw runs end()'s steps up to rung N, then is dropped, so the RSX thread's own counters read the real
	// cost of the steps past the rung. 1 = here, 2 = after the analysis, 3 = after the texture env, 4 = after the program,
	// 5 = after the program env, 6 = after the barriers and the texture binds (before the geometry). Every draw, not only the
	// expensive ones: a draw dropped half way leaves units marked loaded with no descriptor written, and only a draw that
	// passes the rung would bind them; with every draw stopped at the same rung none does. A dropped draw leaves what
	// OFFSCREEN's skip (SP48, above) leaves. A change of rung (on, off, another rung) marks everything dirty once, so the
	// draw after it is a full stock draw.
	// vanillad1: X536 the finer rungs (re/notes/X536/design.md; builder2.md): 31 / 32 inside the texture step (before / after
	// the search), 41-43 inside the program step (load_program, VKGSRender.cpp: it sets m_vd1_rung_stop), 61-64 inside the
	// geometry step (after the layout, the upload, the vertex env and view binds, the pipeline and descriptor commit). 6-30
	// stay rung 6; any other value (33-40, 44-60, 65 and up) is no rung: the draw is drawn.
	const u32 vd1_rung = vd1::live(vd1::lf::SP57);
	{
		static u32 s_vd1_last_rung = 0; // RSX thread only
		if (vd1_rung != s_vd1_last_rung) [[unlikely]]
		{
			s_vd1_last_rung = vd1_rung;
			vd1_sdm(vd1_sdm_rung); // vanillad1: X536 build 2 texture (SP61): the mark's source, counted
			m_samplers_dirty.store(true);
			m_graphics_state |= rsx::pipeline_state::invalidate_pipeline_bits | rsx::pipeline_state::pipeline_config_dirty |
				rsx::pipeline_state::fragment_texture_state_dirty | rsx::pipeline_state::vertex_texture_state_dirty;
			m_textures_dirty.fill(true);
			m_vertex_textures_dirty.fill(true);
			if (m_program)
			{
				// as begin() does when a pipeline bit is dirty
				m_prev_program = m_program;
				m_program = nullptr;
			}
		}
	}

	// vanillad1: X536: dropped[] by slot: 1-6 the X535 rungs (their slots unchanged), 7-15 the rungs below, 0 any other value
	// (a stop load_program made while end() had read another value of the live flag)
	static constexpr u32 vd1_rung_slots[] = { 1, 2, 3, 4, 5, 6, 31, 32, 41, 42, 43, 61, 62, 63, 64 };
	struct vd1_ladder_stats_t
	{
		u64 dropped[16] = {}; // vanillad1: X536 (was 7)
		u64 last_us = 0;
	};
	static vd1_ladder_stats_t s_vd1_ladder; // RSX thread only

	// The drop at rung N. barriers_done: the rung is past stock's write barriers, its texture binds and the release of the
	// temporaries (rung 6); before it, they are done here as stock does them, so a draw that draws nothing leaves the same.
	// vanillad1: X536 clause_walked: rungs 61-64, whose passes end()'s own loop has walked (each pass's pipeline
	// dependencies applied, the clause's index back at 0): execute_nop_draw, which walks it again from the start, is not run.
	const auto vd1_ladder_drop = [&](u32 rung, bool barriers_done, bool clause_walked = false)
	{
		if (!m_program && (m_graphics_state & rsx::pipeline_state::invalidate_pipeline_bits))
		{
			m_program = m_prev_program;
		}

		if (!barriers_done)
		{
			if (auto ds = std::get<1>(m_rtts.m_bound_depth_stencil))
			{
				ds->write_barrier(*m_current_command_buffer);

				if (m_graphics_state.test(rsx::zeta_address_cyclic_barrier) &&
					ds->current_layout != VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL)
				{
					ds->change_layout(*m_current_command_buffer, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL);
					ds->reset_surface_counters();
					invalidate_render_pass();
				}
			}

			for (auto& rtt : m_rtts.m_bound_render_targets)
			{
				if (auto surface = std::get<1>(rtt))
				{
					surface->write_barrier(*m_current_command_buffer);
				}
			}

			m_graphics_state.clear(rsx::zeta_address_cyclic_barrier);
			m_texture_cache.release_uncached_temporary_subresources();
		}

		if (!clause_walked) // vanillad1: X536
		{
			execute_nop_draw();
		}
		m_rtts.on_write(m_framebuffer_layout.color_write_enabled, m_framebuffer_layout.zeta_write_enabled);

		auto& s = s_vd1_ladder;
		u32 slot = 0; // vanillad1: X536: the rung's slot (0 = no rung)
		for (u32 k = 0; k < std::size(vd1_rung_slots); k++)
		{
			if (vd1_rung_slots[k] == rung)
			{
				slot = k + 1;
				break;
			}
		}
		s.dropped[slot]++;
		if (const u64 now = get_system_time(); now - s.last_us >= 10'000'000)
		{
			if (s.last_us)
			{
				// vanillad1: X536: the X535 line's start kept as it was (re/notes/X535/ladder_parse.py), the new rungs after it
				rsx_log.notice("vanillad1: LADDER 10s: SP57=%u draws dropped at rung 1 %llu, 2 %llu, 3 %llu, 4 %llu, 5 %llu, 6 %llu, "
					"31 %llu, 32 %llu, 41 %llu, 42 %llu, 43 %llu, 61 %llu, 62 %llu, 63 %llu, 64 %llu, other %llu",
					vd1_rung, s.dropped[1], s.dropped[2], s.dropped[3], s.dropped[4], s.dropped[5], s.dropped[6],
					s.dropped[7], s.dropped[8], s.dropped[9], s.dropped[10], s.dropped[11], s.dropped[12], s.dropped[13],
					s.dropped[14], s.dropped[15], s.dropped[0]);
			}
			s = {};
			s.last_us = now;
		}

		rsx::thread::end();
	};

	if (vd1_rung == 1) [[unlikely]]
	{
		vd1_ladder_drop(1, false);
		return;
	}

	// vanillad1: X527.17f PSTAGE (live SP20=1): the per-draw program stage's ceiling for a memo. Counted per draw: which
	// dirty bits made the stage run (analyse_current_rsx_pipeline's prefetches, load_program's lookup), its cycles, and
	// whether its result (the pipeline and both programs) came out the same as the last draw's: a stage that ran and
	// changed nothing is what any memo of the stage could save, at most. Counting only.
	const bool vd1_ps = vd1::live(vd1::lf::SP33) == 1;
	const u32 vd1_ps_bits = vd1_ps ? static_cast<u32>(m_graphics_state.load()) : 0u;
	const auto* vd1_ps_prog = m_program;
	const auto* vd1_ps_vp = m_vertex_prog;
	const auto* vd1_ps_fp = m_fragment_prog;
	const u64 vd1_ps_t0 = vd1_ps ? utils::get_tsc() : 0;

	analyse_current_rsx_pipeline();
	if (vd1_ph.self) vd1_ph.st[1] = utils::get_tsc(); // vanillad1: X527.14p PHASE

	if (vd1_rung == 2) [[unlikely]] // vanillad1: X535 LADDER
	{
		vd1_ladder_drop(2, false);
		return;
	}

	const u64 vd1_ps_t1 = vd1_ps ? utils::get_tsc() : 0;

	m_frame_stats.setup_time += m_profiler.duration();

	// vanillad1: X536 LADDER rungs 31 / 32: load_texture_env stops every unit at the rung (this one call only: the OOM retry
	// below runs it as stock)
	const bool vd1_tex_stop = vd1_rung == 31 || vd1_rung == 32;
	vd1_rung_in::s_tex = vd1_tex_stop ? vd1_rung : 0;
	load_texture_env();
	vd1_rung_in::s_tex = 0;
	if (vd1_ph.self) vd1_ph.st[2] = utils::get_tsc(); // vanillad1: X527.14p PHASE
	m_frame_stats.textures_upload_time += m_profiler.duration();

	if (vd1_rung == 3 || vd1_tex_stop) [[unlikely]] // vanillad1: X535 LADDER; X536: 31 and 32 drop here, as rung 3 does
	{
		vd1_ladder_drop(vd1_rung, false);
		return;
	}

	const u64 vd1_ps_t2 = vd1_ps ? utils::get_tsc() : 0;
	const bool vd1_ps_ok = load_program();
	if (vd1_ph.self) vd1_ph.st[3] = utils::get_tsc(); // vanillad1: X527.14p PHASE
	if (vd1_ps) [[unlikely]]
	{
		vd1_pstage_note(vd1_ps_bits, (vd1_ps_t1 - vd1_ps_t0) + (utils::get_tsc() - vd1_ps_t2),
			vd1_ps_ok && m_program == vd1_ps_prog && m_vertex_prog == vd1_ps_vp && m_fragment_prog == vd1_ps_fp);
	}

	if (!vd1_ps_ok)
	{
		// Program is not ready, skip drawing this
		std::this_thread::yield();
		execute_nop_draw();
		// m_rtts.on_write(); - breaks games for obvious reasons
		rsx::thread::end();
		return;
	}

	// vanillad1: X536 LADDER rungs 41-43 (the contract in re/notes/X536/design.md): load_program stopped at its rung's point,
	// set the flag and returned true; m_program is left untouched or null with m_prev_program valid, and the drop puts it
	// back as for rungs 1-4. The flag is tested whatever end() read for SP57: a stop is always dropped.
	if (m_vd1_rung_stop) [[unlikely]]
	{
		m_vd1_rung_stop = false;
		vd1_ladder_drop(vd1_rung, false);
		return;
	}

	if (vd1_rung == 4) [[unlikely]] // vanillad1: X535 LADDER
	{
		vd1_ladder_drop(4, false);
		return;
	}

	// Load program execution environment
	load_program_env();
	if (vd1_ph.self) vd1_ph.st[4] = utils::get_tsc(); // vanillad1: X527.14p PHASE
	m_frame_stats.setup_time += m_profiler.duration();

	if (vd1_rung == 5) [[unlikely]] // vanillad1: X535 LADDER
	{
		vd1_ladder_drop(5, false);
		return;
	}

	// vanillad1: X527.14b HOVER (live SP2): could this draw's state overwrite the whole surface? (no blend, alpha test, KIL,
	// depth or stencil test; every colour channel written; scissor and viewport covering the clip). The geometry is not known
	// here: a "full" draw is a candidate for a dead hand-over, not a proof.
	if (vd1::live(vd1::lf::SP2) || vd1::live(vd1::lf::SP3)) [[unlikely]]
	{
		const auto& r = regs;
		const bool vd1_full = m_draw_fbo && !r.blend_enabled() && !r.alpha_test_enabled() && !(r.shader_control() & 0x80u) && /* RSX_SHADER_CONTROL_USES_KIL */
			!r.depth_test_enabled() && !r.stencil_test_enabled() &&
			r.color_mask_r(0) && r.color_mask_g(0) && r.color_mask_b(0) && r.color_mask_a(0) &&
			m_scissor.offset.x == 0 && m_scissor.offset.y == 0 &&
			m_scissor.extent.width >= m_draw_fbo->width() && m_scissor.extent.height >= m_draw_fbo->height() &&
			r.viewport_origin_x() == 0 && r.viewport_origin_y() == 0 &&
			r.viewport_width() >= r.surface_clip_width() && r.viewport_height() >= r.surface_clip_height();

		if (vd1::live(vd1::lf::SP2))
		{
			vk::vd1_hover::g_draw_state.store(vd1_full ? 2u : 1u);
		}

		// vanillad1: X527.14c SP3 (live, a probe that only counts): the draws that are the first use of an inherited surface with
		// full-surface state, by vertex program, vertex count, primitive and target size, the 12 commonest every 10 s (the step
		// before an exact carry-over skip: which full-screen passes these are, and whether a handful of programs cover them)
		if (vd1_full && vd1::live(vd1::lf::SP3))
		{
			bool vd1_inherits = false;
			for (auto& rtt : m_rtts.m_bound_render_targets)
			{
				if (auto surface = std::get<1>(rtt); surface && !surface->old_contents.empty())
				{
					vd1_inherits = true;
					break;
				}
			}

			struct vd1_sp3_key
			{
				u64 vp; u32 count; u32 prim; u32 w; u32 h;
				bool operator==(const vd1_sp3_key&) const = default;
			};
			struct vd1_sp3_hash
			{
				usz operator()(const vd1_sp3_key& k) const { return static_cast<usz>(k.vp ^ (u64{k.count} << 32) ^ (u64{k.prim} << 56) ^ (u64{k.w} << 16) ^ k.h); }
			};
			static std::unordered_map<vd1_sp3_key, u32, vd1_sp3_hash> s_sp3; // RSX thread only
			static u64 s_sp3_last_us = 0;
			static u32 s_sp3_total = 0;

			if (vd1_inherits)
			{
				// X527.14f: get_elements_count() reads get_range(), which ensures a current pass, and none has begun here (the RSX
				// thread's fatal "Verification failed (object: 0x0)" on build 5b6caf4e); get_subranges() and pass_count() ensure
				// too. No draw-clause count is read before emit_geometry: the slot carries the draw command instead (1 array,
				// 2 inlined array, 3 indexed) in the "verts" field's place.
				const u32 vd1_verts = static_cast<u32>(r.current_draw_clause.command);

				const vd1_sp3_key k{ static_cast<u64>(program_hash_util::vertex_program_utils::get_vertex_program_ucode_hash(current_vertex_program)),
					vd1_verts, static_cast<u32>(r.current_draw_clause.primitive), m_draw_fbo->width(), m_draw_fbo->height() };
				s_sp3[k]++;
				s_sp3_total++;
			}

			if (const u64 now = get_system_time(); now - s_sp3_last_us >= 10'000'000)
			{
				s_sp3_last_us = now;
				std::vector<std::pair<vd1_sp3_key, u32>> rows(s_sp3.begin(), s_sp3.end());
				std::sort(rows.begin(), rows.end(), [](const auto& a, const auto& b) { return a.second > b.second; });
				std::string top;
				for (usz i = 0; i < rows.size() && i < 12; i++)
				{
					const auto& [key, n] = rows[i];
					fmt::append(top, " | vp %016llx n=%u cmd %u prim %u %ux%u", key.vp, n, key.count, key.prim, key.w, key.h);
				}
				rsx_log.notice("vanillad1: SP3 10s: full-surface-state draws first using an inherited surface %u (%u kinds):%s", s_sp3_total, ::size32(rows), top);
				s_sp3.clear();
				s_sp3_total = 0;
			}
		}
	}

	// Apply write memory barriers
	if (auto ds = std::get<1>(m_rtts.m_bound_depth_stencil))
	{
		ds->write_barrier(*m_current_command_buffer);

		if (m_graphics_state.test(rsx::zeta_address_cyclic_barrier) &&
			ds->current_layout != VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL)
		{
			// We actually need to end the subpass as a minimum. Without this, early-Z optimiazations in following draws will clobber reads from previous draws and cause flickering.
			// Since we're ending the subpass, might as well restore DCC/HiZ for extra performance
			ds->change_layout(*m_current_command_buffer, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL);
			ds->reset_surface_counters();

			// Regenerate render pass key
			invalidate_render_pass();
		}
	}

	for (auto &rtt : m_rtts.m_bound_render_targets)
	{
		if (auto surface = std::get<1>(rtt))
		{
			surface->write_barrier(*m_current_command_buffer);
		}
	}

	vk::vd1_hover::g_draw_state.store(0); // vanillad1: X527.14b HOVER

	m_graphics_state.clear(rsx::zeta_address_cyclic_barrier);
	if (vd1_ph.self) vd1_ph.st[5] = utils::get_tsc(); // vanillad1: X527.14p PHASE

	m_frame_stats.setup_time += m_profiler.duration();

	// Now bind the shader resources. It is important that this takes place after the barriers so that we don't end up with stale descriptors
	for (int retry = 0; retry < 3; ++retry)
	{
		if (retry > 0 && m_samplers_dirty) [[ unlikely ]]
		{
			// Reload texture env if referenced objects were invalidated during OOM handling.
			load_texture_env();

			// Do not trust fragment/vertex texture state after a texture state reset.
			// NOTE: We don't want to change the program - it's too late for that now. We just need to harmonize the state.
			m_graphics_state |= rsx::vertex_program_state_dirty | rsx::fragment_program_state_dirty;
			get_current_fragment_program(fs_sampler_state);
			get_current_vertex_program(vs_sampler_state);
			m_graphics_state.clear(rsx::pipeline_state::invalidate_pipeline_bits);
		}

		const bool out_of_memory = m_shader_interpreter.is_interpreter(m_program)
			? bind_interpreter_texture_env()
			: bind_texture_env();

		if (!out_of_memory)
		{
			break;
		}

		// Handle OOM
		if (!on_vram_exhausted(rsx::problem_severity::fatal))
		{
			// It is not possible to free memory. Just use placeholder textures. Can cause graphics glitches but shouldn't crash otherwise
			break;
		}
	}

	m_texture_cache.release_uncached_temporary_subresources();
	if (vd1_ph.self) vd1_ph.st[6] = utils::get_tsc(); // vanillad1: X527.14p PHASE
	m_frame_stats.textures_upload_time += m_profiler.duration();

	if (vd1_rung >= 6 && vd1_rung <= 30) [[unlikely]] // vanillad1: X535 LADDER (6-30: the last rung; X536: was 6 and above)
	{
		vd1_ladder_drop(6, true);
		return;
	}

	u32 sub_index = 0;               // RSX subdraw ID
	m_current_draw.subdraw_id = 0;   // Host subdraw ID. Invalid RSX subdraws do not increment this value

	if (m_graphics_state & rsx::pipeline_state::invalidate_vk_dynamic_state)
	{
		m_current_command_buffer->flags |= vk::command_buffer::cb_reload_dynamic_state;
	}

	// vanillad1: X536 LADDER rungs 61-64: every pass of the clause stops at the rung inside emit_geometry (the loop itself is
	// stock's, so each pass's pipeline dependencies are applied once, in order)
	vd1_rung_in::s_geo = (vd1_rung >= 61 && vd1_rung <= 64) ? vd1_rung : 0;

	auto& draw_call = regs.current_draw_clause;
	draw_call.begin();
	do
	{
		emit_geometry(sub_index++);

		if (draw_call.is_trivial_instanced_draw)
		{
			// We already completed. End the draw.
			draw_call.end();
		}
	}
	while (draw_call.next());
	if (vd1_ph.self) vd1_ph.st[7] = utils::get_tsc(); // vanillad1: X527.14p PHASE

	if (m_current_command_buffer->flags & vk::command_buffer::cb_has_conditional_render)
	{
		_vkCmdEndConditionalRenderingEXT(*m_current_command_buffer);
		m_current_command_buffer->flags &= ~(vk::command_buffer::cb_has_conditional_render);
	}

	// vanillad1: X536 LADDER rungs 61-64: the drop, past the barriers and texture binds (barriers_done) with the clause walked
	// by the loop above (no execute_nop_draw). Not counted in m_vd1_draws_in_cb: no draw was recorded (as at every rung).
	if (vd1_rung_in::s_geo) [[unlikely]]
	{
		vd1_rung_in::s_geo = 0;
		vd1_ladder_drop(vd1_rung, true, true);
		return;
	}

	m_rtts.on_write(m_framebuffer_layout.color_write_enabled, m_framebuffer_layout.zeta_write_enabled);

	m_vd1_draws_in_cb++; // vanillad1: X527 SUBN (counted always: the 10-s line shows draws per submit with SUBN off too)
	m_vd1_frame_draws++; // vanillad1: X548.3 build W SP69: draws since the flip

	rsx::thread::end();
}
