#include "Emu/Cell/SPUThread.h" // vanillad1: label safety (X421): the stall dump samples the SPU threads; first, before the Vulkan headers bring in X11, whose CWX macro breaks SPUOpcodes.h on Linux
#include "Emu/RSX/VK/vkutils/descriptors.h"
#include "Emu/vd1_live.h"
#include "stdafx.h"
#include "Emu/RSX/vd1_halves.h" // vanillad1: X548.3 S1: rsx::back_ctx()
#include "Emu/RSX/vd1_split.h" // vanillad1: X548.3 T2: A's fault to B (vd1_s2::a_fault)
#include "../Overlays/overlay_compile_notification.h"
#include "../Overlays/Shaders/shader_loading_dialog_native.h"

#include "VKAsyncScheduler.h"
#include "VKCommandStream.h"
#include "VKCommonPipelineLayout.h"
#include "VKCompute.h"
#include "VKGSRender.h"
#include "VKHelpers.h"
#include "VKRenderPass.h"
#include "VKResourceManager.h"
#include "vd1_shadow_scaled.h" // vanillad1: X515.2
#include "vd1_vxenv.h" // vanillad1: X536 build 2 geometry (SP63)
#include "Emu/RSX/vd1_rsxwait.h" // vanillad1: X548.1 instruments: FRAME / RSXWAIT (the card's call sites)

#include "vkutils/buffer_object.h"
#include "vkutils/scratch.h"
#include "vkutils/barriers.h" // vanillad1: X527.18
#include "vkutils/sampler.h" // vanillad1: X527.18 GL1

#include "Emu/RSX/rsx_methods.h"
#include "Emu/RSX/Host/MM.h"
#include "Emu/RSX/Host/RSXDMAWriter.h"
#include "Emu/RSX/NV47/HW/context_accessors.define.h"
#include "Emu/Memory/vm_locking.h"
#include "Emu/RSX/Core/RSXReservationLock.hpp" // vanillad1: GPU lighting (X300.2)
#include "Emu/RSX/NV47/HW/nv0039.h" // vanillad1: G-buffer byte on the GPU (X300.7)
#include "Emu/Cell/timers.hpp" // vanillad1: GPU lighting (X300.2)
#include "Emu/IdManager.h" // vanillad1: label safety (X421)
#include <cmath>
#include <cstring>

#include "../Program/SPIRVCommon.h"

#include "util/asm.hpp"
#include <vulkan/vulkan_core.h>

namespace vk
{
	VkCompareOp get_compare_func(rsx::comparison_function op, bool reverse_direction = false);

	std::pair<VkFormat, VkComponentMapping> get_compatible_surface_format(rsx::surface_color_format color_format)
	{
		const VkComponentMapping o_rgb = { VK_COMPONENT_SWIZZLE_R, VK_COMPONENT_SWIZZLE_G, VK_COMPONENT_SWIZZLE_B, VK_COMPONENT_SWIZZLE_ONE };
		const VkComponentMapping z_rgb = { VK_COMPONENT_SWIZZLE_R, VK_COMPONENT_SWIZZLE_G, VK_COMPONENT_SWIZZLE_B, VK_COMPONENT_SWIZZLE_ZERO };

		switch (color_format)
		{
#if !defined(__APPLE__) || !defined(ARCH_X64)
		case rsx::surface_color_format::r5g6b5:
			return std::make_pair(VK_FORMAT_R5G6B5_UNORM_PACK16, vk::default_component_map);

		case rsx::surface_color_format::x1r5g5b5_o1r5g5b5:
			return std::make_pair(VK_FORMAT_A1R5G5B5_UNORM_PACK16, o_rgb);

		case rsx::surface_color_format::x1r5g5b5_z1r5g5b5:
			return std::make_pair(VK_FORMAT_A1R5G5B5_UNORM_PACK16, z_rgb);
#else
		// assign B8G8R8A8_UNORM to formats that are not supported by Metal on non-Apple GPUs
		case rsx::surface_color_format::r5g6b5:
			return std::make_pair(VK_FORMAT_B8G8R8A8_UNORM, vk::default_component_map);

		case rsx::surface_color_format::x1r5g5b5_o1r5g5b5:
			return std::make_pair(VK_FORMAT_B8G8R8A8_UNORM, o_rgb);

		case rsx::surface_color_format::x1r5g5b5_z1r5g5b5:
			return std::make_pair(VK_FORMAT_B8G8R8A8_UNORM, z_rgb);
#endif
		case rsx::surface_color_format::a8r8g8b8:
			return std::make_pair(VK_FORMAT_B8G8R8A8_UNORM, vk::default_component_map);

		case rsx::surface_color_format::a8b8g8r8:
			return std::make_pair(VK_FORMAT_R8G8B8A8_UNORM, vk::default_component_map);

		case rsx::surface_color_format::x8b8g8r8_o8b8g8r8:
			return std::make_pair(VK_FORMAT_R8G8B8A8_UNORM, o_rgb);

		case rsx::surface_color_format::x8b8g8r8_z8b8g8r8:
			return std::make_pair(VK_FORMAT_R8G8B8A8_UNORM, z_rgb);

		case rsx::surface_color_format::x8r8g8b8_z8r8g8b8:
			return std::make_pair(VK_FORMAT_B8G8R8A8_UNORM, z_rgb);

		case rsx::surface_color_format::x8r8g8b8_o8r8g8b8:
			return std::make_pair(VK_FORMAT_B8G8R8A8_UNORM, o_rgb);

		case rsx::surface_color_format::w16z16y16x16:
			return std::make_pair(VK_FORMAT_R16G16B16A16_SFLOAT, vk::default_component_map);

		case rsx::surface_color_format::w32z32y32x32:
			return std::make_pair(VK_FORMAT_R32G32B32A32_SFLOAT, vk::default_component_map);

		case rsx::surface_color_format::b8:
		{
			const VkComponentMapping no_alpha = { VK_COMPONENT_SWIZZLE_R, VK_COMPONENT_SWIZZLE_R, VK_COMPONENT_SWIZZLE_R, VK_COMPONENT_SWIZZLE_ONE };
			return std::make_pair(VK_FORMAT_R8_UNORM, no_alpha);
		}

		case rsx::surface_color_format::g8b8:
		{
			const VkComponentMapping gb_rg = { VK_COMPONENT_SWIZZLE_R, VK_COMPONENT_SWIZZLE_G, VK_COMPONENT_SWIZZLE_R, VK_COMPONENT_SWIZZLE_G };
			return std::make_pair(VK_FORMAT_R8G8_UNORM, gb_rg);
		}

		case rsx::surface_color_format::x32:
		{
			const VkComponentMapping rrrr = { VK_COMPONENT_SWIZZLE_R, VK_COMPONENT_SWIZZLE_R, VK_COMPONENT_SWIZZLE_R, VK_COMPONENT_SWIZZLE_R };
			return std::make_pair(VK_FORMAT_R32_SFLOAT, rrrr);
		}

		default:
			rsx_log.error("Surface color buffer: Unsupported surface color format (0x%x)", static_cast<u32>(color_format));
			return std::make_pair(VK_FORMAT_B8G8R8A8_UNORM, vk::default_component_map);
		}
	}

	VkLogicOp get_logic_op(rsx::logic_op op)
	{
		switch (op)
		{
		case rsx::logic_op::logic_clear: return VK_LOGIC_OP_CLEAR;
		case rsx::logic_op::logic_and: return VK_LOGIC_OP_AND;
		case rsx::logic_op::logic_and_reverse: return VK_LOGIC_OP_AND_REVERSE;
		case rsx::logic_op::logic_copy: return VK_LOGIC_OP_COPY;
		case rsx::logic_op::logic_and_inverted: return VK_LOGIC_OP_AND_INVERTED;
		case rsx::logic_op::logic_noop: return VK_LOGIC_OP_NO_OP;
		case rsx::logic_op::logic_xor: return VK_LOGIC_OP_XOR;
		case rsx::logic_op::logic_or : return VK_LOGIC_OP_OR;
		case rsx::logic_op::logic_nor: return VK_LOGIC_OP_NOR;
		case rsx::logic_op::logic_equiv: return VK_LOGIC_OP_EQUIVALENT;
		case rsx::logic_op::logic_invert: return VK_LOGIC_OP_INVERT;
		case rsx::logic_op::logic_or_reverse: return VK_LOGIC_OP_OR_REVERSE;
		case rsx::logic_op::logic_copy_inverted: return VK_LOGIC_OP_COPY_INVERTED;
		case rsx::logic_op::logic_or_inverted: return VK_LOGIC_OP_OR_INVERTED;
		case rsx::logic_op::logic_nand: return VK_LOGIC_OP_NAND;
		case rsx::logic_op::logic_set: return VK_LOGIC_OP_SET;
		default:
			fmt::throw_exception("Unknown logic op 0x%x", static_cast<u32>(op));
		}
	}

	VkBlendFactor get_blend_factor(rsx::blend_factor factor)
	{
		switch (factor)
		{
		case rsx::blend_factor::one: return VK_BLEND_FACTOR_ONE;
		case rsx::blend_factor::zero: return VK_BLEND_FACTOR_ZERO;
		case rsx::blend_factor::src_alpha: return VK_BLEND_FACTOR_SRC_ALPHA;
		case rsx::blend_factor::dst_alpha: return VK_BLEND_FACTOR_DST_ALPHA;
		case rsx::blend_factor::src_color: return VK_BLEND_FACTOR_SRC_COLOR;
		case rsx::blend_factor::dst_color: return VK_BLEND_FACTOR_DST_COLOR;
		case rsx::blend_factor::constant_color: return VK_BLEND_FACTOR_CONSTANT_COLOR;
		case rsx::blend_factor::constant_alpha: return VK_BLEND_FACTOR_CONSTANT_ALPHA;
		case rsx::blend_factor::one_minus_src_color: return VK_BLEND_FACTOR_ONE_MINUS_SRC_COLOR;
		case rsx::blend_factor::one_minus_dst_color: return VK_BLEND_FACTOR_ONE_MINUS_DST_COLOR;
		case rsx::blend_factor::one_minus_src_alpha: return VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
		case rsx::blend_factor::one_minus_dst_alpha: return VK_BLEND_FACTOR_ONE_MINUS_DST_ALPHA;
		case rsx::blend_factor::one_minus_constant_alpha: return VK_BLEND_FACTOR_ONE_MINUS_CONSTANT_ALPHA;
		case rsx::blend_factor::one_minus_constant_color: return VK_BLEND_FACTOR_ONE_MINUS_CONSTANT_COLOR;
		case rsx::blend_factor::src_alpha_saturate: return VK_BLEND_FACTOR_SRC_ALPHA_SATURATE;
		default:
			fmt::throw_exception("Unknown blend factor 0x%x", static_cast<u32>(factor));
		}
	}

	VkBlendOp get_blend_op(rsx::blend_equation op)
	{
		switch (op)
		{
		case rsx::blend_equation::add_signed:
			rsx_log.error("blend equation add_signed used. Emulating using FUNC_ADD");
			[[fallthrough]];
		case rsx::blend_equation::add: return VK_BLEND_OP_ADD;
		case rsx::blend_equation::reverse_add_signed:
			rsx_log.error("blend equation reverse_add_signed used. Emulating using FUNC_ADD");
			return VK_BLEND_OP_ADD;
		case rsx::blend_equation::subtract: return VK_BLEND_OP_SUBTRACT;
		case rsx::blend_equation::reverse_subtract_signed:
			rsx_log.error("blend equation reverse_subtract_signed used. Emulating using FUNC_REVERSE_SUBTRACT");
			[[fallthrough]];
		case rsx::blend_equation::reverse_subtract: return VK_BLEND_OP_REVERSE_SUBTRACT;
		case rsx::blend_equation::min: return VK_BLEND_OP_MIN;
		case rsx::blend_equation::max: return VK_BLEND_OP_MAX;
		default:
			fmt::throw_exception("Unknown blend op: 0x%x", static_cast<u32>(op));
		}
	}

	VkStencilOp get_stencil_op(rsx::stencil_op op)
	{
		switch (op)
		{
		case rsx::stencil_op::keep: return VK_STENCIL_OP_KEEP;
		case rsx::stencil_op::zero: return VK_STENCIL_OP_ZERO;
		case rsx::stencil_op::replace: return VK_STENCIL_OP_REPLACE;
		case rsx::stencil_op::incr: return VK_STENCIL_OP_INCREMENT_AND_CLAMP;
		case rsx::stencil_op::decr: return VK_STENCIL_OP_DECREMENT_AND_CLAMP;
		case rsx::stencil_op::invert: return VK_STENCIL_OP_INVERT;
		case rsx::stencil_op::incr_wrap: return VK_STENCIL_OP_INCREMENT_AND_WRAP;
		case rsx::stencil_op::decr_wrap: return VK_STENCIL_OP_DECREMENT_AND_WRAP;
		default:
			fmt::throw_exception("Unknown stencil op: 0x%x", static_cast<u32>(op));
		}
	}

	VkFrontFace get_front_face(rsx::front_face ffv)
	{
		switch (ffv)
		{
		case rsx::front_face::cw: return VK_FRONT_FACE_CLOCKWISE;
		case rsx::front_face::ccw: return VK_FRONT_FACE_COUNTER_CLOCKWISE;
		default:
			fmt::throw_exception("Unknown front face value: 0x%x", static_cast<u32>(ffv));
		}
	}

	VkCullModeFlags get_cull_face(rsx::cull_face cfv)
	{
		switch (cfv)
		{
		case rsx::cull_face::back: return VK_CULL_MODE_BACK_BIT;
		case rsx::cull_face::front: return VK_CULL_MODE_FRONT_BIT;
		case rsx::cull_face::front_and_back: return VK_CULL_MODE_FRONT_AND_BACK;
		default:
			fmt::throw_exception("Unknown cull face value: 0x%x", static_cast<u32>(cfv));
		}
	}

	struct vertex_input_assembly_state
	{
		VkPrimitiveTopology primitive;
		VkBool32 restart_index_enabled;
	};

	vertex_input_assembly_state decode_vertex_input_assembly_state()
	{
		const auto& vd1_r = rsx::vd1_halves::b_file(); // vanillad1: X548.3 T2: B's file in modes 3-4, the global before
		vertex_input_assembly_state state{};
		const auto& current_draw = vd1_r.current_draw_clause;
		const auto [primitive, emulated_primitive] = vk::get_appropriate_topology(current_draw.primitive);

		if (vd1_r.restart_index_enabled() &&
			!current_draw.is_disjoint_primitive &&
			current_draw.command == rsx::draw_command::indexed &&
			!emulated_primitive &&
			!vk::emulate_primitive_restart(current_draw.primitive))
		{
			state.restart_index_enabled = VK_TRUE;
		}

		state.primitive = primitive;
		return state;
	}

	// TODO: This should be deprecated soon (kd)
	vk::pipeline_props decode_rsx_state(
		const rsx::context* ctx,
		const vertex_input_assembly_state& vertex_input,
		vk::render_target* ds,
		const rsx::backend_configuration& backend_config,
		u8 num_draw_buffers,
		u8 num_rasterization_samples,
		bool depth_bounds_support,
		bool force_disable_blending)
	{
		vk::pipeline_props properties{};

		// Input assembly
		properties.state.set_primitive_type(vertex_input.primitive);
		properties.state.enable_primitive_restart(vertex_input.restart_index_enabled);

		// Rasterizer state
		properties.state.set_attachment_count(num_draw_buffers);
		properties.state.set_front_face(vk::get_front_face(REGS(ctx)->front_face_mode()));
		properties.state.enable_depth_clamp(REGS(ctx)->depth_clamp_enabled() || !REGS(ctx)->depth_clip_enabled());
		properties.state.enable_depth_bias(true);
		properties.state.enable_depth_bounds_test(depth_bounds_support);

		if (REGS(ctx)->depth_test_enabled())
		{
			//NOTE: Like stencil, depth write is meaningless without depth test
			properties.state.set_depth_mask(REGS(ctx)->depth_write_enabled());
			properties.state.enable_depth_test(vk::get_compare_func(REGS(ctx)->depth_func()));
		}

		if (REGS(ctx)->cull_face_enabled())
		{
			properties.state.enable_cull_face(vk::get_cull_face(REGS(ctx)->cull_face_mode()));
		}

		const auto host_write_mask = rsx::get_write_output_mask(REGS(ctx)->surface_color());
		for (uint index = 0; index < num_draw_buffers; ++index)
		{
			bool color_mask_b = REGS(ctx)->color_mask_b(index);
			bool color_mask_g = REGS(ctx)->color_mask_g(index);
			bool color_mask_r = REGS(ctx)->color_mask_r(index);
			bool color_mask_a = REGS(ctx)->color_mask_a(index);

			switch (REGS(ctx)->surface_color())
			{
			case rsx::surface_color_format::b8:
				rsx::get_b8_colormask(color_mask_r, color_mask_g, color_mask_b, color_mask_a);
				break;
			case rsx::surface_color_format::g8b8:
				rsx::get_g8b8_r8g8_colormask(color_mask_r, color_mask_g, color_mask_b, color_mask_a);
				break;
			default:
				break;
			}

			properties.state.set_color_mask(
				index,
				color_mask_r && host_write_mask[0],
				color_mask_g && host_write_mask[1],
				color_mask_b && host_write_mask[2],
				color_mask_a && host_write_mask[3]);
		}

		// LogicOp and Blend are mutually exclusive. If both are enabled, LogicOp takes precedence.
		if (REGS(ctx)->logic_op_enabled())
		{
			properties.state.enable_logic_op(vk::get_logic_op(REGS(ctx)->logic_operation()));
		}
		else if (!force_disable_blending)
		{
			VkBlendFactor sfactor_rgb, sfactor_a, dfactor_rgb, dfactor_a;
			VkBlendOp equation_rgb, equation_a;

			if (const auto blend_enabled = REGS(ctx)->blend_enabled_mask())
			{
				sfactor_rgb = vk::get_blend_factor(REGS(ctx)->blend_func_sfactor_rgb());
				sfactor_a = vk::get_blend_factor(REGS(ctx)->blend_func_sfactor_a());
				dfactor_rgb = vk::get_blend_factor(REGS(ctx)->blend_func_dfactor_rgb());
				dfactor_a = vk::get_blend_factor(REGS(ctx)->blend_func_dfactor_a());
				equation_rgb = vk::get_blend_op(REGS(ctx)->blend_equation_rgb());
				equation_a = vk::get_blend_op(REGS(ctx)->blend_equation_a());

				for (u8 idx = 0; idx < num_draw_buffers; ++idx)
				{
					if (blend_enabled & (1u << idx))
					{
						properties.state.enable_blend(idx, sfactor_rgb, sfactor_a, dfactor_rgb, dfactor_a, equation_rgb, equation_a);
					}
				}
			}
		}

		if (REGS(ctx)->stencil_test_enabled())
		{
			if (!REGS(ctx)->two_sided_stencil_test_enabled())
			{
				properties.state.enable_stencil_test(
					vk::get_stencil_op(REGS(ctx)->stencil_op_fail()),
					vk::get_stencil_op(REGS(ctx)->stencil_op_zfail()),
					vk::get_stencil_op(REGS(ctx)->stencil_op_zpass()),
					vk::get_compare_func(REGS(ctx)->stencil_func()),
					0xFF, 0xFF); //write mask, func_mask, ref are dynamic
			}
			else
			{
				properties.state.enable_stencil_test_separate(0,
					vk::get_stencil_op(REGS(ctx)->stencil_op_fail()),
					vk::get_stencil_op(REGS(ctx)->stencil_op_zfail()),
					vk::get_stencil_op(REGS(ctx)->stencil_op_zpass()),
					vk::get_compare_func(REGS(ctx)->stencil_func()),
					0xFF, 0xFF); //write mask, func_mask, ref are dynamic

				properties.state.enable_stencil_test_separate(1,
					vk::get_stencil_op(REGS(ctx)->back_stencil_op_fail()),
					vk::get_stencil_op(REGS(ctx)->back_stencil_op_zfail()),
					vk::get_stencil_op(REGS(ctx)->back_stencil_op_zpass()),
					vk::get_compare_func(REGS(ctx)->back_stencil_func()),
					0xFF, 0xFF); //write mask, func_mask, ref are dynamic
			}

			if (ds && ds->samples() > 1 && !(ds->stencil_init_flags & 0xFF00))
			{
				if (properties.state.ds.front.failOp != VK_STENCIL_OP_KEEP ||
					properties.state.ds.front.depthFailOp != VK_STENCIL_OP_KEEP ||
					properties.state.ds.front.passOp != VK_STENCIL_OP_KEEP ||
					properties.state.ds.back.failOp != VK_STENCIL_OP_KEEP ||
					properties.state.ds.back.depthFailOp != VK_STENCIL_OP_KEEP ||
					properties.state.ds.back.passOp != VK_STENCIL_OP_KEEP)
				{
					// Toggle bit 9 to signal require full bit-wise transfer
					ds->stencil_init_flags |= (1 << 8);
				}
			}
		}

		if (backend_config.supports_hw_a2c || num_rasterization_samples > 1)
		{
			const bool alpha_to_one_enable = REGS(ctx)->msaa_alpha_to_one_enabled() && backend_config.supports_hw_a2one;

			properties.state.set_multisample_state(
				num_rasterization_samples,
				REGS(ctx)->msaa_sample_mask(),
				REGS(ctx)->msaa_enabled(),
				REGS(ctx)->msaa_alpha_to_coverage_enabled(),
				alpha_to_one_enable);

			// A problem observed on multiple GPUs is that interior geometry edges can resolve 0 samples unless we force shading rate of 1.
			// For whatever reason, the way MSAA images are 'resolved' on PS3 bypasses this issue.
			// NOTE: We do not do image resolve at all, the output is merely 'exploded' and the guest application is responsible for doing the resolve in software as it is on real hardware.
			properties.state.set_multisample_shading_rate(1.f);
		}

		return properties;
	}
}

u64 VKGSRender::get_cycles()
{
	return thread_ctrl::get_cycles(static_cast<named_thread<VKGSRender>&>(*this));
}

VKGSRender::VKGSRender(utils::serial* ar) noexcept : GSRender(ar)
{
	// Initialize dependencies
	g_fxo->need<rsx::dma_manager>();
	g_fxo->need<vk::driver_manager_thread>();

	if (vk::vd1_cs_boot_on() && !g_cfg.video.multithreaded_rsx) // vanillad1: X527 C1 stage 1 (CSUB): the submit worker
	{
		g_fxo->need<vk::vd1_cs_thread>();
	}

	vk::vd1_cs_rec_init(vk::vd1_cs_boot_on() && !g_cfg.video.multithreaded_rsx); // vanillad1: X527 C1 stage 3 (CSREC): the packet arena

	if (!m_instance.create("RPCS3"))
	{
		rsx_log.fatal("Could not find a Vulkan compatible GPU driver. Your GPU(s) may not support Vulkan, or you need to install the Vulkan runtime and drivers");
		m_device = VK_NULL_HANDLE;
		return;
	}

	m_instance.bind();

	std::vector<vk::physical_device>& gpus = m_instance.enumerate_devices();

	// Actually confirm  that the loader found at least one compatible device
	// This should not happen unless something is wrong with the driver setup on the target system
	if (gpus.empty())
	{
		//We can't throw in Emulator::Load, so we show error and return
		rsx_log.fatal("No compatible GPU devices found");
		m_device = VK_NULL_HANDLE;
		return;
	}

	bool gpu_found = false;
	std::string adapter_name = g_cfg.video.vk.adapter;

	display_handle_t display = m_frame->handle();

#ifdef HAVE_X11
	std::visit([this](auto&& p) {
		using T = std::decay_t<decltype(p)>;
		if constexpr (std::is_same_v<T, std::pair<Display*, Window>>)
		{
			m_display_handle = p.first; XFlush(m_display_handle);
		}
	}, display);
#endif

	for (auto &gpu : gpus)
	{
		if (gpu.get_name() == adapter_name)
		{
			m_swapchain.reset(m_instance.create_swapchain(display, gpu));
			gpu_found = true;
			break;
		}
	}

	if (!gpu_found || adapter_name.empty())
	{
		m_swapchain.reset(m_instance.create_swapchain(display, gpus[0]));
	}

	if (!m_swapchain)
	{
		m_device = VK_NULL_HANDLE;
		rsx_log.fatal("Could not successfully initialize a swapchain");
		return;
	}

	m_device = const_cast<vk::render_device*>(&m_swapchain->get_device());
	vk::set_current_renderer(m_swapchain->get_device());
	vk::init();

	m_swapchain_dims.width = m_frame->client_width();
	m_swapchain_dims.height = m_frame->client_height();

	if (!m_swapchain->init(m_swapchain_dims.width, m_swapchain_dims.height))
	{
		swapchain_unavailable = true;
	}

	// create command buffer...
	m_command_buffer_pool.create((*m_device), m_device->get_graphics_queue_family());
	m_primary_cb_list.create(m_command_buffer_pool, vk::command_buffer::access_type_hint::flush_only);
	m_primary_cb_list.vd1_mark_deferrable(); // vanillad1: X527 CSREC: only this chain; its pool has no other user (C1 trap 7)
	m_current_command_buffer = m_primary_cb_list.get();
	m_current_command_buffer->begin();

	// Create secondary command_buffer for parallel operations
	m_secondary_command_buffer_pool.create((*m_device), m_device->get_graphics_queue_family());
	m_secondary_cb_list.create(m_secondary_command_buffer_pool, vk::command_buffer::access_type_hint::all);
	m_vd1_label_cb_list.create(m_secondary_command_buffer_pool, vk::command_buffer::access_type_hint::all); // vanillad1: label batching (P9)
	{ // vanillad1: sdsm on the GPU (X301.2): VANILLAD1_GPU_SDSM set = the label and self-jump hooks call the backend
		const char* env = std::getenv("VANILLAD1_GPU_SDSM");
		m_vd1_sdsm_on = env && *env && std::strcmp(env, "0") != 0 && std::strcmp(env, "off") != 0;
		vd1_nsdsm_boot(); // vanillad1 (X550 R2): live SP87 set at boot arms the same two hooks; the boot line
	}

	//Occlusion
	m_occlusion_query_manager = std::make_unique<vk::query_pool_manager>(*m_device, VK_QUERY_TYPE_OCCLUSION, OCCLUSION_MAX_POOL_SIZE);
	m_occlusion_map.resize(rsx::reports::occlusion_query_count);

	for (u32 n = 0; n < rsx::reports::occlusion_query_count; ++n)
		m_occlusion_query_data[n].driver_handle = n;

	if (g_cfg.video.precise_zpass_count || (rsx::reports::vd1_zpass_count() & 4)) // vanillad1: X515.9
	{
		m_occlusion_query_manager->set_control_flags(VK_QUERY_CONTROL_PRECISE_BIT, 0);
	}

	// VRAM allocation
	// This first set is bound persistently, so grow notifications are enabled.
	m_attrib_ring_info.create(VK_BUFFER_USAGE_UNIFORM_TEXEL_BUFFER_BIT, VK_ATTRIB_RING_BUFFER_SIZE_M * 0x100000, vk::heap_pool_default, "attrib buffer", 0x400000, VK_TRUE);
	m_fragment_env_ring_info.create(VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, VK_UBO_RING_BUFFER_SIZE_M * 0x100000, vk::heap_pool_low_latency, "fragment env buffer", 0x10000, VK_TRUE);
	m_vertex_env_ring_info.create(VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, VK_UBO_RING_BUFFER_SIZE_M * 0x100000, vk::heap_pool_default, "vertex env buffer", 0x10000, VK_TRUE);
	m_fragment_texture_params_ring_info.create(VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, VK_UBO_RING_BUFFER_SIZE_M * 0x100000, vk::heap_pool_low_latency, "fragment texture params buffer", 0x10000, VK_TRUE);
	m_vertex_layout_ring_info.create(VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_UBO_RING_BUFFER_SIZE_M * 0x100000, vk::heap_pool_low_latency, "vertex layout buffer", 0x10000, VK_TRUE);
	m_fragment_constants_ring_info.create(VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, VK_UBO_RING_BUFFER_SIZE_M * 0x100000, vk::heap_pool_low_latency, "fragment constants buffer", 0x10000, VK_TRUE);
	m_transform_constants_ring_info.create(VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, VK_TRANSFORM_CONSTANTS_BUFFER_SIZE_M * 0x100000, vk::heap_pool_default, "transform constants buffer", 0x10000, VK_TRUE);
	m_raster_env_ring_info.create(VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_UBO_RING_BUFFER_SIZE_M * 0x100000, vk::heap_pool_low_latency, "raster env buffer", 0x10000, VK_TRUE);
	// Below here, we do not bind these persistently. Each draw call specifies the range manually so we do not need heap_grow notifications.
	m_instancing_buffer_ring_info.create(VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_TRANSFORM_CONSTANTS_BUFFER_SIZE_M * 0x100000, vk::heap_pool_default, "instancing data buffer");
	m_index_buffer_ring_info.create(VK_BUFFER_USAGE_INDEX_BUFFER_BIT, VK_INDEX_RING_BUFFER_SIZE_M * 0x100000, vk::heap_pool_default, "index buffer");
	m_texture_upload_buffer_ring_info.create(VK_BUFFER_USAGE_TRANSFER_SRC_BIT, VK_TEXTURE_UPLOAD_RING_BUFFER_SIZE_M * 0x100000, vk::heap_pool_default, "texture upload buffer", 32 * 0x100000);

	vk::data_heap_manager::register_ring_buffers
	({
		std::ref(m_attrib_ring_info),
		std::ref(m_fragment_env_ring_info),
		std::ref(m_vertex_env_ring_info),
		std::ref(m_fragment_texture_params_ring_info),
		std::ref(m_vertex_layout_ring_info),
		std::ref(m_fragment_constants_ring_info),
		std::ref(m_transform_constants_ring_info),
		std::ref(m_index_buffer_ring_info),
		std::ref(m_texture_upload_buffer_ring_info),
		std::ref(m_raster_env_ring_info),
		std::ref(m_instancing_buffer_ring_info)
	});

	m_flushable_data_heaps = vk::data_heap_manager::to_list().filter(FN(x->has_shadow()));

	const auto shadermode = g_cfg.video.shadermode.get();

	if (shadermode == shader_mode::async_with_interpreter || shadermode == shader_mode::interpreter_only)
	{
		m_vertex_instructions_buffer.create(VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, 64 * 0x100000, vk::heap_pool_low_latency, "vertex instructions buffer", 512 * 16);
		m_fragment_instructions_buffer.create(VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, 64 * 0x100000, vk::heap_pool_low_latency, "fragment instructions buffer", 2048);

		vk::data_heap_manager::register_ring_buffers
		({
			std::ref(m_vertex_instructions_buffer),
			std::ref(m_fragment_instructions_buffer)
		});
	}

	// Initialize optional allocation information with placeholders
	m_vertex_env_buffer_info = { *m_vertex_env_ring_info.heap, 0, VK_WHOLE_SIZE };
	m_vertex_constants_buffer_info = { *m_transform_constants_ring_info.heap, 0, VK_WHOLE_SIZE };
	m_fragment_env_buffer_info = { *m_fragment_env_ring_info.heap, 0, VK_WHOLE_SIZE };
	m_fragment_texture_params_buffer_info = { *m_fragment_texture_params_ring_info.heap, 0, VK_WHOLE_SIZE };
	m_raster_env_buffer_info = { *m_raster_env_ring_info.heap, 0, VK_WHOLE_SIZE };
	m_vertex_layout_stream_info = { *m_vertex_layout_ring_info.heap, 0, VK_WHOLE_SIZE };
	m_fragment_constants_buffer_info = { *m_fragment_constants_ring_info.heap, 0, VK_WHOLE_SIZE };

	const auto& limits = m_device->gpu().get_limits();
	m_texbuffer_view_size = std::min(limits.maxTexelBufferElements, VK_ATTRIB_RING_BUFFER_SIZE_M * 0x100000u);

	// Initialize bulk allocators
	m_vertex_env_allocator = std::make_unique<rsx::data_heap::bulk_allocator<256, 96>>(
		m_vertex_env_ring_info,
		std::min<u32>(limits.maxUniformBufferRange / 96u, 1024u));

	m_transform_constants_allocator = std::make_unique<rsx::data_heap::bulk_allocator<256, 16>>(
		m_transform_constants_ring_info,
		std::min<u32>(limits.maxUniformBufferRange / 16u, 8192u)
	);

	m_fragment_constants_allocator = std::make_unique<rsx::data_heap::bulk_allocator<256, 16>>(
		m_fragment_constants_ring_info,
		std::min<u32>(limits.maxUniformBufferRange / 16u, 8192u)
	);

	if (m_texbuffer_view_size < 0x800000)
	{
		// Warn, only possibly expected on macOS
		rsx_log.warning("Current driver may crash due to memory limitations (%uk)", m_texbuffer_view_size / 1024);
	}

	m_max_async_frames = m_swapchain->get_swap_image_count();
	m_frame_context_storage.resize(m_max_async_frames);
	m_current_frame = &m_frame_context_storage[0];

	for (auto& ctx : m_frame_context_storage)
	{
		ctx.init(*m_device);
	}

	const auto& memory_map = m_device->get_memory_mapping();
	null_buffer = std::make_unique<vk::buffer>(*m_device, 32, memory_map.device_local, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, VK_BUFFER_USAGE_UNIFORM_TEXEL_BUFFER_BIT, 0, VMM_ALLOCATION_POOL_UNDEFINED);
	null_buffer_view = std::make_unique<vk::buffer_view>(*m_device, null_buffer->value, VK_FORMAT_R8_UINT, 0, 32);

	// Initialize the shader compiler stack
	const int preferred_compiler_threads = g_cfg.video.shader_compiler_threads_count == 0
		? utils::get_thread_count()                   // We spawn the initial pipe compiler with all threads during the boot sequence by default.
		: g_cfg.video.shader_compiler_threads_count;  // Respect user override if set

	spirv::initialize_compiler_context();
	vk::initialize_pipe_compiler(preferred_compiler_threads);

	m_prog_buffer = std::make_unique<vk::program_cache>
	(
		[this](const vk::pipeline_props& props, const RSXVertexProgram& vp, const RSXFragmentProgram& fp)
		{
			// Program was linked or queued for linking
			m_shaders_cache->store(props, vp, fp);
		}
	);

	if (g_cfg.video.disable_vertex_cache)
		m_vertex_cache = std::make_unique<vk::null_vertex_cache>();
	else
		m_vertex_cache = std::make_unique<vk::weak_vertex_cache>();

	m_shaders_cache = std::make_unique<vk::shader_cache>(*m_prog_buffer, "vulkan", "v1.95");

	for (u32 i = 0; i < m_swapchain->get_swap_image_count(); ++i)
	{
		const auto target_layout = m_swapchain->get_optimal_present_layout();
		const auto target_image = m_swapchain->get_image(i);
		VkClearColorValue clear_color{};
		VkImageSubresourceRange range = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };

		vk::change_image_layout(*m_current_command_buffer, target_image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, range);
		vkCmdClearColorImage(*m_current_command_buffer, target_image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &clear_color, 1, &range);
		vk::change_image_layout(*m_current_command_buffer, target_image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, target_layout, range);

	}

	m_texture_cache.initialize((*m_device), m_device->get_graphics_queue(),
			m_texture_upload_buffer_ring_info);

	vk::get_overlay_pass<vk::ui_overlay_renderer>()->init(*m_current_command_buffer, m_texture_upload_buffer_ring_info);

	if (shadermode == shader_mode::async_with_interpreter || shadermode == shader_mode::interpreter_only)
	{
		m_shader_interpreter.init(*m_device);
	}

	backend_config.supports_multidraw = true;
	backend_config.supports_hw_instanced_rendering = true;
	backend_config.supports_programmable_blending = true;

	backend_config.supports_last_provoking_vertex = m_device->get_provoking_vertex_last_support();
	if (!backend_config.supports_last_provoking_vertex)
	{
		rsx_log.warning("VK_EXT_provoking_vertex with provokingVertexLast is unavailable; RSX flat shading will fall back to smooth interpolation.");
	}

	// NVIDIA has broken attribute interpolation
	backend_config.supports_normalized_barycentrics = (
		!vk::is_NVIDIA(vk::get_driver_vendor()) ||
		!m_device->get_barycoords_support() ||
		g_cfg.video.shader_precision == gpu_preset_level::low);

	// NOTE: We do not actually need multiple sample support for A2C to work
	// This is here for visual consistency - will be removed when AA problems due to mipmaps are fixed
	if (g_cfg.video.antialiasing_level != msaa_level::none)
	{
		backend_config.supports_hw_msaa = true;
		backend_config.supports_hw_a2c = true;
		backend_config.supports_hw_a2c_1spp = true;
		backend_config.supports_hw_a2one = m_device->get_alpha_to_one_support();
	}

	// NOTE: On NVIDIA cards going back decades (including the PS3) there is a slight normalization inaccuracy in compressed formats.
	// Confirmed in BLES01916 (The Evil Within) which uses RGB565 for some virtual texturing data.
	backend_config.supports_hw_renormalization = vk::is_NVIDIA(vk::get_driver_vendor());

	// Conditional rendering support
	// Do not use on MVK due to a speedhack we rely on (streaming results without stopping the current renderpass)
	// If we break the renderpasses, MVK loses around 75% of its performance in troublesome spots compared to just doing a CPU sync
	backend_config.supports_hw_conditional_render = (vk::get_driver_vendor() != vk::driver_vendor::MVK);

	// Passthrough DMA
	backend_config.supports_passthrough_dma = m_device->get_external_memory_host_support();

	// Host sync
	backend_config.supports_host_gpu_labels = !!g_cfg.video.host_label_synchronization;

	// Async compute and related operations
	if (g_cfg.video.vk.asynchronous_texture_streaming)
	{
		// Optimistic, enable async compute
		backend_config.supports_asynchronous_compute = true;

		if (m_device->get_graphics_queue() == m_device->get_transfer_queue())
		{
			rsx_log.error("Cannot run graphics and async transfer in the same queue. Async uploads are disabled. This is a limitation of your GPU");
			backend_config.supports_asynchronous_compute = false;
		}
	}

	// Sanity checks
	switch (vk::get_driver_vendor())
	{
	case vk::driver_vendor::NVIDIA:
		if (backend_config.supports_asynchronous_compute)
		{
			if (auto chip_family = vk::get_chip_family();
				chip_family == vk::chip_class::NV_kepler || chip_family == vk::chip_class::NV_maxwell)
			{
				rsx_log.warning("Older NVIDIA cards do not meet requirements for true asynchronous compute due to some driver fakery.");
			}

			rsx_log.notice("Forcing safe async compute for NVIDIA device to avoid crashing.");
			g_cfg.video.vk.asynchronous_scheduler.set(vk_gpu_scheduler_mode::safe);
		}
		break;
	case vk::driver_vendor::NVK:
		// TODO: Verify if this driver crashes or not
		rsx_log.warning("NVK behavior with passthrough DMA is unknown. Proceed with caution.");
		break;
#if !defined(_WIN32)
		// Anything running on AMDGPU kernel driver will not work due to the check for fd-backed memory allocations
	case vk::driver_vendor::RADV:
	case vk::driver_vendor::AMD:
#if !defined(__linux__)
		// Intel chipsets would fail on BSD in most cases and DRM_IOCTL_i915_GEM_USERPTR unimplemented
	case vk::driver_vendor::ANV:
#endif
		if (backend_config.supports_passthrough_dma)
		{
			rsx_log.error("AMDGPU kernel driver on Linux and INTEL driver on some platforms cannot support passthrough DMA buffers.");
			backend_config.supports_passthrough_dma = false;
		}
		break;
#endif
	case vk::driver_vendor::INTEL:
		// As expected host allocations won't work on INTEL despite the extension being present
		if (backend_config.supports_passthrough_dma)
		{
			rsx_log.error("INTEL driver does not support passthrough DMA buffers");
			backend_config.supports_passthrough_dma = false;
		}
		break;
	default: break;
	}

	if (backend_config.supports_asynchronous_compute)
	{
		m_async_compute_memory_barrier =
		{
			.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2_KHR,
			.pNext = nullptr,
			.srcStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT_KHR | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR,
			.srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT_KHR,
			.dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT_KHR | VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT_KHR,
			.dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT_KHR
		};

		m_async_compute_dependency_info =
		{
			.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO_KHR,
			.memoryBarrierCount = 1,
			.pMemoryBarriers = &m_async_compute_memory_barrier
		};

		// Run only if async compute can be used.
		g_fxo->init<vk::AsyncTaskScheduler>(g_cfg.video.vk.asynchronous_scheduler, m_async_compute_dependency_info);
	}

	if (backend_config.supports_host_gpu_labels)
	{
		if (backend_config.supports_passthrough_dma)
		{
			m_host_object_data = std::make_unique<vk::buffer>(*m_device,
				0x10000,
				memory_map.host_visible_coherent, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT,
				VK_BUFFER_USAGE_TRANSFER_DST_BIT, 0,
				VMM_ALLOCATION_POOL_SYSTEM);

			m_host_dma_ctrl = std::make_unique<rsx::RSXDMAWriter>(m_host_object_data->map(0, 0x10000));
		}
		else
		{
			rsx_log.error("Your GPU/driver does not support extensions required to enable passthrough DMA emulation. Host GPU labels will be disabled.");
			backend_config.supports_host_gpu_labels = false;
		}
	}

	if (!backend_config.supports_host_gpu_labels &&
		!backend_config.supports_asynchronous_compute)
	{
		// Disable passthrough DMA unless we enable a feature that requires it.
		// I'm avoiding an explicit checkbox for this until I figure out why host labels don't fix all problems with passthrough.
		backend_config.supports_passthrough_dma = false;
	}
}

VKGSRender::~VKGSRender()
{
	// Force-release ZCULL-ctrl since it is a pointer to self.
	zcull_ctrl.release();

	if (m_device == VK_NULL_HANDLE)
	{
		//Initialization failed
		return;
	}

	// Flush DMA queue
	while (!g_fxo->get<rsx::dma_manager>().sync())
	{
		do_local_task(rsx::FIFO::state::lock_wait);
	}

	//Wait for device to finish up with resources
	vk::vd1_hold_flush(); // vanillad1: X548.3 flip hold (SP81): a present still held is made (or was dropped) before the device goes idle
	vk::vd1_cs_help_drain(); // vanillad1: X527 C1 (CSUB): nothing left queued on the submit worker
	vkDeviceWaitIdle(*m_device);

	// Globals. TODO: Refactor lifetime management
	if (auto async_scheduler = g_fxo->try_get<vk::AsyncTaskScheduler>())
	{
		async_scheduler->destroy();
	}

	// GC cleanup
	vk::get_resource_manager()->flush();

	// Host data
	if (m_host_object_data)
	{
		m_host_object_data->unmap();
		m_host_object_data.reset();
	}

	// Clear flush requests
	m_flush_requests.clear_pending_flag();

	// Shaders
	vk::destroy_pipe_compiler();        // Ensure no pending shaders being compiled
	spirv::finalize_compiler_context(); // Shut down the glslang compiler
	m_prog_buffer->clear();             // Delete shader objects
	m_shader_interpreter.destroy();

	m_persistent_attribute_storage.reset();
	m_volatile_attribute_storage.reset();
	m_vd1_vx_bind = nullptr;
	vd1_vx_shutdown(); // vanillad1: X527.15 SP24: the slot buffer and its view, before the device goes

	// Upscaler (references some global resources)
	m_upscaler.reset();

	// Heaps
	vk::data_heap_manager::reset();
	vd1_vxenv::g_state.last_valid = false; // vanillad1: X536 build 2 geometry (SP63): the kept record went with its ring (the frame id restarts too)

	// Fallback bindables
	null_buffer.reset();
	m_vd1_gl_readback.reset(); // vanillad1: GPU lighting (X300.2)
	null_buffer_view.reset();

	if (m_current_frame == &m_aux_frame_context)
	{
		// Return resources back to the owner
		m_current_frame = &m_frame_context_storage[m_current_queue_index];
		m_current_frame->grab_resources(m_aux_frame_context);
	}

	// CPU frame contexts
	for (auto &ctx : m_frame_context_storage)
	{
		ctx.destroy(*m_device);
	}
	m_current_frame = nullptr;
	m_frame_context_storage.clear();

	// Textures
	m_rtts.destroy();
	m_texture_cache.destroy();

	m_overlay_recording_img.reset();
	m_stencil_mirror_sampler.reset();

	// Queries
	m_occlusion_query_manager.reset();
	m_cond_render_buffer.reset();

	// Command buffer
	m_primary_cb_list.destroy();
	m_secondary_cb_list.destroy();
	m_vd1_label_cb = nullptr; // vanillad1: label batching (P9)
	m_vd1_label_cb_list.destroy();

	m_command_buffer_pool.destroy();
	m_secondary_command_buffer_pool.destroy();

	// Descriptors
	vk::descriptors::flush();

	// Global resources
	vk::destroy_global_resources();

	// Device handles/contexts
	m_swapchain->destroy();
	m_instance.destroy();

#if defined(HAVE_X11) && defined(HAVE_VULKAN)
	if (m_display_handle)
		XCloseDisplay(m_display_handle);
#endif
}

// vanillad1: fault stats (X300.3): VANILLAD1_FAULT_STATS=<seconds> (texture_cache.h vd1_fault_stats_secs). Every fault the
// handler below sees is timed (TSC) and counted by its section (the base; "blk" = the 64 KB block of the address when the
// texture cache had no section there), access, thread class and job (the SPU profiler's program hash in
// cpu_thread::block_hash, else "pc" = the SPU's / PPU's pc). Every <seconds> the RSX thread (do_local_task) logs the
// totals and the 12 rows with the most time as rsx_log warnings "vanillad1 faults: ..." and starts over. Off: one
// predictable branch per fault and per do_local_task.
namespace vd1_fault
{
	struct key
	{
		u32 base;  // section base, or the 64 KB block of the address (flags bit 3)
		u32 flags; // bit 0 write, bits 1-2 thread (0 other, 1 PPU, 2 SPU, 3 RSX), bit 3 no section
		u64 job;   // block_hash, else bit 63 | pc (SPU, PPU); 0 for other threads

		bool operator==(const key&) const = default;
	};

	struct key_hash
	{
		usz operator()(const key& k) const noexcept
		{
			return static_cast<usz>((k.job * 0x9e3779b97f4a7c15ull) ^ (u64{k.base} << 4) ^ k.flags);
		}
	};

	struct value
	{
		u64 n = 0, ticks = 0, max_ticks = 0, frames = 0, last_flip = umax;
		u64 n_flush = 0, hs_ticks = 0, fl_ticks = 0;
		u64 n_sync = 0, n_bound = 0, n_retag = 0, n_fast = 0, xfers = 0, wbs = 0;
		u32 size = 0, fmt = 0, w = 0, h = 0, ctx = 0, nsec = 0;
	};

	static shared_mutex s_mtx;
	static std::unordered_map<key, value, key_hash> s_map;
	static atomic_t<u64> s_next{0};
	static u64 s_last_flip = 0; // RSX thread only

	// The faulting thread, on its way out of VKGSRender::on_access_violation
	static void record(u32 address, bool is_writing, const vk::texture_cache::thrashed_set& r, bool flushing, bool fast,
		u64 ticks, u64 hs, u64 fl, u64 flip)
	{
		key k{};
		k.flags = is_writing ? 1u : 0u;

		if (const auto cpu = get_current_cpu_thread())
		{
			const thread_class c = cpu->get_class();
			k.flags |= (c == thread_class::ppu ? 1u : c == thread_class::spu ? 2u : c == thread_class::rsx ? 3u : 0u) << 1;

			if (c == thread_class::spu || c == thread_class::ppu)
			{
				k.job = cpu->block_hash ? cpu->block_hash : (1ull << 63) | (cpu->get_pc() & (c == thread_class::spu ? 0x3ffffu : ~0u));
			}
		}

		if (r.vd1_base)
		{
			k.base = r.vd1_base;
		}
		else
		{
			k.base = address & ~0xffffu;
			k.flags |= 1u << 3;
		}

		std::lock_guard lock(s_mtx);
		auto& v = s_map[k];
		v.n++;
		v.ticks += ticks;
		v.max_ticks = std::max(v.max_ticks, ticks);
		v.frames += v.last_flip != flip;
		v.last_flip = flip;
		v.n_flush += flushing;
		v.hs_ticks += hs;
		v.fl_ticks += fl;
		v.n_sync += r.vd1_sync;
		v.n_bound += r.vd1_bound;
		v.n_retag += r.vd1_retag;
		v.n_fast += fast;
		v.xfers += r.vd1_xfer;
		v.wbs += r.vd1_wb;

		if (r.vd1_base)
		{
			v.size = r.vd1_size;
			v.fmt = r.vd1_fmt;
			v.w = r.vd1_w;
			v.h = r.vd1_h;
			v.ctx = r.vd1_ctx;
		}

		v.nsec = std::max<u32>(v.nsec, r.vd1_nsec);
	}

	static const char* ctx_name(u32 ctx)
	{
		switch (ctx)
		{
		case rsx::texture_upload_context::shader_read: return "shader_read";
		case rsx::texture_upload_context::blit_engine_src: return "blit_src";
		case rsx::texture_upload_context::blit_engine_dst: return "blit_dst";
		case rsx::texture_upload_context::framebuffer_storage: return "fbo";
		case rsx::texture_upload_context::dma: return "dma";
		default: return "-";
		}
	}

	// The RSX thread (VKGSRender::do_local_task)
	static void maybe_dump(u64 flip)
	{
		const u64 freq = utils::get_tsc_freq() ? utils::get_tsc_freq() : 1'000'000'000;
		const u64 now = utils::get_tsc();
		const u64 next = s_next.load();

		if (!next || now < next)
		{
			if (!next)
			{
				s_next.store(now + freq * rsx::vd1_fault_stats_secs());
				s_last_flip = flip;
			}

			return;
		}

		s_next.store(now + freq * rsx::vd1_fault_stats_secs());

		std::vector<std::pair<key, value>> rows;
		{
			std::lock_guard lock(s_mtx);
			rows.assign(s_map.begin(), s_map.end());
			s_map.clear();
		}

		std::sort(rows.begin(), rows.end(), [](const auto& a, const auto& b) { return a.second.ticks > b.second.ticks; });

		value tot{};

		for (const auto& [k, v] : rows)
		{
			tot.n += v.n;
			tot.ticks += v.ticks;
			tot.n_flush += v.n_flush;
			tot.hs_ticks += v.hs_ticks;
			tot.fl_ticks += v.fl_ticks;
			tot.n_fast += v.n_fast;
		}

		// do_update's re-locks (texture_cache.h), the four sections re-locked most
		std::vector<std::pair<u32, u32>> rearms(rsx::g_vd1_fault_rearm_bases.begin(), rsx::g_vd1_fault_rearm_bases.end());
		rsx::g_vd1_fault_rearm_bases.clear();
		std::sort(rearms.begin(), rearms.end(), [](const auto& a, const auto& b) { return a.second > b.second; });
		std::string rearm_top;

		for (usz i = 0; i < rearms.size() && i < 4; i++)
		{
			fmt::append(rearm_top, " 0x%08x x%u", rearms[i].first, rearms[i].second);
		}

		const u64 frames = flip - s_last_flip;
		s_last_flip = flip;
		const double ms = 1000.0 / static_cast<double>(freq);

		rsx_log.warning("vanillad1 faults: %u s, %llu frames: %llu faults (%llu flushing, %llu fast), %.1f ms in the handler (handshake %.1f ms, flush %.1f ms); %llu re-locks%s; %llu written back by the RSX thread; %u rows",
			rsx::vd1_fault_stats_secs(), frames, tot.n, tot.n_flush, tot.n_fast, static_cast<double>(tot.ticks) * ms,
			static_cast<double>(tot.hs_ticks) * ms, static_cast<double>(tot.fl_ticks) * ms, rsx::g_vd1_fault_rearms.exchange(0), rearm_top,
			rsx::g_vd1_fault_rsx_wb.exchange(0), ::size32(rows));

		static constexpr const char* s_class[] = { "other", "PPU", "SPU", "RSX" };

		for (usz i = 0; i < rows.size() && i < 12; i++)
		{
			const auto& [k, v] = rows[i];
			const std::string job = !k.job ? std::string("-") : (k.job >> 63) ? fmt::format("pc 0x%05x", k.job & 0xffffffffu) : fmt::format("job %016x", k.job);

			rsx_log.warning("vanillad1 faults: %s 0x%08x %s %s %s: %llu in %llu frames, %.2f ms (max %.0f us); flushing %llu (handshake %.2f ms, flush %.2f ms, "
				"GPU copies %llu, written back %llu, cache changed %llu), had a copy %llu, bound %llu, fast %llu | %s %ux%u fmt 0x%x size 0x%x, sections <= %u",
				(k.flags & 8) ? "blk" : "sec", k.base, (k.flags & 1) ? "write" : "read", s_class[(k.flags >> 1) & 3], job,
				v.n, v.frames, static_cast<double>(v.ticks) * ms, static_cast<double>(v.max_ticks) * ms * 1000.0,
				v.n_flush, static_cast<double>(v.hs_ticks) * ms, static_cast<double>(v.fl_ticks) * ms, v.xfers, v.wbs, v.n_retag,
				v.n_sync, v.n_bound, v.n_fast, ctx_name(v.ctx), v.w, v.h, v.fmt, v.size, v.nsec);
		}
	}
}

// vanillad1: X301: the fault fast path's lock switches (FFTRY, FFLOCK): their counters every 10 s while one is on
static void vd1_ff_log()
{
	if (!vd1::live(vd1::lf::FFLOCK) && !vd1::live(vd1::lf::FFTRY))
	{
		return;
	}

	const u64 now = get_system_time() / 1000;
	u64 last = rsx::vd1_ff_stats::g_last_log.load();

	if (now - last < 10'000 || !rsx::vd1_ff_stats::g_last_log.compare_exchange_strong(last, now))
	{
		return;
	}

	rsx_log.notice("vanillad1: ff lock 10s: FFTRY=%u FFLOCK=%u FFWAIT=%u fast=%u stock=%u tries=%u timeouts=%u wb_skips=%u",
		vd1::live(vd1::lf::FFTRY), vd1::live(vd1::lf::FFLOCK), vd1::live(vd1::lf::FFWAIT),
		rsx::vd1_ff_stats::g_fast.exchange(0), rsx::vd1_ff_stats::g_stock.exchange(0), rsx::vd1_ff_stats::g_tries.exchange(0),
		rsx::vd1_ff_stats::g_timeouts.exchange(0), rsx::vd1_ff_stats::g_wb_skips.exchange(0));
}

// vanillad1: X527.14 TCWAIT (live): the pre-wait's counters (vk::texture_cache::vd1_tc_prewait), any thread; the RSX thread logs
// them every 10 s (do_local_task)
namespace vd1_tcw
{
	static atomic_t<u64> g_rsx{0}, g_other{0}, g_done{0}, g_gaveup{0}, g_timeout{0}, g_ticks{0}, g_max{0};
	static atomic_t<u64> g_would{0}, g_would_ticks{0}; // check mode: stock flush_all entered with a copy still running, its time

	static constexpr u64 limit_us = 16'000;

	static void note(int r, bool on_rsx, u64 ticks)
	{
		if (r == 0)
		{
			return;
		}

		(on_rsx ? g_rsx : g_other)++;
		(r == 1 ? g_done : r == 4 ? g_timeout : g_gaveup)++;
		g_ticks += ticks;
		g_max.atomic_op([ticks](u64& v) { if (ticks > v) v = ticks; });
	}

	static void log(u64 now_us)
	{
		static u64 s_last_us = 0; // RSX thread only

		if (now_us - s_last_us < 10'000'000)
		{
			return;
		}

		s_last_us = now_us;

		if (!vd1::live(vd1::lf::TCWAIT) && !g_rsx.load() && !g_other.load() && !g_would.load())
		{
			return;
		}

		const u64 freq = utils::get_tsc_freq();
		const double ms = freq ? 1000.0 / static_cast<double>(freq) : 1.0 / 3'000'000.0;
		const u64 n_rsx = g_rsx.exchange(0), n_other = g_other.exchange(0), n_done = g_done.exchange(0), n_gaveup = g_gaveup.exchange(0);
		const u64 n_timeout = g_timeout.exchange(0), t_wait = g_ticks.exchange(0), t_max = g_max.exchange(0);
		const u64 n_would = g_would.exchange(0), t_would = g_would_ticks.exchange(0);
		rsx_log.notice("vanillad1: TCWAIT 10s: TCWAIT=%u pre-waits %llu (RSX %llu, other %llu): done %llu, gave up %llu, timeouts %llu, %.2f ms waited (max %.2f ms); "
			"check: would wait under the lock %llu, %.2f ms in flush_all there",
			vd1::live(vd1::lf::TCWAIT), n_rsx + n_other, n_rsx, n_other, n_done, n_gaveup, n_timeout,
			static_cast<double>(t_wait) * ms, static_cast<double>(t_max) * ms, n_would, static_cast<double>(t_would) * ms);
	}
}

// vanillad1: X548.3 S2 census split (RSXWAIT, SP62=1): the game threads' faults as holders of the texture cache's exclusive lock,
// by thread: how many, read or write, the path, the hold split into its parts (rsx::vd1_xc, texture_cache.h), the top pages. A
// fault folds its numbers here once at its end (g_mtx, SP62=1 only); the RSX thread logs and empties the table every 10 s
// (do_local_task): one "RSXWAIT 10s holders" line a thread. The RSX thread's own faults are not in it.
namespace vd1_xcl
{
	enum path : u32 { xp_classify, xp_fast, xp_stock, xp_stock_tcw, xp_other, xp_count }; // vanillad1: s2c: xp_expwb gone with EXPWB

	struct page_t
	{
		u32 page;
		u32 n;
		u64 tsc;
	};

	struct row_t
	{
		char name[40];
		u32 n;
		u32 n_write;
		u32 n_path[xp_count];
		u64 hold;
		u64 hmax;
		u64 part[rsx::vd1_xc::p_count];
		page_t pages[8];
		u32 npages;
		u64 pages_other;
	};

	static constexpr u32 k_rows = 12; // vanillad1: X548.3 s2b: 12 (the six SPU kernel threads filled six, the PPU job threads fell into "other")
	static std::mutex g_mtx;
	static row_t g_rows[k_rows]{};
	static u32 g_nrows = 0;
	static u32 g_other_n = 0;   // faults of threads past the k_rows rows
	static u64 g_other_hold = 0;

	// The fault's end, on its own thread (tl_on still set)
	static void fold(u32 page, bool write, u32 path)
	{
		namespace xc = rsx::vd1_xc;
		const u64 hold = xc::tl_hold;
		const std::string name = thread_ctrl::get_name();

		std::lock_guard lock(g_mtx);
		row_t* r = nullptr;

		for (u32 i = 0; i < g_nrows; i++)
		{
			if (std::strncmp(g_rows[i].name, name.c_str(), sizeof(g_rows[i].name) - 1) == 0)
			{
				r = &g_rows[i];
				break;
			}
		}

		if (!r)
		{
			if (g_nrows == k_rows)
			{
				g_other_n++;
				g_other_hold += hold;
				return;
			}

			r = &g_rows[g_nrows++];
			*r = {};
			const usz len = std::min<usz>(name.size(), sizeof(r->name) - 1);
			std::memcpy(r->name, name.data(), len);
			r->name[len] = 0;
		}

		r->n++;
		r->n_write += write ? 1 : 0;
		r->n_path[path < xp_count ? path : xp_other]++;
		r->hold += hold;
		r->hmax = std::max(r->hmax, hold);

		for (u32 k = 0; k < xc::p_count; k++)
		{
			r->part[k] += xc::tl_part[k];
		}

		for (u32 i = 0; i < r->npages; i++)
		{
			if (r->pages[i].page == page)
			{
				r->pages[i].n++;
				r->pages[i].tsc += hold;
				return;
			}
		}

		if (r->npages < 8)
		{
			r->pages[r->npages++] = { page, 1, hold };
			return;
		}

		r->pages_other += hold;
	}

	static void log(u64 now_us)
	{
		static u64 s_last_us = 0; // RSX thread only

		if (now_us - s_last_us < 10'000'000)
		{
			return;
		}

		const u64 prev_us = s_last_us;
		s_last_us = now_us;

		row_t rows[k_rows];
		u32 nrows = 0, other_n = 0;
		u64 other_hold = 0;
		{
			std::lock_guard lock(g_mtx);
			nrows = g_nrows;
			std::copy_n(g_rows, nrows, rows);
			other_n = g_other_n;
			other_hold = g_other_hold;
			g_nrows = 0;
			g_other_n = 0;
			g_other_hold = 0;
		}

		if (rsx::vd1_wait::mode() != 1 || !prev_us || (!nrows && !other_n))
		{
			return;
		}

		namespace xc = rsx::vd1_xc;
		const u64 freq = utils::get_tsc_freq();
		const double ms = freq ? 1000.0 / static_cast<double>(freq) : 1.0 / 3'000'000.0;
		const double secs = static_cast<double>(now_us - prev_us) / 1'000'000.0;
		const auto per_s = [&](u64 t) { return static_cast<double>(t) * ms / secs; };

		for (u32 i = 0; i < nrows; i++)
		{
			row_t& r = rows[i];
			const u64 parts = r.part[xc::p_classify] + r.part[xc::p_writeback] + r.part[xc::p_unprotect] + r.part[xc::p_protect];
			const u64 other = r.hold > parts ? r.hold - parts : 0;

			std::sort(r.pages, r.pages + r.npages, [](const page_t& a, const page_t& b) { return a.tsc > b.tsc; });
			std::string pages;
			u64 rest = r.pages_other;

			for (u32 j = 0; j < r.npages; j++)
			{
				if (j < 4)
				{
					fmt::append(pages, " 0x%08x %.2f (%u)", r.pages[j].page, per_s(r.pages[j].tsc), r.pages[j].n);
				}
				else
				{
					rest += r.pages[j].tsc;
				}
			}

			rsx_log.notice("vanillad1: RSXWAIT 10s holders: %s: %u faults (write %u; classify only %u, fast path %u, stock %u, stock after a TCWAIT "
				"pre-wait %u, other %u), exclusive hold %.2f ms a second (classify %.2f, write-back %.2f, unprotect %.2f, its page "
				"protection %.2f, other %.2f), max %.3f ms a fault; pages (ms a second):%s, "
				"the rest %.2f",
				static_cast<const char*>(r.name), r.n, r.n_write, r.n_path[xp_classify], r.n_path[xp_fast], r.n_path[xp_stock], r.n_path[xp_stock_tcw],
				r.n_path[xp_other], per_s(r.hold), per_s(r.part[xc::p_classify]), per_s(r.part[xc::p_writeback]), per_s(r.part[xc::p_unprotect]),
				per_s(r.part[xc::p_protect]), per_s(other), static_cast<double>(r.hmax) * ms, pages, per_s(rest));
		}

		if (other_n)
		{
			rsx_log.notice("vanillad1: RSXWAIT 10s holders: other threads: %u faults, exclusive hold %.2f ms a second", other_n, per_s(other_hold));
		}
	}
}

// vanillad1: X548.3 S2 a game thread's fault as a holder of the cache lock: tl_on (rsx::vd1_xc) for the fault's length (the census
// split, SP62=1); at its end the numbers go to vd1_xcl's table. on = false: nothing
struct vd1_xc_fault_t
{
	bool on = false;
	bool census = false;
	bool write = false;
	u32 page = 0;
	u32 path = vd1_xcl::xp_classify;

	vd1_xc_fault_t(u32 address, bool is_writing, bool wanted)
	{
		if (!wanted || rsx::vd1_xc::tl_on) // the RSX thread, SP62 off, or a fault inside a fault's handling: not booked
		{
			return;
		}

		on = true;
		census = rsx::vd1_wait::mode() == 1;
		write = is_writing;
		page = address & ~0xfffu;
		rsx::vd1_xc::reset();
		rsx::vd1_xc::tl_on = true;
	}

	~vd1_xc_fault_t()
	{
		if (!on)
		{
			return;
		}

		rsx::vd1_xc::released(); // a hold still open (none expected)

		if (census)
		{
			vd1_xcl::fold(page, write, path);
		}

		rsx::vd1_xc::tl_on = false;
	}

	vd1_xc_fault_t(const vd1_xc_fault_t&) = delete;
	vd1_xc_fault_t& operator=(const vd1_xc_fault_t&) = delete;
};

bool VKGSRender::on_access_violation(u32 address, bool is_writing)
{
	// vanillad1: X548.3 T2 (modes 3-4; q3, s2_plan constraints 2 and 7): A's own fault never enters the texture cache (A takes
	// no cache lock). It is a stream barrier: B runs everything A posted (A is stopped here, so that is A's place), then runs
	// this fault as its own (is_current_thread() is B: the inline service as today) and answers (vd1_s2::a_fault)
	if (rsx::vd1_halves::threaded() && rsx::vd1_at::is_a()) [[unlikely]]
	{
		return rsx::vd1_s2::a_fault(address, is_writing);
	}

	rsx::vd1_wait::site_tag vd1_st("fault"); // vanillad1: X548.3 build W: the texture cache lock's holder census
	// vanillad1: X548.3 S2: a game thread's fault books its holds of the cache lock (the census split, SP62=1)
	vd1_xc_fault_t vd1_xc(address, is_writing, rsx::vd1_wait::rsxwait_on() && !is_current_thread()); // s2b: the gate at the flip (s2c: SP62=1 only)
	// vanillad1: fault stats (X300.3): VANILLAD1_FAULT_STATS (vd1_fault above), the time from here to each return
	const bool vd1_stats = rsx::vd1_fault_stats_secs() != 0;
	const u64 vd1_t0 = vd1_stats ? utils::get_tsc() : 0;

	rsx::mm_flush(address);

	vk::texture_cache::thrashed_set result;
	{
		const rsx::invalidation_cause cause = is_writing ? rsx::invalidation_cause::deferred_write : rsx::invalidation_cause::deferred_read;
		result = m_texture_cache.invalidate_address(*m_secondary_cb_list.get(), address, cause);
	}

	// vanillad1: fault stats (X300.3): declared after result, so it records before result goes out of scope
	struct vd1_scope_t
	{
		const vk::texture_cache::thrashed_set* r;
		bool on;
		u32 address;
		bool is_writing;
		bool flushing;
		u64 t0;
		u64 flip;
		u64 hs = 0;
		u64 fl = 0;
		bool fast = false;

		~vd1_scope_t()
		{
			if (on) [[unlikely]]
			{
				vd1_fault::record(address, is_writing, *r, flushing, fast, utils::get_tsc() - t0, hs, fl, flip);
			}
		}
	} vd1_scope{ &result, vd1_stats, address, is_writing, result.num_flushable > 0, vd1_t0, int_flip_index };

	if (result.invalidate_samplers)
	{
		std::lock_guard lock(m_sampler_mutex);
		vd1_sdm(vd1_sdm_fault); // vanillad1: X536 build 2 texture (SP61): the mark's source, counted
		m_samplers_dirty.store(true);
	}

	if (!result.violation_handled)
	{
		return zcull_ctrl->on_access_violation(address);
	}

	if (result.num_flushable > 0)
	{
		if (g_fxo->get<rsx::dma_manager>().is_current_thread())
		{
			vd1_xc.path = vd1_xcl::xp_other; // vanillad1: X548.3 S2 census split

			// The offloader thread cannot handle flush requests
			ensure(!(m_queue_status & flush_queue_state::deadlock));

			m_offloader_fault_range = g_fxo->get<rsx::dma_manager>().get_fault_range(is_writing);
			m_offloader_fault_cause = (is_writing) ? rsx::invalidation_cause::write : rsx::invalidation_cause::read;

			g_fxo->get<rsx::dma_manager>().set_mem_fault_flag();
			m_queue_status |= flush_queue_state::deadlock;
			m_eng_interrupt_mask |= rsx::backend_interrupt;

			// Wait for deadlock to clear
			while (m_queue_status & flush_queue_state::deadlock)
			{
				utils::pause();
			}

			if (vd1_stats) // vanillad1: fault stats (X300.3)
			{
				vd1_scope.hs = utils::get_tsc() - vd1_t0;
			}

			g_fxo->get<rsx::dma_manager>().clear_mem_fault_flag();
			return true;
		}

		// vanillad1: fault fast path (X300.3): VANILLAD1_FAULT_FAST. Every section to flush already holds a readback copy (the
		// eager copy at unbind) that the GPU has finished, or finishes within VANILLAD1_FAULT_FAST_WAIT_US once submitted:
		// nothing needs the GPU, so this thread writes it back and unprotects it alone. No flush request: the RSX thread is
		// neither waited for nor parked, and its command buffer is not submitted early. Anything else: the stock path below.
		if (!is_current_thread() && rsx::vd1_fault_fast_covers(utils::address_range32::start_length(address, 1)))
		{
			const u64 vd1_wait = rsx::vd1_fault_fast_wait_us();
			const u64 vd1_tf = vd1_stats ? utils::get_tsc() : 0;

			int vd1_done = 0;

			if (const u32 vd1_gap = vd1::live(vd1::lf::FFLOCK))
			{
				// X301: FFLOCK=<us>: a copy still on the GPU is waited for outside the texture cache's lock, in rounds <us> apart,
				// so the RSX thread (texture binds, the write-back) is not parked behind this thread's wait. The limit is the
				// same (FFWAIT / VANILLAD1_FAULT_FAST_WAIT_US); each round classifies again under the lock if the cache moved.
				const u64 vd1_freq = utils::get_tsc_freq();
				const u64 vd1_per_us = vd1_freq ? vd1_freq / 1'000'000 : 3'000;
				const u64 vd1_limit = vd1_wait * vd1_per_us;
				const u64 vd1_tw0 = utils::get_tsc();

				for (;;)
				{
					vd1_done = m_texture_cache.vd1_flush_all_ready(*m_secondary_cb_list.get(), result,
						[](vk::cached_texture_section& section) { return section.vd1_copy_state(); });

					if (vd1_done != 2)
					{
						break;
					}

					if (utils::get_tsc() - vd1_tw0 > vd1_limit)
					{
						rsx::vd1_ff_stats::g_timeouts++;
						vd1_done = 0;
						break;
					}

					rsx::vd1_ff_stats::g_tries++;
					const u64 vd1_tg = utils::get_tsc();
					while (utils::get_tsc() - vd1_tg < vd1_gap * vd1_per_us)
					{
						utils::pause();
					}
				}
			}
			else
			{
				vd1_done = m_texture_cache.vd1_flush_all_ready(*m_secondary_cb_list.get(), result,
					[vd1_wait](vk::cached_texture_section& section) { return section.vd1_copy_done(vd1_wait); });
			}

			vd1_ff_log();

			if (vd1_done == 1)
			{
				if (vd1_stats)
				{
					vd1_scope.fl = utils::get_tsc() - vd1_tf;
				}

				rsx::vd1_ff_stats::g_fast++;
				vd1_scope.fast = true;
				vd1_xc.path = vd1_xcl::xp_fast; // vanillad1: X548.3 S2 census split
				return true;
			}

			rsx::vd1_ff_stats::g_stock++;
		}

		// vanillad1: X527.14 TCWAIT (live): 1 = copies already submitted are waited for here, outside the exclusive cache lock
		// (another thread before its flush request; the RSX thread below, after its own submit); 2 = check mode: stock runs, a
		// flush_all entered with a copy still running is counted and timed (the lock held across a GPU wait). 0 = stock.
		// X527.14c: build 9f0322e0 measured 1 at -1.5 % (Gatehouse, 100 %). The cause: another thread's pre-wait ran before the
		// stock path's vm::temporary_unlock below, so a PPU (job #1: its 32x1 copies are submitted early with RB32, so the pre-wait
		// engaged) waited milliseconds still holding its vm lock, and every vm::writer_lock (the SPUs' heavy reservation stores)
		// spun on it (it flags each locked PPU with cpu_flag::memory and waits); stock waits only after the unlock. Now 1 unlocks
		// first, and a moved cache tag no longer ends the wait (keep_on_retag). 3 = the RSX thread's pre-wait only.
		const u32 vd1_tcw_mode = vd1::live(vd1::lf::TCWAIT);
		bool vd1_tcw_would = false;
		vd1_xc.path = vd1_xcl::xp_stock; // vanillad1: X548.3 S2 census split

		if (vd1_tcw_mode == 1 && !is_current_thread())
		{
			vm::temporary_unlock(); // as the stock path does before its flush request (a no-op there afterwards)
			const u64 vd1_tw = utils::get_tsc();
			const int vd1_r = m_texture_cache.vd1_tc_prewait(result, vd1_tcw::limit_us, true);
			vd1_tcw::note(vd1_r, false, utils::get_tsc() - vd1_tw);
			vd1_xc.path = vd1_r == 1 ? vd1_xcl::xp_stock_tcw : vd1_xcl::xp_stock; // vanillad1: X548.3 S2 census split
		}

		bool has_queue_ref = false;
		std::function<void()> data_transfer_completed_callback{};
		const u64 vd1_t1 = vd1_stats ? utils::get_tsc() : 0; // vanillad1: fault stats (X300.3): the handshake from here

		if (!is_current_thread()) [[likely]]
		{
			// Always submit primary cb to ensure state consistency (flush pending changes such as image transitions)
			vm::temporary_unlock();

			std::lock_guard lock(m_flush_queue_mutex);

			rsx::vd1_wait::g_flush_addr.store(address, std::memory_order_relaxed); // vanillad1: X548.1 instruments: RSXWAIT's address
			m_flush_requests.post(false);
			m_eng_interrupt_mask |= rsx::backend_interrupt;
			has_queue_ref = true;
		}
		else
		{
			if (vk::is_uninterruptible())
			{
				rsx_log.error("Fault in uninterruptible code!");
			}

			// Flush primary cb queue to sync pending changes (e.g image transitions!)
			flush_command_queue();

			// vanillad1: X527.14 TCWAIT: the RSX thread's own fault (SDPRE's pre-flush of sdsm's depth copy): its copy is
			// submitted now; wait for it before flush_all takes the exclusive lock (X527 fight: ~17 % of the RSX thread in
			// imp_flush's wait under it, the SPUs' faults on the hand-off pages queued behind)
			if (vd1_tcw_mode == 1 || vd1_tcw_mode == 3)
			{
				const u64 vd1_tw = utils::get_tsc();
				const int vd1_r = m_texture_cache.vd1_tc_prewait(result, vd1_tcw::limit_us, true);
				vd1_tcw::note(vd1_r, true, utils::get_tsc() - vd1_tw);
			}
		}

		if (has_queue_ref)
		{
			// Wait for the RSX thread to process request if it hasn't already
			m_flush_requests.producer_wait();

			data_transfer_completed_callback = [&]()
			{
				m_flush_requests.remove_one();
				has_queue_ref = false;
			};
		}

		if (vd1_tcw_mode == 2) // vanillad1: X527.14 TCWAIT check mode: does stock flush_all hold the lock across a GPU wait here?
		{
			vd1_tcw_would = m_texture_cache.vd1_tc_prewait(result, 0) == 3;
		}

		const u64 vd1_t2 = (vd1_stats || vd1_tcw_would) ? utils::get_tsc() : 0; // vanillad1: fault stats (X300.3): the flush from here

		m_texture_cache.flush_all(*m_secondary_cb_list.next(), result, data_transfer_completed_callback);

		if (vd1_tcw_would) // vanillad1: X527.14 TCWAIT check mode
		{
			vd1_tcw::g_would++;
			vd1_tcw::g_would_ticks += utils::get_tsc() - vd1_t2;
		}

		if (vd1_stats) // vanillad1: fault stats (X300.3)
		{
			vd1_scope.hs = vd1_t2 - vd1_t1;
			vd1_scope.fl = utils::get_tsc() - vd1_t2;
		}

		if (has_queue_ref)
		{
			// Release RSX thread if it's still locked
			m_flush_requests.remove_one();
		}
	}

	return true;
}

void VKGSRender::on_invalidate_memory_range(const utils::address_range32 &range, rsx::invalidation_cause cause)
{
	std::lock_guard lock(m_secondary_cb_guard);

	auto data = m_texture_cache.invalidate_range(*m_secondary_cb_list.next(), range, cause);
	AUDIT(data.empty());

	if (cause == rsx::invalidation_cause::unmap)
	{
		if (data.violation_handled)
		{
			m_texture_cache.purge_unreleased_sections();
			{
				std::lock_guard lock(m_sampler_mutex);
				vd1_sdm(vd1_sdm_unmap); // vanillad1: X536 build 2 texture (SP61): the mark's source, counted
				m_samplers_dirty.store(true);
			}
		}

		vk::unmap_dma(range.start, range.length());
	}
}

void VKGSRender::on_semaphore_acquire_wait()
{
	if (m_flush_requests.pending() ||
		(async_flip_requested & flip_request::emu_requested) ||
		(m_queue_status & flush_queue_state::deadlock))
	{
		// vanillad1: X548.1 instruments: this work inside a semaphore or empty-list wait is taken out of it (its own card waits stay card)
		rsx::vd1_wait::scope vd1_ws(rsx::vd1_wait::k_local, 0, rsx::vd1_wait::m_spin);
		do_local_task(rsx::FIFO::state::lock_wait);
	}
}

bool VKGSRender::on_vram_exhausted(rsx::problem_severity severity)
{
	ensure(!vk::is_uninterruptible() && rsx::get_current_renderer()->is_current_thread());

	bool texture_cache_relieved = false;
	if (severity >= rsx::problem_severity::fatal)
	{
		// Hard sync before trying to evict anything. This guarantees no UAF crashes in the driver.
		// As a bonus, we also get a free gc pass
		flush_command_queue(true, true);
		g_fxo->get<vk::driver_manager_thread>().drain();

		if (m_texture_cache.is_overallocated())
		{
			// Evict some unused textures. Do not evict any active references
			std::set<u32> exclusion_list;
			auto scan_array = [&](const auto& texture_array)
			{
				for (auto i = 0ull; i < texture_array.size(); ++i)
				{
					const auto& tex = texture_array[i];
					const auto addr = rsx::get_address(tex.offset(), tex.location());
					exclusion_list.insert(addr);
				}
			};

			scan_array(rsx::vd1_halves::b_file().fragment_textures);
			scan_array(rsx::vd1_halves::b_file().vertex_textures);

			// Hold the secondary lock guard to prevent threads from trying to touch access violation handler stuff
			std::lock_guard lock(m_secondary_cb_guard);

			rsx_log.warning("Texture cache is overallocated. Will evict unnecessary textures.");
			texture_cache_relieved = m_texture_cache.evict_unused(exclusion_list);
		}
	}

	texture_cache_relieved |= m_texture_cache.handle_memory_pressure(severity);
	if (severity == rsx::problem_severity::low)
	{
		// Low severity only handles invalidating unused textures
		return texture_cache_relieved;
	}

	bool surface_cache_relieved = false;
	const auto mem_info = m_device->get_memory_mapping();

	// Check if we need to spill
	if (severity >= rsx::problem_severity::fatal &&                // Only spill for fatal errors
		mem_info.device_local != mem_info.host_visible_coherent && // Do not spill if it is an IGP, there is nowhere to spill to
		m_rtts.is_overallocated())                                 // Surface cache must be over-allocated by the design quota
	{
		// Queue a VRAM spill operation.
		m_rtts.spill_unused_memory();
	}

	// Moderate severity and higher also starts removing stale render target objects
	if (m_rtts.handle_memory_pressure(*m_current_command_buffer, severity))
	{
		surface_cache_relieved = true;
		m_rtts.trim(*m_current_command_buffer, severity);
	}

	const bool any_cache_relieved = (texture_cache_relieved || surface_cache_relieved);
	if (severity < rsx::problem_severity::fatal)
	{
		return any_cache_relieved;
	}

	if (surface_cache_relieved && !m_samplers_dirty)
	{
		// If surface cache was modified destructively, then we must reload samplers touching the surface cache.
		bool invalidate_samplers = false;
		auto scan_array = [&](const auto& texture_array, const auto& sampler_states)
		{
			if (invalidate_samplers)
			{
				return;
			}

			for (auto i = 0ull; i < texture_array.size(); ++i)
			{
				if (texture_array[i].enabled() &&
					sampler_states[i] &&
					sampler_states[i]->upload_context == rsx::texture_upload_context::framebuffer_storage)
				{
					invalidate_samplers = true;
					break;
				}
			}
		};

		scan_array(rsx::vd1_halves::b_file().fragment_textures, fs_sampler_state);
		scan_array(rsx::vd1_halves::b_file().vertex_textures, vs_sampler_state);

		if (invalidate_samplers)
		{
			vd1_sdm(vd1_sdm_pressure); // vanillad1: X536 build 2 texture (SP61): the mark's source, counted
			m_samplers_dirty.store(true);
		}
	}

	// Imminent crash, full GPU sync is the least of our problems
	flush_command_queue(true, true);

	return any_cache_relieved;
}

void VKGSRender::on_descriptor_pool_fragmentation(bool is_fatal)
{
	if (!is_fatal)
	{
		// It is very likely that the release is simply in progress (enqueued)
		m_primary_cb_list.wait_all();
		return;
	}

	// Just flush everything. Unless the hardware is very deficient, this should happen very rarely.
	flush_command_queue(true, true);
}

void VKGSRender::notify_tile_unbound(u32 tile)
{
	//TODO: Handle texture writeback
	if (false)
	{
		u32 addr = rsx::get_address(tiles[tile].offset, tiles[tile].location);
		on_notify_pre_memory_unmapped(addr, tiles[tile].size, *std::make_unique<std::vector<std::pair<u64, u64>>>());
		m_rtts.invalidate_surface_address(addr, false);
	}

	{
		std::lock_guard lock(m_sampler_mutex);
		vd1_sdm(vd1_sdm_tile); // vanillad1: X536 build 2 texture (SP61): the mark's source, counted
		m_samplers_dirty.store(true);
	}
}

void VKGSRender::check_present_status()
{
	while (!m_queued_frames.empty())
	{
		auto ctx = m_queued_frames.front();
		if (!ctx->swap_command_buffer->poke())
		{
			return;
		}

		frame_context_cleanup(ctx);
	}
}

void VKGSRender::set_viewport()
{
	const auto& vd1_r = rsx::vd1_halves::b_file(); // vanillad1: X548.3 T2: B's file in modes 3-4, the global before
	const auto [clip_width, clip_height] = rsx::apply_resolution_scale<true>(
		resolution_scaling_config,
		vd1_r.surface_clip_width(), vd1_r.surface_clip_height());

	const auto zclip_near = vd1_r.clip_min();
	const auto zclip_far = vd1_r.clip_max();

	//NOTE: The scale_offset matrix already has viewport matrix factored in
	m_viewport.x = 0;
	m_viewport.y = 0;
	m_viewport.width = clip_width;
	m_viewport.height = clip_height;

	if (m_device->get_unrestricted_depth_range_support())
	{
		m_viewport.minDepth = zclip_near;
		m_viewport.maxDepth = zclip_far;
	}
	else
	{
		m_viewport.minDepth = 0.f;
		m_viewport.maxDepth = 1.f;
	}

	m_current_command_buffer->flags |= vk::command_buffer::cb_reload_dynamic_state;
	m_graphics_state.clear(rsx::pipeline_state::zclip_config_state_dirty);
}

void VKGSRender::set_scissor(bool clip_viewport)
{
	areau scissor;
	if (get_scissor(scissor, clip_viewport))
	{
		m_scissor.extent.height = scissor.height();
		m_scissor.extent.width = scissor.width();
		m_scissor.offset.x = scissor.x1;
		m_scissor.offset.y = scissor.y1;

		m_current_command_buffer->flags |= vk::command_buffer::cb_reload_dynamic_state;
	}
}

void VKGSRender::bind_viewport()
{
	if (m_graphics_state & rsx::pipeline_state::zclip_config_state_dirty)
	{
		if (m_device->get_unrestricted_depth_range_support())
		{
			m_viewport.minDepth = rsx::vd1_halves::b_file().clip_min();
			m_viewport.maxDepth = rsx::vd1_halves::b_file().clip_max();
		}

		m_graphics_state.clear(rsx::pipeline_state::zclip_config_state_dirty);
	}

	vkCmdSetViewport(*m_current_command_buffer, 0, 1, &m_viewport);
	vkCmdSetScissor(*m_current_command_buffer, 0, 1, &m_scissor);
}

void VKGSRender::on_init_thread()
{
	vk::vd1_cs_rec_set_producer(); // vanillad1: X527 CSREC: this thread encodes the primary chain from its next begin()

	if (m_device == VK_NULL_HANDLE)
	{
		fmt::throw_exception("No Vulkan device was created");
	}

	GSRender::on_init_thread();
	zcull_ctrl.reset(static_cast<::rsx::reports::ZCULL_control*>(this));

	if (g_cfg.video.shadermode == shader_mode::async_with_interpreter ||
		g_cfg.video.shadermode == shader_mode::interpreter_only)
	{
		std::unique_ptr<rsx::shader_loading_dialog> dlg = m_overlay_manager
			? std::make_unique<rsx::shader_loading_dialog_native>(this)
			: std::make_unique<rsx::shader_loading_dialog>();
		m_shader_interpreter.preload(dlg.get());
		dlg->close();
	}

	if (g_cfg.video.shadermode != shader_mode::interpreter_only)
	{
		if (!m_overlay_manager)
		{
			m_frame->hide();
			m_shaders_cache->load(nullptr);
			m_frame->show();
		}
		else
		{
			rsx::shader_loading_dialog_native dlg(this);

			// TODO: Handle window resize messages during loading on GPUs without OUT_OF_DATE_KHR support
			m_shaders_cache->load(&dlg);
		}
	}

	// Now we properly initialize the pipe compiler as per the user's configuration
	if (!g_cfg.video.shader_compiler_threads_count)
	{
		vk::resize_pipe_compiler(g_cfg.video.shader_compiler_threads_count);
	}
}

void VKGSRender::on_exit()
{
	vk::vd1_cs_rec_stop(m_current_command_buffer); // vanillad1: X527 CSREC: replay all; the open buffer and every later one are recorded directly
	GSRender::on_exit();
	vk::destroy_pipe_compiler(); // Ensure no pending shaders being compiled
	zcull_ctrl.release();
}

void VKGSRender::clear_surface(u32 mask)
{
	const auto& vd1_r = rsx::vd1_halves::b_file(); // vanillad1: X548.3 T2: B's file in modes 3-4, the global before
	if (skip_current_frame || swapchain_unavailable) return;

	// If stencil write mask is disabled, remove clear_stencil bit
	if (!vd1_r.stencil_mask()) mask &= ~RSX_GCM_CLEAR_STENCIL_BIT;

	// Ignore invalid clear flags
	if (!(mask & RSX_GCM_CLEAR_ANY_MASK)) return;

	u8 ctx = rsx::framebuffer_creation_context::context_draw;
	if (mask & RSX_GCM_CLEAR_COLOR_RGBA_MASK) ctx |= rsx::framebuffer_creation_context::context_clear_color;
	if (mask & RSX_GCM_CLEAR_DEPTH_STENCIL_MASK) ctx |= rsx::framebuffer_creation_context::context_clear_depth;

	// vanillad1: X527 CFDROP: a depth clear whose scissor covers the whole surface clip (prepare_rtts' depth commit may drop
	// the dead colour section at the same address instead of writing it back)
	{
		const auto& r = vd1_r;
		m_vd1_cfdrop_clear = (mask & RSX_GCM_CLEAR_DEPTH_BIT) && vd1::live(vd1::lf::CFDROP) &&
			r.surface_clip_origin_x() == 0 && r.surface_clip_origin_y() == 0 &&
			r.scissor_origin_x() == 0 && r.scissor_origin_y() == 0 &&
			r.scissor_width() >= r.surface_clip_width() && r.scissor_height() >= r.surface_clip_height();
	}
	init_buffers(rsx::framebuffer_creation_context{ctx});
	m_vd1_cfdrop_clear = false;

	if (!m_graphics_state.test(rsx::rtt_config_valid))
	{
		return;
	}

	//float depth_clear = 1.f;
	u32   stencil_clear = 0;
	u32   depth_stencil_mask = 0;

	std::vector<VkClearAttachment> clear_descriptors;
	VkClearValue depth_stencil_clear_values = {}, color_clear_values = {};

	u16 scissor_x = static_cast<u16>(m_scissor.offset.x);
	u16 scissor_w = static_cast<u16>(m_scissor.extent.width);
	u16 scissor_y = static_cast<u16>(m_scissor.offset.y);
	u16 scissor_h = static_cast<u16>(m_scissor.extent.height);

	const u16 fb_width = m_draw_fbo->width();
	const u16 fb_height = m_draw_fbo->height();

	//clip region
	std::tie(scissor_x, scissor_y, scissor_w, scissor_h) = rsx::clip_region<u16>(fb_width, fb_height, scissor_x, scissor_y, scissor_w, scissor_h, true);
	VkClearRect region = { { { scissor_x, scissor_y }, { scissor_w, scissor_h } }, 0, 1 };

	const bool full_frame = (scissor_w == fb_width && scissor_h == fb_height);
	bool update_color = false, update_z = false;
	auto surface_depth_format = vd1_r.surface_depth_fmt();

	if (auto ds = std::get<1>(m_rtts.m_bound_depth_stencil); mask & RSX_GCM_CLEAR_DEPTH_STENCIL_MASK)
	{
		if (mask & RSX_GCM_CLEAR_DEPTH_BIT)
		{
			u32 max_depth_value = get_max_depth_value(surface_depth_format);

			u32 clear_depth = vd1_r.z_clear_value(is_depth_stencil_format(surface_depth_format));
			float depth_clear = static_cast<float>(clear_depth) / max_depth_value;

			depth_stencil_clear_values.depthStencil.depth = depth_clear;
			depth_stencil_clear_values.depthStencil.stencil = stencil_clear;

			depth_stencil_mask |= VK_IMAGE_ASPECT_DEPTH_BIT;
		}

		if (is_depth_stencil_format(surface_depth_format))
		{
			if (mask & RSX_GCM_CLEAR_STENCIL_BIT)
			{
				u8 clear_stencil = vd1_r.stencil_clear_value();
				depth_stencil_clear_values.depthStencil.stencil = clear_stencil;

				depth_stencil_mask |= VK_IMAGE_ASPECT_STENCIL_BIT;

				if (ds->samples() > 1)
				{
					if (full_frame) ds->stencil_init_flags &= 0xFF;
					ds->stencil_init_flags |= clear_stencil;
				}
			}
		}

		if ((depth_stencil_mask && depth_stencil_mask != ds->aspect()) || !full_frame)
		{
			// At least one aspect is not being cleared or the clear does not cover the full frame
			// Steps to initialize memory are required

			if (ds->state_flags & rsx::surface_state_flags::erase_bkgnd &&  // Needs initialization
				ds->old_contents.empty() && !g_cfg.video.read_depth_buffer) // No way to load data from memory, so no initialization given
			{
				// Only one aspect was cleared. Make sure to memory initialize the other before removing dirty flag
				const auto ds_mask = (mask & RSX_GCM_CLEAR_DEPTH_STENCIL_MASK);
				if (ds_mask == RSX_GCM_CLEAR_DEPTH_BIT && (ds->aspect() & VK_IMAGE_ASPECT_STENCIL_BIT))
				{
					// Depth was cleared, initialize stencil
					depth_stencil_clear_values.depthStencil.stencil = 0xFF;
					depth_stencil_mask |= VK_IMAGE_ASPECT_STENCIL_BIT;
				}
				else if (ds_mask == RSX_GCM_CLEAR_STENCIL_BIT)
				{
					// Stencil was cleared, initialize depth
					depth_stencil_clear_values.depthStencil.depth = 1.f;
					depth_stencil_mask |= VK_IMAGE_ASPECT_DEPTH_BIT;
				}
			}
			else
			{
				// Barrier required before any writes
				vk::vd1_hover::g_draw_state.store(3); // vanillad1: X527.14b HOVER: a partial clear
				ds->write_barrier(*m_current_command_buffer);
				vk::vd1_hover::g_draw_state.store(0);
			}
		}
	}

	if (auto colormask = (mask & RSX_GCM_CLEAR_COLOR_RGBA_MASK))
	{
		if (!m_draw_buffers.empty())
		{
			bool use_fast_clear = (colormask == RSX_GCM_CLEAR_COLOR_RGBA_MASK);;
			u8 clear_a = vd1_r.clear_color_a();
			u8 clear_r = vd1_r.clear_color_r();
			u8 clear_g = vd1_r.clear_color_g();
			u8 clear_b = vd1_r.clear_color_b();

			switch (vd1_r.surface_color())
			{
			case rsx::surface_color_format::x32:
			case rsx::surface_color_format::w16z16y16x16:
			case rsx::surface_color_format::w32z32y32x32:
			{
				//NOP
				colormask = 0;
				break;
			}
			case rsx::surface_color_format::b8:
			{
				rsx::get_b8_clear_color(clear_r, clear_g, clear_b, clear_a);
				colormask = rsx::get_b8_clearmask(colormask);
				use_fast_clear = (colormask & RSX_GCM_CLEAR_RED_BIT);
				break;
			}
			case rsx::surface_color_format::g8b8:
			{
				rsx::get_g8b8_clear_color(clear_r, clear_g, clear_b, clear_a);
				colormask = rsx::get_g8b8_r8g8_clearmask(colormask);
				use_fast_clear = ((colormask & RSX_GCM_CLEAR_COLOR_RG_MASK) == RSX_GCM_CLEAR_COLOR_RG_MASK);
				break;
			}
			case rsx::surface_color_format::r5g6b5:
			{
				rsx::get_rgb565_clear_color(clear_r, clear_g, clear_b, clear_a);
				use_fast_clear = ((colormask & RSX_GCM_CLEAR_COLOR_RGB_MASK) == RSX_GCM_CLEAR_COLOR_RGB_MASK);
				break;
			}
			case rsx::surface_color_format::x1r5g5b5_o1r5g5b5:
			{
				rsx::get_a1rgb555_clear_color(clear_r, clear_g, clear_b, clear_a, 255);
				break;
			}
			case rsx::surface_color_format::x1r5g5b5_z1r5g5b5:
			{
				rsx::get_a1rgb555_clear_color(clear_r, clear_g, clear_b, clear_a, 0);
				break;
			}
			case rsx::surface_color_format::a8b8g8r8:
			case rsx::surface_color_format::x8b8g8r8_o8b8g8r8:
			case rsx::surface_color_format::x8b8g8r8_z8b8g8r8:
			{
				rsx::get_abgr8_clear_color(clear_r, clear_g, clear_b, clear_a);
				colormask = rsx::get_abgr8_clearmask(colormask);
				break;
			}
			default:
			{
				break;
			}
			}

			if (colormask)
			{
				if (!use_fast_clear || !full_frame)
				{
					// If we're not clobber all the memory, a barrier is required
					vk::vd1_hover::g_draw_state.store(3); // vanillad1: X527.14b HOVER: a partial clear
					for (const auto& index : m_rtts.m_bound_render_target_ids)
					{
						m_rtts.m_bound_render_targets[index].second->write_barrier(*m_current_command_buffer);
					}
					vk::vd1_hover::g_draw_state.store(0);
				}

				color_clear_values.color.float32[0] = static_cast<float>(clear_r) / 255;
				color_clear_values.color.float32[1] = static_cast<float>(clear_g) / 255;
				color_clear_values.color.float32[2] = static_cast<float>(clear_b) / 255;
				color_clear_values.color.float32[3] = static_cast<float>(clear_a) / 255;

				if (use_fast_clear)
				{
					for (u32 index = 0; index < m_draw_buffers.size(); ++index)
					{
						clear_descriptors.push_back({ VK_IMAGE_ASPECT_COLOR_BIT, index, color_clear_values });
					}
				}
				else
				{
					color4f clear_color =
					{
						color_clear_values.color.float32[0],
						color_clear_values.color.float32[1],
						color_clear_values.color.float32[2],
						color_clear_values.color.float32[3]
					};

					auto attachment_clear_pass = vk::get_overlay_pass<vk::attachment_clear_pass>();
					attachment_clear_pass->run(*m_current_command_buffer, m_draw_fbo, region.rect, colormask, clear_color, get_render_pass());
				}

				update_color = true;
			}
		}
	}

	if (depth_stencil_mask)
	{
		if ((depth_stencil_mask & VK_IMAGE_ASPECT_STENCIL_BIT) &&
			vd1_r.stencil_mask() != 0xff)
		{
			// Partial stencil clear. Disables fast stencil clear
			auto ds = std::get<1>(m_rtts.m_bound_depth_stencil);
			auto key = vk::get_renderpass_key({ ds });
			auto renderpass = vk::get_renderpass(*m_device, key);

			vk::get_overlay_pass<vk::stencil_clear_pass>()->run(
				*m_current_command_buffer, ds, region.rect,
				depth_stencil_clear_values.depthStencil.stencil,
				vd1_r.stencil_mask(), renderpass);

			depth_stencil_mask &= ~VK_IMAGE_ASPECT_STENCIL_BIT;
		}

		if (depth_stencil_mask)
		{
			clear_descriptors.push_back({ static_cast<VkImageAspectFlags>(depth_stencil_mask), 0, depth_stencil_clear_values });
		}

		update_z = true;
	}

	if (update_color || update_z)
	{
		m_rtts.on_write({ update_color, update_color, update_color, update_color }, update_z);
	}

	if (!clear_descriptors.empty())
	{
		begin_render_pass();
		vkCmdClearAttachments(*m_current_command_buffer, ::size32(clear_descriptors), clear_descriptors.data(), 1, &region);
	}
}

void VKGSRender::flush_command_queue(bool hard_sync, bool do_not_switch)
{
	close_and_submit_command_buffer();

	if (hard_sync)
	{
		rsx::vd1_wait::tag vd1_tag(rsx::vd1_wait::cs_hard_sync); // vanillad1: X548.1 instruments: the card waits of a hard sync

		// wait for the latest instruction to execute
		m_current_command_buffer->reset();

		// Clear all command buffer statuses
		m_primary_cb_list.poke_all();

		// Drain present queue
		// vanillad1: X548.1 instruments: the polls that finished no frame are one wait for the card (a poll that did is cleanup work)
		const bool vd1_drain_on = rsx::vd1_wait::tl_rsx && rsx::vd1_wait::mode() != 2 && !m_queued_frames.empty();
		u64 vd1_drain = 0;
		while (!m_queued_frames.empty())
		{
			const usz vd1_queued = m_queued_frames.size();
			const u64 vd1_t0 = vd1_drain_on ? rsx::vd1_wait::clk() : 0;
			check_present_status();
			if (vd1_drain_on && m_queued_frames.size() == vd1_queued)
			{
				vd1_drain += rsx::vd1_wait::clk() - vd1_t0;
			}
		}
		if (vd1_drain)
		{
			rsx::vd1_wait::add_card(rsx::vd1_wait::cs_drain, rsx::vd1_wait::m_spin, vd1_drain);
		}

		m_flush_requests.clear_pending_flag();
	}

	if (!do_not_switch)
	{
		// Grab next cb in line and make it usable
		// NOTE: Even in the case of a hard sync, this is required to free any waiters on the CB (ZCULL)
		m_current_command_buffer = m_primary_cb_list.next();
		m_current_command_buffer->reset();
	}
	else
	{
		// Special hard-sync where we must preserve the CB. This can happen when an emergency event handler is invoked and needs to flush to hw.
		ensure(hard_sync);
	}

	// Just in case a queued frame holds a ref to this cb, drain the present queue
	check_present_status();

	if (m_occlusion_query_active)
	{
		m_current_command_buffer->flags |= vk::command_buffer::cb_load_occluson_task;
	}

	m_current_command_buffer->begin();
}

// vanillad1: label batching (P9): VANILLAD1_LABEL_BATCH=<n> (read once, logged once; 0 / unset = stock)
static u32 vd1_label_batch_n()
{
	static const u32 s_n = []()
	{
		const char* env = std::getenv("VANILLAD1_LABEL_BATCH");
		const u32 n = env ? static_cast<u32>(std::strtoul(env, nullptr, 10)) : 0u;
		if (n) rsx_log.notice("vanillad1: host labels in batches (VANILLAD1_LABEL_BATCH=%u)", n);
		return n;
	}();
	if (const u32 live_n = vd1::live(vd1::lf::LABEL)) return live_n; // vanillad1: live switch (X302): non-zero overrides the env
	return s_n;
}

// vanillad1: label safety (X421): VANILLAD1_LABEL_SAFE=<bits> (read once, logged once; 0 / unset = P9 as it was)
static u32 vd1_label_max_us()
{
	static const u32 s_us = []()
	{
		const char* env = std::getenv("VANILLAD1_LABEL_MAX_US");
		const u32 us = env ? static_cast<u32>(std::strtoul(env, nullptr, 0)) : 0u;
		return us ? us : 300u;
	}();
	return s_us;
}

static u32 vd1_label_safe()
{
	static const u32 s_safe = []()
	{
		const char* env = std::getenv("VANILLAD1_LABEL_SAFE");
		const u32 v = env ? static_cast<u32>(std::strtoul(env, nullptr, 0)) : 0u;
		if (v) rsx_log.notice("vanillad1: label safety VANILLAD1_LABEL_SAFE=0x%x (1 texture-read unbatched, 2 flush at SET_REFERENCE, 4 age cap %u us, 8 no same-address collapse, 16 NV406E release unbatched, 32 flush at jump/call/return)", v, vd1_label_max_us());
		return v;
	}();
	return s_safe;
}

// vanillad1: label safety (X421): VANILLAD1_LABEL_TRACE=1: the label history, dumped at a self-jump stall (RSX thread only)
static bool vd1_label_trace()
{
	static const bool s_on = []()
	{
		const char* env = std::getenv("VANILLAD1_LABEL_TRACE");
		const bool on = env && *env == '1';
		if (on) rsx_log.notice("vanillad1: label trace on (VANILLAD1_LABEL_TRACE=1): dumped at a self-jump stall");
		return on;
	}();
	return s_on;
}

namespace vd1_lsafe
{
	struct event_t { u64 t; u32 get; u32 type; u32 addr; u32 value; char path; };
	struct flush_t { u64 t; u32 count; u32 get; char why; };
	struct last_t { u32 addr; u32 value; u64 t; char path; };

	static event_t s_ev[512]{};
	static u32 s_ev_n = 0;
	static flush_t s_fl[64]{};
	static u32 s_fl_n = 0;
	static last_t s_last[96]{};
	static u32 s_last_n = 0;
	static u32 s_stalls = 0;
	static u32 s_dumps = 0;

	static u32 vd1_rd32(u32 addr) { return vm::read32(addr); }
}

void VKGSRender::vd1_ltrace(char path, u32 type, u32 addr, u32 value)
{
	using namespace vd1_lsafe;
	const u64 now = get_system_time();
	s_ev[s_ev_n++ % 512] = { now, fifo_ctrl ? fifo_ctrl->get_pos() : 0u, type, addr, value, path };

	if (path == 'J' || path == 'R' || path == 'A')
	{
		return;
	}

	for (u32 i = 0; i < std::min<u32>(s_last_n, 96); i++)
	{
		if (s_last[i].addr == addr)
		{
			s_last[i] = { addr, value, now, path };
			return;
		}
	}

	if (s_last_n < 96)
	{
		s_last[s_last_n++] = { addr, value, now, path };
	}
}

void VKGSRender::vd1_label_note(char kind, u32 a, u32 b)
{
	vd1_ltrace(kind, 0, a, b);
}

void VKGSRender::vd1_label_stall_dump(u32 get, u32 put)
{
	using namespace vd1_lsafe;
	s_stalls++;

	if (!vd1_label_trace() || s_dumps >= 4 || (s_stalls != 1 && s_stalls % 15 != 0))
	{
		return;
	}

	s_dumps++;
	const u64 now = get_system_time();
	rsx_log.warning("vanillad1 lsafe dump %u: stall #%u at io 0x%x, put 0x%x; batch open=%d count=%u age=%llu us; safe=0x%x n=%u; %u events, %u flushes so far",
		s_dumps, s_stalls, get, put, m_vd1_label_cb ? 1 : 0, m_vd1_label_count, m_vd1_label_cb ? now - m_vd1_label_open_t : 0ull,
		m_vd1_label_safe, m_vd1_label_n, s_ev_n, s_fl_n);

	for (u32 i = (s_fl_n > 24 ? s_fl_n - 24 : 0); i < s_fl_n; i++)
	{
		const auto& f = s_fl[i % 64];
		rsx_log.warning("vanillad1 lsafe flush -%llu us why=%c count=%u get=0x%x", now - f.t, f.why, f.count, f.get);
	}

	for (u32 i = (s_ev_n > 96 ? s_ev_n - 96 : 0); i < s_ev_n; i++)
	{
		const auto& e = s_ev[i % 512];
		const bool label = e.path != 'J' && e.path != 'R' && e.path != 'A';
		const u32 mem = (label && vm::check_addr(e.addr)) ? vd1_rd32(e.addr) : 0u;
		rsx_log.warning("vanillad1 lsafe ev -%llu us %c get=0x%x type=0x%x addr=0x%x value=0x%x mem=0x%x", now - e.t, e.path, e.get, e.type, e.addr, e.value, mem);
	}

	for (u32 i = 0; i < std::min<u32>(s_last_n, 96); i++)
	{
		const auto& l = s_last[i];
		const u32 mem = vm::check_addr(l.addr) ? vd1_rd32(l.addr) : 0u;
		rsx_log.warning("vanillad1 lsafe last addr=0x%x wrote=0x%x mem=0x%x%s -%llu us %c", l.addr, l.value, mem, mem != l.value ? " MISMATCH" : "", now - l.t, l.path);
	}

	if (label_addr && vm::check_addr(label_addr, vm::page_readable, 0x1000))
	{
		std::string line;
		for (u32 i = 0; i < 256; i++)
		{
			if (const u32 v = vd1_rd32(label_addr + i * 16))
			{
				fmt::append(line, " %x:%x", i * 16, v);
			}
		}
		rsx_log.warning("vanillad1 lsafe label area 0x%x:%s", label_addr, line);
	}

	if (vm::check_addr(0x019343e8))
	{
		const u32 fence = vd1_rd32(0x019343e8);
		const u32 next = vd1_rd32(0x019343e4);
		rsx_log.warning("vanillad1 lsafe fence *(0x019343e8)=0x%x -> 0x%x; *(0x019343e4)=0x%x -> 0x%x", fence,
			(fence && vm::check_addr(fence)) ? vd1_rd32(fence) : 0u, next, (next && vm::check_addr(next)) ? vd1_rd32(next) : 0u);
	}

	for (u32 s = 0; s < 8; s++)
	{
		idm::select<named_thread<spu_thread>>([&](u32 id, spu_thread& spu)
		{
			const u32 line = spu.raddr ? spu.raddr : (spu.last_getllar_addr != umax ? spu.last_getllar_addr : 0u);
			u32 w[4]{};
			if (s == 0 && line && vm::check_addr(line))
			{
				for (u32 k = 0; k < 4; k++) w[k] = vd1_rd32(line + k * 4);
			}
			rsx_log.warning("vanillad1 lsafe spu s%u id=0x%x pc=0x%x raddr=0x%x getllar=0x%x mfc cmd=0x%x eal=0x%x lsa=0x%x size=0x%x line=%08x %08x %08x %08x",
				s, id, spu.pc, spu.raddr, spu.last_getllar_addr, static_cast<u32>(spu.ch_mfc_cmd.cmd), spu.ch_mfc_cmd.eal, spu.ch_mfc_cmd.lsa,
				static_cast<u32>(spu.ch_mfc_cmd.size), w[0], w[1], w[2], w[3]);
		});

		std::this_thread::sleep_for(std::chrono::milliseconds(2));
	}
}

// vanillad1: label batching (P9): end the open batch: the newest label id, one submit, then the label counts as released
void VKGSRender::vd1_label_flush()
{
	const char vd1_why = m_vd1_flush_why; // vanillad1: X527 C1 (CSUB): a guest waiting on these labels gets them now ('E', 'A')

	if (!m_vd1_label_cb)
	{
		m_vd1_flush_why = '?'; // vanillad1: label safety (X421)
		return;
	}

	if (m_vd1_ltrace) [[unlikely]] // vanillad1: label safety (X421): the flush and why
	{
		auto& f = vd1_lsafe::s_fl[vd1_lsafe::s_fl_n++ % 64];
		f = { get_system_time(), m_vd1_label_count, fifo_ctrl ? fifo_ctrl->get_pos() : 0u, m_vd1_flush_why };
	}
	m_vd1_flush_why = '?';
	m_vd1_batch_naddr = 0;

	rsx::scoped_stat_timer vd1_timer(m_profiler.enabled, m_frame_stats.vd1_lsubmit);
	auto cmd = m_vd1_label_cb;
	m_vd1_label_cb = nullptr;
	m_vd1_label_open = false;
	m_vd1_label_count = 0;

	vkCmdUpdateBuffer(*cmd, m_host_object_data->value, ::offset32(&vk::host_data_t::commands_complete_event), 8, &m_vd1_label_last_id);
	cmd->end();

	vk::queue_submit_t submit_info = { m_device->get_graphics_queue(), nullptr };
	cmd->submit(submit_info);

	if (vd1_why == 'E' || vd1_why == 'A') // vanillad1: X527 C1 (CSUB): the FIFO is empty or the guest acquires: submit now, not on the worker's wake
	{
		vk::vd1_cs_help_drain();
	}

	m_host_dma_ctrl->host_ctx()->on_label_release();
	m_frame_stats.vd1_lbatches++;
}

std::pair<volatile vk::host_data_t*, VkBuffer> VKGSRender::map_host_object_data() const
{
	return { m_host_dma_ctrl->host_ctx(), m_host_object_data->value };
}

// vanillad1: X301: LBAR (live switch): the label batch's same-address rule by a barrier, not a submit; RSX thread only
namespace vd1_lbar_stats
{
	static u32 barriers = 0;
	static u32 dup_flushes = 0;
	static u64 last_ms = 0;
}

static void vd1_lbar_log()
{
	if (!vd1::live(vd1::lf::LBAR))
	{
		return;
	}

	const u64 now = get_system_time() / 1000;
	if (now - vd1_lbar_stats::last_ms < 10'000)
	{
		return;
	}

	vd1_lbar_stats::last_ms = now;
	rsx_log.notice("vanillad1: lbar 10s: LBAR=%u barriers=%u dup_flushes=%u", vd1::live(vd1::lf::LBAR), vd1_lbar_stats::barriers, vd1_lbar_stats::dup_flushes);
	vd1_lbar_stats::barriers = 0;
	vd1_lbar_stats::dup_flushes = 0;
}

// vanillad1: X527 LBLD (live): counters, RSX thread only; one "vanillad1: lbld 10s" line every 10 s while the switch is on
namespace vd1_lbld_stats
{
	static u32 done = 0, would = 0, routed = 0, drains = 0;
	static u64 drain_us = 0, last_ms = 0;
}

// The decision of one release (log line every 10 s), or with is_drain the time a drain =1 would have skipped took
static void vd1_lbld_note(u32 mode, bool is_done, bool is_would, bool is_routed, u64 waited_us, bool is_drain = false)
{
	namespace s = vd1_lbld_stats;

	if (is_drain)
	{
		s::drains++;
		s::drain_us += waited_us;
		return;
	}

	if (is_done) s::done++;
	if (is_would) s::would++;
	if (is_routed) s::routed++;

	const u64 now = get_system_time() / 1000;
	if (!s::last_ms)
	{
		s::last_ms = now;
	}
	else if (now - s::last_ms >= 10'000)
	{
		rsx_log.notice("vanillad1: lbld 10s: LBLD=%u texture-read releases with the loads done %u, older labels still on the card %u, "
			"routed into a batch %u; drains timed %u, %.1f ms", mode, s::done, s::would, s::routed, s::drains, s::drain_us / 1000.);
		s::done = s::would = s::routed = s::drains = 0;
		s::drain_us = 0;
		s::last_ms = now;
	}
}

bool VKGSRender::release_GCM_label(u32 type, u32 address, u32 args)
{
	if (!backend_config.supports_host_gpu_labels)
	{
		return false;
	}

	auto host_ctx = ensure(m_host_dma_ctrl->host_ctx());

	// vanillad1: label batching (P9)
	// vanillad1: label safety (X421): bit 1 keeps texture-read labels, bit 16 NV406E releases out of batches (an open batch is written first,
	// then stock RPCS3 handles the label)
	const u32 vd1_safe = vd1_label_safe();
	m_vd1_label_safe = vd1_safe;
	m_vd1_ltrace = vd1_label_trace();
	const bool vd1_unbatched = ((vd1_safe & 1) && type == NV4097_TEXTURE_READ_SEMAPHORE_RELEASE) || ((vd1_safe & 16) && type == NV406E_SEMAPHORE_RELEASE);
	if (vd1_unbatched && m_vd1_label_cb)
	{
		m_vd1_flush_why = 'T';
		vd1_label_flush();
	}
	const u32 vd1_n = vd1_unbatched ? 0u : vd1_label_batch_n();
	m_vd1_label_n = vd1_label_batch_n();

	// vanillad1: X527 LBLD (live): a texture-read release with every texture load done but older host labels still on the card
	// (stock: spin in drain_label_queue until the card reaches them, then the CPU writes this one: 3.1 % of the RSX thread in the
	// fight, X527) goes into a label batch instead (batching on only, VANILLAD1_LABEL_BATCH / LABEL): its write lands behind those
	// labels in queue order, as the drain's order promises, and the thread does not wait. =2 runs stock and counts the releases
	// =1 would route, with the time their drain took.
	const u32 vd1_lbld = vd1::live(vd1::lf::LBLD);
	const bool vd1_texread_done = type == NV4097_TEXTURE_READ_SEMAPHORE_RELEASE && host_ctx->texture_loads_completed();
	const bool vd1_lbld_would = vd1_lbld && vd1_texread_done && vd1_n && !m_vd1_label_cb && !host_ctx->in_flight_commands_completed();
	const bool vd1_lbld_route = vd1_lbld_would && vd1_lbld == 1;
	const bool vd1_texread_batched = (vd1_n && m_vd1_label_cb && vd1_texread_done) || vd1_lbld_route;
	if (vd1_lbld)
	{
		vd1_lbld_note(vd1_lbld, vd1_texread_done, vd1_lbld_would, vd1_lbld_route, 0);
	}

	if (type == NV4097_TEXTURE_READ_SEMAPHORE_RELEASE && host_ctx->texture_loads_completed() && !vd1_texread_batched)
	{
		// All texture loads already seen by the host GPU
		// Wait for all previously submitted labels to be flushed
		vk::vd1_cs_help_drain(); // vanillad1: X527 C1 (CSUB): the labels' command buffers reach the queue first
		const u64 vd1_d0 = vd1_lbld_would ? get_system_time() : 0; // vanillad1: X527 LBLD=2: the wait =1 would skip
		{ rsx::scoped_stat_timer vd1_timer(m_profiler.enabled, m_frame_stats.vd1_drain); m_host_dma_ctrl->drain_label_queue(); } // vanillad1: RSX timers (P3)
		if (vd1_lbld_would) vd1_lbld_note(vd1_lbld, false, false, false, get_system_time() - vd1_d0, true);
		if (m_vd1_ltrace) [[unlikely]] vd1_ltrace('C', type, address, args); // vanillad1: label safety (X421)
		return false;
	}

	vk::set_dma_label_hint(true); // vanillad1: passthrough labels only (VKDMA.cpp)
	const auto mapping = vk::map_dma(address, 4);
	vk::set_dma_label_hint(false);
	const auto write_data = std::bit_cast<u32, be_t<u32>>(args);

	if (!dynamic_cast<vk::memory_block_host*>(mapping.second->memory.get()))
	{
		// NVIDIA GPUs can disappoint when DMA blocks straddle VirtualAlloc boundaries.
		// Take the L and try the fallback.
		rsx_log.warning("Host label update at 0x%x was not possible.", address);
		m_vd1_flush_why = 'F'; // vanillad1: label safety (X421)
		vd1_label_flush(); // vanillad1: label batching (P9)
		if (m_vd1_ltrace) [[unlikely]] vd1_ltrace('F', type, address, args); // vanillad1: label safety (X421)
		vk::vd1_cs_help_drain(); // vanillad1: X527 C1 (CSUB): the labels' command buffers reach the queue first
		{ rsx::scoped_stat_timer vd1_timer(m_profiler.enabled, m_frame_stats.vd1_drain); m_host_dma_ctrl->drain_label_queue(); } // vanillad1: RSX timers (P3)
		return false;
	}

	// vanillad1: label batching (P9): the label id is taken below, after the batch has been flushed for a primary-path label

	// vanillad1: host label order (L20.2.1): only a texture-read release may overtake the draws
	// still in the primary command buffer; any other label is written behind them.
	// vanillad1: label order opt-in (P4): only with VANILLAD1_LABEL_ORDER=1 (its flushes cost 5.7 ms a frame, P3,
	// and it was not the band's fix); otherwise RPCS3's own condition
	static const bool s_label_order = []()
	{
		const char* env = std::getenv("VANILLAD1_LABEL_ORDER");
		const bool on = env && *env == '1';
		if (on) rsx_log.notice("vanillad1: host labels behind the pending draws (VANILLAD1_LABEL_ORDER=1)");
		return on;
	}();
	// vanillad1: label batching (P9): an open batch counts as released for the texture-load test (it is the newest acquire)
	const u64 vd1_released = m_vd1_label_cb ? host_ctx->last_label_acquire_event : host_ctx->last_label_release2_event;
	const bool vd1_primary = !vd1_texread_batched && (host_ctx->texture_load_request_event > vd1_released ||
		(s_label_order && type != NV4097_TEXTURE_READ_SEMAPHORE_RELEASE));
	// vanillad1: label barrier (X302): E25 on: no barrier for a batched label. Its write goes into a command buffer submitted
	// before the primary, so the barrier orders nothing there and only ends the open render pass.
	if (!(vd1::live(vd1::lf::E25) && vd1_n && !vd1_primary))
	{
		vk::insert_global_memory_barrier(*m_current_command_buffer);
	}
	if (vd1_primary)
	{
		m_vd1_flush_why = 'X'; // vanillad1: label safety (X421)
		vd1_label_flush(); // the primary submit writes commands_complete_event for this label: older ids go first
	}

	// vanillad1: label safety (X421): bit 8, no value of a label is lost inside a batch: an address already in the open batch writes the batch first
	if ((vd1_safe & 8) && vd1_n && !vd1_primary && m_vd1_label_cb &&
		(m_vd1_batch_naddr >= 64 || std::find(m_vd1_batch_addr, m_vd1_batch_addr + m_vd1_batch_naddr, address) != m_vd1_batch_addr + m_vd1_batch_naddr))
	{
		if (vd1::live(vd1::lf::LBAR))
		{
			// X301: LBAR: the batch's earlier writes are ordered before the ones that follow by a transfer barrier in the same
			// command buffer, not by submitting it: a second write to an address lands after the first (bit 8's need: two
			// same-address vkCmdUpdateBuffers with no barrier may land in any order), and the batch stays open
			vk::insert_global_memory_barrier(*m_vd1_label_cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
				VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT);
			m_vd1_batch_naddr = 0;
			vd1_lbar_stats::barriers++;
		}
		else
		{
			m_vd1_flush_why = 'D';
			vd1_label_flush();
			vd1_lbar_stats::dup_flushes++;
		}
	}

	vd1_lbar_log(); // X301: LBAR's counters every 10 s while it is on

	const auto release_event_id = host_ctx->on_label_acquire();
	m_frame_stats.vd1_labels++;

	if (vd1_primary)
	{
		vkCmdUpdateBuffer(*m_current_command_buffer, mapping.second->value, mapping.first, 4, &write_data);
		if (m_vd1_ltrace) [[unlikely]] vd1_ltrace('P', type, address, args); // vanillad1: label safety (X421)
		{ rsx::scoped_stat_timer vd1_timer(m_profiler.enabled, m_frame_stats.vd1_lsubmit); flush_command_queue(); } // vanillad1: RSX timers (P3)
	}
	else if (vd1_n) // vanillad1: label batching (P9): append to the open batch
	{
		if (!m_vd1_label_cb)
		{
			m_vd1_label_cb = m_vd1_label_cb_list.next();
			m_vd1_label_cb->begin();
			m_vd1_label_count = 0;
			m_vd1_label_open = true;
			m_vd1_label_open_t = get_system_time(); // vanillad1: label safety (X421)
			m_vd1_batch_naddr = 0;
		}

		vkCmdUpdateBuffer(*m_vd1_label_cb, mapping.second->value, mapping.first, 4, &write_data);
		m_vd1_label_last_id = release_event_id;
		m_vd1_label_count++;
		if (m_vd1_batch_naddr < 64) m_vd1_batch_addr[m_vd1_batch_naddr++] = address; // vanillad1: label safety (X421)
		if (m_vd1_ltrace) [[unlikely]] vd1_ltrace('B', type, address, args); // vanillad1: label safety (X421)

		if (vd1_n > 1 && m_vd1_label_count >= vd1_n)
		{
			m_vd1_flush_why = 'N'; // vanillad1: label safety (X421)
			vd1_label_flush();
		}
	}
	else
	{
		rsx::scoped_stat_timer vd1_timer(m_profiler.enabled, m_frame_stats.vd1_lsubmit); // vanillad1: label order opt-in (P4): the secondary path too
		auto cmd = m_secondary_cb_list.next();
		cmd->begin();
		vkCmdUpdateBuffer(*cmd, mapping.second->value, mapping.first, 4, &write_data);
		vkCmdUpdateBuffer(*cmd, m_host_object_data->value, ::offset32(&vk::host_data_t::commands_complete_event), 8, &release_event_id);
		cmd->end();

		vk::queue_submit_t submit_info = { m_device->get_graphics_queue(), nullptr };
		cmd->submit(submit_info);

		host_ctx->on_label_release();
		if (m_vd1_ltrace) [[unlikely]] vd1_ltrace('S', type, address, args); // vanillad1: label safety (X421)
	}

	return true;
}

void VKGSRender::on_guest_texture_read(const vk::command_buffer& cmd)
{
	if (!backend_config.supports_host_gpu_labels)
	{
		return;
	}

	// Queue a sync update on the CB doing the load
	auto host_ctx = ensure(m_host_dma_ctrl->host_ctx());
	const auto event_id = host_ctx->on_texture_load_acquire();
	vkCmdUpdateBuffer(cmd, m_host_object_data->value, ::offset32(&vk::host_data_t::texture_load_complete_event), sizeof(u64), &event_id);
}

void VKGSRender::write_barrier(u32 address, u32 range)
{
	ensure(is_current_thread());
	m_rtts.invalidate_range(utils::address_range32::start_length(address, range));
}

void VKGSRender::sync_hint(rsx::FIFO::interrupt_hint hint, rsx::reports::sync_hint_payload_t payload)
{
	rsx::thread::sync_hint(hint, payload);

	if (!(m_current_command_buffer->flags & vk::command_buffer::cb_has_occlusion_task))
	{
		// Occlusion queries not enabled, do nothing
		return;
	}

	// Occlusion test result evaluation is coming up, avoid a hard sync
	switch (hint)
	{
	case rsx::FIFO::interrupt_hint::conditional_render_eval:
	{
		// If a flush request is already enqueued, do nothing
		if (m_flush_requests.pending())
		{
			return;
		}

		// If the result is not going to be read by CELL, do nothing
		const auto ref_addr = static_cast<u32>(payload.address);
		if (!zcull_ctrl->is_query_result_urgent(ref_addr))
		{
			// No effect on CELL behaviour, it will be faster to handle this in RSX code
			return;
		}

		// OK, cell will be accessing the results, probably.
		// Try to avoid flush spam, it is more costly to flush the CB than it is to just upload the vertex data
		// This is supposed to be an optimization afterall.
		const auto now = get_system_time();
		if ((now - m_last_cond_render_eval_hint) > 50)
		{
			// Schedule a sync on the next loop iteration
			m_flush_requests.post(false);
			m_flush_requests.remove_one();
		}

		m_last_cond_render_eval_hint = now;
		break;
	}
	case rsx::FIFO::interrupt_hint::zcull_sync:
	{
		// Check if the required report is synced to this CB
		auto& data = m_occlusion_map[payload.query->driver_handle];

		// NOTE: Currently, a special condition exists where the indices can be empty even with active draw count.
		// This is caused by async compiler and should be removed when ubershaders are added in
		if (!data.is_current(m_current_command_buffer) || data.indices.empty())
		{
			return;
		}

		// Unavoidable hard sync coming up, flush immediately
		// This heavyweight hint should be used with caution
		std::lock_guard lock(m_flush_queue_mutex);
		flush_command_queue();

		if (m_flush_requests.pending())
		{
			// Clear without wait
			m_flush_requests.clear_pending_flag();
		}
		break;
	}
	}
}

void VKGSRender::do_local_task(rsx::FIFO::state state)
{
	// vanillad1: X548.3 T1: B's own work (every caller: on_task, cpu_wait, the acquire's wait, the exit): mode 2's net counts
	// back-half reads outside B (vd1_halves.h; one load and branch otherwise)
	const rsx::vd1_halves::b_scope vd1_bs;

	// vanillad1: label safety (X421): bit 4, an open batch older than VANILLAD1_LABEL_MAX_US is written now
	if (m_vd1_label_cb && (m_vd1_label_safe & 4) && get_system_time() - m_vd1_label_open_t >= vd1_label_max_us()) [[unlikely]]
	{
		m_vd1_flush_why = 'G';
		vd1_label_flush();
	}

	if (rsx::vd1_fault_stats_secs()) [[unlikely]] // vanillad1: fault stats (X300.3)
	{
		vd1_fault::maybe_dump(int_flip_index);

		// vanillad1: X527: why the fault fast path took or declined faults (rsx::vd1_ff_why), every 10 s
		static u64 s_why_last_us = 0;
		if (const u64 now = get_system_time(); now - s_why_last_us >= 10'000'000)
		{
			s_why_last_us = now;
			auto take = [](u32 r) { return static_cast<u32>(rsx::vd1_ff_why::g[r].exchange(0)); };
			namespace w = rsx::vd1_ff_why;
			rsx_log.notice("vanillad1: ff why 10s: ok=%u empty=%u retag_clean=%u retag_stock=%u notsync=%u always=%u range=%u excl_fb=%u notready=%u pending=%u"
				" | copy_done: set=%u done=%u nofence=%u unsubmitted=%u timeout=%u",
				take(w::ok), take(w::empty), take(w::retag_clean), take(w::retag_stock), take(w::notsync), take(w::always), take(w::range),
				take(w::excl_fb), take(w::notready), take(w::pending), take(w::cd_set), take(w::cd_done), take(w::cd_nofence), take(w::cd_unsub),
				take(w::cd_timeout));
		}
	}

	const u64 vd1_now_us = get_system_time(); // vanillad1: X548.3 s2b: one clock read for the 10-s lines (S2 added two; s2c: two lines, EXPWB's gone)
	vd1_tcw::log(vd1_now_us); // vanillad1: X527.14 TCWAIT: its 10-s line
	vd1_xcl::log(vd1_now_us); // vanillad1: X548.3 S2 census split: "RSXWAIT 10s holders" (SP62=1)

	// vanillad1: X527.14b HOVER (live SP2): its 10-s line (vk::vd1_hover, VKRenderTargets.h)
	if (const u32 vd1_hv = vd1::live(vd1::lf::SP2))
	{
		static u64 s_hv_last_us = 0;
		if (const u64 now = get_system_time(); now - s_hv_last_us >= 10'000'000)
		{
			s_hv_last_us = now;
			namespace h = vk::vd1_hover;
			rsx_log.notice("vanillad1: HOVER 10s: SP2=%u surfaces inheriting old contents %llu (sections %llu, from another size %llu); "
				"first use: a read %llu, a draw %llu, a draw with full-surface state %llu, a partial clear %llu, another write %llu",
				vd1_hv, h::g_inherit.exchange(0), h::g_sections.exchange(0), h::g_resized.exchange(0), h::g_read.exchange(0),
				h::g_draw.exchange(0), h::g_draw_full.exchange(0), h::g_clear.exchange(0), h::g_other.exchange(0));
		}
	}

	// vanillad1: X527.14 RB32 (live): its 10-s line (vk::texture_cache::vd1_rb32_stats)
	if (const u32 vd1_rb = vd1::live(vd1::lf::RB32))
	{
		static u64 s_rb_last_us = 0;
		if (const u64 now = get_system_time(); now - s_rb_last_us >= 10'000'000)
		{
			s_rb_last_us = now;
			auto& st = m_texture_cache.vd1_rb32_stats;
			rsx_log.notice("vanillad1: RB32 10s: RB32=%u tiny readback pages queued %u, early submits %u, written back %u, would be written back (2) %u, declined %u",
				vd1_rb, st[0], st[1], st[2], st[3], st[4]);
			for (auto& v : st) v = 0;
		}
	}

	// vanillad1: X527.14 TINYTEX (live): its 10-s line (rsx::vd1_tinytex, texture_cache_utils.h)
	if (const u32 vd1_tt = vd1::live(vd1::lf::TINYTEX))
	{
		static u64 s_tt_last_us = 0;
		if (const u64 now = get_system_time(); now - s_tt_last_us >= 10'000'000)
		{
			s_tt_last_us = now;
			namespace tt = rsx::vd1_tinytex;
			u32 hot = 0;
			std::string hot_list;
			for (const auto& s : tt::g_slot)
			{
				const u64 v = s.load(std::memory_order_relaxed);
				if (static_cast<u32>(v) >= tt::hot_writes)
				{
					hot++;
					if (hot <= 4) fmt::append(hot_list, " 0x%08x", static_cast<u32>(v >> 32));
				}
			}
			rsx_log.notice("vanillad1: TINYTEX 10s: TINYTEX=%u write faults on tiny textures %llu, hot uploads %llu (hash-guarded when 1), "
				"draw re-lookups %llu, found changed %llu; hot bases %u:%s",
				vd1_tt, tt::g_wfaults.exchange(0), tt::g_hot.exchange(0), tt::g_relooks.exchange(0), tt::g_changed.exchange(0), hot, hot_list);
		}
	}

	if (m_queue_status & flush_queue_state::deadlock)
	{
		// Clear offloader deadlock
		// NOTE: It is not possible to handle regular flush requests before this is cleared
		// NOTE: This may cause graphics corruption due to unsynchronized modification
		on_invalidate_memory_range(m_offloader_fault_range, m_offloader_fault_cause);
		m_queue_status.clear(flush_queue_state::deadlock);
	}

	if (m_queue_status & flush_queue_state::flushing)
	{
		// Abort recursive CB submit requests.
		// When flushing flag is already set, only deadlock events may be processed.
		return;
	}
	else if (m_flush_requests.pending())
	{
		if (m_flush_queue_mutex.try_lock())
		{
			rsx::scoped_stat_timer vd1_timer(m_profiler.enabled, m_frame_stats.vd1_flushsvc); // vanillad1: RSX timers (P3)
			// TODO: Determine if a hard sync is necessary
			// Pipeline barriers later may do a better job synchronizing than wholly stalling the pipeline
			flush_command_queue();

			m_flush_requests.clear_pending_flag();
			{
				// vanillad1: X548.1 instruments: the requesting threads' readbacks (their card waits and copies), by the last fault address
				rsx::vd1_wait::scope vd1_ws(rsx::vd1_wait::k_card, rsx::vd1_wait::cs_flush_service, rsx::vd1_wait::m_spin,
					rsx::vd1_wait::g_flush_addr.load(std::memory_order_relaxed));
				m_flush_requests.consumer_wait();
			}
			m_flush_queue_mutex.unlock();
		}
	}
	else if (!vd1_b_in_draw() && state != rsx::FIFO::state::lock_wait) // vanillad1: X548.3 T2: B's own flag in modes 3-4
	{
		if (m_graphics_state & rsx::pipeline_state::framebuffer_reads_dirty)
		{
			//This will re-engage locks and break the texture cache if another thread is waiting in access violation handler!
			//Only call when there are no waiters
			m_texture_cache.do_update();
			m_graphics_state.clear(rsx::pipeline_state::framebuffer_reads_dirty);
		}

		// vanillad1: fault fast path (X300.3): VANILLAD1_FAULT_FAST_WB: eager copies the GPU has finished go to guest memory
		// now (no flush request is pending here), so the CPU's first access to them does not fault
		if (rsx::vd1_fault_fast_wb()) [[unlikely]]
		{
			if (m_texture_cache.vd1_writeback_ready(*m_current_command_buffer,
				[](vk::cached_texture_section& section) { return section.vd1_copy_done(0); }))
			{
				std::lock_guard lock(m_sampler_mutex);
				vd1_sdm(vd1_sdm_fault_wb); // vanillad1: X536 build 2 texture (SP61): the mark's source, counted
				m_samplers_dirty.store(true);
			}
		}

		// vanillad1: X527.14 RB32 (live): the tiny targets' pages, once their copies are done (1 = written back; 2 = counted)
		if (const u32 vd1_rb32 = vd1::live(vd1::lf::RB32))
		{
			if (m_texture_cache.vd1_rb32_writeback(*m_current_command_buffer, vd1_rb32 == 1,
				[](vk::cached_texture_section& section) { return section.vd1_copy_state() == 1; }))
			{
				std::lock_guard lock(m_sampler_mutex);
				vd1_sdm(vd1_sdm_rb32); // vanillad1: X536 build 2 texture (SP61): the mark's source, counted
				m_samplers_dirty.store(true);
			}
		}
	}

	rsx::thread::do_local_task(state);

	switch (state)
	{
	case rsx::FIFO::state::lock_wait:
		// Critical check finished
		return;
	//case rsx::FIFO::state::spinning:
	//case rsx::FIFO::state::empty:
		// We have some time, check the present queue
		//check_present_status();
		//break;
	default:
		break;
	}

	if (m_overlay_manager)
	{
		const auto should_ignore = vd1_b_in_draw() && state != rsx::FIFO::state::empty; // vanillad1: X548.3 T2: B's flag in modes 3-4
		if ((async_flip_requested & flip_request::native_ui) && !should_ignore && !is_stopped())
		{
			flush_command_queue(true);
			rsx::display_flip_info_t info{};
			info.buffer = current_display_buffer;
			flip(info);
		}
	}
}

// vanillad1: X536 PREC (live SP60: 1 use, 2 check; VKGSRender.h, re/notes/X536/builder1.md): the program record. A draw that
// stock sends down load_program's whole step (pipeline bits or the config bit set, no compiled program bound, or another
// topology / restart flag) builds a key from identities made where the content is first read (the fragment program's
// candidate in prefetch_fragment_program, the vertex program's E20 entry, the decoded state interned here, each referenced
// unit's inputs interned) and the words load_program's step reads; a hit writes everything the step would leave and runs
// none of it. Exact by construction: every identity names fixed content (never reused while an entry lives), and where
// stock reads something the step itself does not recompute (the state left by the previous lookup, the fragment program's
// fields when get_current_fragment_program does not run, the units' old dimension bits) the key holds it. Never stored: no
// pipeline, an interpreter, a pipeline still compiling (the program cache's miss flag). Nothing a record names is freed while
// it lives: programs and pipelines are elements of the program cache's maps, never moved, replaced or erased until clear(),
// which empties the record (m_vd1_clear_gen). SP60=2 runs stock after the lookup and compares every field it would write.
namespace
{
	enum vd1_prec_stat : u32
	{
		vd1p_steps, vd1p_hits, vd1p_misses, vd1p_stores, vd1p_no_fp, vd1p_no_vp, vd1p_no_state, vd1p_vtex, vd1p_early, vd1p_gone,
		vd1p_skip, vd1p_refused, vd1p_cmp, vd1p_diff,
		vd1p_f0, // + 0 pipeline, 1 vertex program, 2 fragment program, 3 state, 4 fp ctrl, 5 fp texcoord / mrt / two-sided,
		         // 6 fp texture state, 7 fp texture parameters, 8 vp state, 9 state bits, 10 binding tables
		// vanillad1: X536 record: a miss by its first cause (an identity in its key made since the previous record step: the
		// fragment program's, the vertex program's, a unit's, the state's; else every identity old), and stores over a live entry
		vd1p_mc_fp = vd1p_f0 + 11, vd1p_mc_vp, vd1p_mc_unit, vd1p_mc_state, vd1p_mc_old, vd1p_evict,
		vd1p_no_unit, vd1p_exhausted, // vanillad1: X536 record: not keyed: a unit without an identity; the identities exhausted
		// vanillad1: X536 record (r2), the diagnostic: evicted entries that had hit / never hit; all-old misses whose key was
		// evicted before; all-old misses (not evicted before, check mode) by the word group that differs from the last key of
		// the same (fragment identity, vertex identity) pair, a miss counted in every group that differs
		vd1p_ev_hit, vd1p_ev_nohit, vd1p_old_evicted,
		vd1p_d_path, vd1p_d_state, vd1p_d_topo, vd1p_d_rp, vd1p_d_vp, vd1p_d_fp, vd1p_d_units, vd1p_d_dims, vd1p_d_none, vd1p_d_nopair,
		vd1p_count
	};
	constexpr u32 vd1p_fields = 11;
	static_assert(vd1p_count <= 64); // m_vd1_prec_stats

	// The pipeline state compared and hashed byte for byte, all but cs.pAttachments (a pointer into the object itself, rebased
	// on every copy). Not stock's operator== (it skips the attachments past the count and the multisample state at one
	// sample): an identity names the exact bytes stock would leave. Every copy is a memcpy of a memset start (graphics_pipeline_state).
	usz vd1_props_ptr_offset()
	{
		static const usz s_off = []()
		{
			const vk::pipeline_props p{};
			return static_cast<usz>(reinterpret_cast<const u8*>(&p.state.cs.pAttachments) - reinterpret_cast<const u8*>(&p));
		}();
		return s_off;
	}

	static_assert(sizeof(vk::pipeline_props) % 8 == 0);

	u64 vd1_props_hash(const vk::pipeline_props& p)
	{
		const u8* b = reinterpret_cast<const u8*>(&p);
		const usz skip = vd1_props_ptr_offset();
		u64 h = 0xcbf29ce484222325ull;
		for (usz off = 0; off < sizeof(vk::pipeline_props); off += 8)
		{
			if (off == skip) continue;
			u64 v;
			std::memcpy(&v, b + off, sizeof(v));
			h = (h ^ v) * 0x100000001b3ull;
		}
		h ^= h >> 29;
		return h ? h : 1;
	}

	bool vd1_props_same(const vk::pipeline_props& a, const vk::pipeline_props& b)
	{
		const u8* x = reinterpret_cast<const u8*>(&a);
		const u8* y = reinterpret_cast<const u8*>(&b);
		const usz skip = vd1_props_ptr_offset();
		return std::memcmp(x, y, skip) == 0 &&
			std::memcmp(x + skip + sizeof(void*), y + skip + sizeof(void*), sizeof(vk::pipeline_props) - skip - sizeof(void*)) == 0;
	}

	// 2 bits per unit (texture_dimensions' layout)
	u32 vd1_ext2(u32 mask)
	{
		u32 r = 0;
		for (u32 i = 0; i < 16; i++)
		{
			if (mask & (1u << i)) r |= 3u << (i * 2);
		}
		return r;
	}

	// The m_graphics_state bits load_program's step touches, and what it leaves in them (key word 0: bit 0 the fragment
	// program pipeline bits, 3 the config bit, 5 the previous program an interpreter in async_with_interpreter mode)
	constexpr u32 vd1_prec_bits_mask =
		static_cast<u32>(rsx::pipeline_state::invalidate_pipeline_bits) | static_cast<u32>(rsx::pipeline_state::pipeline_config_dirty) |
		static_cast<u32>(rsx::pipeline_state::fragment_texture_state_dirty) | static_cast<u32>(rsx::pipeline_state::zeta_address_is_cyclic) |
		static_cast<u32>(rsx::pipeline_state::zeta_address_cyclic_barrier) | static_cast<u32>(rsx::pipeline_state::transform_constants_dirty) |
		static_cast<u32>(rsx::pipeline_state::fragment_constants_dirty);

	u32 vd1_prec_predict(u32 g0, u32 path, bool zeta_cyclic, bool any_written)
	{
		u32 g = g0 & ~static_cast<u32>(rsx::pipeline_state::invalidate_pipeline_bits);
		if (path & 1)
		{
			// get_current_fragment_program
			if (any_written) g |= static_cast<u32>(rsx::pipeline_state::fragment_texture_state_dirty);
			const bool was = !!(g0 & static_cast<u32>(rsx::pipeline_state::zeta_address_is_cyclic));
			g &= ~static_cast<u32>(rsx::pipeline_state::zeta_address_is_cyclic);
			if (zeta_cyclic) g |= static_cast<u32>(rsx::pipeline_state::zeta_address_is_cyclic);
			if (was && !zeta_cyclic) g |= static_cast<u32>(rsx::pipeline_state::zeta_address_cyclic_barrier);
		}
		if (path & 8)
		{
			g &= ~static_cast<u32>(rsx::pipeline_state::pipeline_config_dirty);
		}
		if (path & 32)
		{
			// async_with_interpreter: from the interpreter back to a compiled program
			g |= static_cast<u32>(rsx::pipeline_state::transform_constants_dirty) | static_cast<u32>(rsx::pipeline_state::fragment_constants_dirty);
		}
		return g;
	}

	bool vd1_slot_same(const rsx::fragment_program_texture_config::TIU_slot& a, const rsx::fragment_program_texture_config::TIU_slot& b)
	{
		// the fields get_current_fragment_program writes: scale and bias, remap, control; the clamp range only with its bit
		if (std::memcmp(a.scale, b.scale, sizeof(a.scale) + sizeof(a.bias)) != 0 || a.remap != b.remap || a.control != b.control)
		{
			return false;
		}
		return !(a.control & (1u << rsx::texture_control_bits::CLAMP_TEXCOORDS_BIT)) ||
			std::memcmp(a.clamp_min, b.clamp_min, sizeof(a.clamp_min) + sizeof(a.clamp_max)) == 0;
	}

	void vd1_slot_copy(rsx::fragment_program_texture_config::TIU_slot& dst, const rsx::fragment_program_texture_config::TIU_slot& src)
	{
		std::memcpy(dst.scale, src.scale, sizeof(dst.scale) + sizeof(dst.bias)); // scale and bias together, as stock copies them
		dst.remap = src.remap;
		dst.control = src.control;
		if (src.control & (1u << rsx::texture_control_bits::CLAMP_TEXCOORDS_BIT))
		{
			std::memcpy(dst.clamp_min, src.clamp_min, sizeof(dst.clamp_min) + sizeof(dst.clamp_max));
		}
	}
}

u32 VKGSRender::vd1_prec_intern(const vk::pipeline_props& props, u32* slot)
{
	auto& t = *m_vd1_prec;
	const u64 h = vd1_props_hash(props);
	const u32 set = static_cast<u32>((h >> 7) & 511); // vanillad1: X536 record: 512 sets
	u32 pick = 4;
	m_vd1_prec_intern_new = false;
	for (u32 w = 0; w < 4; w++)
	{
		const auto& e = t.props[set * 4 + w];
		if (e.id && e.hash == h && vd1_props_same(e.props, props))
		{
			*slot = set * 4 + w;
			return e.id;
		}
		if (!e.id && pick == 4) pick = w;
	}
	if (pick == 4) pick = t.props_way[set]++ & 3;

	if (t.next_props_id >= 0xffffff00u) [[unlikely]]
	{
		// The identities wrap: every record and every interned state is dropped and the numbering starts again
		t.tag.fill(0);
		for (auto& p : t.props) p.id = 0;
		t.evicted.fill(0); // vanillad1: X536 record (r2): the diagnostic's memories, of keys under the old numbering
		for (auto& p : t.pairs) p.fp = p.vp = 0;
		t.next_props_id = 1;
		m_vd1_prec_props_id = 0;
		m_vd1_prec_props_key = 0; // vanillad1: X536 record
		m_vd1_prec_wraps++;
	}

	auto& e = t.props[set * 4 + pick];
	e.id = t.next_props_id++;
	e.hash = h;
	e.props = props;
	*slot = set * 4 + pick;
	m_vd1_prec_intern_new = true; // vanillad1: X536 record
	return e.id;
}

void VKGSRender::vd1_prec_tick(u32 mode)
{
	static u64 s_last_us = 0; // RSX thread only
	const u64 now = get_system_time();
	if (!s_last_us)
	{
		s_last_us = now;
		return;
	}
	if (now - s_last_us < 10'000'000)
	{
		return;
	}
	s_last_us = now;

	const auto& s = m_vd1_prec_stats;
	rsx_log.notice("vanillad1: PREC 10s: SP60=%u record steps %llu: hits %llu, misses %llu, stores %llu, not stored (no pipeline yet, "
		"interpreter) %llu; not keyed: fp identity %llu, vp identity %llu, state identity %llu, vertex textures %llu; stock's own "
		"\"nothing changed\" %llu, a bound program with config and pipeline bits %llu; entries whose state slot was reused %llu; "
		"fp candidates: hits %u, misses %u, analysis different %u; unit identities kept %u, interned %u, kept without a compare "
		"(no resolve mark) %u; unit intern finds %u; misses by first cause: new fp %llu, new vp %llu, new unit %llu, new state %llu, "
		"all old %llu; stores over a live entry %llu; fp candidate misses into an occupied slot %u, into an empty slot %u; "
		"fp identities found by content %u, new %u; not keyed: unit identity %llu, identities exhausted %llu; "
		"evicted entries that had hit %llu, never hit %llu; all-old misses among recently evicted keys %llu; all-old misses by "
		"the word group that differs from the pair's last key (check mode): path %llu, state %llu, topology / restart %llu, "
		"render pass %llu, vertex %llu, fragment %llu, units %llu, old dimension bits %llu, none %llu, no earlier key %llu",
		mode, s[vd1p_steps], s[vd1p_hits], s[vd1p_misses], s[vd1p_stores], s[vd1p_refused], s[vd1p_no_fp], s[vd1p_no_vp],
		s[vd1p_no_state], s[vd1p_vtex], s[vd1p_early], s[vd1p_skip], s[vd1p_gone],
		m_vd1_prec_fp_stats[0], m_vd1_prec_fp_stats[1], m_vd1_prec_fp_stats[2], m_vd1_prec_unit_stats[0], m_vd1_prec_unit_stats[1],
		m_vd1_prec_unit_stats[2],
		// vanillad1: X536 record: the diagnostic's fields, after the old ones (build1_parse.py reads the line's start)
		m_vd1_prec_unit_stats[4], s[vd1p_mc_fp], s[vd1p_mc_vp], s[vd1p_mc_unit], s[vd1p_mc_state], s[vd1p_mc_old], s[vd1p_evict],
		m_vd1_prec_fp_stats[3], m_vd1_prec_fp_stats[4], m_vd1_prec_fp_stats[5], m_vd1_prec_fp_stats[6],
		s[vd1p_no_unit], s[vd1p_exhausted],
		s[vd1p_ev_hit], s[vd1p_ev_nohit], s[vd1p_old_evicted],
		s[vd1p_d_path], s[vd1p_d_state], s[vd1p_d_topo], s[vd1p_d_rp], s[vd1p_d_vp], s[vd1p_d_fp], s[vd1p_d_units], s[vd1p_d_dims],
		s[vd1p_d_none], s[vd1p_d_nopair]);
	if (mode == 2)
	{
		// vanillad1: X536 merge: "units changed without a resolve mark" is the mark's own check (every unit is compared in
		// SP60=2): anything but 0 means a path changes a unit's inputs without passing a mark, and SP60=1 would be wrong there
		const u64* f = &s[vd1p_f0];
		rsx_log.notice("vanillad1: PREC 10s: SP60=2 check: compared %llu, different %llu (pipeline %llu, vertex program %llu, "
			"fragment program %llu, state %llu, fp ctrl %llu, fp texcoord / mrt / two-sided %llu, fp texture state %llu, "
			"fp texture parameters %llu, vp state %llu, state bits %llu, binding tables %llu); units changed without a resolve mark %u",
			s[vd1p_cmp], s[vd1p_diff], f[0], f[1], f[2], f[3], f[4], f[5], f[6], f[7], f[8], f[9], f[10], m_vd1_prec_unit_stats[3]);
	}

	for (auto& v : m_vd1_prec_stats) v = 0;
	for (auto& v : m_vd1_prec_fp_stats) v = 0;
	for (auto& v : m_vd1_prec_unit_stats) v = 0;
}

// The record step, before stock's: true = a hit was written (load_program returns true); false = stock runs, with what this
// step decoded and compared (ctx), and vd1_prec_end runs after it
bool VKGSRender::vd1_prec_begin(vd1_prec_ctx_t& ctx, VkPrimitiveTopology topology, VkBool32 restart, u32 mode, bool async_interpreter)
{
	ctx.active = true;
	ctx.gstate0 = m_graphics_state.load();

	if (!m_vd1_prec) [[unlikely]]
	{
		m_vd1_prec = std::make_unique<vd1_prec_table_t>();
		m_vd1_prec_clear_gen = m_prog_buffer->m_vd1_clear_gen;
		m_vd1_prec_props_id = 0;
		m_vd1_prec_props_key = 0; // vanillad1: X536 record
	}
	else if (m_vd1_prec_clear_gen != m_prog_buffer->m_vd1_clear_gen) [[unlikely]]
	{
		// The program cache was cleared (its elements and pipelines are gone): all dropped. (X536 record: the identities no
		// longer wrap, they stop at their limit; vd1_prec_exhausted below, so no epoch is followed here.)
		m_vd1_prec->tag.fill(0);
		for (auto& p : m_vd1_prec->props) p.id = 0;
		m_vd1_prec->evicted.fill(0); // vanillad1: X536 record (r2): the diagnostic's memories
		for (auto& p : m_vd1_prec->pairs) p.fp = p.vp = 0;
		m_vd1_prec_clear_gen = m_prog_buffer->m_vd1_clear_gen;
		m_vd1_prec_props_id = 0;
		m_vd1_prec_props_key = 0; // vanillad1: X536 record
	}
	ctx.wraps = m_vd1_prec_wraps;

	auto& st = m_vd1_prec_stats;
	if ((++st[vd1p_steps] & 255) == 0)
	{
		vd1_prec_tick(mode); // the clock read once in 256 steps
	}

	// vanillad1: X536 record: the miss diagnostic's flags: identities made since the previous record step (read and cleared
	// here, so a flag never outlives the step that first carries the new identity)
	const bool born_fp = std::exchange(m_vd1_prec_fp_born, false);
	const bool born_vp = std::exchange(m_vd1_prec_vp_born, false);
	bool born_state = std::exchange(m_vd1_prec_state_born, false);
	m_vd1_prec_unit_born = false;

	// vanillad1: X536 record: the RSX thread's identities ran out (vd1_prec_new_id stops at its limit): nothing is keyed or
	// stored for the rest of the session (identities issued before stay valid, but the record is simply off)
	if (vd1_prec_exhausted()) [[unlikely]]
	{
		st[vd1p_exhausted]++;
		return false;
	}

	const u32 g = ctx.gstate0;
	const bool fdirty = !!(g & static_cast<u32>(rsx::pipeline_state::fragment_program_dirty));
	const bool vdirty = !!(g & static_cast<u32>(rsx::pipeline_state::vertex_program_dirty));
	const bool xdirty = !!(g & static_cast<u32>(rsx::pipeline_state::xform_instancing_state_dirty));
	const bool cdirty = !!(g & static_cast<u32>(rsx::pipeline_state::pipeline_config_dirty));
	const bool bound = m_program && !m_shader_interpreter.is_interpreter(m_program);

	if (cdirty && bound && (fdirty || vdirty || xdirty))
	{
		// stock runs get_current_*_program before its "nothing changed" compare: left to stock (rare: begin() drops the
		// program when a pipeline bit is set; these bits were set after it, by the analysis)
		st[vd1p_skip]++;
		return false;
	}

	// Stock's render pass check, moved in front of get_current_*_program (which neither read the render pass key nor change
	// the programmable-blending bit it tests: an export bit they keep); stock's own check after a miss then finds it done
	if (!!(current_fragment_program.ctrl & RSX_SHADER_CONTROL_PROGRAMMABLE_BLENDING) !=
		vk::renderpass_has_input_attachments(m_current_renderpass_key))
	{
		invalidate_render_pass();
	}

	if (cdirty)
	{
		// Stock's decode, its inputs as stock passes them (none is written by get_current_*_program)
		const vk::vertex_input_assembly_state vertex_state{ topology, restart };
		m_vd1_prec_decoded = vk::decode_rsx_state(
			rsx::back_ctx(), // vanillad1: X548.3 S1: the back half's context
			vertex_state,
			m_rtts.m_bound_depth_stencil.second,
			backend_config,
			static_cast<u8>(m_draw_buffers.size()),
			u8((m_current_renderpass_key >> 16) & 0xF),
			m_device->get_depth_bounds_support(),
			!!(current_fragment_program.ctrl & RSX_SHADER_CONTROL_PROGRAMMABLE_BLENDING));
		m_vd1_prec_decoded.renderpass_key = m_current_renderpass_key;
		ctx.decoded = true;

		if (bound)
		{
			// stock's own compare, made once (stock's step reads ctx.early)
			ctx.early = (m_pipeline_properties == m_vd1_prec_decoded) ? 1 : 2;
			if (ctx.early == 1)
			{
				st[vd1p_early]++;
				return false;
			}
		}
	}

	// The key (VKGSRender.h vd1_prec_key_t, 40 words, unused words 0)
	auto& k = ctx.key;
	std::memset(k.w, 0, sizeof(k.w));
	k.w[0] = (fdirty ? 1u : 0u) | (vdirty ? 2u : 0u) | (xdirty ? 4u : 0u) | (cdirty ? 8u : 0u) | (async_interpreter ? 16u : 0u) |
		((async_interpreter && m_shader_interpreter.is_interpreter(m_prev_program)) ? 32u : 0u);
	k.w[1] = m_vd1_prec_fp_ident;
	k.w[2] = m_vd1_prec_vp_ident;
	if (!k.w[1])
	{
		st[vd1p_no_fp]++;
		return false;
	}
	if (!k.w[2])
	{
		st[vd1p_no_vp]++;
		return false;
	}

	if (cdirty)
	{
		// the decoded state's identity (topology, restart flag and render pass key are inside it)
		u32 slot = 0;
		k.w[3] = vd1_prec_intern(m_vd1_prec_decoded, &slot);
		born_state = m_vd1_prec_intern_new; // vanillad1: X536 record: the miss diagnostic (the previous step's state is not in this key)
	}
	else
	{
		// the state the previous step left, and the three fields stock writes into it. vanillad1: X536 record: that state's
		// identity with those three fields zeroed (m_vd1_prec_props_key): stock replaces exactly them before its lookup
		// (set_primitive_type, enable_primitive_restart, renderpass_key), so two old states equal but for them give the same
		// lookup input, the same validation and the same result; the key holds the three current values (words 4-7)
		k.w[3] = m_vd1_prec_props_key;
		k.w[4] = static_cast<u32>(topology);
		k.w[5] = static_cast<u32>(restart);
		k.w[6] = static_cast<u32>(m_current_renderpass_key);
		k.w[7] = static_cast<u32>(m_current_renderpass_key >> 32);
	}
	if (!k.w[3])
	{
		st[vd1p_no_state]++;
		return false;
	}

	// what get_current_vertex_program leaves (ctrl, output mask, texture state), from its inputs
	if (!vd1_prec_vp_post(&k.w[8]))
	{
		st[vd1p_vtex]++;
		return false;
	}

	if (fdirty)
	{
		// get_current_fragment_program's inputs: its registers and state (6 words), each referenced unit's identity (16), and
		// the old dimension bits of the referenced units it does not write (it clears a unit's other bits, not these)
		vd1_prec_fp_inputs(&k.w[12]);
		// vanillad1: X536 merge: units without a resolve mark keep their identity (SP60=1). X536 record: a referenced unit
		// without an identity (0) would read as an unreferenced one: not keyed
		if (!vd1_prec_unit_ids(&k.w[18], mode))
		{
			st[vd1p_no_unit]++;
			return false;
		}
		const u32 ref = current_fp_metadata.referenced_textures_mask;
		const u32 written = vd1_prec_fp_written_mask();
		k.w[34] = current_fp_texture_state.texture_dimensions & vd1_ext2(ref & ~written);
	}
	else
	{
		// the fragment program's fields as they are (get_current_fragment_program does not run; the searches read them)
		const auto& f = current_fragment_program;
		k.w[12] = f.ctrl;
		k.w[13] = f.texcoord_control_mask;
		k.w[14] = (f.two_sided_lighting ? 1u : 0u) | (f.mrt_buffers_count << 8);
		k.w[15] = f.texture_state.texture_dimensions;
		k.w[16] = u32{f.texture_state.redirected_textures} | (u32{f.texture_state.shadow_textures} << 16);
		k.w[17] = f.texture_state.multisampled_textures;
	}

	u64 h = 0xcbf29ce484222325ull;
	for (const u32 v : k.w) h = (h ^ v) * 0x100000001b3ull;
	h ^= h >> 31;
	if (!h) h = 1;
	ctx.hash = h;
	ctx.keyed = true;

	auto& t = *m_vd1_prec;
	const u32 set = static_cast<u32>(h & 1023);
	u32 found = umax, empty = umax;
	for (u32 w = 0; w < 4; w++)
	{
		const u32 i = set * 4 + w;
		if (t.tag[i] == h && std::memcmp(t.key[i].w, k.w, sizeof(k.w)) == 0)
		{
			found = i;
			break;
		}
		if (!t.tag[i] && empty == umax) empty = i;
	}

	// vanillad1: X536 record (r2), the diagnostic (check mode): the last key seen for this (fragment, vertex) identity pair
	auto* pair = mode == 2 ? &t.pairs[static_cast<u32>(((u64{k.w[1]} * 0x9E3779B97F4A7C15ull) ^ (u64{k.w[2]} * 0xC2B2AE3D27D4EB4Full)) >> 52)] : nullptr;
	const auto note_pair = [&]()
	{
		if (pair)
		{
			pair->fp = k.w[1];
			pair->vp = k.w[2];
			pair->key = k;
		}
	};

	if (found != umax)
	{
		const auto& v = t.val[found];
		ctx.slot = found;
		note_pair();
		if (t.props[v.props_slot].id != v.props_id)
		{
			// the state it left was evicted from the intern table: a miss, the store replaces this entry
			st[vd1p_gone]++;
			return false;
		}

		st[vd1p_hits]++;
		t.flags[found] |= 3; // vanillad1: X536 record (r2): the second chance, and the diagnostic's "had hit"
		if (mode == 1)
		{
			vd1_prec_apply(ctx, v);
			return true;
		}
		ctx.hit = true; // check mode: stock runs, vd1_prec_end compares
		return false;
	}

	st[vd1p_misses]++;
	// vanillad1: X536 record: the miss by its first cause
	const auto cause = born_fp ? vd1p_mc_fp : born_vp ? vd1p_mc_vp : m_vd1_prec_unit_born ? vd1p_mc_unit : born_state ? vd1p_mc_state : vd1p_mc_old;
	st[cause]++;

	// vanillad1: X536 record (r2), the diagnostic: an all-old miss whose key was evicted before (capacity), else (check mode)
	// which word groups differ from the pair's last key
	if (cause == vd1p_mc_old)
	{
		if (t.evicted[h & 16383] == h)
		{
			st[vd1p_old_evicted]++;
		}
		else if (pair)
		{
			if (pair->fp != k.w[1] || pair->vp != k.w[2])
			{
				st[vd1p_d_nopair]++;
			}
			else
			{
				const auto diff = [&](u32 from, u32 to)
				{
					return std::memcmp(&pair->key.w[from], &k.w[from], (to - from) * sizeof(u32)) != 0;
				};
				const bool d[8] = { diff(0, 1), diff(3, 4), diff(4, 6), diff(6, 8), diff(8, 12), diff(12, 18), diff(18, 34), diff(34, 35) };
				bool any = false;
				for (u32 i = 0; i < 8; i++)
				{
					st[vd1p_d_path + i] += d[i];
					any = any || d[i];
				}
				st[vd1p_d_none] += !any;
			}
		}
	}
	note_pair();

	// vanillad1: X536 record (r2): a free way if the set has one; else umax, and the victim is picked at the store
	// (vd1_prec_end), so a miss that is never stored (no pipeline yet, interpreter, still compiling) clears no way's
	// second chance
	ctx.slot = empty;
	return false;
}

// A hit: what stock's step would leave, written (get_current_*_program's fields and bits, the state, both programs and the
// pipeline, the hint as the searches leave it, the miss flag, PGSAME's memory dropped, FPMRU / VPHINT's note, the binding
// tables). Not repeated: the debug overlay's lookup counts, PHASE's timers, a depth texture's error line.
void VKGSRender::vd1_prec_apply(const vd1_prec_ctx_t& ctx, const vd1_prec_val_t& v)
{
	const u32 path = ctx.key.w[0];
	auto& t = *m_vd1_prec;

	// get_current_vertex_program (the values the key holds; unchanged ones when it would not run)
	current_vertex_program.ctrl = ctx.key.w[8];
	current_vertex_program.output_mask = ctx.key.w[9];
	current_vertex_program.texture_state.texture_dimensions = ctx.key.w[10];
	current_vertex_program.texture_state.multisampled_textures = static_cast<u16>(ctx.key.w[11]);

	if (path & 1)
	{
		// get_current_fragment_program
		auto& f = current_fragment_program;
		f.ctrl = v.fp_ctrl;
		f.texcoord_control_mask = v.fp_texcoord;
		f.mrt_buffers_count = v.fp_mrt;
		f.two_sided_lighting = v.fp_two_sided;
		f.texture_state = v.fp_tex_state;

		const u32 ref = v.ref_mask;
		const u32 ref2 = vd1_ext2(ref);
		auto& s = current_fp_texture_state;
		s.texture_dimensions = (s.texture_dimensions & ~ref2) | (v.fp_unit_state.texture_dimensions & ref2);
		s.redirected_textures = static_cast<u16>((s.redirected_textures & ~ref) | (v.fp_unit_state.redirected_textures & ref));
		s.shadow_textures = static_cast<u16>((s.shadow_textures & ~ref) | (v.fp_unit_state.shadow_textures & ref));
		s.multisampled_textures = static_cast<u16>((s.multisampled_textures & ~ref) | (v.fp_unit_state.multisampled_textures & ref));

		for (u32 i = 0; i < 16; i++)
		{
			if (v.written_mask & (1u << i)) vd1_slot_copy(f.texture_params.slots_[i], v.params[i]);
		}
	}

	const u32 bits = vd1_prec_predict(ctx.gstate0, path, v.zeta_cyclic, v.written_mask != 0);
	m_graphics_state.clear(vd1_prec_bits_mask);
	m_graphics_state |= bits & vd1_prec_bits_mask;

	// the state the lookup left (validated); copied only when it is not already the one in place
	if (m_vd1_prec_props_id != v.props_id)
	{
		m_pipeline_properties = t.props[v.props_slot].props;
		m_vd1_prec_props_id = v.props_id;
	}
	m_vd1_prec_props_key = v.props_key; // vanillad1: X536 record: the same state's normalised identity, for the next key
	// vanillad1: X536 merge (review): stock's step always ends with m_vd1_pg_decoded false (the PGSAME block at its end);
	// a hit leaves the same, so the next stock lookup sees what it would after a stock step
	m_vd1_pg_decoded = false;
	m_vd1_pg_valid = false; // PGSAME's previous lookup is not this one

	m_program = v.pipe;
	m_vertex_prog = v.vp;
	m_fragment_prog = v.fp;
	rsx::program_cache_hint_t::cache_vertex_program(&m_program_cache_hint, current_vertex_program, const_cast<VKVertexProgram*>(v.vp));
	rsx::program_cache_hint_t::cache_fragment_program(&m_program_cache_hint, current_fragment_program, const_cast<VKFragmentProgram*>(v.fp));
	m_prog_buffer->vd1_note_record_hit();
	vd1_prog_note(v.vp, v.fp); // X527 FPMRU / VPHINT: what the lookup found

	std::tie(m_vs_binding_table, m_fs_binding_table) = get_binding_table();
}

// After stock's step: the state it left interned (the next step's key reads its identity); a miss stored, a check compared
void VKGSRender::vd1_prec_end(vd1_prec_ctx_t& ctx, u32 /*mode: the same work in both; check mode's ctx.hit compares*/)
{
	auto& t = *m_vd1_prec;
	auto& st = m_vd1_prec_stats;

	// check mode: the record's state against stock's, before the intern below can evict the record's slot
	const bool props_diff = ctx.keyed && ctx.hit && ctx.wraps == m_vd1_prec_wraps &&
		(t.props[t.val[ctx.slot].props_slot].id != t.val[ctx.slot].props_id ||
		!vd1_props_same(m_pipeline_properties, t.props[t.val[ctx.slot].props_slot].props));

	// vanillad1: X536 record: first the state with topology, restart flag and render pass key zeroed (the next key's word 3,
	// see vd1_prec_begin), then the state itself (a hit's copy; interned last so its slot is the likelier to survive)
	{
		vk::pipeline_props norm = m_pipeline_properties;
		norm.state.set_primitive_type(VkPrimitiveTopology{});
		norm.state.enable_primitive_restart(VK_FALSE);
		norm.renderpass_key = 0;
		u32 norm_slot = 0;
		m_vd1_prec_props_key = vd1_prec_intern(norm, &norm_slot);
		m_vd1_prec_state_born = m_vd1_prec_intern_new;
	}
	u32 post_slot = 0;
	m_vd1_prec_props_id = vd1_prec_intern(m_pipeline_properties, &post_slot);

	if (!ctx.keyed || ctx.wraps != m_vd1_prec_wraps)
	{
		return;
	}

	const u32 path = ctx.key.w[0];
	const bool fdirty = !!(path & 1);
	const u32 written = fdirty ? vd1_prec_fp_written_mask() : 0u;

	if (ctx.hit)
	{
		// SP60=2: every field the record would have written, against what stock wrote
		const auto& v = t.val[ctx.slot];
		bool d[vd1p_fields] = {};
		d[0] = m_program != v.pipe;
		d[1] = m_vertex_prog != v.vp;
		d[2] = m_fragment_prog != v.fp;
		d[3] = props_diff;
		if (fdirty)
		{
			const auto& f = current_fragment_program;
			const auto& s = current_fp_texture_state;
			const u32 ref = v.ref_mask;
			const u32 ref2 = vd1_ext2(ref);
			d[4] = f.ctrl != v.fp_ctrl;
			d[5] = f.texcoord_control_mask != v.fp_texcoord || f.mrt_buffers_count != v.fp_mrt || f.two_sided_lighting != v.fp_two_sided;
			d[6] = !(f.texture_state == v.fp_tex_state) || ref != static_cast<u32>(current_fp_metadata.referenced_textures_mask) ||
				((s.texture_dimensions ^ v.fp_unit_state.texture_dimensions) & ref2) ||
				((s.redirected_textures ^ v.fp_unit_state.redirected_textures) & ref) ||
				((s.shadow_textures ^ v.fp_unit_state.shadow_textures) & ref) ||
				((s.multisampled_textures ^ v.fp_unit_state.multisampled_textures) & ref);
			d[7] = written != static_cast<u32>(v.written_mask);
			for (u32 i = 0; i < 16 && !d[7]; i++)
			{
				if (written & (1u << i)) d[7] = !vd1_slot_same(f.texture_params.slots_[i], v.params[i]);
			}
		}
		d[8] = current_vertex_program.ctrl != ctx.key.w[8] || current_vertex_program.output_mask != ctx.key.w[9] ||
			current_vertex_program.texture_state.texture_dimensions != ctx.key.w[10] ||
			static_cast<u32>(current_vertex_program.texture_state.multisampled_textures) != ctx.key.w[11];
		const u32 bits = vd1_prec_predict(ctx.gstate0, path, v.zeta_cyclic, v.written_mask != 0);
		d[9] = ((bits ^ m_graphics_state.load()) & vd1_prec_bits_mask) != 0;
		d[10] = !m_program || m_shader_interpreter.is_interpreter(m_program) || !v.vp || !v.fp ||
			m_vs_binding_table != &v.vp->binding_table || m_fs_binding_table != &v.fp->binding_table;

		st[vd1p_cmp]++;
		bool any = false;
		for (u32 i = 0; i < vd1p_fields; i++)
		{
			st[vd1p_f0 + i] += d[i];
			any = any || d[i];
		}
		st[vd1p_diff] += any;
		return; // the entry stays as stored: a field that keeps differing keeps being counted
	}

	// A miss: stored only for a compiled pipeline found whole (not null, not the interpreter, not still compiling)
	// vanillad1: X536 record: and only with both state identities known (the intern never returns 0; kept as a guard: a
	// value naming identity 0 would pass the hit's slot check against an empty slot)
	if (!m_program || m_shader_interpreter.is_interpreter(m_program) || !m_vertex_prog || !m_fragment_prog ||
		m_prog_buffer->check_cache_missed() || !m_vd1_prec_props_id || !m_vd1_prec_props_key)
	{
		st[vd1p_refused]++;
		return;
	}

	// vanillad1: X536 record (r2): the victim, picked here at the store: a free way found by the lookup, else second chance
	// (the set's pointer passes a way that hit since its last pass, clearing that bit, and takes the first that did not; at
	// most 5 steps: after 4 cleared bits the fifth way has none). The lookup's slot index is still valid here: between
	// vd1_prec_begin and this function nothing stores into the record table (stores are made only here, one per
	// load_program, on the RSX thread); the table is emptied only in vd1_prec_begin or by an intern wrap, and a wrap makes
	// ctx.wraps differ, which returned above before any store.
	if (ctx.slot == umax)
	{
		const u32 set = static_cast<u32>(ctx.hash & 1023);
		u32 pick = umax;
		for (u32 n = 0; n < 5 && pick == umax; n++)
		{
			const u32 i = set * 4 + (t.way[set]++ & 3);
			if (t.flags[i] & 1)
			{
				t.flags[i] = static_cast<u8>(t.flags[i] & ~1u);
			}
			else
			{
				pick = i;
			}
		}
		ctx.slot = pick;
	}

	auto& v = t.val[ctx.slot];
	v.pipe = m_program;
	v.vp = m_vertex_prog;
	v.fp = m_fragment_prog;
	v.props_id = m_vd1_prec_props_id;
	v.props_slot = post_slot;
	v.props_key = m_vd1_prec_props_key; // vanillad1: X536 record
	if (fdirty)
	{
		const auto& f = current_fragment_program;
		v.fp_ctrl = f.ctrl;
		v.fp_texcoord = f.texcoord_control_mask;
		v.fp_mrt = f.mrt_buffers_count;
		v.fp_two_sided = f.two_sided_lighting;
		v.zeta_cyclic = m_graphics_state.test(rsx::zeta_address_is_cyclic);
		v.ref_mask = static_cast<u16>(current_fp_metadata.referenced_textures_mask);
		v.written_mask = static_cast<u16>(written);
		v.fp_tex_state = f.texture_state;
		v.fp_unit_state = current_fp_texture_state;
		for (u32 i = 0; i < 16; i++)
		{
			if (written & (1u << i)) v.params[i] = f.texture_params.slots_[i];
		}
	}
	else
	{
		v.written_mask = 0;
		v.ref_mask = 0;
		v.zeta_cyclic = false;
	}
	// vanillad1: X536 record: a store over a live entry with another key (an eviction; a reused-slot miss rewrites its own key)
	if (t.tag[ctx.slot] && std::memcmp(t.key[ctx.slot].w, ctx.key.w, sizeof(ctx.key.w)) != 0)
	{
		st[vd1p_evict]++;
		// vanillad1: X536 record (r2), the diagnostic: did the evicted entry ever hit; its hash kept for the "evicted before" count
		st[(t.flags[ctx.slot] & 2) ? vd1p_ev_hit : vd1p_ev_nohit]++;
		t.evicted[t.tag[ctx.slot] & 16383] = t.tag[ctx.slot];
	}
	t.key[ctx.slot] = ctx.key;
	t.tag[ctx.slot] = ctx.hash;
	t.flags[ctx.slot] = 0; // vanillad1: X536 record (r2)
	st[vd1p_stores]++;
}

bool VKGSRender::load_program()
{
	const auto shadermode = g_cfg.video.shadermode.get();

	// TODO: EXT_dynamic_state should get rid of this sillyness soon (kd)
	const auto vertex_state = vk::decode_vertex_input_assembly_state();

	// vanillad1: X536 rungs 41-43 (SP57; re/notes/X536/design.md): at the rung's point load_program sets m_vd1_rung_stop and
	// returns true; end() (VKDraw.cpp) drops the draw. Every return of this function while the rung is 41-43 stops (a draw
	// that needs none of the step passes the rung's point trivially). At a stop the pipeline bits this call found set
	// (invalidate_pipeline_bits, pipeline_config_dirty) are set again, so the next full draw runs the step again (end() reads
	// SP57 once and this function again: a stop it did not expect, or a rung it read and this did not, stay safe) and
	// end()'s vd1_ladder_drop puts m_program back from m_prev_program as for rungs 1-4. m_program, m_vertex_prog and
	// m_fragment_prog are left as they were at entry.
	const u32 vd1_rung = vd1::live(vd1::lf::SP57);
	const bool vd1_r4x = vd1_rung >= 41 && vd1_rung <= 43;
	const u32 vd1_bits0 = m_graphics_state.load() & (rsx::pipeline_state::invalidate_pipeline_bits | rsx::pipeline_state::pipeline_config_dirty);
	const auto vd1_rung_stop = [&]()
	{
		m_graphics_state |= vd1_bits0;
		m_vd1_rung_stop = true;
		return true;
	};

	// vanillad1: X536 PREC (live SP60; vd1_prec_begin below): not with the rungs 41-43, not in interpreter-only mode. Off, the
	// identity of m_pipeline_properties is forgotten (stock may change the properties without interning them).
	const u32 vd1_prec = (vd1_r4x || shadermode == shader_mode::interpreter_only) ? 0u : vd1::live(vd1::lf::SP60);
	if (!vd1_prec)
	{
		m_vd1_prec_props_id = 0;
		m_vd1_prec_props_key = 0; // vanillad1: X536 record
	}
	vd1_prec_ctx_t vd1_pctx;
	if (vd1_prec &&
		((m_graphics_state & (rsx::pipeline_state::invalidate_pipeline_bits | rsx::pipeline_state::pipeline_config_dirty)) ||
		!m_program || m_shader_interpreter.is_interpreter(m_program) ||
		m_pipeline_properties.state.ia.topology != vertex_state.primitive ||
		m_pipeline_properties.state.ia.primitiveRestartEnable != vertex_state.restart_index_enabled))
	{
		// The draws stock sends down its whole step (below the early return): the record, then stock on a miss
		if (vd1_prec_begin(vd1_pctx, vertex_state.primitive, vertex_state.restart_index_enabled, vd1_prec,
			shadermode == shader_mode::async_with_interpreter))
		{
			return true;
		}
	}

	if (m_graphics_state & rsx::pipeline_state::invalidate_pipeline_bits)
	{
		const u64 vd1_ph_t = m_vd1_ph_on ? utils::get_tsc() : 0; // vanillad1: X527.14p PHASE
		get_current_fragment_program(fs_sampler_state);
		ensure(current_fragment_program.valid);

		get_current_vertex_program(vs_sampler_state);

		m_graphics_state.clear(rsx::pipeline_state::invalidate_pipeline_bits);
		if (m_vd1_ph_on) m_vd1_ph_inner[1] += utils::get_tsc() - vd1_ph_t;
	}
	else if (!(m_graphics_state & rsx::pipeline_state::pipeline_config_dirty) &&
		m_program &&
		m_pipeline_properties.state.ia.topology == vertex_state.primitive &&
		m_pipeline_properties.state.ia.primitiveRestartEnable == vertex_state.restart_index_enabled)
	{
		if (!m_shader_interpreter.is_interpreter(m_program)) [[ likely ]]
		{
			if (vd1_r4x) [[unlikely]] return vd1_rung_stop(); // vanillad1: X536 rungs 41-43
			return true;
		}

		if (shadermode == shader_mode::interpreter_only)
		{
			if (vd1_r4x) [[unlikely]] return vd1_rung_stop(); // vanillad1: X536 rungs 41-43

			m_program = m_shader_interpreter.get(
				m_pipeline_properties,
				current_fp_metadata,
				current_vp_metadata,
				current_vertex_program.ctrl,
				current_fragment_program.ctrl);

			std::tie(m_vs_binding_table, m_fs_binding_table) = get_binding_table();
			return true;
		}
	}

	// vanillad1: X536 rung 41: after get_current_fragment_program / get_current_vertex_program
	if (vd1_rung == 41) [[unlikely]]
	{
		return vd1_rung_stop();
	}

	if (!!(current_fragment_program.ctrl & RSX_SHADER_CONTROL_PROGRAMMABLE_BLENDING) !=
		vk::renderpass_has_input_attachments(m_current_renderpass_key))
	{
		invalidate_render_pass();
	}

	auto &vertex_program = current_vertex_program;
	auto &fragment_program = current_fragment_program;

	if (m_graphics_state & rsx::pipeline_state::pipeline_config_dirty)
	{
		// vanillad1: X536 PREC: the record step decoded this draw's state already (the same call, same inputs: nothing it
		// reads changes between there and here); stock's compare is not made twice
		vk::pipeline_props properties = vd1_pctx.decoded ? m_vd1_prec_decoded : vk::decode_rsx_state(
			rsx::back_ctx(), // vanillad1: X548.3 S1: the back half's context
			vertex_state,
			m_rtts.m_bound_depth_stencil.second,
			backend_config,
			static_cast<u8>(m_draw_buffers.size()),
			u8((m_current_renderpass_key >> 16) & 0xF),
			m_device->get_depth_bounds_support(),
			!!(current_fragment_program.ctrl & RSX_SHADER_CONTROL_PROGRAMMABLE_BLENDING)
		);

		properties.renderpass_key = m_current_renderpass_key;
		if (m_program &&
			!m_shader_interpreter.is_interpreter(m_program) &&
			(vd1_pctx.early ? vd1_pctx.early == 1 : m_pipeline_properties == properties))
		{
			// Nothing changed
			if (vd1_r4x) [[unlikely]] return vd1_rung_stop(); // vanillad1: X536 rungs 41-43 (42's point: after the compare)
			return true;
		}

		// Fallthrough
		m_pipeline_properties = properties;
		m_graphics_state.clear(rsx::pipeline_state::pipeline_config_dirty);
		m_vd1_pg_decoded = true; // vanillad1: X527.14n PGSAME: the properties were built again
	}
	else
	{
		// Update primitive type and restart index. Note that this is not needed with EXT_dynamic_state
		m_pipeline_properties.state.set_primitive_type(vertex_state.primitive);
		m_pipeline_properties.state.enable_primitive_restart(vertex_state.restart_index_enabled);
		m_pipeline_properties.renderpass_key = m_current_renderpass_key;
	}

	// vanillad1: X536 rung 42: after the state decode and its compare
	if (vd1_rung == 42) [[unlikely]]
	{
		return vd1_rung_stop();
	}

	const auto* vd1_vp0 = m_vertex_prog; // vanillad1: X536 rung 43: put back at its stop
	const auto* vd1_fp0 = m_fragment_prog;
	m_vertex_prog = nullptr;
	m_fragment_prog = nullptr;

	if (shadermode != shader_mode::interpreter_only) [[likely]]
	{
		vk::enter_uninterruptible();

		if (g_cfg.video.debug_overlay)
		{
			m_frame_stats.program_cache_lookups_total += 2;
			if (m_program_cache_hint.has_fragment_program())
			{
				m_frame_stats.program_cache_lookups_ellided++;
			}
			if (m_program_cache_hint.has_vertex_program())
			{
				m_frame_stats.program_cache_lookups_ellided++;
			}
		}

		// vanillad1: X527.14n PGSAME (live SP45): are the properties passed now those of the previous lookup, byte for byte?
		// Only the decode path above replaces them; the other path sets the topology, the restart flag and the render pass,
		// compared here; and the lookup's validation ANDs the fragment program's output masks into them in place, so the
		// previous lookup must have changed nothing there. Stock still decides everything else (see program_state_cache).
		const u32 vd1_pg = vd1::live(vd1::lf::SP45);
		const auto& vd1_ia = m_pipeline_properties.state.ia;
		const auto& vd1_att = m_pipeline_properties.state.att_state;
		if (vd1_pg)
		{
			m_prog_buffer->m_vd1_pg_same = m_vd1_pg_valid && !m_vd1_pg_decoded && vd1_ia.topology == m_vd1_pg_topology &&
				vd1_ia.primitiveRestartEnable == m_vd1_pg_restart && m_pipeline_properties.renderpass_key == m_vd1_pg_rp;
		}
		const u32 vd1_masks_before[4] = { vd1_att[0].colorWriteMask, vd1_att[1].colorWriteMask, vd1_att[2].colorWriteMask, vd1_att[3].colorWriteMask };

		// Load current program from cache
		const u64 vd1_ph_t = m_vd1_ph_on ? utils::get_tsc() : 0; // vanillad1: X527.14p PHASE
		m_prog_buffer->m_vd1_ph_on = m_vd1_ph_on;
		m_prog_buffer->m_vd1_stop_after_search = vd1_rung == 43; // vanillad1: X536 rung 43
		const auto vd1_found = m_prog_buffer->get_graphics_pipeline(
			&m_program_cache_hint,
			vertex_program,
			fragment_program,
			m_pipeline_properties,
			shadermode != shader_mode::recompiler, true);
		if (m_prog_buffer->m_vd1_search_stopped) [[unlikely]]
		{
			// vanillad1: X536 rung 43: stopped after the two program searches (ProgramStateCache.h); their result is not used
			m_prog_buffer->m_vd1_search_stopped = false;
			m_prog_buffer->m_vd1_stop_after_search = false;
			m_vertex_prog = vd1_vp0;
			m_fragment_prog = vd1_fp0;
			m_prog_buffer->m_vd1_pg_would = nullptr;
			m_prog_buffer->m_vd1_pg_same = false; // PGSAME's flag is read by the lookup past the stop: not left set
			m_vd1_pg_valid = false;
			vk::leave_uninterruptible();
			return vd1_rung_stop();
		}
		m_prog_buffer->m_vd1_stop_after_search = false;
		std::tie(m_program, m_vertex_prog, m_fragment_prog) = vd1_found;
		if (m_vd1_ph_on) // vanillad1: X527.14p PHASE: a lookup that missed the pipeline map built (or queued) one
		{
			m_vd1_ph_inner[m_prog_buffer->check_cache_missed() ? 3 : 2] += utils::get_tsc() - vd1_ph_t;
		}

		// vanillad1: X527.14n PGSAME: record this lookup (a pipeline only), check mode, the 10-s line
		if (vd1_pg)
		{
			auto& pc = *m_prog_buffer;
			if (pc.m_vd1_pg_would && pc.m_vd1_pg_would != m_program) pc.m_vd1_pg_stats[3]++;
			pc.m_vd1_pg_would = nullptr;

			const bool vd1_noop = vd1_masks_before[0] == vd1_att[0].colorWriteMask && vd1_masks_before[1] == vd1_att[1].colorWriteMask &&
				vd1_masks_before[2] == vd1_att[2].colorWriteMask && vd1_masks_before[3] == vd1_att[3].colorWriteMask;
			m_vd1_pg_valid = m_program && m_vertex_prog && m_fragment_prog && vd1_noop;
			pc.m_vd1_pg_pipe = m_vd1_pg_valid ? m_program : nullptr;
			pc.m_vd1_pg_vp = m_vertex_prog ? m_vertex_prog->id : umax;
			pc.m_vd1_pg_fp = m_fragment_prog ? m_fragment_prog->id : umax;
			m_vd1_pg_topology = vd1_ia.topology;
			m_vd1_pg_restart = vd1_ia.primitiveRestartEnable;
			m_vd1_pg_rp = m_pipeline_properties.renderpass_key;

			static u64 s_pg_last_us = 0;
			if (const u64 now = get_system_time(); now - s_pg_last_us >= 10'000'000)
			{
				s_pg_last_us = now;
				rsx_log.notice("vanillad1: PGSAME 10s: SP45=%u lookups with the previous lookup's properties %u, hits (the same programs) %u, "
					"misses %u, check mismatches %u", vd1_pg, pc.m_vd1_pg_stats[0], pc.m_vd1_pg_stats[1], pc.m_vd1_pg_stats[2], pc.m_vd1_pg_stats[3]);
				for (auto& v : pc.m_vd1_pg_stats) v = 0;
			}
		}
		else
		{
			m_vd1_pg_valid = false;
		}
		m_vd1_pg_decoded = false;

		vd1_prog_note(m_vertex_prog, m_fragment_prog); // vanillad1: X527 FPMRU / VPHINT: what the lookup found

		// vanillad1: X527.14n VPCMEMO (live SP46): its 10-s line (program_state_cache::m_vd1_vc_stats)
		if (const u32 vd1_vc = vd1::live(vd1::lf::SP46))
		{
			static u64 s_vc_last_us = 0;
			if (const u64 now = get_system_time(); now - s_vc_last_us >= 10'000'000)
			{
				s_vc_last_us = now;
				auto& st = m_prog_buffer->m_vd1_vc_stats;
				rsx_log.notice("vanillad1: VPCMEMO 10s: SP46=%u vertex program searches by content %u, memo hits %u, misses %u, check mismatches %u",
					vd1_vc, st[0], st[1], st[2], st[3]);
				for (auto& v : st) v = 0;
			}
		}

		// vanillad1: X527.14m FPCMEMO (live SP39): its 10-s line (program_state_cache::m_vd1_fc_stats)
		if (const u32 vd1_fc = vd1::live(vd1::lf::SP39))
		{
			static u64 s_fc_last_us = 0;
			if (const u64 now = get_system_time(); now - s_fc_last_us >= 10'000'000)
			{
				s_fc_last_us = now;
				auto& st = m_prog_buffer->m_vd1_fc_stats;
				rsx_log.notice("vanillad1: FPCMEMO 10s: SP39=%u fragment program searches by content %u, memo hits %u, misses %u, check mismatches %u",
					vd1_fc, st[0], st[1], st[2], st[3]);
				for (auto& v : st) v = 0;
			}
		}

		// vanillad1: X527.14d PWIDE (live SP4): its 10-s line (program_state_cache::m_vd1_pw_stats)
		if (const u32 vd1_pw = vd1::live(vd1::lf::SP4))
		{
			static u64 s_pw_last_us = 0;
			if (const u64 now = get_system_time(); now - s_pw_last_us >= 10'000'000)
			{
				s_pw_last_us = now;
				auto& st = m_prog_buffer->m_vd1_pw_stats;
				rsx_log.notice("vanillad1: PWIDE 10s: SP4=%u pipeline lookups with both programs known %u, memo hits %u, misses %u, "
					"check mismatches %u, same key as the previous lookup %u",
					vd1_pw, st[0], st[1], st[2], st[3], st[4]);
				for (auto& v : st) v = 0;
			}
		}

		vk::leave_uninterruptible();

		if (m_prog_buffer->check_cache_missed())
		{
			// Notify the user with HUD notification
			if (g_cfg.misc.show_shader_compilation_hint)
			{
				if (m_overlay_manager)
				{
					rsx::overlays::show_shader_compile_notification();
				}
			}
		}
	}
	else
	{
		if (vd1_rung == 43) [[unlikely]] // vanillad1: X536 rung 43 (interpreter only: no search to stop after)
		{
			m_vertex_prog = vd1_vp0;
			m_fragment_prog = vd1_fp0;
			return vd1_rung_stop();
		}
		m_program = nullptr;
	}

	if (shadermode == shader_mode::async_with_interpreter || shadermode == shader_mode::interpreter_only)
	{
		const bool is_interpreter = !m_program;
		const bool was_interpreter = m_shader_interpreter.is_interpreter(m_prev_program);

		// First load the next program if not available
		if (!m_program)
		{
			m_program = m_shader_interpreter.get(
				m_pipeline_properties,
				current_fp_metadata,
				current_vp_metadata,
				current_vertex_program.ctrl,
				current_fragment_program.ctrl);

			// Program has changed, reupload
			m_interpreter_state = rsx::invalidate_pipeline_bits;
		}

		// If swapping between interpreter and recompiler, we need to adjust some flags to reupload data as needed.
		if (is_interpreter != was_interpreter)
		{
			// Always reupload transform constants when going between interpreter and recompiler
			m_graphics_state |= rsx::transform_constants_dirty;

			// Always reload fragment constansts when moving from interpreter back to recompiler.
			if (was_interpreter)
			{
				m_graphics_state |= rsx::fragment_constants_dirty;
			}
		}
	}

	if (m_program)
	{
		std::tie(m_vs_binding_table, m_fs_binding_table) = get_binding_table();
	}
	else
	{
		m_vs_binding_table = nullptr;
		m_fs_binding_table = nullptr;
	}

	// vanillad1: X536 PREC: the properties stock left interned, then the record stored (a miss) or compared (check mode)
	if (vd1_pctx.active)
	{
		vd1_prec_end(vd1_pctx, vd1_prec);
	}

	return m_program != nullptr;
}

// vanillad1: X527.17i BINDSKIP (live SP43). load_program_env binds 7-8 buffers a draw; most are the very binds it made the
// draw before (DYNUBO's windows move rarely). A bind is skipped when this call site's last bind was for the same program
// and binding, with the same buffer, offset, range and resource id, and the binding's stamp (descriptor_table_t, renewed on
// every write to the slot or to its dynamic offset and when the slots are reset; one counter for all programs, so a new
// program at an old address never matches) still equals the one taken after that bind: then the slot and its dynamic
// offset hold exactly what this bind would store, and bind_uniform would return without a change. 1 = skip; 2 = check:
// the bind is made anyway and a skip that would have been wrong (the stamp moved: the bind changed something) is counted.
// SP40's clauses: patch_transform_constants binds the constants window between subdraws with bind_uniform itself; a change
// moves that binding's stamp, so the next draw's bind of site 5 is not skipped (the two cannot disagree).
namespace
{
	struct vd1_bindskip_stats
	{
		u64 binds = 0, skipped = 0, checked = 0, wrong = 0;
		u64 last_us = 0;
	} s_vd1_bs;
}

void VKGSRender::vd1_bind_buffer(u32 site, const VkDescriptorBufferInfoEx& info, u32 set, u32 binding)
{
	const u32 mode = vd1::live(vd1::lf::SP43);
	if (!mode)
	{
		m_program->bind_uniform(info, set, binding);
		return;
	}

	auto& s = s_vd1_bs;
	auto& memo = m_vd1_bind_memo[site];
	s.binds++;

	const u64 stamp_now = m_program->vd1_slot_stamp(set, binding);
	const bool same = stamp_now && memo.stamp == stamp_now && memo.program == m_program && memo.set == set && memo.binding == binding &&
		memo.buffer == info.buffer && memo.offset == info.offset && memo.range == info.range && memo.resource == info.resourceId;

	if (same && mode == 1)
	{
		s.skipped++;
	}
	else
	{
		m_program->bind_uniform(info, set, binding);
		const u64 stamp_after = m_program->vd1_slot_stamp(set, binding);
		if (same)
		{
			s.checked++;
			s.wrong += stamp_after != stamp_now;
		}
		memo = { m_program, set, binding, info.buffer, info.offset, info.range, info.resourceId, stamp_after };
	}

	if ((s.binds & 4095) == 0)
	{
		if (const u64 now = get_system_time(); !s.last_us)
		{
			s.last_us = now;
		}
		else if (now - s.last_us >= 10'000'000)
		{
			rsx_log.notice("vanillad1: BINDSKIP 10s: SP43=%u buffer binds %llu, skipped %llu; check: would skip %llu, of them wrongly %llu",
				mode, s.binds, s.skipped, s.checked, s.wrong);
			s = {};
			s.last_us = now;
		}
	}
}

void VKGSRender::load_program_env()
{
	if (!m_program)
	{
		fmt::throw_exception("Unreachable right now");
	}

	const auto& ctx = REGS(rsx::back_ctx());
	const auto& gpu_limits = m_device->gpu().get_limits();

	const u32 fragment_constants_size = current_fp_metadata.program_constants_buffer_length;
	const bool is_interpreter = m_shader_interpreter.is_interpreter(m_program);

	const bool update_transform_constants = !!(m_graphics_state & rsx::pipeline_state::transform_constants_dirty);
	const bool update_fragment_constants = !!(m_graphics_state & rsx::pipeline_state::fragment_constants_dirty);
	const bool update_vertex_env = !!(m_graphics_state & rsx::pipeline_state::vertex_state_dirty);
	const bool update_fragment_env = !!(m_graphics_state & rsx::pipeline_state::fragment_state_dirty);
	bool update_fragment_texture_env = !!(m_graphics_state & rsx::pipeline_state::fragment_texture_state_dirty); // vanillad1: X515.2 may set it
	const bool update_instruction_buffers = (!!m_interpreter_state && is_interpreter);
	const bool update_raster_env = (ctx->polygon_stipple_enabled() && !!(m_graphics_state & rsx::pipeline_state::polygon_stipple_pattern_dirty));
	const bool update_instancing_data = ctx->current_draw_clause.is_trivial_instanced_draw;

	if (update_vertex_env)
	{
		// Vertex state. Note, we're now on std430 alignment here, not hardware alignment.
		// Use the bulk allocator here
		const auto mem = m_vertex_env_allocator->alloc();
		auto buf = m_vertex_env_ring_info.map<char>(mem, 96);

		m_draw_processor.fill_scale_offset_data(buf, false);
		m_draw_processor.fill_user_clip_data(buf + 64);
		*(reinterpret_cast<u32*>(buf + 68)) = ctx->transform_branch_bits();
		*(reinterpret_cast<f32*>(buf + 72)) = ctx->point_size() * resolution_scaling_config.scale_factor();
		*(reinterpret_cast<f32*>(buf + 76)) = ctx->clip_min();
		*(reinterpret_cast<f32*>(buf + 80)) = ctx->clip_max();

		m_vertex_env_ring_info.unmap();
		m_vertex_env_dynamic_offset = mem;

		m_vertex_env_buffer_info = m_vertex_env_ring_info.window<256>(m_vertex_env_dynamic_offset, 96, gpu_limits.maxUniformBufferRange);
		m_vertex_env_dynamic_offset -= m_vertex_env_buffer_info.offset;
	}

	if (update_instancing_data)
	{
		// Combines transform load + instancing lookup table
		const auto alignment = m_device->gpu().get_limits().minStorageBufferOffsetAlignment;
		usz indirection_table_offset = 0;
		usz constants_data_table_offset = 0;

		rsx::io_buffer indirection_table_buf([&](usz size) -> std::pair<void*, usz>
		{
			indirection_table_offset = m_instancing_buffer_ring_info.alloc<1>(utils::align(size, alignment));
			return std::make_pair(m_instancing_buffer_ring_info.map(indirection_table_offset, size), size);
		});

		rsx::io_buffer constants_array_buf([&](usz size) -> std::pair<void*, usz>
		{
			constants_data_table_offset = m_instancing_buffer_ring_info.alloc<1>(utils::align(size, alignment));
			return std::make_pair(m_instancing_buffer_ring_info.map(constants_data_table_offset, size), size);
		});

		const auto bound_vertex_prog = m_shader_interpreter.is_interpreter(m_program) ? nullptr : m_vertex_prog;
		m_draw_processor.fill_constants_instancing_buffer(indirection_table_buf, constants_array_buf, bound_vertex_prog);
		m_instancing_buffer_ring_info.unmap();

		m_instancing_indirection_buffer_info = { *m_instancing_buffer_ring_info.heap, indirection_table_offset, indirection_table_buf.size() };
		m_instancing_constants_array_buffer_info = { *m_instancing_buffer_ring_info.heap, constants_data_table_offset, constants_array_buf.size() };
	}
	else if (update_transform_constants)
	{
		// Transform constants
		usz mem_offset = 0;
		auto alloc_storage = [&](usz size) -> std::pair<void*, usz>
		{
			mem_offset = m_transform_constants_allocator->alloc_bytes(size);
			return std::make_pair(m_transform_constants_ring_info.map(mem_offset, size), size);
		};

		auto io_buf = rsx::io_buffer(alloc_storage);
		upload_transform_constants(io_buf);

		if (!io_buf.empty())
		{
			m_transform_constants_ring_info.unmap();
			m_xform_constants_dynamic_offset = mem_offset;

			m_vertex_constants_buffer_info = m_transform_constants_ring_info.window<16>(m_xform_constants_dynamic_offset, io_buf.size(), gpu_limits.maxUniformBufferRange);
			m_xform_constants_dynamic_offset -= m_vertex_constants_buffer_info.offset;
		}
	}

	if (update_fragment_constants && !m_shader_interpreter.is_interpreter(m_program))
	{
		// Fragment constants
		if (fragment_constants_size)
		{
			m_fragment_constants_dynamic_offset = m_fragment_constants_allocator->alloc_bytes(fragment_constants_size);
			auto buf = m_fragment_constants_ring_info.map(m_fragment_constants_dynamic_offset, fragment_constants_size);

			m_prog_buffer->fill_fragment_constants_buffer({ reinterpret_cast<float*>(buf), fragment_constants_size },
				*ensure(m_fragment_prog), current_fragment_program, true);

			if (vk::vd1_shadow::on()) // vanillad1: X515.2: a scaled shadow depth's texel constant at the host size
			{
				vk::vd1_shadow::patch_constants(reinterpret_cast<f32*>(buf), fragment_constants_size / sizeof(f32), current_fp_metadata.referenced_textures_mask);
			}

			m_fragment_constants_ring_info.unmap();

			m_fragment_constants_buffer_info = m_fragment_constants_ring_info.window<16>(m_fragment_constants_dynamic_offset, fragment_constants_size, gpu_limits.maxUniformBufferRange);
			m_fragment_constants_dynamic_offset -= m_fragment_constants_buffer_info.offset;
		}
	}

	if (update_fragment_env)
	{
		m_fragment_env_dynamic_offset = m_fragment_env_ring_info.static_alloc<32>();
		auto buf = m_fragment_env_ring_info.map(m_fragment_env_dynamic_offset, 32);

		m_draw_processor.fill_fragment_state_buffer(buf, current_fragment_program);
		m_fragment_env_ring_info.unmap();

		m_fragment_env_buffer_info = m_fragment_env_ring_info.window<32>(m_fragment_env_dynamic_offset, 32, gpu_limits.maxUniformBufferRange);
		m_fragment_env_dynamic_offset -= m_fragment_env_buffer_info.offset;
	}

	// vanillad1: X515.2: a unit whose texel constant moved to the host size reads its UN coordinates at the host size too
	if (vk::vd1_shadow::on() && vk::vd1_shadow::apply_scale(current_fragment_program.texture_params, current_fp_metadata.referenced_textures_mask))
	{
		update_fragment_texture_env = true;
	}

	if (update_fragment_texture_env)
	{
		m_texture_parameters_dynamic_offset = m_fragment_texture_params_ring_info.static_alloc<256, 768>();
		auto buf = m_fragment_texture_params_ring_info.map(m_texture_parameters_dynamic_offset, 768);

		current_fragment_program.texture_params.write_to(buf, current_fp_metadata.referenced_textures_mask);
		m_fragment_texture_params_ring_info.unmap();

		m_fragment_texture_params_buffer_info = m_fragment_texture_params_ring_info.window<768>(m_texture_parameters_dynamic_offset, 768, gpu_limits.maxUniformBufferRange);
		m_texture_parameters_dynamic_offset -= m_fragment_texture_params_buffer_info.offset;
	}

	if (update_raster_env)
	{
		m_stipple_array_dynamic_offset = m_raster_env_ring_info.static_alloc<128>();
		auto buf = m_raster_env_ring_info.map(m_stipple_array_dynamic_offset, 128);

		std::memcpy(buf, ctx->polygon_stipple_pattern(), 128);
		m_raster_env_ring_info.unmap();

		m_graphics_state.clear(rsx::pipeline_state::polygon_stipple_pattern_dirty);
	}

	if (update_instruction_buffers)
	{
		if (m_interpreter_state & rsx::vertex_program_dirty)
		{
			// Attach vertex buffer data
			const auto vp_block_length = current_vp_metadata.ucode_length + 16;
			auto vp_mapping = m_vertex_instructions_buffer.alloc<256>(vp_block_length);
			auto vp_buf = static_cast<u8*>(m_vertex_instructions_buffer.map(vp_mapping, vp_block_length));

			auto vp_config = reinterpret_cast<u32*>(vp_buf);
			vp_config[0] = current_vertex_program.base_address;
			vp_config[1] = current_vertex_program.entry;
			vp_config[2] = current_vertex_program.output_mask;
			vp_config[3] = ctx->two_side_light_en()? 1u: 0u;

			std::memcpy(vp_buf + 16, current_vertex_program.data.data(), current_vp_metadata.ucode_length);
			m_vertex_instructions_buffer.unmap();

			m_vertex_instructions_buffer_info = { *m_vertex_instructions_buffer.heap, vp_mapping, vp_block_length };
		}

		if (m_interpreter_state & rsx::fragment_program_dirty)
		{
			// Attach fragment buffer data
			const auto fp_block_length = current_fp_metadata.program_ucode_length + 16;
			auto fp_mapping = m_fragment_instructions_buffer.alloc<256>(fp_block_length);
			auto fp_buf = static_cast<u8*>(m_fragment_instructions_buffer.map(fp_mapping, fp_block_length));

			// Control mask
			const auto control_masks = reinterpret_cast<u32*>(fp_buf);
			control_masks[0] = ctx->shader_control();
			control_masks[1] = current_fragment_program.texture_state.texture_dimensions;

			std::memcpy(fp_buf + 16, current_fragment_program.get_data(), current_fragment_program.ucode_length);
			m_fragment_instructions_buffer.unmap();

			m_fragment_instructions_buffer_info = { *m_fragment_instructions_buffer.heap, fp_mapping, fp_block_length };
		}
	}

	// vanillad1: X527.17i BINDSKIP (live SP43): each bind through vd1_bind_buffer (site 0..11), skipped when it is the bind this
	// site made last for the same program and binding, with the same buffer, offset, range and resource, and the binding's
	// stamp unchanged since (nothing else wrote the slot or its dynamic offset: patch_transform_constants, emit_geometry ...)
	vd1_bind_buffer(0, m_vertex_env_buffer_info, vk::glsl::binding_set_index_vertex, m_vs_binding_table->context_buffer_location);
	vd1_bind_buffer(1, m_vertex_layout_stream_info, vk::glsl::binding_set_index_vertex, m_vs_binding_table->vertex_buffers_location + 2);
	vd1_bind_buffer(2, m_fragment_env_buffer_info, vk::glsl::binding_set_index_fragment, m_fs_binding_table->context_buffer_location);
	vd1_bind_buffer(3, m_fragment_texture_params_buffer_info, vk::glsl::binding_set_index_fragment, m_fs_binding_table->tex_param_location);
	vd1_bind_buffer(4, m_raster_env_buffer_info, vk::glsl::binding_set_index_fragment, m_fs_binding_table->polygon_stipple_params_location);

	if (m_vs_binding_table->cbuf_location != umax)
	{
		vd1_bind_buffer(5, m_vertex_constants_buffer_info, vk::glsl::binding_set_index_vertex, m_vs_binding_table->cbuf_location);
	}

	if (m_shader_interpreter.is_interpreter(m_program))
	{
		vd1_bind_buffer(6, m_vertex_instructions_buffer_info, vk::glsl::binding_set_index_vertex, m_shader_interpreter.get_vertex_instruction_location());
		vd1_bind_buffer(7, m_fragment_instructions_buffer_info, vk::glsl::binding_set_index_fragment, m_shader_interpreter.get_fragment_instruction_location());
	}
	else if (m_fs_binding_table->cbuf_location != umax)
	{
		vd1_bind_buffer(11, m_fragment_constants_buffer_info, vk::glsl::binding_set_index_fragment, m_fs_binding_table->cbuf_location);
	}

	if (vk::emulate_conditional_rendering())
	{
		const vk::buffer& predicate = m_cond_render_buffer ? *m_cond_render_buffer : *vk::get_scratch_buffer(*m_current_command_buffer, 4, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_ACCESS_NONE);
		const u32 offset = cond_render_ctrl.hw_cond_active ? 0 : 4;
		vd1_bind_buffer(8, { predicate, offset, 4 }, vk::glsl::binding_set_index_vertex, m_vs_binding_table->cr_pred_buffer_location);
	}

	// vanillad1: flatten repeat draws (P8): a vertex program without instancing bindings (it reads no constants) has nothing to bind
	if ((current_vertex_program.ctrl & RSX_SHADER_CONTROL_INSTANCED_CONSTANTS) &&
		m_vs_binding_table->instanced_lut_buffer_location != umax && m_vs_binding_table->instanced_cbuf_location != umax)
	{
		vd1_bind_buffer(9, m_instancing_indirection_buffer_info, vk::glsl::binding_set_index_vertex, m_vs_binding_table->instanced_lut_buffer_location);
		vd1_bind_buffer(10, m_instancing_constants_array_buffer_info, vk::glsl::binding_set_index_vertex, m_vs_binding_table->instanced_cbuf_location);
	}

	// Clear flags
	rsx::flags32_t handled_flags =
		rsx::pipeline_state::fragment_state_dirty |
		rsx::pipeline_state::vertex_state_dirty |
		rsx::pipeline_state::fragment_texture_state_dirty;

	if (!update_instancing_data)
	{
		handled_flags |= rsx::pipeline_state::transform_constants_dirty;
	}

	if (update_fragment_constants && !m_shader_interpreter.is_interpreter(m_program))
	{
		handled_flags |= rsx::pipeline_state::fragment_constants_dirty;
	}

	if (m_shader_interpreter.is_interpreter(m_program))
	{
		ensure(m_vertex_constants_buffer_info.range >= 468 * 16);
	}

	m_graphics_state.clear(handled_flags);
}

std::pair<const vs_binding_table_t*, const fs_binding_table_t*> VKGSRender::get_binding_table() const
{
	ensure(m_program);

	if (!m_shader_interpreter.is_interpreter(m_program))
	{
		return { &m_vertex_prog->binding_table, &m_fragment_prog->binding_table };
	}

	const auto& [vs, fs] = m_shader_interpreter.get_shaders();
	ensure(vs && fs, "Invalid interpreter configuration");
	return { &vs->binding_table, &fs->binding_table };
}

bool VKGSRender::is_current_program_interpreted() const
{
	return m_program && m_shader_interpreter.is_interpreter(m_program);
}

void VKGSRender::upload_transform_constants(const rsx::io_buffer& buffer)
{
	const bool is_interpreter = m_shader_interpreter.is_interpreter(m_program);
	const usz transform_constants_size = (is_interpreter || m_vertex_prog->has_indexed_constants) ? 8192 : m_vertex_prog->constant_ids.size() * 16;

	if (transform_constants_size)
	{
		buffer.reserve(transform_constants_size);
		auto buf = buffer.data();

		const auto constant_ids = (transform_constants_size == 8192)
			? std::span<const u16>{}
			: std::span<const u16>(m_vertex_prog->constant_ids);
		m_draw_processor.fill_vertex_program_constants_data(buf, constant_ids);
	}
}

namespace
{
	// vanillad1: X536 build 2 geometry (SP63, vd1_vxenv.h): the bytes stock writes into a record (the nine header words and
	// the attribute pair of every input the vertex program references), compared
	bool vd1_vx_masked_equal(const u8* a, const u8* b, u16 mask)
	{
		if (std::memcmp(a, b, vd1_vxenv::c_header_words * 4u) != 0)
		{
			return false;
		}

		for (u32 i = 0; i < 16u; i++)
		{
			if (((mask >> i) & 1u) && std::memcmp(a + 40u + 8u * i, b + 40u + 8u * i, 8u) != 0)
			{
				return false;
			}
		}

		return true;
	}

	// vanillad1: X536 build 2 geometry: the record's layout part (which inputs, each pair's first word, the second word's three
	// flag bits; not the 29-bit offset): what a per-layout template would hold. Never 0 (0 marks an empty table slot).
	u64 vd1_vx_layout_key(const u8* rec, u16 mask)
	{
		u64 h = 0xcbf29ce484222325ull ^ mask;
		for (u32 i = 0; i < 16u; i++)
		{
			if (!((mask >> i) & 1u))
			{
				continue;
			}

			u32 w[2];
			std::memcpy(w, rec + 40u + 8u * i, 8u);
			h = (h ^ w[0]) * 0x100000001b3ull;
			h = (h ^ (w[1] & 0xe0000000u) ^ (i << 8)) * 0x100000001b3ull;
		}
		return h | 1u;
	}

	// vanillad1: X536 build 2 geometry (SP63 2 and 4): what changed from the draw before, by field group; whether the whole
	// record repeats (the draw before, or one of the last eight, in this frame: the only repeats mode 1 could take); the
	// layouts (same as the draw before; a 256-slot table by key: hits, new, slots taken over)
	void vd1_vx_count(const vd1_vxenv::record_t& rec, u16 mask, u64 frame, const void* program)
	{
		auto& g = vd1_vxenv::g_state;
		auto& s = g.s;
		s.counted++;

		if (g.prev_valid)
		{
			u32 h[vd1_vxenv::c_header_words];
			u32 p[vd1_vxenv::c_header_words];
			std::memcpy(h, rec.b, sizeof(h));
			std::memcpy(p, g.prev.b, sizeof(p));

			if (h[0] != p[0] || h[1] != p[1]) s.chg_base++;
			if (h[2] != p[2]) s.chg_draw_id++;
			if (h[3] != p[3]) s.chg_xform++;
			if (h[4] != p[4]) s.chg_vsctx++;
			if (h[5] != p[5]) s.chg_fsconst++;
			if (h[6] != p[6]) s.chg_fsctx++;
			if (h[7] != p[7]) s.chg_texbase++;
			if (h[8] != p[8]) s.chg_stipple++;

			if (mask != g.prev_mask)
			{
				s.chg_mask++;
				s.chg_attr_fixed++;
				s.chg_attr_offset++;
			}
			else
			{
				bool fixed = false, offset = false;
				for (u32 i = 0; i < 16u; i++)
				{
					if (!((mask >> i) & 1u))
					{
						continue;
					}

					u32 w[2], pw[2];
					std::memcpy(w, rec.b + 40u + 8u * i, 8u);
					std::memcpy(pw, g.prev.b + 40u + 8u * i, 8u);
					fixed = fixed || w[0] != pw[0] || (w[1] & 0xe0000000u) != (pw[1] & 0xe0000000u);
					offset = offset || (w[1] & 0x1fffffffu) != (pw[1] & 0x1fffffffu);
				}
				if (fixed) s.chg_attr_fixed++;
				if (offset) s.chg_attr_offset++;
			}

			if (g.prev_frame == frame && std::memcmp(rec.b, g.prev.b, vd1_vxenv::c_record_bytes) == 0)
			{
				s.same_record++;
			}
		}

		bool in_recent = false;
		for (u32 k = 0; k < vd1_vxenv::c_recent && !in_recent; k++)
		{
			in_recent = g.recent_frame[k] == frame && std::memcmp(rec.b, g.recent[k].b, vd1_vxenv::c_record_bytes) == 0;
		}
		if (in_recent) s.same_recent++;
		g.recent[g.recent_next] = rec;
		g.recent_frame[g.recent_next] = frame;
		g.recent_next = (g.recent_next + 1u) % vd1_vxenv::c_recent;

		const u64 key = vd1_vx_layout_key(rec.b, mask);
		if (g.prev_valid && key == g.prev_layout) s.same_layout++;
		auto& slot = g.layouts[key >> 56];
		if (slot.key == key)
		{
			s.layout_hits++;
			slot.draws++;
		}
		else
		{
			if (slot.key) s.layout_evicted++;
			slot.key = key;
			slot.draws = 1;
			s.layout_new++;
		}

		if (program != g.prev_program) s.program_changed++;
		g.prev_program = program;

		g.prev = rec;
		g.prev_frame = frame;
		g.prev_mask = mask;
		g.prev_valid = true;
		g.prev_layout = key;
	}

	// vanillad1: X536 build 2 geometry: the 10-s lines (every 1,024 records the clock is read). Line 1: the record path's own
	// counts; line 2 (modes 2, 4): the field groups; line 3 (mode 4): ns a draw for each piece between rungs 62 and 63.
	void vd1_vx_report(bool e12_supported)
	{
		auto& g = vd1_vxenv::g_state;
		auto& s = g.s;
		if (s.records & 1023u)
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

		rsx_log.notice("vanillad1: VXREC 10s: SP63=%u records %llu (immediate or inline %llu, in clauses of several passes %llu); "
			"written %llu, repeats taken %llu (not taken: none kept %llu, new frame %llu, heap moved %llu, bytes differ %llu); "
			"check: compared %llu, different %llu, repeats %llu, repeats whose ring slot differs from stock %llu",
			s.mode, s.records, s.immediate, s.multi_pass, s.written, s.reused, s.miss_none, s.miss_frame, s.miss_heap, s.miss_bytes,
			s.compared, s.different, s.repeats, s.repeats_ring_different);

		if (s.counted)
		{
			u64 top[3] = {};
			for (const auto& slot : g.layouts)
			{
				if (!slot.key) continue;
				if (slot.draws > top[0]) { top[2] = top[1]; top[1] = top[0]; top[0] = slot.draws; }
				else if (slot.draws > top[1]) { top[2] = top[1]; top[1] = slot.draws; }
				else if (slot.draws > top[2]) { top[2] = slot.draws; }
			}

			rsx_log.notice("vanillad1: VXREC 10s: SP63=%u counted %llu, changed from the draw before: vertex bases %llu, draw id %llu, "
				"transform constants offset %llu, vertex context %llu, fragment constants %llu, fragment context %llu, texture parameters %llu, "
				"stipple %llu, input mask %llu, attribute formats %llu, attribute offsets %llu; whole record as the draw before %llu, "
				"as one of the 8 before %llu (same frame); layout as the draw before %llu, layouts new %llu (slots taken over %llu), "
				"hits %llu, draws on the three most used %llu %llu %llu; program changed %llu",
				s.mode, s.counted, s.chg_base, s.chg_draw_id, s.chg_xform, s.chg_vsctx, s.chg_fsconst, s.chg_fsctx, s.chg_texbase,
				s.chg_stipple, s.chg_mask, s.chg_attr_fixed, s.chg_attr_offset, s.same_record, s.same_recent, s.same_layout,
				s.layout_new, s.layout_evicted, s.layout_hits, top[0], top[1], top[2], s.program_changed);
		}

		if (s.timed)
		{
			const double ns_per_tick = 1e9 / static_cast<double>(std::max<u64>(utils::get_tsc_freq(), 1));
			const double per = ns_per_tick / static_cast<double>(s.timed);
			rsx_log.notice("vanillad1: VXREC 10s: SP63=%u ns a draw (%llu timed): occlusion begin %.1f, views and ring allocation %.1f, "
				"record header %.1f, push constants %.1f, attribute fill %.1f, the two view binds %.1f; the bind changed the slot: "
				"persistent %llu, volatile %llu; occlusion queries begun %llu; blend pushes %llu; E12 %u (device support %u)",
				s.mode, s.timed, static_cast<double>(s.tk[vd1_vxenv::tk_occlusion]) * per, static_cast<double>(s.tk[vd1_vxenv::tk_alloc]) * per,
				static_cast<double>(s.tk[vd1_vxenv::tk_header]) * per, static_cast<double>(s.tk[vd1_vxenv::tk_push]) * per,
				static_cast<double>(s.tk[vd1_vxenv::tk_fill]) * per, static_cast<double>(s.tk[vd1_vxenv::tk_binds]) * per,
				s.bind_changed[0], s.bind_changed[1], s.occlusion_begun, s.blend_push,
				vk::vd1_draw_id_from_base_instance() ? 1u : 0u, e12_supported ? 1u : 0u);
		}

		const u32 mode = s.mode;
		s = {};
		s.mode = mode;
		s.last_us = now;
		for (auto& slot : g.layouts)
		{
			slot = {};
		}
	}
}

void VKGSRender::update_vertex_env(u32 id, const vk::vertex_upload_info& vertex_info)
{
#pragma pack(push, 1)
	struct rsx_prog_vertex_layout_entry_t
	{
		u32 vertex_base_index;
		u32 vertex_index_offset;
		u32 draw_id;
		u32 xform_constants_offset;
		u32 vs_context_offset;
		u32 fs_constants_offset;
		u32 fs_context_offset;
		u32 fs_texture_base_index;
		u32 fs_stipple_pattern_offset;
		u32 reserved;
		s32 attrib_data[1];
	};
#pragma pack(pop)

	// Actual allocation must have been done previously
	const u32 vs_constant_id_offset = static_cast<u32>(m_xform_constants_dynamic_offset) / 16u;
	const u32 vertex_context_offset = static_cast<u32>(m_vertex_env_dynamic_offset) / 96u;
	const u32 fs_constant_id_offset = static_cast<u32>(m_fragment_constants_dynamic_offset) / 16u;
	const u32 fs_context_offset = static_cast<u32>(m_fragment_env_dynamic_offset) / 32u;
	const u32 fs_texture_base_index = static_cast<u32>(m_texture_parameters_dynamic_offset) / 48u;
	const u32 fs_stipple_pattern_offset = static_cast<u32>(m_stipple_array_dynamic_offset) / 16u;

	// vanillad1: X536 build 2 geometry (SP63, vd1_vxenv.h): stock's statements, unchanged, as three steps a record can be built
	// with: the nine header words, the push constants, the attribute pairs. emit_geometry chose the pass's mode.
	auto& vd1_g = vd1_vxenv::g_state;
	const u32 vd1_mode = vd1_g.draw_mode;
	const bool vd1_measure = (vd1_mode == vd1_vxenv::mode_measure);

	const auto vd1_pack_header = [&](rsx_prog_vertex_layout_entry_t* dst)
	{
		// Pack
		dst->vertex_base_index = vertex_info.vertex_index_base;
		dst->vertex_index_offset = vertex_info.vertex_index_offset;
		dst->draw_id = id;

		dst->xform_constants_offset = vs_constant_id_offset;
		dst->vs_context_offset = vertex_context_offset;

		dst->fs_constants_offset = fs_constant_id_offset;
		dst->fs_context_offset = fs_context_offset;
		dst->fs_texture_base_index = fs_texture_base_index;
		dst->fs_stipple_pattern_offset = fs_stipple_pattern_offset;
	};

	const auto vd1_push = [&]()
	{
		// vanillad1: draw parameters through the instance base (X302, upstream 8e26652): the vertex shader reads it from there when on
		if (!vk::vd1_draw_id_from_base_instance())
		{
			vkCmdPushConstants(
				*m_current_command_buffer,
				m_program->layout(),
				VK_SHADER_STAGE_VERTEX_BIT,
				0,
				4,
				&m_draw_parameters_index);
		}

		if (current_fragment_program.ctrl & RSX_SHADER_CONTROL_PROGRAMMABLE_BLENDING)
		{
			// TODO: This should be cached aggressively.
			u32 blend_config[7];
			blend_config[0] = REGS(rsx::back_ctx())->registers[NV4097_SET_BLEND_EQUATION];
			blend_config[1] = REGS(rsx::back_ctx())->registers[NV4097_SET_BLEND_FUNC_SFACTOR];
			blend_config[2] = REGS(rsx::back_ctx())->registers[NV4097_SET_BLEND_FUNC_DFACTOR];

			const auto blend_colors = rsx::get_constant_blend_colors();
			blend_config[3] = std::bit_cast<u32>(blend_colors[0]);
			blend_config[4] = std::bit_cast<u32>(blend_colors[1]);
			blend_config[5] = std::bit_cast<u32>(blend_colors[2]);
			blend_config[6] = std::bit_cast<u32>(blend_colors[3]);

			vkCmdPushConstants(
				*m_current_command_buffer,
				m_program->layout(),
				VK_SHADER_STAGE_FRAGMENT_BIT,
				4,
				28,
				blend_config);

			if (vd1_measure) vd1_g.s.blend_push++;
		}
	};

	const auto vd1_fill = [&](rsx_prog_vertex_layout_entry_t* dst)
	{
		// Now actually fill in the data
		m_draw_processor.fill_vertex_layout_state(
			m_vertex_layout,
			current_vp_metadata,
			vertex_info.first_vertex,
			vertex_info.allocated_vertex_count,
			dst->attrib_data,
			vertex_info.persistent_window_offset,
			vertex_info.volatile_window_offset);
	};

	// vanillad1: X536 build 2 geometry: the record built in cached memory (modes 1-4). Zeroed first, so the bytes stock never
	// writes (the reserved word, the pairs of inputs the vertex program does not reference) are 0 here instead of the ring's
	// old bytes; the shader reads neither (RSXVertexFetch.glsl reads attrib_data[location] for the program's own inputs only).
	const auto vd1_build = [&](vd1_vxenv::record_t& rec)
	{
		std::memset(rec.b, 0, sizeof(rec.b));
		auto* r = reinterpret_cast<rsx_prog_vertex_layout_entry_t*>(rec.b);
		vd1_pack_header(r);
		vd1_fill(r);
	};

	const auto vd1_is_immediate = [&]()
	{
		const auto& clause = REGS(rsx::back_ctx())->current_draw_clause;
		return clause.is_immediate_draw || clause.command == rsx::draw_command::inlined_array;
	};

	if (vd1_mode == vd1_vxenv::mode_use || vd1_mode == vd1_vxenv::mode_write) [[unlikely]]
	{
		// vanillad1: X536 build 2 geometry (SP63=1 use, 3 write): the record built in cached memory, then either a repeat
		// (mode 1, single-pass clause: emit_geometry made no allocation) or one contiguous copy into the ring.
		auto& s = vd1_g.s;
		s.records++;
		if (vd1_is_immediate()) s.immediate++;
		if (!vd1_g.single_pass) s.multi_pass++;

		vd1_vxenv::record_t rec;
		vd1_build(rec);

		const u64 frame = vk::get_current_frame_id();
		const void* heap = m_vertex_layout_ring_info.heap.get();
		const void* buffer = m_vertex_layout_ring_info.heap->value;
		bool reuse = false;

		if (vd1_g.deferred)
		{
			// Exact: the bytes are the same, so the shader reads the same parameters at the old index. Safe: the old record was
			// written in this frame (the frame id advances right after tag_frame_end takes the heap snapshot that later frees
			// it, VKPresent.cpp), into this heap's buffer (a grown heap is a new buffer), and the ring never hands out a range
			// of the frame being recorded; the layout stream info names that same buffer. (Review N3: load_program_env bound the
			// stream before this draw's upload_vertex_data renews the info after a grow, so for a draw or two after a mid-draw
			// grow the bound buffer can be the old one: stock reads the old buffer there too, an upstream quirk, not a new one.)
			if (!vd1_g.last_valid) s.miss_none++;
			else if (vd1_g.last_frame != frame) s.miss_frame++;
			else if (vd1_g.last_heap != heap || vd1_g.last_buffer != buffer || m_vertex_layout_stream_info.buffer != m_vertex_layout_ring_info.heap->value) s.miss_heap++;
			else if (std::memcmp(rec.b, vd1_g.last.b, vd1_vxenv::c_record_bytes) != 0) s.miss_bytes++;
			else reuse = true;
		}

		if (reuse)
		{
			m_draw_parameters_index = vd1_g.last_index;
			s.reused++;
		}
		else
		{
			if (vd1_g.deferred)
			{
				// As emit_geometry would have allocated for a clause of one pass
				m_vertex_layout_dynamic_offset = m_vertex_layout_ring_info.alloc<8>(168u);
			}

			const u32 vertex_layout_offset = static_cast<u32>(m_vertex_layout_dynamic_offset) / 168u;
			auto buf = m_vertex_layout_ring_info.map(m_vertex_layout_dynamic_offset + (168u * id), 168u);
			std::memcpy(buf, rec.b, vd1_vxenv::c_record_bytes);
			m_vertex_layout_ring_info.unmap();

			m_draw_parameters_index = vertex_layout_offset + id;
			s.written++;

			vd1_g.last = rec;
			vd1_g.last_index = m_draw_parameters_index;
			vd1_g.last_frame = frame;
			vd1_g.last_heap = m_vertex_layout_ring_info.heap.get();
			vd1_g.last_buffer = m_vertex_layout_ring_info.heap->value;
			vd1_g.last_valid = true;
		}

		vd1_g.deferred = false;
		vd1_push();
		vd1_vx_report(m_device->get_shader_draw_parameters_support());
		return;
	}

	const u32 vertex_layout_offset = static_cast<u32>(m_vertex_layout_dynamic_offset) / 168u;
	auto buf = m_vertex_layout_ring_info.map(m_vertex_layout_dynamic_offset + (168u * id), 168u);
	auto dst = reinterpret_cast<rsx_prog_vertex_layout_entry_t*>(buf);

	vd1_pack_header(dst);
	if (vd1_measure) vd1_vxenv::tick(vd1_vxenv::tk_header);

	m_draw_parameters_index = vertex_layout_offset + id;
	vd1_push();
	if (vd1_measure) vd1_vxenv::tick(vd1_vxenv::tk_push);

	vd1_fill(dst);

	m_vertex_layout_ring_info.unmap();

	if (vd1_mode == vd1_vxenv::mode_off) [[likely]]
	{
		return;
	}

	// vanillad1: X536 build 2 geometry (SP63=2 check, 4 measure): stock wrote the ring above. Its record again in cached
	// memory (A: built over 0xA5 bytes, so only what stock writes is defined) and the use mode's (B), outside the timed pieces
	if (vd1_measure) vd1_vxenv::tick(vd1_vxenv::tk_fill);

	auto& s = vd1_g.s;
	s.records++;
	if (vd1_is_immediate()) s.immediate++;
	if (!vd1_g.single_pass) s.multi_pass++;

	const u16 mask = current_vp_metadata.referenced_inputs_mask;
	const u64 frame = vk::get_current_frame_id();
	vd1_vxenv::record_t b;
	vd1_build(b);

	if (vd1_mode == vd1_vxenv::mode_check)
	{
		vd1_vxenv::record_t a;
		std::memset(a.b, 0xA5, sizeof(a.b));
		auto* ra = reinterpret_cast<rsx_prog_vertex_layout_entry_t*>(a.b);
		vd1_pack_header(ra);
		vd1_fill(ra);

		s.compared++;
		if (!vd1_vx_masked_equal(a.b, b.b, mask)) s.different++;

		// The use mode's repeat decision, as mode 1 would take it: a would-be repeat must give every byte stock writes now
		const void* heap = m_vertex_layout_ring_info.heap.get();
		const void* buffer = m_vertex_layout_ring_info.heap->value;
		if (vd1_g.single_pass && vd1_g.last_valid && vd1_g.last_frame == frame && vd1_g.last_heap == heap && vd1_g.last_buffer == buffer &&
			m_vertex_layout_stream_info.buffer == m_vertex_layout_ring_info.heap->value &&
			std::memcmp(b.b, vd1_g.last.b, vd1_vxenv::c_record_bytes) == 0)
		{
			// vanillad1: X536 build 2 geometry (review G1): the slot the repeat would bind, read back from the ring (stock wrote
			// it there; one read of write-combined memory per would-be repeat, check mode only), against stock's record now,
			// over the bytes stock writes for this program. Tests what the repeat rests on: the kept index is the right slot,
			// and nothing rewrote it in this frame. (A shadow heap's map() also notes a dirty range: a redundant copy of the
			// same bytes.)
			s.repeats++;
			vd1_vxenv::record_t ring;
			const auto* src = m_vertex_layout_ring_info.map(u64{vd1_g.last_index} * 168u, 168u);
			std::memcpy(ring.b, src, vd1_vxenv::c_record_bytes);
			m_vertex_layout_ring_info.unmap();
			if (!vd1_vx_masked_equal(a.b, ring.b, mask)) s.repeats_ring_different++;
		}
		else
		{
			vd1_g.last = b;
			vd1_g.last_index = m_draw_parameters_index;
			vd1_g.last_frame = frame;
			vd1_g.last_heap = heap;
			vd1_g.last_buffer = buffer;
			vd1_g.last_valid = true;
		}
	}

	vd1_vx_count(b, mask, frame, m_program);
	vd1_vx_report(m_device->get_shader_draw_parameters_support());

	if (vd1_measure) vd1_g.t_mark = utils::get_tsc();
}

void VKGSRender::patch_transform_constants(rsx::context* /*ctx*/, u32 index, u32 count)
{
	if (!m_program || !m_vertex_prog)
	{
		// Shouldn't be reachable, but handle it correctly anyway
		m_graphics_state |= rsx::pipeline_state::transform_constants_dirty;
		return;
	}

	if (!m_vertex_prog->overlaps_constants_range(index, count))
	{
		// Nothing meaningful to us
		return;
	}

	// vanillad1: X527.17h DMERGE (SP40 on, or a clause SP40 built): the patch as load_program_env uploads constants. Stock
	// writes the new block's absolute ring offset into m_xform_constants_dynamic_offset, but every draw's layout record
	// (update_vertex_env) reads it as an offset inside the bound window (load_program_env subtracts the window's start), and
	// the window is not moved to the new block: the later subdraws of a clause read constants from outside it (P8's first
	// build: VK_ERROR_DEVICE_LOST when clauses of different ranges were chained). Here the block comes from the same
	// allocator, the window is taken around it, the offset made relative, and the window bound for the next subdraw's bind.
	// X527.17j review 6: only a clause SP40 built (SP40=2 and any clause it did not build stay stock, draw for draw)
	if (rsx::vd1_halves::b_file().current_draw_clause.vd1_dmerge)
	{
		const auto& gpu_limits = m_device->gpu().get_limits();
		usz mem_offset = 0;
		auto alloc_storage = [&](usz size) -> std::pair<void*, usz>
		{
			mem_offset = m_transform_constants_allocator->alloc_bytes(size);
			return std::make_pair(m_transform_constants_ring_info.map(mem_offset, size), size);
		};

		auto io_buf = rsx::io_buffer(alloc_storage);
		upload_transform_constants(io_buf);

		if (!io_buf.empty())
		{
			m_transform_constants_ring_info.unmap();
			m_xform_constants_dynamic_offset = mem_offset;
			m_vertex_constants_buffer_info = m_transform_constants_ring_info.window<16>(m_xform_constants_dynamic_offset, io_buf.size(), gpu_limits.maxUniformBufferRange);
			m_xform_constants_dynamic_offset -= m_vertex_constants_buffer_info.offset;

			if (m_vs_binding_table && m_vs_binding_table->cbuf_location != umax)
			{
				m_program->bind_uniform(m_vertex_constants_buffer_info, vk::glsl::binding_set_index_vertex, m_vs_binding_table->cbuf_location);
			}
		}
		return;
	}

	// Buffer updates mid-pass violate the spec and destroy performance on NVIDIA
	auto allocate_mem = [&](usz size) -> std::pair<void*, usz>
	{
		const usz alignment = m_device->gpu().get_limits().minStorageBufferOffsetAlignment;
		m_xform_constants_dynamic_offset = m_transform_constants_ring_info.alloc<1>(utils::align(size, alignment));
		return std::make_pair(m_transform_constants_ring_info.map(m_xform_constants_dynamic_offset, size), size);
	};

	rsx::io_buffer iobuf(allocate_mem);
	upload_transform_constants(iobuf);

	if (!iobuf.empty())
	{
		m_transform_constants_ring_info.unmap();
	}
}

void VKGSRender::init_buffers(rsx::framebuffer_creation_context context, bool)
{
	{ rsx::scoped_stat_timer vd1_timer(m_profiler.enabled, m_frame_stats.vd1_rtts); prepare_rtts(context); } // vanillad1: RSX timers (P3)
}

namespace
{
	// vanillad1: X527 SUBN: draws per primary submit, a line per 10 s
	struct vd1_subn_stats_t
	{
		u32 submits = 0, by_subn = 0, empty = 0, max_draws = 0;
		u64 draws = 0;
		u32 hist[5]{}; // 1-15, 16-63, 64-255, 256-1023, 1024+ draws
		u64 last_ms = 0;
	} s_vd1_subn;
}

void VKGSRender::vd1_subn_on_submit()
{
	auto& s = s_vd1_subn;
	const u32 d = m_vd1_draws_in_cb;
	m_vd1_draws_in_cb = 0;
	m_vd1_last_submit_us = get_system_time();
	s.submits++;
	if (m_vd1_flush_why == 'S') s.by_subn++;
	s.draws += d;
	s.max_draws = std::max(s.max_draws, d);
	if (!d) s.empty++;
	else s.hist[d < 16 ? 0 : d < 64 ? 1 : d < 256 ? 2 : d < 1024 ? 3 : 4]++;
	const u64 now = m_vd1_last_submit_us / 1000;
	if (!s.last_ms) { s.last_ms = now; return; }
	if (now - s.last_ms < 10000) return;
	auto& pm = m_prog_buffer->m_vd1_pmemo_stats; // vanillad1: X527 PMEMO
	rsx_log.notice("vanillad1: subn 10s: SUBN=%u primary submits %u (by SUBN %u, empty %u), draws %llu, max %u a submit; "
		"submits with 1-15 draws %u, 16-63 %u, 64-255 %u, 256-1023 %u, 1024+ %u; PMEMO=%u hits %u misses %u bad %u; CFDROP=%u commit flushes %u dropped %u",
		vd1::live(vd1::lf::SUBN), s.submits, s.by_subn, s.empty, s.draws, s.max_draws, s.hist[0], s.hist[1], s.hist[2], s.hist[3], s.hist[4],
		vd1::live(vd1::lf::PMEMO), pm[0], pm[1], pm[2], vd1::live(vd1::lf::CFDROP), m_texture_cache.vd1_cf_flush, m_texture_cache.vd1_cf_drop);
	pm[0] = pm[1] = pm[2] = 0;
	m_texture_cache.vd1_cf_flush = m_texture_cache.vd1_cf_drop = 0;

	// vanillad1: X527.17 DSMRU (SP17): descriptor-set reuse, every 10 s while the switch is on (reuse remembering 1: 8 sets,
	// 2: 32, 3: 128 a table; 4: count only, with the miss reasons; X527.17l)
	if (const u32 vd1_ds = vd1::live(vd1::lf::SP17))
	{
		namespace g = vk::glsl;
		auto& d = g::g_vd1_dsmru;
		const u64 commits = d[g::dsmru_commits];
		rsx_log.notice("vanillad1: DSMRU 10s: SP17=%u commits %llu hits %llu (%.1f %%) misses %llu stale-gen %llu uncacheable %llu "
			"evicted while still valid %llu",
			vd1_ds, commits, d[g::dsmru_hits], commits ? 100.0 * static_cast<double>(d[g::dsmru_hits]) / static_cast<double>(commits) : 0.0,
			d[g::dsmru_misses], d[g::dsmru_stale], d[g::dsmru_uncacheable], d[g::dsmru_evicted_valid]);
		if (vd1_ds == 4) // vanillad1: X527.17c: why each commit was needed (VKProgramPipeline.cpp vd1_why; SP17=4 since X527.17l)
		{
			if (const std::string why = g::vd1_dsmru_why_take(); !why.empty())
			{
				rsx_log.notice("vanillad1: DSMRU why 10s: %s", why);
			}
		}
	}
	std::fill(std::begin(vk::glsl::g_vd1_dsmru), std::end(vk::glsl::g_vd1_dsmru), u64{0});
	if (const u32 vd1_du = vd1::live(vd1::lf::SP19)) // vanillad1: X527.17c DYNUBO (VKProgramPipeline.cpp)
	{
		rsx_log.notice("vanillad1: DYNUBO 10s: SP19=%u %s", vd1_du, vk::glsl::vd1_dynubo_take());
	}

	s = {};
	s.last_ms = now;
}

void VKGSRender::close_and_submit_command_buffer(vk::fence* pFence, VkSemaphore wait_semaphore, VkSemaphore signal_semaphore, VkPipelineStageFlags pipeline_stage_flags)
{
	vd1_subn_on_submit(); // vanillad1: X527 SUBN (reads m_vd1_flush_why before the label flush resets it)
	if (m_vd1_flush_why == '?') m_vd1_flush_why = 'P'; // vanillad1: label safety (X421)
	vd1_label_flush(); // vanillad1: label batching (P9): the batch first (the primary submit writes commands_complete_event for newer labels)

	ensure(!m_queue_status.test_and_set(flush_queue_state::flushing));

	// Host MM sync before executing anything on the GPU
	rsx::mm_flush();

	// Workaround for deadlock occuring during RSX offloader fault
	// TODO: Restructure command submission infrastructure to avoid this condition
	const bool sync_success = g_fxo->get<rsx::dma_manager>().sync();
	const VkBool32 force_flush = !sync_success;

	if (vk::test_status_interrupt(vk::heap_dirty))
	{
		if (const auto dirty_list = m_flushable_data_heaps.filter(FN(x->is_dirty()));
			!dirty_list.empty())
		{
			auto secondary_command_buffer = m_secondary_cb_list.next();
			secondary_command_buffer->begin();

			for (auto& heap : dirty_list)
			{
				heap->sync(*secondary_command_buffer);
			}

			secondary_command_buffer->end();

			vk::queue_submit_t submit_info{ m_device->get_graphics_queue(), nullptr };
			secondary_command_buffer->submit(submit_info, force_flush);
		}

		vk::clear_status_interrupt(vk::heap_dirty);
	}

#if 0 // Currently unreachable
	if (m_current_command_buffer->flags & vk::command_buffer::cb_has_conditional_render)
	{
		ensure(m_render_pass_open);
		_vkCmdEndConditionalRenderingEXT(*m_current_command_buffer);
	}
#endif

	// End any active renderpasses; the caller should handle reopening
	if (vk::is_renderpass_open(*m_current_command_buffer))
	{
		close_render_pass();
	}

	// End open queries. Flags will be automatically reset by the submit routine
	if (m_current_command_buffer->flags & vk::command_buffer::cb_has_open_query)
	{
		auto open_query = m_occlusion_map[m_active_query_info->driver_handle].indices.back();
		m_occlusion_query_manager->end_query(*m_current_command_buffer, open_query);
		m_current_command_buffer->flags &= ~vk::command_buffer::cb_has_open_query;
	}

	if (m_host_dma_ctrl && m_host_dma_ctrl->host_ctx()->needs_label_release())
	{
		vkCmdUpdateBuffer(*m_current_command_buffer,
			m_host_object_data->value,
			::offset32(&vk::host_data_t::commands_complete_event),
			sizeof(u64),
			const_cast<u64*>(&m_host_dma_ctrl->host_ctx()->last_label_acquire_event));

		m_host_dma_ctrl->host_ctx()->on_label_release();
	}

	m_current_command_buffer->end();
	m_current_command_buffer->tag();

	// Supporting concurrent access vastly simplifies this logic.
	// Instead of doing CB slice injection, we can just chain these together logically with the async stream going first
	vk::queue_submit_t primary_submit_info{ m_device->get_graphics_queue(), pFence };
	vk::queue_submit_t secondary_submit_info{};

	if (wait_semaphore)
	{
		primary_submit_info.wait_on(wait_semaphore, pipeline_stage_flags);
	}

	if (auto async_scheduler = g_fxo->try_get<vk::AsyncTaskScheduler>();
		async_scheduler && async_scheduler->is_recording())
	{
		if (async_scheduler->is_host_mode())
		{
			const VkSemaphore async_sema = *async_scheduler->get_sema();
			secondary_submit_info.queue_signal(async_sema);
			primary_submit_info.wait_on(async_sema, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT);

			// Delay object destruction by one cycle
			vk::get_resource_manager()->push_down_current_scope();
		}

		async_scheduler->flush(secondary_submit_info, force_flush);
	}

	if (signal_semaphore)
	{
		primary_submit_info.queue_signal(signal_semaphore);
	}

	m_current_command_buffer->submit(primary_submit_info, force_flush);

	m_queue_status.clear(flush_queue_state::flushing);
}

void VKGSRender::prepare_rtts(rsx::framebuffer_creation_context context)
{
	const bool clipped_scissor = (context == rsx::framebuffer_creation_context::context_draw);
	if (m_current_framebuffer_context == context && !m_graphics_state.test(rsx::rtt_config_dirty) && m_draw_fbo)
	{
		// Fast path
		// Framebuffer usage has not changed, framebuffer exists and config regs have not changed
		set_scissor(clipped_scissor);
		return;
	}

	m_graphics_state.clear(
		rsx::rtt_config_dirty |
		rsx::rtt_config_contested |
		rsx::rtt_config_valid |
		rsx::rtt_cache_state_dirty);

	get_framebuffer_layout(context, m_framebuffer_layout);
	if (!m_graphics_state.test(rsx::rtt_config_valid))
	{
		return;
	}

	if (m_draw_fbo && m_framebuffer_layout.ignore_change)
	{
		// Nothing has changed, we're still using the same framebuffer
		// Update flags to match current
		set_scissor(clipped_scissor);
		return;
	}

	m_rtts.prepare_render_target(*m_current_command_buffer,
		m_framebuffer_layout.color_format, m_framebuffer_layout.depth_format,
		m_framebuffer_layout.width, m_framebuffer_layout.height,
		m_framebuffer_layout.target, m_framebuffer_layout.aa_mode, m_framebuffer_layout.raster_type,
		m_framebuffer_layout.color_addresses, m_framebuffer_layout.zeta_address,
		m_framebuffer_layout.actual_color_pitch, m_framebuffer_layout.actual_zeta_pitch,
		resolution_scaling_config);

	// Reset framebuffer information
	const auto color_bpp = get_format_block_size_in_bytes(m_framebuffer_layout.color_format);
	const auto samples = get_format_sample_count(m_framebuffer_layout.aa_mode);
	bool vd1_ff_copied = false; // vanillad1: X527 FFSUB: a readback copy in VANILLAD1_FAULT_FAST's ranges was recorded below
	const u32 vd1_rb32 = vd1::live(vd1::lf::RB32); // vanillad1: X527.14 RB32
	bool vd1_rb32_copied = false;

	for (u8 i = 0; i < rsx::limits::color_buffers_count; ++i)
	{
		// Flush old address if we keep missing it
		if (m_surface_info[i].pitch && g_cfg.video.write_color_buffers &&
			rsx::vd1_wcb_covers(m_surface_info[i].get_memory_range())) // vanillad1: WCB only range (P5)
		{
			const utils::address_range32 rsx_range = m_surface_info[i].get_memory_range();
			m_texture_cache.set_memory_read_flags(rsx_range, rsx::memory_read_flags::flush_once);
			const bool vd1_copied = m_texture_cache.flush_if_cache_miss_likely(*m_current_command_buffer, rsx_range);
			if (vd1_copied && rsx::vd1_fault_fast_covers(rsx_range))
			{
				vd1_ff_copied = true;
			}

			// vanillad1: X527.14 RB32 (live): a tiny target's readback copy (one page at most, e.g. the 32x1 targets at
			// 0xCF880000 / 0400 / 0800) recorded here: queue its page for the RSX thread's write-back (do_local_task) and
			// (1) submit the copy now, so the GPU reaches it before the game's read instead of at that read's flush request
			if (vd1_copied && vd1_rb32 && rsx_range.length() <= 0x1000 && (rsx_range.start >> 12) == (rsx_range.end >> 12))
			{
				m_texture_cache.vd1_rb32_queue(rsx_range.start & ~0xfffu);
				vd1_rb32_copied = true;
			}
		}

		m_surface_info[i].address = m_surface_info[i].pitch = 0;
		m_surface_info[i].width = m_framebuffer_layout.width;
		m_surface_info[i].height = m_framebuffer_layout.height;
		m_surface_info[i].color_format = m_framebuffer_layout.color_format;
		m_surface_info[i].bpp = color_bpp;
		m_surface_info[i].samples = samples;
	}

	// Process depth surface as well
	{
		if (m_depth_surface_info.pitch && g_cfg.video.write_depth_buffer)
		{
			const utils::address_range32 surface_range = m_depth_surface_info.get_memory_range();
			m_texture_cache.set_memory_read_flags(surface_range, rsx::memory_read_flags::flush_once);
			if (m_texture_cache.flush_if_cache_miss_likely(*m_current_command_buffer, surface_range) && rsx::vd1_fault_fast_covers(surface_range))
			{
				vd1_ff_copied = true; // vanillad1: X527 FFSUB
			}
		}

		m_depth_surface_info.address = m_depth_surface_info.pitch = 0;
		m_depth_surface_info.width = m_framebuffer_layout.width;
		m_depth_surface_info.height = m_framebuffer_layout.height;
		m_depth_surface_info.depth_format = m_framebuffer_layout.depth_format;
		m_depth_surface_info.bpp = get_format_block_size_in_bytes(m_framebuffer_layout.depth_format);
		m_depth_surface_info.samples = samples;
	}

	// vanillad1: X527 FFSUB (live): the readback copies just recorded for VANILLAD1_FAULT_FAST's ranges go to the GPU now.
	// The SPUs read those surfaces right after this target switch: a fault waits (vd1_copy_done) only for a copy already
	// submitted, and one still in this command buffer takes the stock flush request, which parks this thread until the
	// faulting thread has submitted its own work (X527: 554 of 709 hand-off faults in 10 s at 200 %). With CSUB the submit
	// itself runs on the worker.
	if (vd1_ff_copied && vd1::live(vd1::lf::FFSUB))
	{
		static u32 s_ffsub_flushes = 0;
		static u64 s_ffsub_last_us = 0;
		s_ffsub_flushes++;

		if (const u64 now = get_system_time(); now - s_ffsub_last_us >= 10'000'000)
		{
			rsx_log.notice("vanillad1: ffsub 10s: flushes=%u (FFSUB=%u)", s_ffsub_flushes, vd1::live(vd1::lf::FFSUB));
			s_ffsub_flushes = 0;
			s_ffsub_last_us = now;
		}

		flush_command_queue();
	}
	else if (vd1_rb32_copied && vd1_rb32 == 1) // vanillad1: X527.14 RB32: the tiny targets' copies go to the GPU now
	{
		m_texture_cache.vd1_rb32_stats[1]++;
		flush_command_queue();
	}

	// Bind created rtts as current fbo...
	const auto draw_buffers = rsx::utility::get_rtt_indexes(m_framebuffer_layout.target);
	m_draw_buffers.clear();
	m_fbo_images.clear();

	for (u8 index : draw_buffers)
	{
		if (auto surface = std::get<1>(m_rtts.m_bound_render_targets[index]))
		{
			m_fbo_images.push_back(surface);

			m_surface_info[index].address = m_framebuffer_layout.color_addresses[index];
			m_surface_info[index].pitch = m_framebuffer_layout.actual_color_pitch[index];
			ensure(surface->rsx_pitch == m_framebuffer_layout.actual_color_pitch[index]);

			m_texture_cache.notify_surface_changed(m_surface_info[index].get_memory_range(m_framebuffer_layout.aa_factors));
			m_draw_buffers.push_back(index);
		}
	}

	if (std::get<0>(m_rtts.m_bound_depth_stencil) != 0)
	{
		auto ds = std::get<1>(m_rtts.m_bound_depth_stencil);
		m_fbo_images.push_back(ds);

		m_depth_surface_info.address = m_framebuffer_layout.zeta_address;
		m_depth_surface_info.pitch = m_framebuffer_layout.actual_zeta_pitch;
		ensure(ds->rsx_pitch == m_framebuffer_layout.actual_zeta_pitch);

		m_texture_cache.notify_surface_changed(m_depth_surface_info.get_memory_range(m_framebuffer_layout.aa_factors));
	}

	// Before messing with memory properties, flush command queue if there are dma transfers queued up
	if (m_current_command_buffer->flags & vk::command_buffer::cb_has_dma_transfer)
	{
		flush_command_queue();
	}

	if (!m_rtts.superseded_surfaces.empty())
	{
		for (auto& surface : m_rtts.superseded_surfaces)
		{
			m_texture_cache.discard_framebuffer_memory_region(*m_current_command_buffer, surface->get_memory_range());
		}

		m_rtts.superseded_surfaces.clear();
	}

	if (!m_rtts.orphaned_surfaces.empty())
	{
		for (auto& [base_addr, surface] : m_rtts.orphaned_surfaces)
		{
			bool lock = surface->is_depth_surface() ? !!g_cfg.video.write_depth_buffer :
				(!!g_cfg.video.write_color_buffers && rsx::vd1_wcb_covers(surface->get_memory_range(), true)); // vanillad1: WCB only range (P5)

			if (lock &&
#ifdef TEXTURE_CACHE_DEBUG
				!m_texture_cache.is_protected(
					base_addr,
					surface->get_memory_range(),
					rsx::texture_upload_context::framebuffer_storage)
#else
				!surface->is_locked()
#endif
				)
			{
				lock = false;
			}

			if (!lock) [[likely]]
			{
				m_texture_cache.commit_framebuffer_memory_region(*m_current_command_buffer, surface->get_memory_range());
				continue;
			}

			m_texture_cache.lock_memory_region(
				*m_current_command_buffer, surface, surface->get_memory_range(), false,
				surface->get_surface_width<rsx::surface_metrics::pixels>(), surface->get_surface_height<rsx::surface_metrics::pixels>(), surface->get_rsx_pitch(),
				surface);
		}

		m_rtts.orphaned_surfaces.clear();
	}

	for (u8 index : m_draw_buffers)
	{
		if (!m_surface_info[index].address || !m_surface_info[index].pitch) continue;

		const utils::address_range32 surface_range = m_surface_info[index].get_memory_range();
		if (g_cfg.video.write_color_buffers && rsx::vd1_wcb_covers(surface_range, true)) // vanillad1: WCB only range (P5)
		{
			m_texture_cache.lock_memory_region(
				*m_current_command_buffer, m_rtts.m_bound_render_targets[index].second, surface_range, true,
				m_surface_info[index].width, m_surface_info[index].height, m_framebuffer_layout.actual_color_pitch[index],
				m_rtts.m_bound_render_targets[index].second);
		}
		else
		{
			m_texture_cache.commit_framebuffer_memory_region(*m_current_command_buffer, surface_range);
		}
	}

	if (m_depth_surface_info.address && m_depth_surface_info.pitch)
	{
		const utils::address_range32 surface_range = m_depth_surface_info.get_memory_range();
		if (g_cfg.video.write_depth_buffer)
		{
			m_texture_cache.lock_memory_region(
				*m_current_command_buffer, m_rtts.m_bound_depth_stencil.second, surface_range, true,
				m_depth_surface_info.width, m_depth_surface_info.height, m_framebuffer_layout.actual_zeta_pitch,
				m_rtts.m_bound_depth_stencil.second);
		}
		else
		{
			m_texture_cache.vd1_commit_cleared = m_vd1_cfdrop_clear; // vanillad1: X527 CFDROP (the depth commit only)
			m_texture_cache.commit_framebuffer_memory_region(*m_current_command_buffer, surface_range);
			m_texture_cache.vd1_commit_cleared = false;
		}
	}

	std::vector<u8> input_attachments{};
	if ((current_fragment_program.ctrl & RSX_SHADER_CONTROL_PROGRAMMABLE_BLENDING) &&
		!m_graphics_state.test(rsx::pipeline_state::fragment_program_state_dirty))
	{
		input_attachments.resize(m_draw_buffers.size());
		std::iota(input_attachments.begin(), input_attachments.end(), 0);
	}

	m_current_renderpass_key = vk::get_renderpass_key(m_fbo_images, input_attachments);
	m_cached_renderpass = vk::get_renderpass(*m_device, m_current_renderpass_key);

	// Search old framebuffers for this same configuration
	const auto [fbo_width, fbo_height] = rsx::apply_resolution_scale<true>(resolution_scaling_config, m_framebuffer_layout.width, m_framebuffer_layout.height);

	if (m_draw_fbo)
	{
		// Release old ref
		m_draw_fbo->release();
	}

	m_draw_fbo = vk::get_framebuffer(*m_device, fbo_width, fbo_height, vk::to_bool32(!input_attachments.empty()), m_cached_renderpass, m_fbo_images);
	m_draw_fbo->add_ref();

	set_viewport();
	set_scissor(clipped_scissor);
	on_framebuffer_layout_updated();

	check_zcull_status(true);
}

void VKGSRender::renderctl(u32 request_code, void* args)
{
	switch (request_code)
	{
	case vk::rctrl_queue_submit:
	{
		const auto packet = reinterpret_cast<vk::queue_submit_t*>(args);
		vk::queue_submit(packet);
		free(packet);
		break;
	}
	default:
		rsx::thread::renderctl(request_code, args);
	}
}

bool VKGSRender::scaled_image_from_memory(const rsx::blit_src_info& src, const rsx::blit_dst_info& dst, bool interpolate)
{
	if (swapchain_unavailable)
		return false;

	if (m_texture_cache.blit(src, dst, interpolate, m_rtts, *m_current_command_buffer))
	{
		// vanillad1: X536 build 2 texture (SP61 >= 1): the blit's mark held apart, so it does not empty RMEMO. Exact because every
		// blit that returns true has moved the texture cache's update tag (upload_scaled_image: update_cache_tag 5 on a DMA
		// destination, 6 on a matched locked section of the target, 3 inside lock_memory_region_impl otherwise; the only other
		// exit returns false), and RMEMO takes no entry whose cache tag differs (re/notes/X536/build2_texture.md, part 1)
		vd1_sdm(vd1_sdm_blit);
		if (vd1::live(vd1::lf::SP61))
		{
			m_vd1_blit_dirty = true;
		}
		else
		{
			m_samplers_dirty.store(true);
		}
		m_current_command_buffer->set_flag(vk::command_buffer::cb_has_blit_transfer);

		if (m_current_command_buffer->flags & vk::command_buffer::cb_has_dma_transfer)
		{
			// A dma transfer has been queued onto this cb
			// This likely means that we're done with the tranfers to the target (writes_likely_completed=1)
			flush_command_queue();
		}
		return true;
	}

	return false;
}

void VKGSRender::begin_occlusion_query(rsx::reports::occlusion_query_info* query)
{
	ensure(!m_occlusion_query_active);

	query->result = 0;
	//query->sync_timestamp = get_system_time();
	m_active_query_info = query;
	m_occlusion_query_active = true;
	m_current_command_buffer->flags |= vk::command_buffer::cb_load_occluson_task;
}

void VKGSRender::end_occlusion_query(rsx::reports::occlusion_query_info* query)
{
	ensure(query == m_active_query_info);

	// NOTE: flushing the queue is very expensive, do not flush just because query stopped
	if (m_current_command_buffer->flags & vk::command_buffer::cb_has_open_query)
	{
		// VK_1_0 rules dictate that query must match subpass behavior on begin/end query.
		// This is slow, so only do this for drivers that care.
		if (vk::use_strict_query_scopes() &&
			vk::is_renderpass_open(*m_current_command_buffer))
		{
			vk::end_renderpass(*m_current_command_buffer);
		}

		// End query
		auto open_query = m_occlusion_map[m_active_query_info->driver_handle].indices.back();
		m_occlusion_query_manager->end_query(*m_current_command_buffer, open_query);
		m_current_command_buffer->flags &= ~vk::command_buffer::cb_has_open_query;
	}

	// Clear occlusion load flag
	m_current_command_buffer->flags &= ~vk::command_buffer::cb_load_occluson_task;

	m_occlusion_query_active = false;
	m_active_query_info = nullptr;
}

bool VKGSRender::check_occlusion_query_status(rsx::reports::occlusion_query_info* query)
{
	if (!query->num_draws)
		return true;

	auto &data = m_occlusion_map[query->driver_handle];
	if (data.indices.empty())
		return true;

	if (data.is_current(m_current_command_buffer))
		return false;

	const u32 oldest = data.indices.front();
	return m_occlusion_query_manager->check_query_status(oldest);
}

void VKGSRender::get_occlusion_query_result(rsx::reports::occlusion_query_info* query)
{
	auto &data = m_occlusion_map[query->driver_handle];
	if (data.indices.empty())
		return;

	if (query->num_draws)
	{
		if (data.is_current(m_current_command_buffer))
		{
			std::lock_guard lock(m_flush_queue_mutex);
			flush_command_queue();

			if (m_flush_requests.pending())
			{
				m_flush_requests.clear_pending_flag();
			}

			rsx_log.warning("[Performance warning] Unexpected ZCULL read caused a hard sync");
			busy_wait();
		}

		data.sync();

		// Gather data
		for (const auto occlusion_id : data.indices)
		{
			query->result += m_occlusion_query_manager->get_query_result(occlusion_id);
			if (query->result && !g_cfg.video.precise_zpass_count && !rsx::reports::vd1_zpass_count()) // vanillad1: X515.9
			{
				// We only need one hit unless precise zcull is requested
				break;
			}
		}
	}

	m_occlusion_query_manager->free_queries(*m_current_command_buffer, data.indices);
	data.indices.clear();
}

void VKGSRender::discard_occlusion_query(rsx::reports::occlusion_query_info* query)
{
	if (m_active_query_info == query)
	{
		end_occlusion_query(query);
	}

	auto &data = m_occlusion_map[query->driver_handle];
	if (data.indices.empty())
		return;

	m_occlusion_query_manager->free_queries(*m_current_command_buffer, data.indices);
	data.indices.clear();
}

void VKGSRender::emergency_query_cleanup(vk::command_buffer* commands)
{
	ensure(commands == static_cast<vk::command_buffer*>(m_current_command_buffer));

	if (m_current_command_buffer->flags & vk::command_buffer::cb_has_open_query)
	{
		auto open_query = m_occlusion_map[m_active_query_info->driver_handle].indices.back();
		m_occlusion_query_manager->end_query(*m_current_command_buffer, open_query);
		m_current_command_buffer->flags &= ~vk::command_buffer::cb_has_open_query;
	}
}

void VKGSRender::begin_conditional_rendering(const std::vector<rsx::reports::occlusion_query_info*>& sources)
{
	ensure(!sources.empty());

	// Flag check whether to calculate all entries or only one
	bool partial_eval;

	// Try and avoid regenerating the data if its a repeat/spam
	// NOTE: The incoming list is reversed with the first entry being the newest
	if (m_cond_render_sync_tag == sources.front()->sync_tag)
	{
		// Already synched, check subdraw which is possible if last sync happened while query was active
		if (!m_active_query_info || m_active_query_info != sources.front())
		{
			rsx::thread::begin_conditional_rendering(sources);
			return;
		}

		// Partial evaluation only
		partial_eval = true;
	}
	else
	{
		m_cond_render_sync_tag = sources.front()->sync_tag;
		partial_eval = false;
	}

	// Time to aggregate
	if (!m_cond_render_buffer)
	{
		auto& memory_props = m_device->get_memory_mapping();
		auto usage_flags = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;

		if (m_device->get_conditional_render_support())
		{
			usage_flags |= VK_BUFFER_USAGE_CONDITIONAL_RENDERING_BIT_EXT;
		}

		m_cond_render_buffer = std::make_unique<vk::buffer>(
			*m_device, 8,
			memory_props.device_local, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
			usage_flags, 0, VMM_ALLOCATION_POOL_UNDEFINED);

		// Fill CR+4 with all-ones. Instead of dynamic flags, just bind the all-ones word to disable CR
		vkCmdFillBuffer(*m_current_command_buffer, m_cond_render_buffer->value, 4, 4, 0xFFFFFFFFu);

		// Ensure the all-ones mask is written before next VS invocation
		vk::insert_buffer_memory_barrier(*m_current_command_buffer, m_cond_render_buffer->value, 4, 4,
			VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_VERTEX_SHADER_BIT,
			VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT);
	}

	VkPipelineStageFlags dst_stage;
	VkAccessFlags dst_access;
	u32 dst_offset = 0;
	u32 num_hw_queries = 0;
	usz first = 0;
	usz last = (!partial_eval) ? sources.size() : 1;

	// Count number of queries available. This is an "opening" evaluation, if there is only one source, read it as-is.
	// The idea is to avoid scheduling a compute task unless we have to.
	for (usz i = first; i < last; ++i)
	{
		auto& query_info = m_occlusion_map[sources[i]->driver_handle];
		num_hw_queries += ::size32(query_info.indices);
	}

	if (m_device->get_conditional_render_support())
	{
		dst_stage = VK_PIPELINE_STAGE_CONDITIONAL_RENDERING_BIT_EXT;
		dst_access = VK_ACCESS_CONDITIONAL_RENDERING_READ_BIT_EXT;
	}
	else
	{
		dst_stage = VK_PIPELINE_STAGE_VERTEX_SHADER_BIT;
		dst_access = VK_ACCESS_SHADER_READ_BIT;
	}

	if (num_hw_queries == 1 && !partial_eval) [[ likely ]]
	{
		// Accept the first available query handle as the source of truth. No aggregation is required.
		for (usz i = first; i < last; ++i)
		{
			auto& query_info = m_occlusion_map[sources[i]->driver_handle];
			if (!query_info.indices.empty())
			{
				const auto& index = query_info.indices.front();
				m_occlusion_query_manager->get_query_result_indirect(*m_current_command_buffer, index, 1, m_cond_render_buffer->value, 0);

				vk::insert_buffer_memory_barrier(*m_current_command_buffer, m_cond_render_buffer->value, 0, 4,
					VK_PIPELINE_STAGE_TRANSFER_BIT, dst_stage,
					VK_ACCESS_TRANSFER_WRITE_BIT, dst_access);

				rsx::thread::begin_conditional_rendering(sources);
				return;
			}
		}

		// This is unreachable unless something went horribly wrong
		fmt::throw_exception("Unreachable");
	}
	else if (num_hw_queries > 0)
	{
		// We'll need to do some result aggregation using a compute shader.
		vk::buffer* scratch = nullptr;

		// Range latching. Because of how the query pool manages allocations using a stack, we get an inverse sequential set of handles/indices that we can easily group together.
		// This drastically boosts performance on some drivers like the NVIDIA proprietary one that seems to have a rather high cost for every individual query transer command.
		struct { u32 first, last; } query_range = { umax, 0 };

		auto copy_query_range_impl = [&]()
		{
			if (!scratch)
			{
				scratch = vk::get_scratch_buffer(*m_current_command_buffer, num_hw_queries * 4, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT);
			}

			const auto count = (query_range.last - query_range.first + 1);
			m_occlusion_query_manager->get_query_result_indirect(*m_current_command_buffer, query_range.first, count, scratch->value, dst_offset);
			dst_offset += count * 4;
		};

		for (usz i = first; i < last; ++i)
		{
			auto& query_info = m_occlusion_map[sources[i]->driver_handle];
			for (const auto& index : query_info.indices)
			{
				// First iteration?
				if (query_range.first == umax)
				{
					query_range = { index, index };
					continue;
				}

				// Head?
				if ((query_range.first - 1) == index)
				{
					query_range.first = index;
					continue;
				}

				// Tail?
				if ((query_range.last + 1) == index)
				{
					query_range.last = index;
					continue;
				}

				// Flush pending queue. In practice, this is never reached and we fall out to the spill block outside the loops
				copy_query_range_impl();

				// Start a new range for the current index
				query_range = { index, index };
			}
		}

		if (query_range.first != umax)
		{
			// Dangling queries, flush
			copy_query_range_impl();
		}

		// Sanity check
		ensure(scratch && dst_offset <= scratch->size());

		if (!partial_eval)
		{
			// Fast path should have been caught above
			ensure(dst_offset > 4);

			// Clear result to zero
			vkCmdFillBuffer(*m_current_command_buffer, m_cond_render_buffer->value, 0, 4, 0);

			vk::insert_buffer_memory_barrier(*m_current_command_buffer, m_cond_render_buffer->value, 0, 4,
				VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
				VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_WRITE_BIT);
		}

		vk::insert_buffer_memory_barrier(*m_current_command_buffer, scratch->value, 0, dst_offset,
			VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
			VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT);

		vk::get_compute_task<vk::cs_aggregator>()->run(*m_current_command_buffer, m_cond_render_buffer.get(), scratch, dst_offset / 4);

		vk::insert_buffer_memory_barrier(*m_current_command_buffer, m_cond_render_buffer->value, 0, 4,
			VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, dst_stage,
			VK_ACCESS_SHADER_WRITE_BIT, dst_access);
	}
	else if (m_program)
	{
		// This can sometimes happen when shaders are compiling, only log if there is a program hit
		rsx_log.warning("Dubious query data pushed to cond render! Please report to developers(q.pending=%d)", sources.front()->pending);
	}

	rsx::thread::begin_conditional_rendering(sources);
}

void VKGSRender::end_conditional_rendering()
{
	thread::end_conditional_rendering();
}

// vanillad1: GPU lighting (X300.2) ---------------------------------------------------------------------------------
// Destiny's deferred lighting SPU job (spu_deferred_lighting_job, docs/findings/spu_lighting.md) as one Vulkan compute
// pass, recorded where the RSX writes the frame slot's "G-buffer ready" word (nv308a.cpp).
// VANILLAD1_GPU_LIGHT: unset / 0 = off (the SPU path); probe = log the slots and surfaces, change nothing;
// shadow = run the pass into scratch memory only (its GPU cost; the SPUs still light the frame); 1 = the swap: the pass
// writes the light target (0xCEB60000) and G-buffer A's write-back pair (0x44813A80), and the SPU job is retired
// (its tile counter set to the last tile, (w/32)*(h/24)-1: 831 at 1024x624, 639 in a 1024x480 cutscene, so the six
// instances find no tile; 831 at 480 rows never completed the job: a 2 s RSX self-jump a frame). A frame that fails a check stays on the SPUs.
// <config>/vd1_gpu_light_dump.flag (shadow / 1): that frame is lit by the SPUs too; its inputs and the GPU result go to
// <config>/vd1_gpu_light_<n>.bin, the SPU's light target to <n>_spu.bin at the next ready word (tools/gpulight.py).
// vanillad1: X541: VANILLAD1_GPU_LIGHT_GUEST_TILE=1 (read once, logged once; unset / 0 = as before): the scaled pass (VD1_SCALED)
// leaves a tile alone only when the GUEST 32x24 tile(s) under it are all far, as the SPU job and the guest-size pass do. With
// it unset the far test runs on 32x24 HOST tiles (8x6 guest pixels at 400 %), so the sky pixels of a mixed guest tile keep
// what was drawn into the light target before the pass (the sun) where the job overwrites them: near the trees at the
// Cosmodrome spawn the full sun reaches the bright pass at 400 % (a white disc, rainbow rims, full-width streaks).
static bool vd1_gl_guest_tile()
{
	static const bool s_on = []()
	{
		const char* env = std::getenv("VANILLAD1_GPU_LIGHT_GUEST_TILE");
		const bool on = env && *env && std::strcmp(env, "0") != 0;
		if (on) rsx_log.notice("vanillad1: scaled GPU lighting skips far tiles by the guest 32x24 tile (VANILLAD1_GPU_LIGHT_GUEST_TILE=%s)", env);
		return on;
	}();
	return s_on;
}

namespace vk
{
	// vanillad1: X467.2 p28 (b): two variants of the shader: Scaled = VD1_SCALED 1, for a frame at a resolution-scaled host size
	// (a partial last tile, the rays at the host pixel centres); the guest-size pass compiles the text as before (VD1_SCALED 0)
	// vanillad1: X527.18: Variant = the shader's cheaper steps, each bit-equal to the stock pass (stock = 0): bits 0-1 VD1_IMG
	// (live GL1: 1 = depth, G-buffer A and the NV0039 source as sampled images, 2 = + the light target's far tiles), bit 2
	// VD1_POWLUT (GL2), bit 3 VD1_QUAD (GL3). One compute task per (Scaled, Variant), compiled at its first use.
	struct cs_vd1_gpu_light_base : compute_task
	{
		const vk::buffer* m_buf = nullptr;
		u32 m_len = 0;
		std::array<u32, 12> m_pc{};
		bool m_scaled_ok = true;   // vanillad1: X467.2 p28 (b): the shader guards a partial tile (an override file without VD1_SCALED: no)
		bool m_variant_ok = true;  // vanillad1: X527.18: an override file without the variant's macros: the caller takes stock
		u32 m_img = 0;             // vanillad1: X527.18 GL1: the sampled images bound at 1..3 (1) or 1..4 (2)
		std::array<const vk::image_view*, 4> m_views{};
		std::unique_ptr<vk::sampler> m_sampler;
		bool m_store = false;      // vanillad1: X527.18 SP16: the two output surfaces as storage images at 5 (G-buffer A) and 6 (light)
		std::array<const vk::image_view*, 2> m_store_views{};
		u32 m_store_binding = 1;  // vanillad1: X527.18 SP16 fix: the storage images' first binding, right after the samplers

		std::vector<glsl::program_input> get_inputs() override
		{
			auto result = compute_task::get_inputs();
			const u32 count = m_img >= 2 ? 4u : m_img ? 3u : 0u;
			for (u32 i = 0; i < count; i++)
			{
				result.push_back(glsl::program_input::make(::glsl::glsl_compute_program, "vd1_img" + std::to_string(i),
					vk::glsl::input_type_texture, 0, i + 1));
			}
			for (u32 i = 0; m_store && i < 2; i++)
			{
				result.push_back(glsl::program_input::make(::glsl::glsl_compute_program, "vd1_out" + std::to_string(i),
					vk::glsl::input_type_storage_texture, 0, m_store_binding + i));
			}
			return result;
		}

		void bind_resources(const vk::command_buffer& cmd) override
		{
			vkCmdPushConstants(cmd, m_program->layout(), VK_SHADER_STAGE_COMPUTE_BIT, 0, push_constants_size, m_pc.data());
			m_program->bind_uniform({ *m_buf, 0, m_len }, 0, 0);
			if (m_img)
			{
				if (!m_sampler)
				{
					m_sampler = std::make_unique<vk::sampler>(*vk::get_current_renderer(),
						VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
						VK_FALSE, 0.f, 1.f, 0.f, 0.f, VK_FILTER_NEAREST, VK_FILTER_NEAREST, VK_SAMPLER_MIPMAP_MODE_NEAREST, VK_BORDER_COLOR_FLOAT_OPAQUE_BLACK);
				}
				const vk::sampler& sampler = *m_sampler;
				const u32 count = m_img >= 2 ? 4u : 3u;
				for (u32 i = 0; i < count; i++)
				{
					m_program->bind_uniform({ *m_views[i], sampler }, 0, i + 1);   // the image in SHADER_READ_ONLY_OPTIMAL now
				}
			}
			for (u32 i = 0; m_store && i < 2; i++)
			{
				m_program->bind_uniform({ *m_store_views[i] }, 0, m_store_binding + i);   // vanillad1: X527.18 SP16: the surface in GENERAL now
			}
		}
	};

	// vanillad1: X527.18 round 2: the variant at run time (it was a template argument): bits 0-3 as above, bit 4 VD1_LSH
	// (live SP13), bit 5 VD1_SPLIT (SP14), bit 6 VD1_EARLY (SP15, only with bit 4)
	struct cs_vd1_gpu_light_v : cs_vd1_gpu_light_base
	{
		cs_vd1_gpu_light_v(bool scaled, u32 variant)
		{
			m_img = variant & 3u;
			m_store = (variant & 128u) != 0; // vanillad1: X527.18 SP16
			m_store_binding = 1u + (m_img >= 2 ? 4u : m_img ? 3u : 0u);
			ssbo_count = 1;
			use_push_constants = true;
			push_constants_size = 48;

			create();

			m_src =
			#include "../Program/GLSLSnippets/VD1GpuLight.glsl"
			;

			// <config>/vd1_gpu_light.glsl (the same file, R"( )" optional) replaces the built-in shader: no rebuild to try a fix
			std::string dir = fs::get_config_dir();
			if (!dir.empty() && dir.back() != '/' && dir.back() != '\\') dir += '/';
			if (fs::file f{ dir + "vd1_gpu_light.glsl" })
			{
				std::string text = f.to_string();
				const usz o1 = text.find("R\"(");
				const usz o2 = text.rfind(")\"");
				if (o1 != umax && o2 != umax && o2 > o1) text = text.substr(o1 + 3, o2 - o1 - 3);
				rsx_log.success("vanillad1: gpu light: the shader from %svd1_gpu_light.glsl (%u bytes)", dir, ::size32(text));
				m_scaled_ok = text.find("VD1_SCALED") != umax; // vanillad1: X467.2 p28 (b)
				// vanillad1: X527.18: a variant needs its macros in the file (else its bindings and the host's copies disagree)
				m_variant_ok = ((variant & 3u) == 0 || text.find("VD1_IMG") != umax) &&
					((variant & 4u) == 0 || text.find("VD1_POWLUT") != umax) &&
					((variant & 8u) == 0 || text.find("VD1_QUAD") != umax) &&
					((variant & 16u) == 0 || text.find("VD1_LSH") != umax) &&
					((variant & 32u) == 0 || text.find("VD1_SPLIT") != umax) &&
					((variant & 64u) == 0 || text.find("VD1_EARLY") != umax) &&
					((variant & 128u) == 0 || text.find("VD1_STORE") != umax);
				m_src = std::move(text);
			}

			const std::pair<std::string_view, std::string> syntax_replace[] =
			{
				{ "%vk", "1" },
				{ "%scaled", scaled ? "1" : "0" }, // vanillad1: X467.2 p28 (b)
				{ "%gtile", vd1_gl_guest_tile() ? "1" : "0" }, // vanillad1: X541 (VANILLAD1_GPU_LIGHT_GUEST_TILE)
				{ "%img", std::to_string(variant & 3u) }, // vanillad1: X527.18 GL1
				{ "%powlut", (variant & 4u) ? "1" : "0" }, // vanillad1: X527.18 GL2
				{ "%quad", (variant & 8u) ? "1" : "0" }, // vanillad1: X527.18 GL3
				{ "%lsh", (variant & 16u) ? "1" : "0" }, // vanillad1: X527.18 SP13
				{ "%split", (variant & 32u) ? "1" : "0" }, // vanillad1: X527.18 SP14
				{ "%early", (variant & 64u) ? "1" : "0" }, // vanillad1: X527.18 SP15
				{ "%store", (variant & 128u) ? "1" : "0" }, // vanillad1: X527.18 SP16
				{ "%sbg", std::to_string(m_store_binding) }, // vanillad1: X527.18 SP16 fix: the host's binding numbers
				{ "%sbl", std::to_string(m_store_binding + 1) },
			};

			m_src = fmt::replace_all(m_src, syntax_replace);

			// vanillad1: X527.18 SP16 fix: the descriptor table (VKProgramPipeline.cpp) sizes its slots by the number of inputs and
			// throws ("Some input bindings were not declared!") unless they are bindings 0 .. N-1, each once. Checked here, once:
			// a variant that fails is declined (m_variant_ok, logged) and the caller takes the stock pass and its copies.
			std::vector<u32> locations;
			for (const auto& in : get_inputs())
			{
				if (in.type != glsl::program_input_type::input_type_push_constant) locations.push_back(in.location);
			}
			std::sort(locations.begin(), locations.end());
			bool dense = true;
			for (usz i = 0; i < locations.size(); i++)
			{
				dense = dense && locations[i] == static_cast<u32>(i);
			}
			if (!dense)
			{
				m_variant_ok = false;
				rsx_log.error("vanillad1: gpu light variant 0x%x%s: its %u bindings are not 0 .. %u: declined (the stock pass and its copies)",
					variant, scaled ? " (scaled)" : "", ::size32(locations), ::size32(locations) - 1);
			}
		}
	};
	// vanillad1: X527.18: the task for (scaled, variant), made at its first use and kept in g_compute_tasks under a key of its
	// own (0x56440000 | scaled << 8 | variant, far above the type indices) so a renderer reset destroys it with the others
	inline cs_vd1_gpu_light_base* vd1_gpu_light_task(bool scaled, u32 variant)
	{
		const u32 key = 0x56440000u | (scaled ? 0x100u : 0u) | (variant & 0xffu);
		auto& e = g_compute_tasks[key];
		if (!e)
		{
			e = std::make_unique<cs_vd1_gpu_light_v>(scaled, variant);
			e->create();
		}
		return static_cast<cs_vd1_gpu_light_base*>(e.get());
	}

	// vanillad1: G-buffer byte on the GPU (X300.7): NV0039's 4 -> 1 gather from the surface's words in scratch: one byte of
	// each host word (byte 3 = A = the guest's first byte: A8R8G8B8 surfaces are byte-swapped into guest memory) packed four
	// to a word, little-endian, as the pass reads the 8-bit buffer
	struct cs_vd1_gbuf_byte : compute_task
	{
		const vk::buffer* m_buf = nullptr;
		u32 m_len = 0;
		std::array<u32, 4> m_pc{};   // o_x (words), o_m (words), the word count out, the shift

		cs_vd1_gbuf_byte()
		{
			ssbo_count = 1;
			use_push_constants = true;
			push_constants_size = 16;

			create();

			m_src =
				"#version 450\n"
				"layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;\n"
				"layout(set = 0, binding = 0, std430) buffer ssbo0 { uint data[]; };\n"
				"layout(push_constant) uniform push_block { uint o_x; uint o_m; uint count; uint shift; };\n"
				"void main()\n"
				"{\n"
				"	const uint i = gl_GlobalInvocationID.x;\n"
				"	if (i >= count) return;\n"
				"	const uint b = o_x + i * 4u;\n"
				"	data[o_m + i] = ((data[b] >> shift) & 255u) | (((data[b + 1u] >> shift) & 255u) << 8) |\n"
				"		(((data[b + 2u] >> shift) & 255u) << 16) | (((data[b + 3u] >> shift) & 255u) << 24);\n"
				"}\n";
		}

		void bind_resources(const vk::command_buffer& cmd) override
		{
			vkCmdPushConstants(cmd, m_program->layout(), VK_SHADER_STAGE_COMPUTE_BIT, 0, push_constants_size, m_pc.data());
			m_program->bind_uniform({ *m_buf, 0, m_len }, 0, 0);
		}
	};
}

namespace
{
	enum class vd1_gl_mode { off, probe, shadow, on };

	vd1_gl_mode vd1_gl_get_mode()
	{
		static const vd1_gl_mode s_mode = []()
		{
			const char* env = std::getenv("VANILLAD1_GPU_LIGHT");
			vd1_gl_mode m = vd1_gl_mode::on;
			if (!env || !*env || !std::strcmp(env, "0")) m = vd1_gl_mode::off;
			else if (!std::strcmp(env, "probe")) m = vd1_gl_mode::probe;
			else if (!std::strcmp(env, "shadow")) m = vd1_gl_mode::shadow;
			if (m != vd1_gl_mode::off) rsx_log.success("vanillad1: VANILLAD1_GPU_LIGHT=%s: GPU lighting %s", env,
				m == vd1_gl_mode::probe ? "probe (no change)" : m == vd1_gl_mode::shadow ? "shadow (the GPU pass into scratch, the SPUs light)" : "on (the GPU lights, the SPU job retired)");
			return m;
		}();
		return s_mode;
	}

	// vanillad1: X467.2 p28 (b): VANILLAD1_GPU_LIGHT_SCALED=1 (read once, logged once; 0 / unset = as before): at a Resolution
	// Scale != 100 the pass takes the hand-off surfaces at their host size (1280 x 780 at 125 %) and lights the frame there
	bool vd1_gl_scaled()
	{
		static const bool s_on = []()
		{
			const char* env = std::getenv("VANILLAD1_GPU_LIGHT_SCALED");
			const bool on = env && *env && std::strcmp(env, "0") != 0;
			if (on) rsx_log.notice("vanillad1: GPU lighting at the host size of a resolution-scaled frame (VANILLAD1_GPU_LIGHT_SCALED=%s)", env);
			return on;
		}();
		return s_on;
	}

	// vanillad1: X515.6 p30: VANILLAD1_GPU_LIGHT_ZRELOAD=1 (read once, logged once; unset / 0 = as before): at the ready word the
	// depth hand-off surface (0x445A3A80) whose memory no longer matches its tag (test() fails: the SPUs rewrote the flushed raw
	// depth as linear depth) but whose RCB hash says "same" (a frame identical to the one before) is reloaded from guest memory
	// anyway: its RCB record is cleared, so the read barrier takes the "first" branch (VKRenderTargets.cpp vd1_rcb_reload_due).
	// Stock RCB leaves the blit's raw words in the image: every tile reads far depth and the frame is unlit (fault D).
	bool vd1_gl_zreload()
	{
		static const bool s_on = []()
		{
			const char* env = std::getenv("VANILLAD1_GPU_LIGHT_ZRELOAD");
			const bool on = env && *env && std::strcmp(env, "0") != 0;
			if (on) rsx_log.notice("vanillad1: GPU lighting reloads a changed depth hand-off the RCB hash calls the same (VANILLAD1_GPU_LIGHT_ZRELOAD=%s)", env);
			return on;
		}();
		return s_on;
	}

	// vanillad1: X527.18 GL3: the quad gate needs clustered subgroup ops in compute and a subgroup of 4 or more (read once,
	// logged once); without them GL3 is declined (counted) and the pass keeps its barrier
	bool vd1_gl_quad_ok()
	{
		static const bool s_ok = []()
		{
			VkPhysicalDeviceSubgroupProperties sg{};
			sg.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES;
			VkPhysicalDeviceProperties2 p2{};
			p2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
			p2.pNext = &sg;
			const VkPhysicalDevice dev = vk::get_current_renderer()->gpu();
			vkGetPhysicalDeviceProperties2(dev, &p2);
			const bool compute = (sg.supportedStages & VK_SHADER_STAGE_COMPUTE_BIT) != 0;
			const bool clustered = (sg.supportedOperations & VK_SUBGROUP_FEATURE_CLUSTERED_BIT) != 0;
			const bool ok = sg.subgroupSize >= 4 && compute && clustered;
			rsx_log.notice("vanillad1: gpu light GL3: subgroup size %u, compute stage %d, clustered ops %d: the quad gate %s",
				sg.subgroupSize, compute, clustered, ok ? "available" : "not available (GL3 declined)");
			return ok;
		}();
		return s_ok;
	}

	struct vd1_gl_counters
	{
		u32 calls = 0, lit = 0, shadow = 0, slot = 0, unfilled = 0, nosurf = 0, badsurf = 0, taken = 0, dumps = 0;
		u32 gb_gpu = 0, gb_nomatch = 0, gb_taken = 0;   // vanillad1: G-buffer byte on the GPU (X300.7)
		u32 sc_frames = 0, sc_mismatch = 0, sc_override = 0, sc_w = 0, sc_h = 0;   // vanillad1: X467.2 p28 (b)
		u32 zsame = 0, zreload = 0;   // vanillad1: X515.6 p30: lit frames with a stale "same" depth hand-off; reloads VANILLAD1_GPU_LIGHT_ZRELOAD forced
		u32 gl_img = 0, gl_imgx = 0, gl_lut = 0, gl_quad = 0, gl_noquad = 0, gl_override = 0;   // vanillad1: X527.18: passes per step, declines
		u32 gl_lsh = 0, gl_split = 0, gl_early = 0;   // vanillad1: X527.18 round 2: passes with SP13 / SP14 / SP15
		u32 gl_store = 0, gl_nostore = 0;              // vanillad1: X527.18 SP16: passes storing into the surfaces; declined
		u64 last_ms = 0;
	} s_vd1_gl;

	void vd1_gl_tick(u32& released)
	{
		const u64 now = get_system_time() / 1000;
		auto& c = s_vd1_gl;
		if (!c.last_ms) { c.last_ms = now; return; }
		if (now - c.last_ms < 10000) return;
		c.last_ms = now;
		rsx_log.notice("vanillad1: gpu light 10s: ready=%u lit=%u shadow=%u declined: slot=%u unfilled=%u nosurf=%u badsurf=%u taken=%u; dumps=%u; "
			"gbuf byte: gpu=%u (copy skipped %u) no match=%u copies run=%u zsame=%u zreload=%u", // zsame, zreload: vanillad1: X515.6 p30
			c.calls, c.lit, c.shadow, c.slot, c.unfilled, c.nosurf, c.badsurf, c.taken, c.dumps, c.gb_gpu, c.gb_taken, c.gb_nomatch, released, c.zsame, c.zreload);
		if (vd1_gl_scaled()) // vanillad1: X467.2 p28 (b)
			rsx_log.notice("vanillad1: gpu light scaled 10s: passes at a host size=%u (last %ux%u); declined: surfaces of two sizes=%u, override shader without VD1_SCALED=%u",
				c.sc_frames, c.sc_w, c.sc_h, c.sc_mismatch, c.sc_override);
		if (vd1::live(vd1::lf::GL1) || vd1::live(vd1::lf::GL2) || vd1::live(vd1::lf::GL3) || c.gl_img || c.gl_lut || c.gl_quad) // vanillad1: X527.18
			rsx_log.notice("vanillad1: gpu light steps 10s: GL1=%u GL2=%u GL3=%u; passes: images=%u (8-bit byte from the image %u) table=%u quad=%u; "
				"declined: quad (no subgroup clustered ops)=%u, override shader without the macros=%u",
				vd1::live(vd1::lf::GL1), vd1::live(vd1::lf::GL2), vd1::live(vd1::lf::GL3), c.gl_img, c.gl_imgx, c.gl_lut, c.gl_quad, c.gl_noquad, c.gl_override);
		if (vd1::live(vd1::lf::SP13) || vd1::live(vd1::lf::SP14) || vd1::live(vd1::lf::SP15) || vd1::live(vd1::lf::SP16) || c.gl_lsh || c.gl_split) // vanillad1: X527.18 round 2
			rsx_log.notice("vanillad1: gpu light steps 2 10s: SP13 (light list)=%u SP14 (split tiles)=%u SP15 (unreached lights out)=%u SP16 (stores)=%u; "
				"passes: list=%u split=%u early=%u stores=%u; stores declined (shadow, dump or surfaces without storage)=%u",
				vd1::live(vd1::lf::SP13), vd1::live(vd1::lf::SP14), vd1::live(vd1::lf::SP15), vd1::live(vd1::lf::SP16), c.gl_lsh, c.gl_split, c.gl_early,
				c.gl_store, c.gl_nostore);
		c = {}; c.last_ms = now;
		released = 0;
	}

	u32 vd1_be32(u32 ea) { return *vm::get_super_ptr<u32>(ea); }
	std::string vd1_gl_dir()
	{
		std::string dir = fs::get_config_dir();
		if (!dir.empty() && dir.back() != '/' && dir.back() != '\\') dir += '/';
		return dir;
	}
	u32 vd1_align(u32 v) { return (v + 255u) & ~255u; }
}

void VKGSRender::vd1_gpu_light_ready(u32 ea)
{
	const vd1_gl_mode mode = vd1_gl_get_mode();
	if (mode == vd1_gl_mode::off)
	{
		return;
	}

	auto& c = s_vd1_gl;
	c.calls++;
	vd1_gl_tick(m_vd1_nv0039_released);

	// A dump waiting for the SPU's result: the previous frame's job is done by now (the PPU waited for it before the
	// draws that sample the target; this frame's job waits for this word)
	if (!m_vd1_gl_spu_file.empty())
	{
		const u32 lt = m_vd1_gl_spu_ea[0], pitch = m_vd1_gl_spu_ea[1], gb = m_vd1_gl_spu_ea[2];
		const u32 w = m_vd1_gl_spu_ea[3] & 0xffff, h = m_vd1_gl_spu_ea[3] >> 16;
		fs::file f(m_vd1_gl_spu_file, fs::rewrite);
		for (u32 y = 0; y < h; y++) f.write(vm::get_super_ptr<u8>(lt + y * pitch), w * 8);
		f.write(vm::get_super_ptr<u8>(gb), w * h * 4);
		rsx_log.notice("vanillad1: gpu light: the SPU's result for the dump -> %s", m_vd1_gl_spu_file);
		m_vd1_gl_spu_file.clear();
	}

	// The slot: three 0x280-B parameter blocks at 0x019562f0, their ready words at 0x44126c80 + 4k
	if (ea < 0x44126c80u || ea >= 0x44126c80u + 12 || (ea & 3))
	{
		c.slot++;
		return;
	}
	const u32 slot = (ea - 0x44126c80u) / 4;
	const u32 P = 0x019562f0u + slot * 0x280u;
	if (vd1_be32(P + 0x48) != ea)
	{
		c.slot++;
		return;
	}
	const u32 n = vd1_be32(P + 0x0c), lights_ea = vd1_be32(P + 0x04);
	const u32 gb_ea = vd1_be32(P + 0x4c), mk_ea = vd1_be32(P + 0x50), z_ea = vd1_be32(P + 0x54), lt_ea = vd1_be32(P + 0x58);
	const u32 w = vd1_be32(P + 0x64), h = vd1_be32(P + 0x68), lt_pitch = vd1_be32(P + 0x6c);
	const u32 ctr_ea = vd1_be32(P + 0x70), tab_ea = vd1_be32(P + 0x7c);

	// lighting_params_fill resets the tile counter to -1 for the frame; anything else = not filled yet, or taken
	if (n == 0 || n > 200 || w != 1024 || h == 0 || h > 624 || (h % 24) || lt_pitch != 8192 || vd1_be32(ctr_ea) != 0xffffffffu)
	{
		c.unfilled++;
		return;
	}

	static u32 s_probe_logs = 0;
	const bool log_now = (mode == vd1_gl_mode::probe) && (s_probe_logs < 12 || (c.calls % 600) == 0);
	if (log_now) s_probe_logs++;

	// vanillad1: X467.2 p28 (b): the frame's w x h on a surface's host image (rsx::apply_resolution_scale, as the texture cache
	// scales a region of a surface); with VANILLAD1_GPU_LIGHT_SCALED unset, w x h itself (the stock test below)
	auto host_size = [&](vk::render_target* s) -> std::pair<u32, u32>
	{
		if (!vd1_gl_scaled()) return { w, h };
		const auto [sw, sh] = rsx::apply_resolution_scale<true>(s->get_resolution_scaling_config(), static_cast<u16>(w), static_cast<u16>(h),
			static_cast<u16>(s->get_surface_width<rsx::surface_metrics::pixels>()), static_cast<u16>(s->get_surface_height<rsx::surface_metrics::pixels>()));
		return { sw, sh };
	};
	u32 W = 0, H = 0;   // vanillad1: X467.2 p28 (b): the pass's size (the first usable surface's host size; = w x h unscaled)
	bool sizes_differ = false;

	auto find = [&](u32 addr, u32 pitch, VkFormat fmt, const char* what) -> vk::render_target*
	{
		vk::render_target* s = m_rtts.get_surface_at(addr);
		if (!s)
		{
			if (log_now) rsx_log.notice("vanillad1: gpu light probe: slot %u %s 0x%x: no surface", slot, what, addr);
			c.nosurf++;
			return nullptr;
		}
		const auto [sw, sh] = host_size(s); // vanillad1: X467.2 p28 (b)
		const bool ok = !s->is_depth_surface() && s->samples() == 1 && s->format() == fmt &&
			s->get_surface_width<rsx::surface_metrics::pixels>() == w && s->get_surface_height<rsx::surface_metrics::pixels>() >= h &&
			s->width() == sw && s->height() >= sh && s->get_rsx_pitch() == pitch;
		if (log_now || !ok)
		{
			static u32 s_bad_logs = 0;
			if (log_now || s_bad_logs++ < 20)
				rsx_log.notice("vanillad1: gpu light %s: slot %u %s 0x%x: %ux%u (image %ux%u) pitch %u fmt %d samples %u depth %d dirty %d -> %s",
					ok ? "probe" : "surface", slot, what, addr, s->get_surface_width<rsx::surface_metrics::pixels>(), s->get_surface_height<rsx::surface_metrics::pixels>(),
					s->width(), s->height(), s->get_rsx_pitch(), static_cast<int>(s->format()), s->samples(), s->is_depth_surface(), s->dirty(), ok ? "ok" : "unusable");
		}
		if (!ok)
		{
			c.badsurf++;
			return nullptr;
		}
		if (!W) { W = sw; H = sh; }
		else if (sw != W || sh != H) sizes_differ = true; // vanillad1: X467.2 p28 (b): never unscaled (all w x h)
		return s;
	};
	vk::render_target* zs = find(z_ea, w * 4, VK_FORMAT_B8G8R8A8_UNORM, "depth");
	vk::render_target* gs = find(gb_ea, w * 4, VK_FORMAT_B8G8R8A8_UNORM, "gbuffer");
	vk::render_target* ls = find(lt_ea, lt_pitch, VK_FORMAT_R16G16B16A16_SFLOAT, "light");
	if (!zs || !gs || !ls || mode == vd1_gl_mode::probe)
	{
		return;
	}
	// vanillad1: X467.2 p28 (b): a scaled frame: one host size for the three, and a shader that guards a partial tile
	const bool host_scaled = (W != w || H != h);
	if (sizes_differ || (host_scaled && !vk::vd1_gpu_light_task(true, 0)->m_scaled_ok))
	{
		static u32 s_sc_logs = 0;
		if (s_sc_logs++ < 10)
			rsx_log.notice("vanillad1: gpu light scaled: slot %u declined: %s (depth %ux%u, G-buffer A %ux%u, light %ux%u)", slot,
				sizes_differ ? "the surfaces' host sizes differ" : "the override shader has no VD1_SCALED guard", zs->width(), zs->height(), gs->width(), gs->height(), ls->width(), ls->height());
		(sizes_differ ? c.sc_mismatch : c.sc_override)++;
		return;
	}

	bool dump = false;
	static u32 s_flag_check = 0;
	// vanillad1: live switch E14 (X302): on = no file check; flip it off to take a dump
	if (!vd1::live(vd1::lf::E14) && (s_flag_check++ % 30) == 0)
	{
		const std::string flag = vd1_gl_dir() + "vd1_gpu_light_dump.flag";
		if (fs::is_file(flag))
		{
			fs::remove_file(flag);
			dump = true;
		}
	}
	if (dump && host_scaled)
	{
		// vanillad1: X467.2 p28 (b): tools/gpulight.py reads guest-size dumps
		dump = false;
		rsx_log.notice("vanillad1: gpu light: no dump at a scaled host size (%ux%u)", W, H);
	}
	const bool swap = (mode == vd1_gl_mode::on) && !dump;

	// vanillad1: G-buffer byte on the GPU (X300.7): this frame's NV0039 copy into the 8-bit buffer, held (or, check, run as
	// before): the pass gathers the byte from the copy's source surface on the GPU instead of reading guest memory
	vk::render_target* xs = nullptr;
	const rsx::vd1_nv0039_args& held = m_vd1_nv0039_held;
	if (held.state != rsx::vd1_nv0039_args::none)
	{
		vk::render_target* s = (held.dst == mk_ea && held.line_length == w && held.line_count >= h && held.out_pitch == static_cast<s32>(w)) ?
			m_rtts.get_surface_at(held.src) : nullptr;
		if (s && !s->is_depth_surface() && s->samples() == 1 && s->format() == VK_FORMAT_B8G8R8A8_UNORM &&
			s->get_surface_width<rsx::surface_metrics::pixels>() == w && s->width() == W &&
			s->get_surface_height<rsx::surface_metrics::pixels>() >= h && s->height() >= H && s->get_rsx_pitch() == static_cast<u32>(held.in_pitch) &&
			host_size(s) == std::pair<u32, u32>{ W, H }) // vanillad1: X467.2 p28 (b): at the pass's host size (W x H = w x h unscaled)
		{
			xs = s;
		}
		else
		{
			c.gb_nomatch++;
			static u32 s_nomatch_logs = 0;
			if (s_nomatch_logs++ < 10)
				rsx_log.notice("vanillad1: gbuf gpu: slot %u: the NV0039 0x%x -> 0x%x %ux%u pitch %d (8-bit buffer 0x%x, %ux%u): %s; the copy runs",
					slot, held.src, held.dst, held.line_length, held.line_count, held.in_pitch, mk_ea, w, h, s ? "the surface does not fit" : "no match / no surface");
		}
	}
	static const u32 s_gb_shift = []()
	{
		const char* env = std::getenv("VANILLAD1_GBUF_BYTE"); // the host byte of the surface word (default 3 = A)
		return 8u * ((env && *env >= '0' && *env <= '3') ? static_cast<u32>(*env - '0') : 3u);
	}();
	static u32 s_gb_checks = 0;
	const bool gb_check = xs && held.state == rsx::vd1_nv0039_args::check && !dump && !host_scaled && (s_gb_checks++ % 10) == 0;

	// vanillad1: X527.18: this frame's variant of the pass (live GL1 / GL2 / GL3; 0 = stock). An override shader without the
	// variant's macros keeps the stock pass.
	u32 gl_variant = std::min<u32>(vd1::live(vd1::lf::GL1), 2u) | (vd1::live(vd1::lf::GL2) ? 4u : 0u);
	if (vd1::live(vd1::lf::GL3))
	{
		if (vd1_gl_quad_ok()) gl_variant |= 8u;
		else c.gl_noquad++;
	}
	// vanillad1: X527.18 round 2 (live): SP13 the tile's visible lights as a list with their records in shared memory; SP14 a
	// tile as three 32 x 8 groups; SP15 the lights that cannot reach a group left out of its list (it needs the list: SP13 on)
	if (vd1::live(vd1::lf::SP13) || vd1::live(vd1::lf::SP15)) gl_variant |= 16u;
	if (vd1::live(vd1::lf::SP14)) gl_variant |= 32u;
	if (vd1::live(vd1::lf::SP15)) gl_variant |= 64u;
	// vanillad1: X527.18 SP16 (live; the surfaces need VANILLAD1_GPU_LIGHT_STORE=1 at boot): the pass stores into G-buffer A and
	// the light target itself, on a swap frame (never shadow: it must not touch the surfaces) that is not a dump (the file
	// takes the buffer's words), when both surfaces were made for it; GL1 then reads its inputs from the images (GL1=1)
	if (vd1::live(vd1::lf::SP16))
	{
		auto storable = [](const vk::render_target* s)
		{
			return (s->info.usage & VK_IMAGE_USAGE_STORAGE_BIT) && (s->info.flags & VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT);
		};
		if (swap && storable(gs) && storable(ls)) gl_variant = (gl_variant & ~3u) | 1u | 128u;
		else c.gl_nostore++;
	}
	vk::cs_vd1_gpu_light_base* job = vk::vd1_gpu_light_task(host_scaled, gl_variant);
	if (gl_variant && !job->m_variant_ok)
	{
		c.gl_override++;
		gl_variant = 0;
		job = vk::vd1_gpu_light_task(host_scaled, 0);
	}
	const u32 gl_img = gl_variant & 3u;
	const bool gl_lut = (gl_variant & 4u) != 0;   // GL2: c, d from the table the pass fills on the card (the CPU's table unused)
	if (gl_variant & 8u) c.gl_quad++;              // GL3: the quad gate by subgroup ops (the shader's own fallback is per tile)
	const u32 gl_rows = (gl_variant & 32u) ? 3u : 1u;   // SP14: three groups a tile row
	if (gl_variant & 16u) c.gl_lsh++;
	if (gl_variant & 32u) c.gl_split++;
	if (gl_variant & 64u) c.gl_early++;
	const bool gl_store = (gl_variant & 128u) != 0;   // SP16: no copy of the light target in, nor of either surface out
	if (gl_store) c.gl_store++;
	// GL1: depth and G-buffer A are read from their surfaces (a dump frame still copies them out for the file); the NV0039
	// source too, except in a gather-check frame (its copy and the gather run as before); at 2, the light target's copy in goes
	const bool img_x = gl_img && xs && !gb_check;

	// The swap: the six SPU instances take the tile past the last first and exit (the PPU's waits complete as usual)
	if (swap)
	{
		rsx::reservation_lock<true> lock(ctr_ea, 4);
		auto& ctr = *vm::get_super_ptr<u32>(ctr_ea);
		if (ctr != 0xffffffffu)
		{
			c.taken++;
			return;
		}
		ctr = (w / 32u) * (h / 24u) - 1u;   // the SPU job's own last tile: the guest size (X467.2: whatever the pass's host size)
		vd1_hook_note_write(ctr_ea, 4);     // vanillad1: X548.3 T2 review I2: a hook's guest write, checked against A's ranges (B, an I-cut word)
	}

	// The scratch layout (bytes): depth, G-buffer A, the 8-bit buffer, the light target, P, lights, table, LUT, [G-buffer A in],
	// [the NV0039 source surface's words (X300.7)]
	// vanillad1: X467.2 p28 (b): all per-pixel arrays at the pass's size W x H (= w x h unscaled)
	const u32 px = W * H;
	const u32 O_Z = 0, O_G = vd1_align(O_Z + px * 4), O_M = vd1_align(O_G + px * 4), O_L = vd1_align(O_M + px);
	const u32 O_P = vd1_align(O_L + px * 8), O_LT = vd1_align(O_P + 0x280), O_T = vd1_align(O_LT + n * 240), O_LUT = vd1_align(O_T + 0x9350);
	const u32 O_G0 = vd1_align(O_LUT + 2048), total_l = dump ? vd1_align(O_G0 + px * 4) : O_G0;
	const u32 O_X = total_l, total = (xs && !img_x) ? vd1_align(O_X + px * 4 + ((px & 3) ? 16u : 0u)) : total_l;   // + the gather's last partial word (X467.2); X527.18: none read from the image

	auto* cmd = m_current_command_buffer;

	// vanillad1: X515.6 p30: the depth hand-off as its read barrier is about to judge it under the RCB rule (VKRenderTargets.cpp
	// memory_barrier: in VANILLAD1_RCB_RANGE and size, a tag, a record): the hash says "same" (no reload) while its memory has
	// changed since the surface last matched it (test() fails). Counted whatever the switch says; VANILLAD1_GPU_LIGHT_ZRELOAD
	// clears the record so the barrier reloads it from guest memory (the reload of every other lit frame, one 2.5 MB upload).
	if (zs->vd1_seen_valid && zs->last_use_tag &&
		rsx::vd1_rcb_covers(zs->get_memory_range()) &&
		rsx::vd1_rcb_size_ok(zs->get_surface_width<rsx::surface_metrics::pixels>(), zs->get_surface_height<rsx::surface_metrics::pixels>()))
	{
		std::array<u64, 2> zb{};
		if (zs->vd1_rcb_bands(zb) && zb == zs->vd1_seen && !zs->test())
		{
			if (swap) c.zsame++;
			if (vd1_gl_zreload())
			{
				zs->vd1_seen_valid = false;
				c.zreload++;
			}
		}
	}

	for (vk::render_target* s : { zs, gs, ls })
	{
		s->read_barrier(*cmd);
	}
	if (xs)
	{
		xs->read_barrier(*cmd);
	}

	vk::buffer* sb = vk::get_scratch_buffer(*cmd, total, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT);
	auto region = [&](vk::render_target* s, u32 off)
	{
		VkBufferImageCopy r{};
		r.bufferOffset = off;
		r.bufferRowLength = W;   // vanillad1: X467.2 p28 (b): the host size (= w x h unscaled)
		r.bufferImageHeight = H;
		r.imageSubresource = { s->aspect(), 0, 0, 1 };
		r.imageExtent = { W, H, 1 };
		return r;
	};
	for (auto [s, off] : { std::pair{ zs, O_Z }, std::pair{ gs, O_G }, std::pair{ ls, O_L } })
	{
		// vanillad1: X527.18 GL1: the shader reads depth and G-buffer A from the surfaces; a dump frame still writes them to the
		// file (depth at O_Z, G-buffer A in at O_G0, straight from the surface); at GL1=2 the light target's far tiles too
		u32 to = off;
		if (gl_img && s == zs && !dump) continue;
		if (gl_img && s == gs)
		{
			if (!dump) continue;
			to = O_G0;
		}
		if ((gl_img >= 2 || gl_store) && s == ls) continue;
		s->push_layout(*cmd, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
		vk::copy_image_to_buffer(*cmd, s, sb, region(s, to));
		s->pop_layout(*cmd);
	}
	if (xs && !img_x) // vanillad1: X527.18 GL1: none when the shader reads the byte from the image
	{
		xs->push_layout(*cmd, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
		vk::copy_image_to_buffer(*cmd, xs, sb, region(xs, O_X));
		xs->pop_layout(*cmd);
	}

	// Guest memory through the unprotected view: P, the lights, the static table (byte-swapped to host words), the 8-bit
	// buffer (bytes; the RSX wrote it with NV0039 earlier in this FIFO), the LUT the job builds from P+0x16c / +0x1cc
	auto& up = *vk::get_upload_heap();
	const u32 U_P = 0, U_LT = vd1_align(0x280), U_T = vd1_align(U_LT + n * 240), U_LUT = vd1_align(U_T + 0x9350), U_M = vd1_align(U_LUT + 2048);
	const u32 up_len = xs ? U_M : U_M + px;   // vanillad1: G-buffer byte on the GPU (X300.7): no 8-bit buffer from guest memory
	const usz up_off = up.alloc<256>(up_len);
	u8* dst = up.map<u8>(up_off, up_len);
	auto swap_words = [&](u32 to, u32 from, u32 bytes)
	{
		const auto* src = vm::get_super_ptr<u32>(from);
		u32* out = reinterpret_cast<u32*>(dst + to);
		for (u32 i = 0; i < bytes / 4; i++) out[i] = src[i];
	};
	swap_words(U_P, P, 0x280);
	if (host_scaled)
	{
		// vanillad1: X467.2 p28 (b): the pass's copy of P carries the host size (the shader's w, h; the guest's P is left alone)
		u32* pw = reinterpret_cast<u32*>(dst + U_P);
		pw[0x64 / 4] = W;
		pw[0x68 / 4] = H;
	}
	swap_words(U_LT, lights_ea, n * 240);
	swap_words(U_T, tab_ea, 0x9350);
	if (!gl_lut) // vanillad1: X527.18 GL2: the pass fills its own table on the card (512 pow calls a frame less here)
	{
		const auto* pf = vm::get_super_ptr<f32>(P);
		const f32 p16c = pf[0x16c / 4], p1cc = pf[0x1cc / 4];
		f32* lut = reinterpret_cast<f32*>(dst + U_LUT);
		for (u32 i = 0; i < 256; i++)
		{
			const f32 v = static_cast<f32>(i) / 255.f;
			const f32 s = std::max(v * v, 1e-4f);
			lut[i * 2] = std::pow(s, p1cc);
			lut[i * 2 + 1] = std::pow(s, p16c);
		}
	}
	if (!xs && !host_scaled)
	{
		std::memcpy(dst + U_M, vm::get_super_ptr<u8>(mk_ea), px);
	}
	else if (!xs)
	{
		// vanillad1: X467.2 p28 (b): the guest's 8-bit buffer (pitch w) to the host size, nearest (vkCmdBlitImage's sample points)
		const u8* mk = vm::get_super_ptr<u8>(mk_ea);
		for (u32 y = 0; y < H; y++)
		{
			const u32 gy = std::min<u32>(h - 1, static_cast<u32>((2ull * y + 1) * h / (2ull * H)));
			for (u32 x = 0; x < W; x++)
			{
				dst[U_M + y * W + x] = mk[gy * w + std::min<u32>(w - 1, static_cast<u32>((2ull * x + 1) * w / (2ull * W)))];
			}
		}
	}
	up.unmap();
	if (up.is_dirty())
	{
		up.sync(*cmd);
	}
	const VkBufferCopy copies[] =
	{
		{ up_off + U_P, O_P, 0x280 }, { up_off + U_LT, O_LT, n * 240 }, { up_off + U_T, O_T, 0x9350 },
		{ up_off + U_LUT, O_LUT, 2048 }, { up_off + U_M, O_M, px },
	};
	vkCmdCopyBuffer(*cmd, up.heap->value, sb->value, xs ? 4 : 5, copies);
	vk::insert_buffer_memory_barrier(*cmd, sb->value, 0, total, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
		VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
	if (xs)
	{
		if (!img_x) // vanillad1: X527.18 GL1: the pass takes the byte from the image itself
		{
			// vanillad1: G-buffer byte on the GPU (X300.7): the 8-bit buffer gathered from the surface's words
			auto* gather = vk::get_compute_task<vk::cs_vd1_gbuf_byte>();
			gather->m_buf = sb;
			gather->m_len = total;
			gather->m_pc = { O_X / 4, O_M / 4, (px + 3) / 4, s_gb_shift };   // vanillad1: X467.2 p28 (b): a partial last word at an odd host size
			gather->run(*cmd, ((px + 3) / 4 + 255) / 256, 1, 1);
			vk::insert_buffer_memory_barrier(*cmd, sb->value, O_M, px, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
				VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT);
		}
		c.gb_gpu++;
		if (swap && held.state == rsx::vd1_nv0039_args::held)
		{
			m_vd1_nv0039_held.state = rsx::vd1_nv0039_args::none;   // taken: the copy (and its readback of the surface) never runs
			c.gb_taken++;
		}
	}
	if (dump && !gl_img) // vanillad1: X527.18 GL1: G-buffer A in went to O_G0 straight from the surface
	{
		const VkBufferCopy keep_in = { O_G, O_G0, px * 4 };
		vkCmdCopyBuffer(*cmd, sb->value, sb->value, 1, &keep_in);
		vk::insert_buffer_memory_barrier(*cmd, sb->value, O_G0, px * 4, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
			VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT);
	}

	// vanillad1: X527.18 GL1: the surfaces the pass samples, in SHADER_READ_ONLY_OPTIMAL for the dispatch (that layout's own
	// barrier waits for the fragment / vertex stages only: the global barriers bring the compute stage in, as vd1_area_shrink.h)
	// vanillad1: X527.18 SP16: with the stores, G-buffer A is read and written by the dispatch and the light target written:
	// every surface it touches in GENERAL (a sampled image may use it), the two outputs re-intersected first as the copy out
	// does, and their uint views (identity swizzle) made for this dispatch only
	vk::render_target* sampled[4] = { zs, gs, img_x ? xs : nullptr, (gl_img >= 2 || gl_store) ? ls : nullptr };
	std::unique_ptr<vk::image_view> store_views[2];
	if (gl_store)
	{
		m_rtts.prepare_transfer_target(*cmd, gs, rsx::surface_access::transfer_write);
		m_rtts.prepare_transfer_target(*cmd, ls, rsx::surface_access::transfer_write);
	}
	if (gl_img)
	{
		const VkImageLayout gl_layout = gl_store ? VK_IMAGE_LAYOUT_GENERAL : VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
		for (vk::render_target* s : sampled)
		{
			if (s) s->push_layout(*cmd, gl_layout);
		}
		vk::insert_global_memory_barrier(*cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
			VK_ACCESS_MEMORY_WRITE_BIT, gl_store ? (VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT) : VK_ACCESS_SHADER_READ_BIT);
		if (gl_store)
		{
			const VkComponentMapping identity = { VK_COMPONENT_SWIZZLE_IDENTITY, VK_COMPONENT_SWIZZLE_IDENTITY, VK_COMPONENT_SWIZZLE_IDENTITY, VK_COMPONENT_SWIZZLE_IDENTITY };
			const VkImageSubresourceRange range = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
			store_views[0] = std::make_unique<vk::image_view>(*m_device, gs, VK_FORMAT_R32_UINT, VK_IMAGE_VIEW_TYPE_2D, identity, range);
			store_views[1] = std::make_unique<vk::image_view>(*m_device, ls, VK_FORMAT_R32G32_UINT, VK_IMAGE_VIEW_TYPE_2D, identity, range);
			job->m_store_views = { store_views[0].get(), store_views[1].get() };
		}
		for (u32 i = 0; i < 4; i++)
		{
			// binding 3 without the NV0039 source: G-buffer A as a stand-in (flags bit 2 off: the shader reads o_m)
			vk::render_target* s = sampled[i] ? sampled[i] : (i == 2 ? gs : nullptr);
			job->m_views[i] = s ? s->get_view(rsx::default_remap_vector.with_encoding(vk::VK_REMAP_IDENTITY)) : nullptr;
		}
		c.gl_img++;
		if (img_x) c.gl_imgx++;
	}
	// flags: bit 0 the light target, bit 1 the G-buffer pair; X527.18 GL1: bit 2 the byte from the image, at bit 16+ its shift
	const u32 gl_flags = 3u | (img_x ? (4u | (s_gb_shift << 16)) : 0u);

	job->m_buf = sb;
	job->m_len = O_G0;
	if (gl_lut)
	{
		// vanillad1: X527.18 GL2: the table pass: one group of the same shader (flags bit 4) writes c, d for the 256 bytes at
		// O_LUT (after the upload barrier above: it orders the CPU table's copy before these writes)
		job->m_pc = { O_Z / 4, O_G / 4, O_M / 4, O_L / 4, O_P / 4, O_LT / 4, O_T / 4, n, gl_flags | 16u, O_LUT / 4, 0u, 0u };
		job->run(*cmd, 1, 1, 1);
		vk::insert_buffer_memory_barrier(*cmd, sb->value, O_LUT, 2048, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
			VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT);
		c.gl_lut++;
	}
	if (!host_scaled)
	{
		job->m_pc = { O_Z / 4, O_G / 4, O_M / 4, O_L / 4, O_P / 4, O_LT / 4, O_T / 4, n, gl_flags, O_LUT / 4, 0u, 0u };
		job->run(*cmd, w / 32, (h / 24) * gl_rows, 1);
	}
	else
	{
		// vanillad1: X467.2 p28 (b): the scaled variant over ceil(W / 32) x ceil(H / 24) tiles (780 / 24 = 32.5 at 125 %), the rays
		// at the host pixel centres: host pixel k's centre is guest (k + 0.5) / s and the SPU's pixel j sits at u = j / w, so
		// u = (k + 0.5 - 0.5 s) / W, s = W / w (VD1GpuLight.glsl bias_x / bias_y)
		const f32 bias_x = 0.5f - 0.5f * (static_cast<f32>(W) / static_cast<f32>(w)), bias_y = 0.5f - 0.5f * (static_cast<f32>(H) / static_cast<f32>(h));
		job->m_pc = { O_Z / 4, O_G / 4, O_M / 4, O_L / 4, O_P / 4, O_LT / 4, O_T / 4, n, gl_flags, O_LUT / 4, std::bit_cast<u32>(bias_x), std::bit_cast<u32>(bias_y) };
		job->run(*cmd, (W + 31) / 32, ((H + 23) / 24) * gl_rows, 1);
		c.sc_frames++;
		c.sc_w = W;
		c.sc_h = H;
	}
	if (gl_img)
	{
		// vanillad1: X527.18 GL1: the reads end before the surfaces go back (that transition waits for fragment / vertex only);
		// SP16: the stores are visible to everything after (draws, samplers, copies, the next frame's pass)
		if (gl_store)
		{
			vk::insert_global_memory_barrier(*cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
				VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT);
		}
		else
		{
			vk::insert_global_memory_barrier(*cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_VERTEX_SHADER_BIT, 0, 0);
		}
		for (int i = 3; i >= 0; i--)
		{
			if (sampled[i]) sampled[i]->pop_layout(*cmd);
		}
	}
	for (auto& v : store_views)
	{
		if (v) vk::get_resource_manager()->dispose(v);   // vanillad1: X527.18 SP16: freed once this command buffer is done
	}
	vk::insert_buffer_memory_barrier(*cmd, sb->value, 0, total, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
		VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT);

	if (swap)
	{
		// The results into the surfaces themselves; marked current so the texture cache samples them with no reload
		for (auto [s, off] : { std::pair{ gs, O_G }, std::pair{ ls, O_L } })
		{
			if (!gl_store) // vanillad1: X527.18 SP16: the dispatch wrote them
			{
				m_rtts.prepare_transfer_target(*cmd, s, rsx::surface_access::transfer_write);
				s->push_layout(*cmd, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
				vk::copy_buffer_to_image(*cmd, sb, s, region(s, off));
				s->pop_layout(*cmd);
			}
			s->on_write(rsx::get_shared_tag());
			m_texture_cache.notify_surface_changed(s->get_memory_range());
			m_texture_cache.vd1_drop_copies(s->get_memory_range()); // vanillad1: fault fast path (X300.3): an eager copy is stale now
			std::array<u64, 2> bands{};
			if (s->vd1_rcb_bands(bands))
			{
				s->vd1_seen = bands;   // guest memory is not going to change: the RCB rule must not reload over this
				s->vd1_seen_valid = true;
			}
		}
		vd1_sdm(vd1_sdm_gpu_light); // vanillad1: X536 build 2 texture (SP61): the mark's source, counted
		m_samplers_dirty.store(true);
		c.lit++;
	}
	else
	{
		c.shadow++;
	}

	if (dump)
	{
		const u32 sizes[] = { px * 4, px * 4, px * 8 };          // depth, G-buffer A out, the light target out
		const u32 offs[] = { O_Z, O_G, O_L };
		const u32 dump_len = px * 4 * 2 + px * 8 + px * 4;      // + G-buffer A in
		if (!m_vd1_gl_readback || m_vd1_gl_readback->size() < dump_len)
		{
			m_vd1_gl_readback = std::make_unique<vk::buffer>(*m_device, dump_len, m_device->get_memory_mapping().host_visible_coherent,
				VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, VK_BUFFER_USAGE_TRANSFER_DST_BIT, 0, VMM_ALLOCATION_POOL_UNDEFINED);
		}
		VkBufferCopy rb[4];
		u32 at = 0;
		for (int i = 0; i < 3; i++) { rb[i] = { offs[i], at, sizes[i] }; at += sizes[i]; }
		rb[3] = { O_G0, at, px * 4 };
		vkCmdCopyBuffer(*cmd, sb->value, m_vd1_gl_readback->value, 4, rb);
		flush_command_queue(true);

		static u32 s_dump_n = 0;
		const std::string name = fmt::format("%svd1_gpu_light_%u", vd1_gl_dir(), s_dump_n++);
		fs::file f(name + ".bin", fs::rewrite);
		const u32 hdr[16] = { 0x4c314456u /* VD1L */, 1u, w, h, n, slot, static_cast<u32>(int_flip_index), 0x280u, n * 240u, px, px * 4, px * 4, px * 8, px * 4, 0, 0 };
		f.write(hdr, sizeof(hdr));
		f.write(vm::get_super_ptr<u8>(P), 0x280);
		f.write(vm::get_super_ptr<u8>(lights_ea), n * 240);
		rsx::nv0039::vd1_release_held(this); // vanillad1: G-buffer byte on the GPU (X300.7): the SPUs light this frame: their bytes now
		f.write(vm::get_super_ptr<u8>(mk_ea), px);
		const u8* mapped = static_cast<const u8*>(m_vd1_gl_readback->map(0, dump_len));
		f.write(mapped, dump_len);   // depth, G-buffer A out, light out, G-buffer A in (host words)
		m_vd1_gl_readback->unmap();
		m_vd1_gl_spu_file = name + "_spu.bin";
		m_vd1_gl_spu_ea[0] = lt_ea; m_vd1_gl_spu_ea[1] = lt_pitch; m_vd1_gl_spu_ea[2] = gb_ea; m_vd1_gl_spu_ea[3] = w | (h << 16);
		rsx_log.success("vanillad1: gpu light: dump -> %s.bin (slot %u, %u lights, %ux%u)", name, slot, n, w, h);
		c.dumps++;
	}

	if (gb_check)
	{
		// vanillad1: G-buffer byte on the GPU (X300.7): the surface's words (each host byte) and the gathered bytes against
		// what NV0039 copied into guest memory earlier in this FIFO (VANILLAD1_GBUF_GPU=check runs the copy as before)
		const u32 len = px * 5;
		if (!m_vd1_gl_readback || m_vd1_gl_readback->size() < len)
		{
			m_vd1_gl_readback = std::make_unique<vk::buffer>(*m_device, len, m_device->get_memory_mapping().host_visible_coherent,
				VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, VK_BUFFER_USAGE_TRANSFER_DST_BIT, 0, VMM_ALLOCATION_POOL_UNDEFINED);
		}
		const VkBufferCopy rb[2] = { { O_X, 0, px * 4 }, { O_M, px * 4, px } };
		vkCmdCopyBuffer(*cmd, sb->value, m_vd1_gl_readback->value, 2, rb);
		flush_command_queue(true);

		const u8* mapped = static_cast<const u8*>(m_vd1_gl_readback->map(0, len));
		const u32* words = reinterpret_cast<const u32*>(mapped);
		const u8* gathered = mapped + px * 4;
		const u8* guest = vm::get_super_ptr<u8>(mk_ea);
		u32 off[4]{}, off_gathered = 0, first = umax, zeros = 0;
		for (u32 i = 0; i < px; i++)
		{
			const u8 g = guest[i];
			zeros += (g == 0) ? 1u : 0u;
			for (u32 k = 0; k < 4; k++) off[k] += (((words[i] >> (8 * k)) & 255u) != g) ? 1u : 0u;
			if (gathered[i] != g)
			{
				off_gathered++;
				if (first == umax) first = i;
			}
		}
		rsx_log.notice("vanillad1: gbuf gpu check: slot %u %ux%u, the copy's bytes against the surface's host byte 0 / 1 / 2 / 3: %u / %u / %u / %u off; "
			"gathered (byte %u): %u off (first at %u: %02x, copy %02x); copy zeros %u",
			slot, w, h, off[0], off[1], off[2], off[3], s_gb_shift / 8, off_gathered, first == umax ? 0u : first,
			first == umax ? 0u : gathered[first], first == umax ? 0u : guest[first], zeros);
		m_vd1_gl_readback->unmap();
	}
}

// vanillad1: sdsm on the GPU (X301.2) --------------------------------------------------------------------------------
// Destiny's sdsm SPU job (spu_sdsm_job, docs/findings/spu_sdsm.md) as one Vulkan compute pass and a CPU finaliser.
// The job: from the frame's depth copy (0x445A3A80) it writes linear depth in place, three small surfaces (half_a, half_b,
// quarter), and per cascade the light-space box of the visible pixels, which crops three shadow matrices; the last SPU
// instance writes them (16-B results, 80-B RSX subroutines) and zeroes a self-jump block the RSX spins on.
// Hook 1, the label (nv308a.cpp): the RSX writes the frame's sequence into sdsm's sync word, which starts the six SPU
// instances. Here: the slot's P, the depth surface; the pass is recorded and submitted; in mode 1 the instances are
// retired first (tile counter = the last tile, finaliser claim = 0: they exit without computing or finalising).
// Hook 2, the self-jump (RSXFIFO.cpp): the RSX reaches the block. Mode 1: wait the pass's event, finalise on the CPU
// (vd1_sdsm_final.h), write half_a / half_b / quarter, the bounds, results and subroutines into guest memory, zero the
// block. The linear depth goes straight into the depth surface (the GPU light pass and the samplers read it there).
// VANILLAD1_GPU_SDSM: unset / 0 / off = off; stats = the self-jump wait only; probe = + the slots and surfaces logged;
// shadow = the pass every frame, the SPUs do the job (its cost); check = the pass every Nth frame
// (VANILLAD1_GPU_SDSM_EVERY, 30) compared with the SPUs' output at the self-jump, the first two compared frames and the
// first two mismatches dumped to <config>/vd1_sdsm_<n>.bin (re/notes/X301.2/sdsmdump.py); 1 / on = the swap.
// Live switch SDSMSPU (vd1_live.h, tools/live.py): 1 = mode 1 leaves each frame to the SPUs (the A/B on one boot).
// <config>/vd1_gpu_sdsm.glsl replaces the built-in shader with no rebuild. A frame that fails a check stays on the SPUs.
//
// vanillad1 (X550 R2): the shadow job in native code (vd1_sdsm_native.h), the third form: the same job on host threads,
// so no SPU touches the depth picture and this thread waits for nothing. Live SP87: 0 = off (the code above and below as
// it was), 1 = native, 2 = check (the SPUs do the frame, native code runs on a copy and every output word is compared at
// the release). Live SP88 = helper threads (0 = this thread does all of it at the self-jump; 1 to 4). The hooks are the
// card's two; they are armed at boot (SP87 non-zero in VANILLAD1_LIVE_SET, or VANILLAD1_GPU_SDSM set). The card's modes
// that record its pass (probe, shadow, check, 1) keep the frame when both are set; with none or stats, SP87 takes it.
// - The label (vd1_nsdsm_label): the card's refusals; the six SPU instances retired the card's way (vd1_sd_retire_spus);
//   the depth copy brought into guest memory by the stock CPU-read flush on this thread (SDPRE's call: afterwards its
//   section is discarded and its pages open, bar the pages it shares with its neighbours); the frame published as tiles.
// - The work: helpers and, at the self-jump, this thread take tiles. The linear depth goes in place through the always-open
//   view (vm::g_sudo_addr): no fault, no texture cache lock. half_a / half_b / quarter go to host buffers.
// - The self-jump (vd1_nsdsm_finish): the last tiles, the card's finaliser, then the guest writes in the card's order and
//   by the card's guarded write (vd1_sd_guest_write: a cached section over a small surface, a result or a subroutine
//   faults on this thread and is invalidated as if an SPU had written it); the wait block's 128 zero bytes last.
// - What a fault would have told about the linear depth is told here: the samplers are marked for a new lookup, the
//   temporary copies of the surface are dropped, and the depth surface's RCB record is cleared so its next consuming
//   read reloads it from guest memory (the SPUs' own path relies on the record's hash having changed).
#include "vd1_sdsm_final.h"
#include "vd1_sdsm_native.h"
#include "util/sysinfo.hpp"

// One frame of the native job and its pool (VKGSRender.h holds it by pointer; made at the first native frame)
struct VKGSRender::vd1_nsd_t
{
	vd1_nsdsm::pool_t pool;
	u32 state = 0;               // 0 none, 1 a native frame in flight (finished at the self-jump), 2 a check frame (the SPUs' job)
	u32 z_ea = 0, w = 0, h = 0;
	std::array<u8, 0x2b0> P{};   // the slot as it was at the label
	std::vector<u8> ha, hb, q;   // the small surfaces, guest order: written to the guest at the finish
	std::vector<u8> in, lin;     // check: the depth at the label, the native linear depth
	u32 check_n = 0;
};

namespace vk
{
	struct cs_vd1_sdsm : compute_task
	{
		const vk::buffer* m_buf = nullptr;
		u32 m_len = 0;
		std::array<u32, 12> m_pc{};

		cs_vd1_sdsm()
		{
			ssbo_count = 1;
			use_push_constants = true;
			push_constants_size = 48;

			create();

			m_src =
			#include "../Program/GLSLSnippets/VD1GpuSdsm.glsl"
			;

			std::string dir = fs::get_config_dir();
			if (!dir.empty() && dir.back() != '/' && dir.back() != '\\') dir += '/';
			if (fs::file f{ dir + "vd1_gpu_sdsm.glsl" })
			{
				std::string text = f.to_string();
				const usz o1 = text.find("R\"(");
				const usz o2 = text.rfind(")\"");
				if (o1 != umax && o2 != umax && o2 > o1) text = text.substr(o1 + 3, o2 - o1 - 3);
				rsx_log.success("vanillad1: gpu sdsm: the shader from %svd1_gpu_sdsm.glsl (%u bytes)", dir, ::size32(text));
				m_src = std::move(text);
			}

			const std::pair<std::string_view, std::string> syntax_replace[] =
			{
				{ "%vk", "1" },
			};

			m_src = fmt::replace_all(m_src, syntax_replace);
		}

		void bind_resources(const vk::command_buffer& cmd) override
		{
			vkCmdPushConstants(cmd, m_program->layout(), VK_SHADER_STAGE_COMPUTE_BIT, 0, push_constants_size, m_pc.data());
			m_program->bind_uniform({ *m_buf, 0, m_len }, 0, 0);
		}
	};
}

namespace
{
	enum vd1_sd_mode : u32 { sd_off = 0, sd_stats, sd_probe, sd_shadow, sd_check, sd_on };

	vd1_sd_mode vd1_sd_get_mode()
	{
		static const vd1_sd_mode s_mode = []()
		{
			const char* env = std::getenv("VANILLAD1_GPU_SDSM");
			vd1_sd_mode m = sd_on;
			if (!env || !*env || !std::strcmp(env, "0") || !std::strcmp(env, "off")) m = sd_off;
			else if (!std::strcmp(env, "stats")) m = sd_stats;
			else if (!std::strcmp(env, "probe")) m = sd_probe;
			else if (!std::strcmp(env, "shadow")) m = sd_shadow;
			else if (!std::strcmp(env, "check")) m = sd_check;
			if (m != sd_off) rsx_log.success("vanillad1: VANILLAD1_GPU_SDSM=%s: sdsm %s", env,
				m == sd_stats ? "on the SPUs, the self-jump wait logged" : m == sd_probe ? "on the SPUs, the slots and surfaces logged" :
				m == sd_shadow ? "shadow (the GPU pass every frame, the SPUs do the job)" : m == sd_check ? "check (the GPU pass compared with the SPUs)" :
				"on the GPU (the SPU job retired)");
			return m;
		}();
		return s_mode;
	}

	u32 vd1_sd_every()
	{
		static const u32 s_every = []()
		{
			const char* env = std::getenv("VANILLAD1_GPU_SDSM_EVERY");
			const u32 v = env ? static_cast<u32>(std::strtoul(env, nullptr, 10)) : 0u;
			return v ? v : 30u;
		}();
		return s_every;
	}

	// vanillad1: X527: VANILLAD1_GPU_SDSM_SCALED=1 (read once): the pass also runs on a depth copy drawn at a resolution scale
	// (host image bigger than the guest size). It still works at the guest size: the surface is shrunk into a guest-size
	// helper by nearest (the SPUs' rule at a scale, VANILLAD1_HANDOFF_NEAREST: they read the same words) and the linear
	// depth grows back into the surface the same way, as the SPUs' write is reloaded. Unset: a scaled surface is declined.
	bool vd1_sd_scaled()
	{
		static const bool s_on = []()
		{
			const char* env = std::getenv("VANILLAD1_GPU_SDSM_SCALED");
			const bool on = env && *env == '1';
			if (on) rsx_log.notice("vanillad1: gpu sdsm also at a resolution scale (VANILLAD1_GPU_SDSM_SCALED=1): nearest shrink and grow");
			return on;
		}();
		return s_on;
	}

	struct vd1_sd_counters
	{
		u32 labels = 0, ran = 0, retired = 0, late = 0, spu_live = 0, slot = 0, unfilled = 0, abort = 0, nosurf = 0, badsurf = 0, taken = 0;
		u32 pre = 0; u64 pre_us = 0, pre_max = 0; // vanillad1: X527 SDPRE
		u64 pre_pending = 0, pre_since_us = 0; u32 pre_pending_max = 0; // vanillad1: X527 SUBN: the command buffer at the pre-flush
		u32 ho2_guarded = 0, ho2 = 0; u64 ho2_us = 0, ho2_max = 0; // vanillad1: X527.14 HO2
		u32 spins = 0, gpu_waits = 0, timeouts = 0, checks = 0, check_bad = 0, dumps = 0;
		u64 spin_us = 0, spin_max = 0, gpu_us = 0, gpu_max = 0, retire_us = 0, retire_max = 0;
		u64 last_ms = 0, last_flip = 0;
	} s_vd1_sd;

	void vd1_sd_tick(u64 flip)
	{
		const u64 now = get_system_time() / 1000;
		auto& c = s_vd1_sd;
		if (!c.last_ms) { c.last_ms = now; c.last_flip = flip; return; }
		if (now - c.last_ms < 10000) return;
		const u64 frames = std::max<u64>(flip - c.last_flip, 1);
		rsx_log.notice("vanillad1: gpu sdsm 10s: %llu frames, labels=%u ran=%u retired=%u (late %u) live SDSMSPU=%u declined: slot=%u unfilled=%u abort=%u nosurf=%u badsurf=%u taken=%u; "
			"self-jump %.3f ms a frame (%u waits, max %.2f ms); GPU wait %.3f ms a frame (%u, max %.2f ms, timeouts %u); retire %.3f ms a frame (max %.2f ms); "
			"checks %u (bad %u), dumps %u; SDPRE=%u pre-flushes %u, %.3f ms a frame (max %.2f ms), unsubmitted draws %.0f (max %u), %.2f ms since the last submit",
			frames, c.labels, c.ran, c.retired, c.late, c.spu_live, c.slot, c.unfilled, c.abort, c.nosurf, c.badsurf, c.taken,
			c.spin_us / 1000. / frames, c.spins, c.spin_max / 1000., c.gpu_us / 1000. / frames, c.gpu_waits, c.gpu_max / 1000., c.timeouts,
			c.retire_us / 1000. / frames, c.retire_max / 1000., c.checks, c.check_bad, c.dumps,
			vd1::live(vd1::lf::SDPRE), c.pre, c.pre_us / 1000. / frames, c.pre_max / 1000.,
			c.pre ? double(c.pre_pending) / c.pre : 0., c.pre_pending_max, c.pre ? c.pre_since_us / 1000. / c.pre : 0.);
		if (vd1::live(vd1::lf::HO2) || c.ho2_guarded) // vanillad1: X527.14 HO2
		{
			rsx_log.notice("vanillad1: HO2 10s: HO2=%u %llu frames, labels %u, the depth input's last page still guarded at the label %u, pre-flushes %u, %.3f ms a frame (max %.2f ms)",
				vd1::live(vd1::lf::HO2), frames, c.labels, c.ho2_guarded, c.ho2, c.ho2_us / 1000. / frames, c.ho2_max / 1000.);
		}
		const u32 dumps = c.dumps;
		c = {};
		c.last_ms = now;
		c.last_flip = flip;
		c.dumps = dumps;   // the dump budget is for the whole boot
	}

	constexpr u32 vd1_sd_ctx = 0x0195fa10u;   // g_sdsm_ctx: 3 parameter slots of 0x2b0 B; +0x81c the sync word's EA
	u32 vd1_sd_be32(u32 ea) { return *vm::get_super_ptr<be_t<u32>>(ea); }
	u32 vd1_sd_align(u32 v) { return (v + 255u) & ~255u; }

	u32 vd1_sd_ordered(f32 f)
	{
		const u32 u = std::bit_cast<u32>(f);
		return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
	}

	f32 vd1_sd_from_ordered(u32 o)
	{
		return std::bit_cast<f32>((o & 0x80000000u) ? (o & 0x7fffffffu) : ~o);
	}

	// A guest write as the RSX's own NV0039 copies do it (through the protected view: a cached section faults and is
	// invalidated as if the SPU had written it)
	void vd1_sd_guest_write(u32 ea, const void* src, u32 len)
	{
		if (!ea || !len)
		{
			return;
		}
		rsx::thread::vd1_hook_note_write(ea, len); // vanillad1: X548.3 T2 review I2: a hook's guest write (checked only inside an I-cut word's hooks)
		rsx::reservation_lock<true> lock(ea, len);
		u8* dst = vm::_ptr<u8>(ea);
		const rsx::simple_array<utils::address_range64> ranges = { utils::address_range64::start_length(reinterpret_cast<u64>(dst), len) };
		rsx::mm_flush(ranges);
		std::memcpy(dst, src, len);
	}

	// vanillad1 (X550 R2): the six SPU instances retired, one way for the card's pass and the native job: they find no tile
	// (the counter at the last one) and no finaliser's claim, and exit (the label has not landed yet). False = an instance
	// already took a tile: nothing is written, the frame stays the SPUs'.
	bool vd1_sd_retire_spus(u32 tile_ea, u32 claim_ea, u32 w, u32 h)
	{
		{
			rsx::reservation_lock<true> lock(tile_ea, 4);
			auto& tile = *vm::get_super_ptr<be_t<u32>>(tile_ea);
			if (tile != 0xffffffffu)
			{
				return false;
			}
			tile = (w / 32u) * (h / 24u) - 1u;
			rsx::thread::vd1_hook_note_write(tile_ea, 4); // vanillad1: X548.3 T2 review I2
		}
		{
			rsx::reservation_lock<true> lock(claim_ea, 4);
			*vm::get_super_ptr<be_t<u32>>(claim_ea) = 0u;
			rsx::thread::vd1_hook_note_write(claim_ea, 4); // vanillad1: X548.3 T2 review I2
		}
		return true;
	}

	// vanillad1 (X550 R2): the native job's counters, one line every 10 s while SP87 is on
	struct vd1_nsd_counters
	{
		u32 frames = 0, ran = 0, late = 0, guard = 0, edge = 0, edge_flush = 0;
		u32 d_card = 0, d_slot = 0, d_unfilled = 0, d_abort = 0, d_taken = 0, d_shape = 0;
		u64 label_us = 0, finish_us = 0, finish_max = 0, wait_spins = 0;
		u32 checks = 0, check_late = 0, sweeps = 0, sweep_guard = 0;
		u64 dz = 0, dha = 0, dhb = 0, dq = 0, dbox = 0, dres = 0, dsub = 0;   // differing words per output (check)
		u32 uz = 0, uhb = 0, ubox = 0, ures = 0, usub = 0;                     // the largest difference in the last place
		u64 last_ms = 0;
	} s_vd1_nsd;

	// vanillad1 (X550 R2) SP87=4 / 5: the helper thread's flush (written there, read and zeroed by the line)
	std::atomic<u32> s_vd1_hf_asked{0}, s_vd1_hf_guarded{0};
	std::atomic<u64> s_vd1_hf_wait_us{0}, s_vd1_hf_flush_us{0};

	void vd1_nsd_tick(vd1_nsdsm::pool_t* pool)
	{
		const u64 now = get_system_time() / 1000;
		auto& n = s_vd1_nsd;
		if (!n.last_ms)
		{
			n.last_ms = now;
			return;
		}
		if (now - n.last_ms < 10000)
		{
			return;
		}
		const u32 t_rsx = pool ? pool->tiles_owner.exchange(0) : 0u, t_helper = pool ? pool->tiles_helper.exchange(0) : 0u;
		const u32 did = std::max<u32>(n.ran + n.checks, 1);
		const u32 hf_asked = s_vd1_hf_asked.exchange(0), hf_guarded = s_vd1_hf_guarded.exchange(0);
		const u64 hf_wait = s_vd1_hf_wait_us.exchange(0), hf_flush = s_vd1_hf_flush_us.exchange(0);
		rsx_log.notice("vanillad1: nsdsm 10s: frames=%u ran=%u declined=%u (card=%u slot=%u unfilled=%u abort=%u taken=%u shape=%u) helpers=%u tiles rsx=%u helper=%u "
			"us label=%.1f us selfjump=%.1f check: frames=%u diff words z=%llu ha=%llu hb=%llu q=%llu box=%llu res=%llu sub=%llu; "
			"largest last-place difference z=%u hb=%u box=%u res=%u sub=%u; late=%u (check %u) guard=%u selfjump max=%llu us, waited on helpers %llu spins; "
			"check sweeps=%u guarded inner pages=%u; the copy's last page still guarded after the flush=%u, flushed too (SP87=3)=%u; "
			"helper flush (SP87=4, 5): asked=%u found guarded=%u, waited for the guard %.0f us a frame, in the flush %.0f us each",
			n.frames, n.ran, n.d_card + n.d_slot + n.d_unfilled + n.d_abort + n.d_taken + n.d_shape,
			n.d_card, n.d_slot, n.d_unfilled, n.d_abort, n.d_taken, n.d_shape,
			std::min<u32>(vd1::live(vd1::lf::SP88), vd1_nsdsm::max_helpers), t_rsx, t_helper,
			static_cast<double>(n.label_us) / did, static_cast<double>(n.finish_us) / did,
			n.checks, n.dz, n.dha, n.dhb, n.dq, n.dbox, n.dres, n.dsub, n.uz, n.uhb, n.ubox, n.ures, n.usub,
			n.late, n.check_late, n.guard, n.finish_max, n.wait_spins, n.sweeps, n.sweep_guard, n.edge, n.edge_flush,
			hf_asked, hf_guarded, static_cast<double>(hf_wait) / std::max<u32>(hf_asked, 1), static_cast<double>(hf_flush) / std::max<u32>(hf_guarded, 1));
		n = {};
		n.last_ms = now;
	}
}

void VKGSRender::vd1_sdsm_label(u32 ea, u32 value)
{
	const vd1_sd_mode mode = vd1_sd_get_mode();
	// vanillad1 (X550 R2): live SP87 (the native job), and a native frame still in flight whatever the switch says now
	const u32 nsd_mode = vd1::live(vd1::lf::SP87);
	const bool nsd_pending = m_vd1_nsd && m_vd1_nsd->state;
	if ((mode == sd_off && !nsd_mode && !nsd_pending) || ea != vd1_sd_be32(vd1_sd_ctx + 0x81c))
	{
		return;
	}

	auto& c = s_vd1_sd;
	c.labels++;
	if (mode != sd_off) // vanillad1 (X550 R2): the card's line only with a card mode (the hooks may be armed by SP87 alone)
	{
		vd1_sd_tick(int_flip_index);
	}

	// A frame whose self-jump never came (no cascades): finish it first, so its block and outputs are never left behind
	if (m_vd1_sd.state == 1)
	{
		c.late++;
		vd1_sdsm_retire(true);
	}
	m_vd1_sd.state = 0;
	if (nsd_pending) [[unlikely]] // vanillad1 (X550 R2): the same for a native frame; a check frame is dropped
	{
		if (m_vd1_nsd->state == 1)
		{
			vd1_nsdsm_finish(true);
		}
		else
		{
			s_vd1_nsd.check_late++;
		}
		m_vd1_nsd->state = 0;
	}

	// The slot: the one this label starts (P[0] = this sync word, P[4] = the sequence written)
	u32 P = 0;
	for (u32 s = 0; s < 3; s++)
	{
		const u32 p = vd1_sd_ctx + s * 0x2b0u;
		if (vd1_sd_be32(p) == ea && vd1_sd_be32(p + 4) == value)
		{
			P = p;
			break;
		}
	}
	if (!P)
	{
		c.slot++;
		if (nsd_mode) [[unlikely]] // vanillad1 (X550 R2)
		{
			s_vd1_nsd.frames++;
			s_vd1_nsd.d_slot++;
		}
		return;
	}

	const u32 z_ea = vd1_sd_be32(P + 0x08), w = vd1_sd_be32(P + 0x260), h = vd1_sd_be32(P + 0x264);
	const u32 tile_ea = vd1_sd_be32(P + 0x248), abort_ea = vd1_sd_be32(P + 0x24c), claim_ea = vd1_sd_be32(P + 0x254);
	const u32 wait_ea = vd1_sd_be32(P + 0x25c);
	m_vd1_sd.wait_ea = wait_ea;   // the stats time the SPUs' frames too
	m_vd1_sdsm_wait_ea = wait_ea; // vanillad1: X548.1 instruments: FRAME / RSXWAIT book the FIFO's spin there as sdsm's
	m_vd1_sd.state = 2;

	// vanillad1 (X550 R2): the native job takes the frame (SP87=1: nothing below applies, no SPU reads the depth copy) or
	// shadows it (SP87=2: the SPUs' frame goes on below as it would without the switch)
	if (nsd_mode && vd1_nsdsm_label(P, nsd_mode)) [[unlikely]]
	{
		return;
	}
	if (mode == sd_off) // the hooks armed by SP87 alone: a frame native code left is the SPUs', as with the hooks off
	{
		return;
	}

	// vanillad1: X527 SDPRE (live, with the SPUs doing the job: VANILLAD1_GPU_SDSM=stats): the six SPU instances read the depth
	// copy (z_ea) the moment this word lands, while its GPU copy and readback still sit in this thread's command buffer, so
	// each read faulted and waited (X527, 200 %: ~800 faults and ~2-3 s of SPU time per 10 s, plus the blocks' ~1 s). Here
	// this thread runs the stock CPU-read flush of the range itself (on_access_violation on the RSX thread: the command
	// buffer submitted, the copy, the write-back to guest memory, the unprotect) before the word lands: the SPUs then read
	// current, unprotected memory. This thread waits for the GPU here instead of at the self-jump a few commands later.
	// X527 build 6: also with VANILLAD1_GPU_SDSM=1 while live SDSMSPU=1 hands the frame back to the SPUs (an A/B of the GPU job
	// against the SPUs' best path on one boot).
	if ((mode != sd_on || vd1::live(vd1::lf::SDSMSPU)) && vd1::live(vd1::lf::SDPRE))
	{
		const u64 t_pre = get_system_time();
		c.pre_pending += m_vd1_draws_in_cb;
		c.pre_pending_max = std::max(c.pre_pending_max, m_vd1_draws_in_cb);
		c.pre_since_us += m_vd1_last_submit_us ? t_pre - std::min(t_pre, m_vd1_last_submit_us) : 0;
		on_access_violation(z_ea, false);
		const u64 d_pre = get_system_time() - t_pre;
		c.pre++;
		c.pre_us += d_pre;
		c.pre_max = std::max(c.pre_max, d_pre);
	}

	// vanillad1: X527.14 HO2 (live, the SPUs doing the job as for SDPRE): the depth copy (z_ea, 1024 x 624 x 4 = 0x270000) ends
	// at 0x44813A80, where the second hand-off buffer (G-buffer A, X300.2) starts, so the input's last page (0x44813000) stays
	// guarded by G-buffer A's section after SDPRE's flush: the job's GETLs of its last rows (SPU pc 0x0748c) fault there (X527
	// fight, per 10 s: "blk 0x44810000" 2,016 faults, 1.1 s, and "sec 0x44813a80" 539, 0.3 s, the SPUs queued on the cache
	// lock behind each other). 1 = this thread runs the stock CPU-read flush of that page too (G-buffer A written back and
	// unprotected, as the SPU's first fault would), right after SDPRE's; 2 = check mode: the page is looked at and counted,
	// nothing flushed. With SDPRE off the page's guard is the depth copy itself, which this flush then writes back.
	if ((mode != sd_on || vd1::live(vd1::lf::SDSMSPU)) && vd1::live(vd1::lf::HO2) && z_ea && w && h && w <= 2048 && h <= 1248)
	{
		const u32 last = z_ea + w * 4u * h - 1u;

		if (m_texture_cache.vd1_page_locked(last))
		{
			c.ho2_guarded++;

			if (vd1::live(vd1::lf::HO2) == 1)
			{
				const u64 t_ho2 = get_system_time();
				on_access_violation(last, false);
				const u64 d_ho2 = get_system_time() - t_ho2;
				c.ho2++;
				c.ho2_us += d_ho2;
				c.ho2_max = std::max(c.ho2_max, d_ho2);
			}
		}
	}

	if (mode == sd_stats)
	{
		return;
	}
	if (mode == sd_on && vd1::live(vd1::lf::SDSMSPU))
	{
		c.spu_live++;   // live switch SDSMSPU (tools/live.py): this frame on the SPUs, for an A/B on one boot
		return;
	}

	if (!w || !h || (w % 32) || (h % 24) || w > 2048 || h > 1248 || !wait_ea || !tile_ea || !claim_ea ||
		vd1_sd_be32(tile_ea) != 0xffffffffu || vd1_sd_be32(claim_ea) != 0xffffffffu)
	{
		c.unfilled++;
		return;
	}
	if (abort_ea && vd1_sd_be32(abort_ea) != 0)
	{
		c.abort++;
		return;
	}

	static u32 s_probe_logs = 0;
	const bool log_now = (mode == sd_probe) && (s_probe_logs < 8 || (c.labels % 600) == 0);
	if (log_now)
	{
		s_probe_logs++;
		rsx_log.notice("vanillad1: gpu sdsm probe: P 0x%x seq %u depth 0x%x %ux%u half_a 0x%x half_b 0x%x quarter 0x%x results 0x%x 0x%x 0x%x subs 0x%x 0x%x 0x%x "
			"reduce 0x%x wait 0x%x masks %u %u lin %g %g records %u",
			P, value, z_ea, w, h, vd1_sd_be32(P + 0x268), vd1_sd_be32(P + 0x26c), vd1_sd_be32(P + 0x270), vd1_sd_be32(P + 0x0c), vd1_sd_be32(P + 0x10),
			vd1_sd_be32(P + 0x14), vd1_sd_be32(P + 0x18), vd1_sd_be32(P + 0x1c), vd1_sd_be32(P + 0x20), vd1_sd_be32(P + 0x258), wait_ea,
			vd1_sd_be32(P + 0x240), vd1_sd_be32(P + 0x244), std::bit_cast<f32>(vd1_sd_be32(P + 0x280)), std::bit_cast<f32>(vd1_sd_be32(P + 0x284)),
			*vm::get_super_ptr<u8>(P + 0x290));
	}

	vk::render_target* zs = m_rtts.get_surface_at(z_ea);
	if (!zs)
	{
		if (log_now) rsx_log.notice("vanillad1: gpu sdsm probe: depth 0x%x: no surface", z_ea);
		c.nosurf++;
		return;
	}
	// vanillad1: X527: at a resolution scale (vd1_sd_scaled) the host image is bigger than the guest's w x h; the pass works at
	// the guest size through a nearest shrink and grow (below). sd_hw x sd_hh = the host pixels behind the guest's w x h.
	// vanillad1: X549.2: also a host image SMALLER than the guest's (a scale below 100: the Deck at 75 % has 768 against 1,024).
	// The same nearest shrink-or-grow both ways: the input grows from sd_hw x sd_hh to w x h, the linear depth shrinks back.
	// Above 100 the test and the sizes are as before (sd_down false).
	const u32 sd_gw = zs->get_surface_width<rsx::surface_metrics::pixels>(), sd_gh = zs->get_surface_height<rsx::surface_metrics::pixels>();
	const bool sd_down = zs->width() < w;
	const bool sd_scaled = vd1_sd_scaled() && sd_gw == w && sd_gh >= h && zs->width() != w;
	const u32 sd_hw = sd_scaled ? static_cast<u32>(zs->width()) : w;
	const u32 sd_hh = sd_scaled ? static_cast<u32>((u64{ zs->height() } * h) / std::max<u32>(sd_gh, 1u)) : h;
	const bool ok = !zs->is_depth_surface() && zs->samples() == 1 && zs->format() == VK_FORMAT_B8G8R8A8_UNORM &&
		sd_gw == w && sd_gh >= h &&
		(sd_scaled ? (sd_down ? (sd_hw > 0 && sd_hh > 0 && sd_hh <= h) : (sd_hh >= h)) : (zs->width() == w && zs->height() >= h)) && zs->get_rsx_pitch() == w * 4;
	if (log_now || !ok)
	{
		static u32 s_bad_logs = 0;
		if (log_now || s_bad_logs++ < 20)
			rsx_log.notice("vanillad1: gpu sdsm %s: depth 0x%x: %ux%u (image %ux%u) pitch %u fmt %d samples %u depth %d -> %s", ok ? "probe" : "surface", z_ea,
				zs->get_surface_width<rsx::surface_metrics::pixels>(), zs->get_surface_height<rsx::surface_metrics::pixels>(), zs->width(), zs->height(),
				zs->get_rsx_pitch(), static_cast<int>(zs->format()), zs->samples(), zs->is_depth_surface(), ok ? "ok" : "unusable");
	}
	if (!ok)
	{
		c.badsurf++;
		return;
	}
	if (mode == sd_probe)
	{
		return;
	}

	static u32 s_check_n = 0;
	const bool check = (mode == sd_check) && ((s_check_n++ % vd1_sd_every()) == 0);
	if (mode == sd_check && !check)
	{
		return;
	}
	const bool swap = (mode == sd_on);

	// The swap: the six SPU instances find no tile and no finaliser's claim, and exit (the label has not landed yet)
	// vanillad1 (X550 R2): the same statements, now in vd1_sd_retire_spus (the native job retires them the same way)
	if (swap && !vd1_sd_retire_spus(tile_ea, claim_ea, w, h))
	{
		c.taken++;
		return;
	}

	// The work buffer (words): input, linear depth, half_a, half_b, quarter, bounds (12), constants (8), P (172)
	const u32 n = w * h, hn = n / 4, qn = n / 16;
	const u32 O_IN = 0, O_LIN = vd1_sd_align(O_IN + n * 4), O_HA = vd1_sd_align(O_LIN + n * 4), O_HB = vd1_sd_align(O_HA + hn * 4);
	const u32 O_Q = vd1_sd_align(O_HB + hn * 4), O_B = vd1_sd_align(O_Q + qn * 4), O_K = O_B + 48, O_P = O_K + 32, total = vd1_sd_align(O_P + 0x2b0);
	if (!m_vd1_sd_work || m_vd1_sd_work->size() < total)
	{
		m_vd1_sd_work = std::make_unique<vk::buffer>(*m_device, total, m_device->get_memory_mapping().device_local, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
			VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, 0, VMM_ALLOCATION_POOL_UNDEFINED);
	}
	// The readback (bytes): bounds, half_a, half_b, quarter; for a check also the linear depth and the input
	auto& pd = m_vd1_sd;
	pd.rb_bounds = 0;
	pd.rb_ha = 256;
	pd.rb_hb = vd1_sd_align(pd.rb_ha + hn * 4);
	pd.rb_q = vd1_sd_align(pd.rb_hb + hn * 4);
	pd.rb_lin = vd1_sd_align(pd.rb_q + qn * 4);
	pd.rb_len = check ? vd1_sd_align(pd.rb_lin + n * 8) : pd.rb_lin;
	if (!m_vd1_sd_readback || m_vd1_sd_readback->size() < pd.rb_len)
	{
		m_vd1_sd_readback = std::make_unique<vk::buffer>(*m_device, std::max<u32>(pd.rb_len, vd1_sd_align(pd.rb_lin + n * 8)), m_device->get_memory_mapping().host_visible_coherent,
			VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, VK_BUFFER_USAGE_TRANSFER_DST_BIT, 0, VMM_ALLOCATION_POOL_UNDEFINED);
	}

	auto* cmd = m_current_command_buffer;
	if (vk::is_renderpass_open(*cmd))
	{
		vk::end_renderpass(*cmd);
	}
	vk::buffer* wb = m_vd1_sd_work.get();

	// The input: the depth copy as the RSX left it (host words = the guest's words)
	zs->read_barrier(*cmd);
	VkBufferImageCopy region{};
	region.bufferOffset = O_IN;
	region.bufferRowLength = w;
	region.bufferImageHeight = h;
	region.imageSubresource = { zs->aspect(), 0, 0, 1 };
	region.imageExtent = { w, h, 1 };
	if (sd_scaled) // vanillad1: X527: the scaled surface shrunk to the guest size by nearest first
	{
		vk::image* sd_tmp = vk::get_typeless_helper(zs->format(), zs->format_class(), w, h);
		vk::copy_scaled_image(*cmd, zs, sd_tmp, areai{ 0, 0, static_cast<s32>(sd_hw), static_cast<s32>(sd_hh) },
			areai{ 0, 0, static_cast<s32>(w), static_cast<s32>(h) }, {}, true, VK_FILTER_NEAREST);
		sd_tmp->push_layout(*cmd, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
		vk::copy_image_to_buffer(*cmd, sd_tmp, wb, region);
		sd_tmp->pop_layout(*cmd);
	}
	else
	{
		zs->push_layout(*cmd, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
		vk::copy_image_to_buffer(*cmd, zs, wb, region);
		zs->pop_layout(*cmd);
	}

	// The bounds' start (2, 2, -2, -2), the constants, P (host words)
	std::memcpy(pd.P.data(), vm::get_super_ptr<u8>(P), 0x2b0);
	std::array<u32, (48 + 32 + 0x2b0) / 4> up{};
	for (u32 i = 0; i < 3; i++)
	{
		up[4 * i + 0] = vd1_sd_ordered(2.f);
		up[4 * i + 1] = vd1_sd_ordered(2.f);
		up[4 * i + 2] = vd1_sd_ordered(-2.f);
		up[4 * i + 3] = vd1_sd_ordered(-2.f);
	}
	{
		const f32 a = std::bit_cast<f32>(vd1_sd_be32(P + 0x284)) * std::bit_cast<f32>(0x07000000u);   // * 2^-113
		const f32 b = std::bit_cast<f32>(vd1_sd_be32(P + 0x280));
		const f32 fhw = static_cast<f32>(w / 2), fhh = static_cast<f32>(h / 2);
		const f32 ihw = 1.f / fhw, ihh = 1.f / fhh;
		const f32 k[8] = { a, b, ihw, ihh, ihw * 0.5f, ihh * 0.5f, fhw, fhh };
		std::memcpy(&up[12], k, sizeof(k));
	}
	for (u32 i = 0; i < 0x2b0 / 4; i++)
	{
		up[20 + i] = vd1_sd_be32(P + i * 4);
	}
	vkCmdUpdateBuffer(*cmd, wb->value, O_B, sizeof(up), up.data());
	vk::insert_buffer_memory_barrier(*cmd, wb->value, 0, total, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
		VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);

	auto* job = vk::get_compute_task<vk::cs_vd1_sdsm>();
	job->m_buf = wb;
	job->m_len = total;
	job->m_pc = { O_IN / 4, O_LIN / 4, O_HA / 4, O_HB / 4, O_Q / 4, O_B / 4, O_K / 4, O_P / 4, w, h, 0u, 0u };
	job->run(*cmd, w / 32, h / 24, 1);
	vk::insert_buffer_memory_barrier(*cmd, wb->value, 0, total, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
		VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT);

	// The swap: the linear depth into the surface itself, marked current (no reload over it); the GPU light pass and the
	// samplers read it there
	if (swap)
	{
		region.bufferOffset = O_LIN;
		m_rtts.prepare_transfer_target(*cmd, zs, rsx::surface_access::transfer_write);
		if (sd_scaled) // vanillad1: X527: into a guest-size helper, then grown into the scaled surface by nearest
		{
			vk::image* sd_tmp = vk::get_typeless_helper(zs->format(), zs->format_class(), w, h);
			sd_tmp->push_layout(*cmd, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
			vk::copy_buffer_to_image(*cmd, wb, sd_tmp, region);
			sd_tmp->pop_layout(*cmd);
			vk::copy_scaled_image(*cmd, sd_tmp, zs, areai{ 0, 0, static_cast<s32>(w), static_cast<s32>(h) },
				areai{ 0, 0, static_cast<s32>(sd_hw), static_cast<s32>(sd_hh) }, {}, true, VK_FILTER_NEAREST);
		}
		else
		{
			zs->push_layout(*cmd, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
			vk::copy_buffer_to_image(*cmd, wb, zs, region);
			zs->pop_layout(*cmd);
		}
		zs->on_write(rsx::get_shared_tag());
		m_texture_cache.notify_surface_changed(zs->get_memory_range());
		m_texture_cache.vd1_drop_copies(zs->get_memory_range()); // vanillad1: fault fast path (X300.3): an eager copy is stale now
		std::array<u64, 2> bands{};
		if (zs->vd1_rcb_bands(bands))
		{
			zs->vd1_seen = bands;   // guest memory is not going to change: the RCB rule must not reload over this
			zs->vd1_seen_valid = true;
		}
		vd1_sdm(vd1_sdm_sdsm); // vanillad1: X536 build 2 texture (SP61): the mark's source, counted
		m_samplers_dirty.store(true);
	}

	// The readback, then the event the self-jump waits on
	{
		VkBufferCopy rb[6];
		u32 nrb = 0;
		rb[nrb++] = { O_B, pd.rb_bounds, 48 };
		rb[nrb++] = { O_HA, pd.rb_ha, hn * 4 };
		rb[nrb++] = { O_HB, pd.rb_hb, hn * 4 };
		rb[nrb++] = { O_Q, pd.rb_q, qn * 4 };
		if (check)
		{
			rb[nrb++] = { O_LIN, pd.rb_lin, n * 4 };
			rb[nrb++] = { O_IN, pd.rb_lin + n * 4, n * 4 };
		}
		vkCmdCopyBuffer(*cmd, wb->value, m_vd1_sd_readback->value, nrb, rb);
	}
	if (m_vd1_sd_event)
	{
		vk::get_resource_manager()->dispose(m_vd1_sd_event);
	}
	m_vd1_sd_event = std::make_unique<vk::event>(*m_device, vk::sync_domain::host);
	{
		VkBufferMemoryBarrier2KHR mem_barrier =
		{
			.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2_KHR,
			.srcStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT_KHR,
			.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT_KHR,
			.dstStageMask = VK_PIPELINE_STAGE_2_HOST_BIT_KHR,
			.dstAccessMask = VK_ACCESS_2_HOST_READ_BIT_KHR,
			.buffer = m_vd1_sd_readback->value,
			.offset = 0,
			.size = pd.rb_len
		};
		m_vd1_sd_event->signal(*cmd,
		{
			.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
			.bufferMemoryBarrierCount = 1,
			.pBufferMemoryBarriers = &mem_barrier
		});
	}

	pd.state = 1;
	pd.mode = mode;
	pd.w = w;
	pd.h = h;
	pd.check = check;
	pd.t_label = get_system_time();
	c.ran++;

	// Submit now: the RSX reaches the self-jump a few commands later and the GPU should be done by then
	flush_command_queue();
}

// vanillad1: X548.3 T2 I-cut (RSXThread.h vd1_hook_writes; re/notes/X548.3/icut_builder.md step 1): what NV308A's hooks
// (nv308a.cpp vd1_color_back: the lighting word first, then sdsm's label for any other single word) write in guest memory,
// with the hooks' own tests, read from guest memory now. Kept next to the two hooks: a change to what either writes must
// change this too (B checks A's registration against it at the hooks' moment and counts what lies outside).
// - The lighting word: the held NV0039 copy is released (nv308a.cpp, every lighting word, any mode), and with the lighting on
//   the swap may write the slot's tile counter (4 B at P[0x70]; vd1_gpu_light_ready's slot test, a superset of its swap).
//   The pass's results go to the surfaces on the card: no guest write here.
// - Any other word: sdsm's hook returns at its first test (mode off, or not g_sdsm_ctx's sync word): nothing.
// - sdsm's label itself: not knowable (its SDPRE / HO2 write-backs flush the texture cache's sections at that page as they
//   are at B's moment; a frame whose self-jump never came is finished from B's copy of P; mode 1's counters): false.
bool VKGSRender::vd1_hook_writes(u32 ea, u32 value, vd1_hook_writes_t& out) const
{
	out = {};
	if (value == 0x60606060u)
	{
		out.held = true;
		if (vd1_gl_get_mode() != vd1_gl_mode::off && ea >= 0x44126c80u && ea < 0x44126c80u + 12 && !(ea & 3))
		{
			const u32 P = 0x019562f0u + ((ea - 0x44126c80u) / 4) * 0x280u;
			if (vd1_be32(P + 0x48) == ea)
			{
				out.lo = vd1_be32(P + 0x70);
				out.hi = out.lo + 4;
			}
		}
		return true;
	}

	// vanillad1 (X550 R2): the native job's label writes too (the depth copy's write-back, the counters, a late frame's
	// outputs): with SP87 on, or a native frame in flight, sdsm's label is as unknowable as with a card mode
	const bool vd1_nsd = vd1::live(vd1::lf::SP87) || (m_vd1_nsd && m_vd1_nsd->state);
	if (!m_vd1_sdsm_on || (vd1_sd_get_mode() == sd_off && !vd1_nsd) || ea != vd1_sd_be32(vd1_sd_ctx + 0x81c))
	{
		return true;
	}

	return false;
}

void VKGSRender::vd1_sdsm_selfjump(u32 ea, bool spinning)
{
	auto& c = s_vd1_sd;
	auto& pd = m_vd1_sd;
	if (!pd.state || ea != pd.wait_ea)
	{
		return;
	}

	const u64 now = get_system_time();
	if (m_vd1_sd_spin_ea != ea)
	{
		m_vd1_sd_spin_ea = ea;
		m_vd1_sd_spin_t0 = now;
	}
	m_vd1_sd_spin_last = now;

	// vanillad1 (X550 R2): a native frame is finished here (this thread takes the tiles that are left, writes the results
	// and zeroes the block: it goes on at once); a check frame is compared when the SPUs release the block
	if (m_vd1_nsd && m_vd1_nsd->state) [[unlikely]]
	{
		if (m_vd1_nsd->state == 1 && spinning)
		{
			vd1_nsdsm_finish(false);
			spinning = false;
		}
		else if (m_vd1_nsd->state == 2 && !spinning)
		{
			vd1_nsdsm_check();
		}
	}

	if (pd.state == 1 && pd.mode == sd_on && spinning)
	{
		vd1_sdsm_retire(false);
		const u64 end = get_system_time();
		c.retire_us += end - now;
		c.retire_max = std::max(c.retire_max, end - now);
		c.retired++;
		spinning = false;
	}

	if (spinning)
	{
		return;
	}

	// Released (the SPUs zeroed the block, or the retire did): the wait, then for shadow / check the GPU pass's own
	const u64 spin = get_system_time() - m_vd1_sd_spin_t0;
	c.spins++;
	c.spin_us += spin;
	c.spin_max = std::max(c.spin_max, spin);
	m_vd1_sd_spin_ea = 0;

	if (pd.state == 1)
	{
		vd1_sdsm_retire(false);   // shadow / check: the SPUs' outputs are in guest memory now
	}
	pd.state = 0;
}

void VKGSRender::vd1_sdsm_retire(bool late)
{
	auto& c = s_vd1_sd;
	auto& pd = m_vd1_sd;
	pd.state = 0;

	const u64 t0 = get_system_time();
	rsx::vd1_wait::tag vd1_tag(rsx::vd1_wait::cs_sdsm_retire); // vanillad1: X548.1 instruments
	if (vk::wait_for_event(m_vd1_sd_event.get(), 2'000'000) != VK_SUCCESS)
	{
		c.timeouts++;
		flush_command_queue(true);
	}
	const u64 waited = get_system_time() - t0;
	c.gpu_waits++;
	c.gpu_us += waited;
	c.gpu_max = std::max(c.gpu_max, waited);

	const u32 w = pd.w, h = pd.h, n = w * h, hn = n / 4, qn = n / 16;
	const u8* rb = static_cast<const u8*>(m_vd1_sd_readback->map(0, pd.rb_len));
	f32 bounds[3][4];
	for (u32 i = 0; i < 12; i++)
	{
		u32 o;
		std::memcpy(&o, rb + pd.rb_bounds + i * 4, 4);
		bounds[i / 4][i % 4] = vd1_sd_from_ordered(o);
	}
	const vd1_sdsm::final_t fin = vd1_sdsm::finalise(pd.P.data(), bounds);
	const u8* Pb = pd.P.data();
	auto pw = [&](u32 off) { return vd1_sdsm::be32(Pb + off); };

	// Guest-order images of what the SPU writes: the reduce block, the three results and subroutines
	u8 red[48], res[3][16], sub[3][76];
	for (u32 i = 0; i < 12; i++) vd1_sdsm::put_be32(red + i * 4, std::bit_cast<u32>(bounds[i / 4][i % 4]));
	for (u32 i = 0; i < 3; i++)
	{
		for (u32 k = 0; k < 4; k++) vd1_sdsm::put_be32(res[i] + k * 4, std::bit_cast<u32>(fin.result[i][k]));
		for (u32 k = 0; k < 19; k++) vd1_sdsm::put_be32(sub[i] + k * 4, fin.cmd[i][k]);
	}

	if (pd.mode == sd_on)
	{
		vd1_sd_guest_write(pw(0x268), rb + pd.rb_ha, hn * 4);
		vd1_sd_guest_write(pw(0x26c), rb + pd.rb_hb, hn * 4);
		vd1_sd_guest_write(pw(0x270), rb + pd.rb_q, qn * 4);
		vd1_sd_guest_write(pw(0x258), red, 48);
		for (u32 i = 0; i < 3; i++)
		{
			vd1_sd_guest_write(pw(0x0c + 4 * i), res[i], 16);
			vd1_sd_guest_write(pw(0x18 + 4 * i), sub[i], 76);
		}
		static const u8 s_zero[128]{};
		vd1_sd_guest_write(pd.wait_ea, s_zero, 128);   // the release: the RSX goes on
		m_vd1_sd_readback->unmap();
		if (late)
		{
			static u32 s_late_logs = 0;
			if (s_late_logs++ < 10) rsx_log.warning("vanillad1: gpu sdsm: the frame's self-jump never came; finished at the next label");
		}
		return;
	}

	if (pd.mode == sd_check && !late)
	{
		// The SPUs' outputs in guest memory against the pass and the finaliser
		const u32* lin = reinterpret_cast<const u32*>(rb + pd.rb_lin);
		const u32* in = reinterpret_cast<const u32*>(rb + pd.rb_lin + n * 4);
		const u32 z_ea = pw(0x08);
		u32 d_lin = 0, d_ha = 0, d_hb = 0, d_q = 0, first_lin = umax;
		for (u32 i = 0; i < n; i++)
		{
			if (vd1_sd_be32(z_ea + i * 4) != lin[i])
			{
				if (first_lin == umax) first_lin = i;
				d_lin++;
			}
		}
		auto cmp = [&](u32 ea, const u8* mine, u32 len)
		{
			if (!ea) return 0u;
			u32 d = 0;
			const u8* g = vm::get_super_ptr<u8>(ea);
			for (u32 i = 0; i < len; i += 4) d += std::memcmp(g + i, mine + i, 4) ? 1u : 0u;
			return d;
		};
		d_ha = cmp(pw(0x268), rb + pd.rb_ha, hn * 4);
		d_hb = cmp(pw(0x26c), rb + pd.rb_hb, hn * 4);
		d_q = cmp(pw(0x270), rb + pd.rb_q, qn * 4);
		const u32 d_red = cmp(pw(0x258), red, 48);
		u32 d_res = 0, d_sub = 0, ulp_res = 0, ulp_sub = 0;
		for (u32 i = 0; i < 3; i++)
		{
			d_res += cmp(pw(0x0c + 4 * i), res[i], 16);
			d_sub += cmp(pw(0x18 + 4 * i), sub[i], 76);
			for (u32 k = 0; k < 4; k++)
			{
				const s64 e = static_cast<s64>(vd1_sd_be32(pw(0x0c + 4 * i) + k * 4)) - static_cast<s64>(std::bit_cast<u32>(fin.result[i][k]));
				ulp_res = std::max<u32>(ulp_res, static_cast<u32>(std::min<s64>(std::abs(e), 0xffffffffll)));
			}
			for (u32 k = 2; k < 18; k++)
			{
				const s64 e = static_cast<s64>(vd1_sd_be32(pw(0x18 + 4 * i) + k * 4)) - static_cast<s64>(fin.cmd[i][k]);
				ulp_sub = std::max<u32>(ulp_sub, static_cast<u32>(std::min<s64>(std::abs(e), 0xffffffffll)));
			}
		}
		const bool bad = d_lin || d_ha || d_hb || d_q || d_red || ulp_res > 2 || ulp_sub > 2;
		c.checks++;
		c.check_bad += bad ? 1 : 0;
		static u32 s_check_logs = 0;
		if (bad || s_check_logs++ < 6 || (c.checks % 20) == 0)
		{
			rsx_log.notice("vanillad1: gpu sdsm check %s: %ux%u: linear depth %u/%u differ (first %u: SPU %08x GPU %08x in %08x), half_a %u, half_b %u, quarter %u, "
				"bounds %u words; results %u words (max %u ulp), subroutines %u words (max %u ulp); GPU wait %.2f ms after the SPUs",
				bad ? "BAD" : "ok", w, h, d_lin, n, first_lin == umax ? 0u : first_lin, first_lin == umax ? 0u : vd1_sd_be32(z_ea + first_lin * 4),
				first_lin == umax ? 0u : lin[first_lin], first_lin == umax ? 0u : in[first_lin], d_ha, d_hb, d_q, d_red, d_res, ulp_res, d_sub, ulp_sub,
				(get_system_time() - t0) / 1000.);
		}

		// A dump (the first two checks and the first two bad ones): P, the input, the pass's outputs, the SPUs'
		static u32 s_dumped_ok = 0, s_dumped_bad = 0;
		if ((bad && s_dumped_bad < 2) || (!bad && s_dumped_ok < 2))
		{
			(bad ? s_dumped_bad : s_dumped_ok)++;
			std::string dir = fs::get_config_dir();
			if (!dir.empty() && dir.back() != '/' && dir.back() != '\\') dir += '/';
			static u32 s_dump_n = 0;
			const std::string name = fmt::format("%svd1_sdsm_%u.bin", dir, s_dump_n++);
			fs::file f(name, fs::rewrite);
			const u32 hdr[16] = { 0x53314456u /* VD1S */, 1u, w, h, bad ? 1u : 0u, static_cast<u32>(int_flip_index), 0x2b0u, n * 4, hn * 4, qn * 4, 48u, 0, 0, 0, 0, 0 };
			f.write(hdr, sizeof(hdr));
			f.write(pd.P.data(), 0x2b0);
			f.write(in, n * 4);                                           // the input (host words)
			f.write(lin, n * 4);                                          // the pass: linear depth (host words)
			f.write(rb + pd.rb_ha, hn * 4); f.write(rb + pd.rb_hb, hn * 4); f.write(rb + pd.rb_q, qn * 4);   // guest order
			f.write(red, 48); f.write(res, sizeof(res)); f.write(sub, sizeof(sub));
			f.write(vm::get_super_ptr<u8>(z_ea), n * 4);                  // the SPUs: in place (guest order)
			const u8 zero[4]{};
			for (u32 off : { 0x268u, 0x26cu })
			{
				if (pw(off)) f.write(vm::get_super_ptr<u8>(pw(off)), hn * 4); else for (u32 i = 0; i < hn; i++) f.write(zero, 4);
			}
			if (pw(0x270)) f.write(vm::get_super_ptr<u8>(pw(0x270)), qn * 4); else for (u32 i = 0; i < qn; i++) f.write(zero, 4);
			f.write(vm::get_super_ptr<u8>(pw(0x258)), 48);
			for (u32 i = 0; i < 3; i++) f.write(vm::get_super_ptr<u8>(pw(0x0c + 4 * i)), 16);
			for (u32 i = 0; i < 3; i++) f.write(vm::get_super_ptr<u8>(pw(0x18 + 4 * i)), 76);
			c.dumps++;
			rsx_log.success("vanillad1: gpu sdsm: dump -> %s (%s)", name, bad ? "bad" : "ok");
		}
	}
	m_vd1_sd_readback->unmap();
}

// vanillad1 (X550 R2): the shadow job in native code (the comment above "vd1_sdsm_final.h"; vd1_sdsm_native.h) ----------

// The constructor's call: live SP87 non-zero at boot arms the label and self-jump hooks (the card's flag); the boot line
void VKGSRender::vd1_nsdsm_boot()
{
	const u32 mode = vd1::live(vd1::lf::SP87);
	const u32 helpers = std::min<u32>(vd1::live(vd1::lf::SP88), vd1_nsdsm::max_helpers);
	const bool avx2 = utils::has_avx2() && utils::has_fma3();
	const vd1_sd_mode card = vd1_sd_get_mode();
	if (mode)
	{
		m_vd1_sdsm_on = true;
	}
	rsx_log.success("vanillad1: nsdsm: mode=%u helpers=%u avx2=%u (live SP87: 0 off, 1 native, 2 check, 3 native with the copy's last page flushed too, 4 native with a helper's flush of the next buffer, 5 the SPUs with that flush, 6 as 4 with the flush after the frame's end; live SP88: helper threads; the tile code is %s; the hooks are %s%s)",
		mode, helpers, avx2 ? 1u : 0u, avx2 ? "AVX2 + FMA" : "scalar: the same words, slowly",
		m_vd1_sdsm_on ? "armed" : "not armed: SP87 set later does nothing on this boot",
		card > sd_stats ? "; VANILLAD1_GPU_SDSM's pass keeps the frame while it is set" : "");
}

// The label, SP87 on. True = native code took the frame (SP87=1): the SPU instances are retired, the depth copy is in
// guest memory and the tiles are published. False = the frame is the SPUs': declined, or a check frame (SP87=2: the copy
// is in guest memory all the same, and native code works on a snapshot of it taken here, before the label lands and so
// before an instance can start).
bool VKGSRender::vd1_nsdsm_label(u32 P, u32 nmode)
{
	auto& n = s_vd1_nsd;
	n.frames++;
	vd1_nsd_tick(m_vd1_nsd ? &m_vd1_nsd->pool : nullptr);

	if (vd1_sd_get_mode() > sd_stats)
	{
		n.d_card++;   // the card's pass is recorded on this frame (probe, shadow, check, 1): it keeps the frame
		return false;
	}

	const u32 z_ea = vd1_sd_be32(P + 0x08), w = vd1_sd_be32(P + 0x260), h = vd1_sd_be32(P + 0x264);
	const u32 tile_ea = vd1_sd_be32(P + 0x248), abort_ea = vd1_sd_be32(P + 0x24c), claim_ea = vd1_sd_be32(P + 0x254);
	const u32 wait_ea = vd1_sd_be32(P + 0x25c);

	// The card's refusals
	if (!vd1_nsdsm::size_ok(w, h) || !wait_ea || !tile_ea || !claim_ea ||
		vd1_sd_be32(tile_ea) != 0xffffffffu || vd1_sd_be32(claim_ea) != 0xffffffffu)
	{
		n.d_unfilled++;
		return false;
	}
	if (abort_ea && vd1_sd_be32(abort_ea) != 0)
	{
		n.d_abort++;
		return false;
	}

	// Native code's own: every output has an address (the SPU job skips work without half_a or quarter: that form is not
	// written here), the "light sample" records pass is off (its enable byte has no writer at retail; not written here),
	// and the depth and the three surfaces are mapped
	const u32 npx = w * h;
	bool shape = z_ea && vd1_sd_be32(P + 0x268) && vd1_sd_be32(P + 0x26c) && vd1_sd_be32(P + 0x270) && vd1_sd_be32(P + 0x258) &&
		!*vm::get_super_ptr<u8>(P + 0x290);
	for (u32 i = 0; i < 3; i++)
	{
		shape = shape && vd1_sd_be32(P + 0x0c + 4 * i) && vd1_sd_be32(P + 0x18 + 4 * i);
	}
	shape = shape && vm::check_addr(z_ea, vm::page_readable | vm::page_writable, npx * 4) &&
		vm::check_addr(vd1_sd_be32(P + 0x268), vm::page_readable | vm::page_writable, npx) &&
		vm::check_addr(vd1_sd_be32(P + 0x26c), vm::page_readable | vm::page_writable, npx) &&
		vm::check_addr(vd1_sd_be32(P + 0x270), vm::page_readable | vm::page_writable, npx / 4);
	if (!shape)
	{
		n.d_shape++;
		return false;
	}

	const u64 t0 = get_system_time();
	const bool use = nmode == 1 || nmode == 3 || nmode == 4 || nmode == 6; // 3 = 1 with the last page's flush below, 4 and 6 = 1 with the helper's flush

	const auto ensure_pool = [this]()
	{
		if (!m_vd1_nsd)
		{
			m_vd1_nsd = decltype(m_vd1_nsd)(new vd1_nsd_t(), +[](vd1_nsd_t* p) { delete p; });
			m_vd1_nsd->pool.fn = vd1_nsdsm::pick_tile(utils::has_avx2() && utils::has_fma3());
			m_vd1_nsd->pool.on_helper_start = +[](u32 index) { thread_base::set_name(fmt::format("vd1 nsdsm %u", index)); };
			m_vd1_nsd->pool.after_task = +[](void* ctx, u32 ea) { static_cast<VKGSRender*>(ctx)->vd1_nsdsm_helper_flush(ea); };
			m_vd1_nsd->pool.after_ctx = this;
		}
	};

	// SP87=5: the SPUs do the job as in the base (nothing retired, nothing computed here); only a helper thread is asked to
	// flush the buffer behind the depth copy early (vd1_nsdsm_helper_flush), so the six instances find its guard gone.
	if (nmode == 5)
	{
		ensure_pool();
		auto& pool = m_vd1_nsd->pool;
		if (!m_vd1_nsd->state)
		{
			vd1_nsdsm::frame_t& f5 = pool.begin();
			f5.tiles = 0; // no tile: the helper goes straight to the side task
			pool.publish_with_task(1, z_ea + npx * 4u + 0x1000u);
		}
		return false;
	}

	// The six SPU instances retired exactly as the card's path retires them (the label has not landed: none has started)
	if (use && !vd1_sd_retire_spus(tile_ea, claim_ea, w, h))
	{
		n.d_taken++;
		return false;
	}

	ensure_pool();
	auto& s = *m_vd1_nsd;

	// The depth copy into guest memory: the stock CPU-read flush of its section on this thread, the call SDPRE makes and
	// the path an SPU's first read takes (the command buffer submitted, the copy waited for, the write-back, the section
	// discarded and its pages opened). Afterwards guest memory holds the picture and no later flush of that section can
	// write over what the tiles put there.
	on_access_violation(z_ea, false);

	// The inner pages of the depth copy (every byte of them is depth) must be open now: a section still locked there would
	// have made an SPU's write fault, and a flushable one could later write over the linear depth. Three of them are looked
	// at every frame; one found locked gets the write fault an SPU would have raised, and is counted (guard= in the line).
	// A check frame sweeps all of them every 64th time and counts (the proof that the three stand for all).
	const u32 pg_first = (z_ea & ~0xfffu) + 0x1000u, pg_last = ((z_ea + npx * 4u - 1u) & ~0xfffu) - 0x1000u;
	if (use && pg_last >= pg_first)
	{
		for (const u32 page : { pg_first, pg_first + (((pg_last - pg_first) / 2u) & ~0xfffu), pg_last })
		{
			if (m_texture_cache.vd1_page_locked(page))
			{
				n.guard++;
				on_access_violation(page, true);
			}
		}
	}
	else if (!use && pg_last >= pg_first && (s.check_n++ % 64u) == 0)
	{
		n.sweeps++;
		for (u32 page = pg_first; page <= pg_last; page += 0x1000u)
		{
			n.sweep_guard += m_texture_cache.vd1_page_locked(page) ? 1u : 0u;
		}
	}

	// SP87=3, a test of the Deck's loss (order 005 block S; re/notes/X550/r2/blockS_reading.md). The depth copy ends at
	// 0x44813A80, where the second hand-off buffer (G-buffer A's copy) starts, so the copy's last page stays guarded by that
	// buffer's section after the flush above (HO2's finding, above in vd1_sdsm_label). With the SPUs doing the job, their
	// reads of the copy's last rows fault on that page and write G-buffer A's section back, once a frame, cheaply. With the
	// job here no SPU touches the page; on the Deck the section is then first hit by SPU writes into the buffer's last rows,
	// 1.5 times a frame at 2.4 ms each with the card waited for, the graphics thread spinning beside them. Counted in every
	// mode: the page still guarded here. 3 = this thread raises the read fault the SPU's first read raised (HO2's own
	// call: the stock CPU-read flush, no picture change).
	if (use)
	{
		if (const u32 last = z_ea + npx * 4u - 1u; m_texture_cache.vd1_page_locked(last))
		{
			n.edge++;

			if (nmode == 3)
			{
				n.edge_flush++;
				on_access_violation(last, false);
			}
		}
	}

	// The frame: no helper is inside the last one when begin() returns
	vd1_nsdsm::frame_t& f = s.pool.begin();
	std::memcpy(s.P.data(), vm::get_super_ptr<u8>(P), 0x2b0);
	vd1_nsdsm::frame_setup(f, s.P.data(), w, h);
	s.ha.resize(npx);
	s.hb.resize(npx);
	s.q.resize(npx / 4);
	if (use)
	{
		// in place, through the always-open view: no fault, no texture cache lock
		f.src = vm::get_super_ptr<u8>(z_ea);
		f.lin = vm::get_super_ptr<u8>(z_ea);
	}
	else
	{
		s.in.resize(npx * 4);
		s.lin.resize(npx * 4);
		std::memcpy(s.in.data(), vm::get_super_ptr<u8>(z_ea), npx * 4);
		f.src = s.in.data();
		f.lin = s.lin.data();
	}
	f.ha = s.ha.data();
	f.hb = s.hb.data();
	f.q = s.q.data();
	s.z_ea = z_ea;
	s.w = w;
	s.h = h;
	s.state = use ? 1 : 2;
	if (nmode == 4 || nmode == 6)
	{
		// SP87=4: helper 0, after its tiles, flushes the buffer behind the depth copy (needs SP88 >= 1). SP87=6: the same,
		// but the flush waits (1.5 ms at most) until this thread has written the frame's end: order 009's SP87=4 window
		// has this thread's write of half_b in the fault handler 1.06 ms a frame, behind the helper's hold of the cache
		// lock, and the finish 1,530 us against 650 with SP87=1.
		s.pool.publish_with_task(std::min<u32>(vd1::live(vd1::lf::SP88), vd1_nsdsm::max_helpers), z_ea + npx * 4u + 0x1000u, nmode == 6);
	}
	else
	{
		s.pool.publish(std::min<u32>(vd1::live(vd1::lf::SP88), vd1_nsdsm::max_helpers));
	}

	n.label_us += get_system_time() - t0;
	n.ran += use ? 1 : 0;
	return use;
}

// SP87=4 and 5, on helper thread 0 (never the graphics thread). ea = one page into the buffer behind the depth copy:
// G-buffer A's hand-off buffer (0x44813A80; the page after its first, because its first page is the depth copy's last
// and the depth copy's own section guards that one until the label's flush). Order 007 (the Deck): in the base the
// shadow job's SPU instances fault on that page while they run; one of them writes the section back by the fast path
// (the card's copy is ready by then) and the others queue on the cache lock behind it, 6.6 to 8.2 ms of SPU time a
// frame. With the job native nobody faults there, and the section is first hit by another job's write, which finds no
// copy and takes the stock path with a card copy (10 to 12.5 ms of SPU time, the graphics thread spinning 1.4 to 1.9 ms).
// Here one host thread raises the read fault an SPU's read raised (on_access_violation as any game thread calls it:
// the fast path when the copy is ready, else stock): the same event as the base's, so no picture change. The page is
// not guarded at the label (SP87=3's and HO2's counters read 0), so it is waited for, 1.5 ms at most.
void VKGSRender::vd1_nsdsm_helper_flush(u32 ea)
{
	s_vd1_hf_asked++;

	const u64 t0 = get_system_time();
	bool guarded = m_texture_cache.vd1_page_locked(ea);

	while (!guarded && get_system_time() - t0 < 1500)
	{
		for (u32 i = 0; i < 64; i++)
		{
			utils::pause();
		}

		guarded = m_texture_cache.vd1_page_locked(ea);
	}

	const u64 t1 = get_system_time();
	s_vd1_hf_wait_us += t1 - t0;

	if (!guarded)
	{
		return;
	}

	s_vd1_hf_guarded++;

	u64 t2 = t1;
	if (auto& pool = m_vd1_nsd->pool; pool.after_wait_owner.load()) // SP87=6: not while the graphics thread writes the frame's end
	{
		while (!pool.owner_done.load() && get_system_time() - t1 < 1500)
		{
			for (u32 i = 0; i < 64; i++)
			{
				utils::pause();
			}
		}

		t2 = get_system_time();
		s_vd1_hf_wait_us += t2 - t1;
	}

	on_access_violation(ea, false);
	s_vd1_hf_flush_us += get_system_time() - t2;
}

namespace
{
	// The guest-order images of what the job's last instance writes: the reduce block, the results, the subroutines
	struct vd1_nsd_out
	{
		u8 red[48], res[3][16], sub[3][76];
		vd1_sdsm::final_t fin;

		vd1_nsd_out(const u8* P, const f32 bounds[3][4])
			: fin(vd1_sdsm::finalise(P, bounds))
		{
			for (u32 i = 0; i < 12; i++) vd1_sdsm::put_be32(red + i * 4, std::bit_cast<u32>(bounds[i / 4][i % 4]));
			for (u32 i = 0; i < 3; i++)
			{
				for (u32 k = 0; k < 4; k++) vd1_sdsm::put_be32(res[i] + k * 4, std::bit_cast<u32>(fin.result[i][k]));
				for (u32 k = 0; k < 19; k++) vd1_sdsm::put_be32(sub[i] + k * 4, fin.cmd[i][k]);
			}
		}
	};
}

// A native frame's end, on this thread: at the self-jump (the block still a jump to itself), or at the next label for a
// frame whose self-jump never came. It never sleeps: the tiles that are left, a spin for the helpers' last ones, then
// the writes in the job's order, the wait block last.
void VKGSRender::vd1_nsdsm_finish(bool late)
{
	auto& s = *m_vd1_nsd;
	auto& n = s_vd1_nsd;
	const u64 t0 = get_system_time();

	n.wait_spins += s.pool.finish();
	f32 bounds[3][4];
	s.pool.bounds(bounds);
	const vd1_nsd_out o(s.P.data(), bounds);
	const u8* Pb = s.P.data();
	auto pw = [&](u32 off) { return vd1_sdsm::be32(Pb + off); };
	const u32 npx = s.w * s.h;

	// The card's writes, in its order and by its guarded write
	vd1_sd_guest_write(pw(0x268), s.ha.data(), npx);
	vd1_sd_guest_write(pw(0x26c), s.hb.data(), npx);
	vd1_sd_guest_write(pw(0x270), s.q.data(), npx / 4);
	vd1_sd_guest_write(pw(0x258), o.red, 48);
	for (u32 i = 0; i < 3; i++)
	{
		vd1_sd_guest_write(pw(0x0c + 4 * i), o.res[i], 16);
		vd1_sd_guest_write(pw(0x18 + 4 * i), o.sub[i], 76);
	}

	// The linear depth is in guest memory (the tiles' writes raised no fault). What a fault would have told: the surface's
	// temporary copies are stale, the samplers must look their textures up again, and the depth surface must take guest
	// memory at its next consuming read. Its RCB record is cleared for that (the SPUs' path leaves it to the record's
	// 192-sample hash, which reads "same" when two frames' depths agree at every sample).
	m_texture_cache.notify_surface_changed(utils::address_range32::start_length(s.z_ea, npx * 4));
	if (vk::render_target* zs = m_rtts.get_surface_at(s.z_ea))
	{
		zs->vd1_seen_valid = false;
	}
	{
		std::lock_guard lock(m_sampler_mutex);
		vd1_sdm(vd1_sdm_sdsm); // vanillad1: X536 build 2 texture (SP61): the mark's source, counted
		m_samplers_dirty.store(true);
	}

	static const u8 s_zero[128]{};
	vd1_sd_guest_write(pw(0x25c), s_zero, 128);   // the release: the RSX goes on
	s.state = 0;
	s.pool.owner_done.store(1); // SP87=6: the helper's flush may start

	const u64 took = get_system_time() - t0;
	n.finish_us += took;
	n.finish_max = std::max(n.finish_max, took);
	if (late)
	{
		n.late++;
		static u32 s_late_logs = 0;
		if (s_late_logs++ < 10) rsx_log.warning("vanillad1: nsdsm: the frame's self-jump never came; finished at the next label");
	}
}

// A check frame's end (SP87=2), when the SPUs have zeroed the block: every word they wrote against native code's
void VKGSRender::vd1_nsdsm_check()
{
	auto& s = *m_vd1_nsd;
	auto& n = s_vd1_nsd;
	const u64 t0 = get_system_time();

	n.wait_spins += s.pool.finish();
	f32 bounds[3][4];
	s.pool.bounds(bounds);
	const vd1_nsd_out o(s.P.data(), bounds);
	const u8* Pb = s.P.data();
	auto pw = [&](u32 off) { return vd1_sdsm::be32(Pb + off); };
	const u32 npx = s.w * s.h;

	// the distance of two f32 words in the last place
	auto ulp = [](u32 a, u32 b)
	{
		const s64 d = static_cast<s64>(vd1_sd_ordered(std::bit_cast<f32>(a))) - static_cast<s64>(vd1_sd_ordered(std::bit_cast<f32>(b)));
		return static_cast<u32>(std::min<s64>(d < 0 ? -d : d, 0xffffffffll));
	};

	// The linear depth (the SPUs' in guest memory): the last place of the 24 bits kept above the stencil byte
	u32 dz = 0, uz = 0, first = umax;
	const u8* gz = vm::get_super_ptr<u8>(s.z_ea);
	for (u32 i = 0; i < npx; i++)
	{
		const u32 g = vd1_sdsm::be32(gz + i * 4), m = vd1_sdsm::be32(s.lin.data() + i * 4);
		if (g != m)
		{
			if (first == umax) first = i;
			dz++;
			uz = std::max(uz, ulp(g & 0xffffff00u, m & 0xffffff00u) >> 8);
		}
	}

	auto cmp = [](u32 ea, const u8* mine, u32 len)
	{
		u32 d = 0;
		const u8* g = vm::get_super_ptr<u8>(ea);
		for (u32 i = 0; i < len; i += 4) d += std::memcmp(g + i, mine + i, 4) ? 1u : 0u;
		return d;
	};
	const u32 dha = cmp(pw(0x268), s.ha.data(), npx);
	const u32 dq = cmp(pw(0x270), s.q.data(), npx / 4);

	// half_b: two 16-bit codes a word (truncated f16: neighbours in value are neighbours as integers)
	u32 dhb = 0, uhb = 0;
	const u8* ghb = vm::get_super_ptr<u8>(pw(0x26c));
	for (u32 i = 0; i < npx; i += 4)
	{
		const u32 g = vd1_sdsm::be32(ghb + i), m = vd1_sdsm::be32(s.hb.data() + i);
		if (g != m)
		{
			dhb++;
			const s32 d_hi = static_cast<s32>(g >> 16) - static_cast<s32>(m >> 16), d_lo = static_cast<s32>(g & 0xffffu) - static_cast<s32>(m & 0xffffu);
			uhb = std::max<u32>(uhb, std::max(d_hi < 0 ? -d_hi : d_hi, d_lo < 0 ? -d_lo : d_lo));
		}
	}

	u32 dbox = 0, ubox = 0, dres = 0, ures = 0, dsub = 0, usub = 0;
	for (u32 i = 0; i < 12; i++)
	{
		const u32 g = vd1_sd_be32(pw(0x258) + i * 4), m = vd1_sdsm::be32(o.red + i * 4);
		dbox += g != m ? 1u : 0u;
		ubox = std::max(ubox, ulp(g, m));
	}
	for (u32 i = 0; i < 3; i++)
	{
		for (u32 k = 0; k < 4; k++)
		{
			const u32 g = vd1_sd_be32(pw(0x0c + 4 * i) + k * 4), m = std::bit_cast<u32>(o.fin.result[i][k]);
			dres += g != m ? 1u : 0u;
			ures = std::max(ures, ulp(g, m));
		}
		for (u32 k = 0; k < 19; k++)   // the 76 bytes the card writes (the SPU's 80th word is stack garbage)
		{
			const u32 g = vd1_sd_be32(pw(0x18 + 4 * i) + k * 4), m = o.fin.cmd[i][k];
			dsub += g != m ? 1u : 0u;
			if (k >= 2 && k < 18) usub = std::max(usub, ulp(g, m));
		}
	}

	n.checks++;
	n.dz += dz; n.dha += dha; n.dhb += dhb; n.dq += dq; n.dbox += dbox; n.dres += dres; n.dsub += dsub;
	n.uz = std::max(n.uz, uz); n.uhb = std::max(n.uhb, uhb); n.ubox = std::max(n.ubox, ubox);
	n.ures = std::max(n.ures, ures); n.usub = std::max(n.usub, usub);

	const bool diff = dz || dha || dhb || dq || dbox || dres || dsub;
	static u32 s_logs = 0, s_diff_logs = 0;
	if (s_logs++ < 4 || (diff && s_diff_logs++ < 12))
	{
		rsx_log.notice("vanillad1: nsdsm check %s: %ux%u: linear depth %u/%u words differ (largest %u in the last place; first %u: SPU %08x native %08x in %08x), "
			"half_a %u, half_b %u (largest %u), quarter %u, box %u (largest %u), results %u (largest %u), subroutines %u (largest %u)",
			diff ? "DIFF" : "equal", s.w, s.h, dz, npx, uz, first == umax ? 0u : first, first == umax ? 0u : vd1_sdsm::be32(gz + first * 4),
			first == umax ? 0u : vd1_sdsm::be32(s.lin.data() + first * 4), first == umax ? 0u : vd1_sdsm::be32(s.in.data() + first * 4),
			dha, dhb, uhb, dq, dbox, ubox, dres, ures, dsub, usub);
	}

	s.state = 0;
	const u64 took = get_system_time() - t0;
	n.finish_us += took;
	n.finish_max = std::max(n.finish_max, took);
}
