#include "stdafx.h"
#include "Emu/vd1_live.h"
#include "RSXThread.h"

#include "Capture/rsx_capture.h"
#include "Common/surface_store.h"
#include "Core/RSXReservationLock.hpp"
#include "Core/RSXEngLock.hpp"
#include "Host/MM.h"
#include "Host/RSXDMAWriter.h"
#include "NV47/HW/context.h"
#include "NV47/HW/context_accessors.define.h"
#include "Program/GLSLCommon.h"
#include "rsx_methods.h"

#include "gcm_printing.h"
#include "RSXDisAsm.h"

#include "Emu/System.h"
#include "Emu/system_utils.hpp"
#include "Emu/Cell/PPUThread.h"
#include "Emu/Cell/timers.hpp"
#include "Emu/Cell/lv2/sys_event.h"
#include "Emu/Cell/lv2/sys_time.h"
#include "Emu/Cell/Modules/cellGcmSys.h"
#include "util/serialization_ext.hpp"
#include "Overlays/overlay_perf_metrics.h"
#include "Overlays/overlay_debug_overlay.h"
#include "Overlays/overlay_manager.h"

#include "Utilities/date_time.h"

#include "util/asm.hpp"
#include "util/tsc.hpp" // vanillad1: X548.3 NV308A 10s

#include <span>
#include <thread>
#include <unordered_set>
#include "vd1_ticket.h" // vanillad1: X548.3 S1
#include "vd1_rsxwait.h" // vanillad1: X548.1 instruments: FRAME 5s, RSXWAIT 10s (SP62)
#include "Common/vd1_textime.h" // vanillad1: X548.1 instruments: TEXTIME 10s (SP65)
#include "vd1_halves.h" // vanillad1: X548.3 S1 G2: rsx::back_regs()
#include "vd1_split.h" // vanillad1: X548.3 S2.1 / S2.2: the split's mode (SP80), its sync points and the stream
#include "vd1_lateread.h" // vanillad1: X548.3 T2: the late-read check (SP80=4)
#include "vd1_earlyread.h" // vanillad1: X548.3 T2 early-read: the early-read check's B side (SP80=4)

namespace rsx::nv308a // vanillad1: X548.3 NV308A 10s (NV47/HW/nv308a.cpp)
{
	extern thread_local bool vd1_in_copy;
	void vd1_fault(u64 tsc);
}

class GSRender;

#define CMD_DEBUG 0

atomic_t<bool> g_user_asked_for_recording = false;
atomic_t<bool> g_user_asked_for_screenshot = false;
atomic_t<bool> g_user_asked_for_frame_capture = false;
atomic_t<bool> g_disable_frame_limit = false;
rsx::frame_trace_data frame_debug;
rsx::frame_capture_data frame_capture;

extern CellGcmOffsetTable offsetTable;
extern thread_local std::string(*g_tls_log_prefix)();
extern atomic_t<u32> g_lv2_preempts_taken;

#ifdef __linux__
// vanillad1 (X550 R3): a training build (-fprofile-instr-generate) writes its profile only at a normal exit.
// VANILLAD1_PGO_DUMP_S=n has the graphics thread write it every n seconds as well (not under 10), so a run that
// is killed still leaves one. Weak: the symbol exists only in a training build, and nothing happens in any other.
extern "C" int __llvm_profile_write_file(void) __attribute__((weak));
#endif

LOG_CHANNEL(perf_log, "PERF");

template <>
bool serialize<rsx::rsx_state>(utils::serial& ar, rsx::rsx_state& o)
{
	ar(o.transform_program);

	// Work around for old RSX captures.
	// RSX capture and savestates both call this method.
	// We do not want to grab transform constants if it is not savestate capture.
	const bool is_savestate_capture = thread_ctrl::get_current() && thread_ctrl::get_name() == "Emu State Capture Thread";
	if (GET_SERIALIZATION_VERSION(global_version) || is_savestate_capture)
	{
		ar(o.transform_constants);
	}

	return ar(o.registers);
}

template <>
bool serialize<rsx::frame_capture_data>(utils::serial& ar, rsx::frame_capture_data& o)
{
	ar(o.magic, o.version, o.LE_format);

	if (o.magic != rsx::c_fc_magic || o.version != rsx::c_fc_version || o.LE_format != u32{std::endian::little == std::endian::native})
	{
		return false;
	}

	return ar(o.tile_map, o.memory_map, o.memory_data_map, o.display_buffers_map, o.replay_commands, o.reg_state);
}

template <>
bool serialize<rsx::frame_capture_data::memory_block_data>(utils::serial& ar, rsx::frame_capture_data::memory_block_data& o)
{
	return ar(o.data);
}

template <>
bool serialize<rsx::frame_capture_data::replay_command>(utils::serial& ar, rsx::frame_capture_data::replay_command& o)
{
	return ar(o.rsx_command, o.memory_state, o.tile_state, o.display_buffer_state);
}

template <>
bool serialize<rsx::rsx_iomap_table>(utils::serial& ar, rsx::rsx_iomap_table& o)
{
	// We do not need more than that
	ar(std::span(o.ea.data(), 512));

	if (!ar.is_writing())
	{
		// Populate o.io
		for (const atomic_t<u32>& ea_addr : o.ea)
		{
			const u32& addr = ea_addr.raw();

			if (addr != umax)
			{
				o.io[addr >> 20].raw() = static_cast<u32>(&ea_addr - o.ea.data()) << 20;
			}
		}
	}

	return true;
}

namespace rsx
{
	std::function<bool(u32 addr, bool is_writing)> g_access_violation_handler;
	bool vd1_wpos_rule(); // vanillad1: X467.2 p28 (a): VANILLAD1_WPOS_RULE (Core/RSXDrawCommands.cpp)

	// TODO: Proper context manager
	static rsx::context s_ctx{ .rsxthr = nullptr, .register_state = &method_registers };

	constexpr u32 fs_export_config_mask =
		RSX_SHADER_CONTROL_EMULATE_DEPTH_COMPARE |
		RSX_SHADER_CONTROL_ROP_MULTISAMPLED |
		RSX_SHADER_CONTROL_PROGRAMMABLE_BLENDING;

	rsx_iomap_table::rsx_iomap_table() noexcept
		: ea(fill_array(-1))
		, io(fill_array(-1))
	{
	}

	u32 get_address(u32 offset, u32 location, u32 size_to_check, std::source_location src_loc)
	{
		const auto render = get_current_renderer();
		std::string_view msg;

		switch (location)
		{
		case CELL_GCM_CONTEXT_DMA_MEMORY_FRAME_BUFFER:
		case CELL_GCM_LOCATION_LOCAL:
		{
			if (offset < render->local_mem_size && render->local_mem_size - offset >= size_to_check)
			{
				return rsx::constants::local_mem_base + offset;
			}

			msg = "Local RSX offset out of range!"sv;
			break;
		}

		case CELL_GCM_CONTEXT_DMA_MEMORY_HOST_BUFFER:
		case CELL_GCM_LOCATION_MAIN:
		{
			if (const u32 ea = render->iomap_table.get_addr(offset); ea != umax)
			{
				if (size_to_check <= 1 || (offset < render->main_mem_size && render->main_mem_size - offset >= size_to_check))
				{
					bool ok = true;

					for (u32 offs_index = 0x100000; offs_index < size_to_check + (offset & 0xfffff); offs_index += 0x100000)
					{
						// This check does not check continuity but rather that it's mapped at all
						if (render->iomap_table.get_addr(offset + offs_index) == umax)
						{
							ok = false;
						}
					}

					if (ok)
					{
						if (!size_to_check || vm::check_addr(ea, 0, size_to_check))
						{
							return ea;
						}
					}
				}
			}

			msg = "RSXIO memory not mapped!"sv;
			break;
		}

		case CELL_GCM_CONTEXT_DMA_REPORT_LOCATION_LOCAL:
		{
			if (offset < sizeof(RsxReports::report) /*&& (offset % 0x10) == 0*/)
			{
				return render->label_addr + ::offset32(&RsxReports::report) + offset;
			}

			msg = "Local RSX REPORT offset out of range!"sv;
			break;
		}

		case CELL_GCM_CONTEXT_DMA_REPORT_LOCATION_MAIN:
		{
			if (const u32 ea = offset < 0x1000000 ? render->iomap_table.get_addr(0x0e000000 + offset) : -1; ea != umax)
			{
				if (!size_to_check || vm::check_addr(ea, 0, size_to_check))
				{
					return ea;
				}
			}

			msg = "RSXIO REPORT memory not mapped!"sv;
			break;
		}

		// They are handled elsewhere for targeted methods, so it's unexpected for them to be passed here
		case CELL_GCM_CONTEXT_DMA_TO_MEMORY_GET_NOTIFY0:
		case CELL_GCM_CONTEXT_DMA_TO_MEMORY_GET_NOTIFY1:
		case CELL_GCM_CONTEXT_DMA_TO_MEMORY_GET_NOTIFY2:
		case CELL_GCM_CONTEXT_DMA_TO_MEMORY_GET_NOTIFY3:
		case CELL_GCM_CONTEXT_DMA_TO_MEMORY_GET_NOTIFY4:
		case CELL_GCM_CONTEXT_DMA_TO_MEMORY_GET_NOTIFY5:
		case CELL_GCM_CONTEXT_DMA_TO_MEMORY_GET_NOTIFY6:
		case CELL_GCM_CONTEXT_DMA_TO_MEMORY_GET_NOTIFY7:
			msg = "CELL_GCM_CONTEXT_DMA_TO_MEMORY_GET_NOTIFYx"sv; break;

		case CELL_GCM_CONTEXT_DMA_NOTIFY_MAIN_0:
		case CELL_GCM_CONTEXT_DMA_NOTIFY_MAIN_1:
		case CELL_GCM_CONTEXT_DMA_NOTIFY_MAIN_2:
		case CELL_GCM_CONTEXT_DMA_NOTIFY_MAIN_3:
		case CELL_GCM_CONTEXT_DMA_NOTIFY_MAIN_4:
		case CELL_GCM_CONTEXT_DMA_NOTIFY_MAIN_5:
		case CELL_GCM_CONTEXT_DMA_NOTIFY_MAIN_6:
		case CELL_GCM_CONTEXT_DMA_NOTIFY_MAIN_7:
			msg = "CELL_GCM_CONTEXT_DMA_NOTIFY_MAIN_x"sv; break;

		case CELL_GCM_CONTEXT_DMA_SEMAPHORE_RW:
		case CELL_GCM_CONTEXT_DMA_SEMAPHORE_R:
		{
			if (offset < sizeof(RsxReports::semaphore) /*&& (offset % 0x10) == 0*/)
			{
				return render->label_addr + offset;
			}

			msg = "DMA SEMAPHORE offset out of range!"sv;
			break;
		}

		case CELL_GCM_CONTEXT_DMA_DEVICE_RW:
		case CELL_GCM_CONTEXT_DMA_DEVICE_R:
		{
			if (offset < 0x100000 /*&& (offset % 0x10) == 0*/)
			{
				return render->device_addr + offset;
			}

			// TODO: What happens here? It could wrap around or access other segments of rsx internal memory etc
			// Or can simply throw access violation error
			msg = "DMA DEVICE offset out of range!"sv;
			break;
		}

		default:
		{
			msg = "Invalid location!"sv;
			break;
		}
		}

		if (size_to_check)
		{
			// Allow failure if specified size
			// This is to allow accurate recovery for failures
			rsx_log.warning("rsx::get_address(offset=0x%x, location=0x%x, size=0x%x): %s%s", offset, location, size_to_check, msg, src_loc);
			return 0;
		}

		fmt::throw_exception("rsx::get_address(offset=0x%x, location=0x%x): %s%s", offset, location, msg, src_loc);
	}

	extern void set_rsx_yield_flag() noexcept
	{
		if (auto rsx = get_current_renderer())
		{
			if (g_cfg.core.allow_rsx_cpu_preempt)
			{
				rsx->state += cpu_flag::yield;
			}
		}
	}

	extern void set_native_ui_flip()
	{
		if (auto rsxthr = rsx::get_current_renderer())
		{
			rsxthr->async_flip_requested |= rsx::thread::flip_request::native_ui;
		}
	}

	static bool evaluate_programmable_blending_state(rsx::context* ctx, u32& fragment_ctrl)
	{
		const bool is_blend_config_dirty = RSX(ctx)->m_graphics_state.test(rsx::blend_config_dirty);
		RSX(ctx)->m_graphics_state.clear(rsx::blend_config_dirty);

		const auto blend_enable_mask = REGS(ctx)->blend_enabled_mask() & REGS(ctx)->surface_color_target_mask();
		const bool programmable_blend_active = !!(fragment_ctrl & RSX_SHADER_CONTROL_PROGRAMMABLE_BLENDING);
		const bool is_blending_active = !!blend_enable_mask && !REGS(ctx)->logic_op_enabled();

		if (!is_blending_active && !programmable_blend_active)
		{
			return false;
		}

		if (!is_blending_active)
		{
			fragment_ctrl &= ~RSX_SHADER_CONTROL_PROGRAMMABLE_BLENDING;
			return true;
		}

		if (g_cfg.video.disable_hardware_blending)
		{
			fragment_ctrl |= RSX_SHADER_CONTROL_PROGRAMMABLE_BLENDING;
			return !programmable_blend_active;
		}

		// We actually need to handle this, we're still blending
		const auto is_signed_equation = [](rsx::blend_equation equation)
		{
			switch (equation)
			{
			case rsx::blend_equation::add_signed:
			case rsx::blend_equation::reverse_add_signed:
			case rsx::blend_equation::reverse_subtract_signed:
				return true;
			default:
				return false;
			}
		};

		const auto factor_references_alpha = [](rsx::blend_factor factor)
		{
			switch (factor)
			{
			case rsx::blend_factor::src_alpha:
			case rsx::blend_factor::one_minus_src_alpha:
			case rsx::blend_factor::dst_alpha:
			case rsx::blend_factor::one_minus_dst_alpha:
			case rsx::blend_factor::src_alpha_saturate:
				return true;
			default:
				return false;
			}
		};

		const auto shader_writes_alpha = [&]()
		{
			for (u32 i = 0, mask = blend_enable_mask; !!mask; mask >>= 1, i++)
			{
				if (REGS(ctx)->color_mask_a(i))
				{
					return true;
				}
			}
			return false;
		};

		bool need_programmable_blending = false;
		const auto surface_format = REGS(ctx)->surface_color();

		switch (surface_format)
		{
		case surface_color_format::x1r5g5b5_z1r5g5b5:
		case surface_color_format::x1r5g5b5_o1r5g5b5:
		case surface_color_format::x8r8g8b8_z8r8g8b8:
		case surface_color_format::x8r8g8b8_o8r8g8b8:
		case surface_color_format::x8b8g8r8_z8b8g8r8:
		case surface_color_format::x8b8g8r8_o8b8g8r8:
			// Force PB if alpha is read in the RGB factors or A is written without passthrough.
			if (factor_references_alpha(REGS(ctx)->blend_func_sfactor_rgb()) ||
				factor_references_alpha(REGS(ctx)->blend_func_dfactor_rgb()))
			{
				need_programmable_blending = true;
			}
			else
			{
				need_programmable_blending = shader_writes_alpha() && (
					REGS(ctx)->blend_equation_a() == rsx::blend_equation::reverse_subtract ||
					REGS(ctx)->blend_equation_a() == rsx::blend_equation::min ||
					REGS(ctx)->blend_equation_a() == rsx::blend_equation::max ||
					REGS(ctx)->blend_func_sfactor_a() != rsx::blend_factor::one ||
					REGS(ctx)->blend_func_dfactor_a() != rsx::blend_factor::zero);
			}
			break;
		case surface_color_format::b8:
		case surface_color_format::g8b8:
			// These 2 don't accept custom factors anyway
			[[ fallthrough ]];
		default:
			need_programmable_blending = need_programmable_blending ||
				is_signed_equation(REGS(ctx)->blend_equation_rgb()) ||
				is_signed_equation(REGS(ctx)->blend_equation_a());
			break;
		}

		if (need_programmable_blending && is_blend_config_dirty)
		{
			RSX(ctx)->m_graphics_state.set(rsx::fragment_state_dirty);
		}

		if (need_programmable_blending == programmable_blend_active)
		{
			return false;
		}

		if (!need_programmable_blending)
		{
			fragment_ctrl &= ~RSX_SHADER_CONTROL_PROGRAMMABLE_BLENDING;
			return true;
		}

		fragment_ctrl |= RSX_SHADER_CONTROL_PROGRAMMABLE_BLENDING;
		return true;
	}

	std::pair<u32, u32> interleaved_range_info::calculate_required_range(u32 first, u32 count)
	{
		if (vertex_range.second)
		{
			// Cached result
			return vertex_range;
		}

		if (single_vertex)
		{
			return { 0, 1 };
		}

		const u32 max_index = (first + count) - 1;
		u32 _max_index = 0;
		u32 _min_index = first;

		auto& regs = rsx::back_regs(); // vanillad1: X548.3 S1 G2: the back half's register file
		u32 frequencies[rsx::limits::vertex_count];
		u32 freq_count = regs.current_draw_clause.command == rsx::draw_command::indexed ? 0 : u32{umax};
		u32 max_result_by_division = 0; // Guaranteed maximum

		for (const auto &attrib : locations)
		{
			if (attrib.frequency <= 1) [[likely]]
			{
				freq_count = umax;
				_max_index = max_index;
			}
			else
			{
				if (attrib.modulo)
				{
					if (max_index >= attrib.frequency)
					{
						// Actually uses the modulo operator
						_min_index = 0;
						_max_index = std::max<u32>(_max_index, attrib.frequency - 1);

						if (max_result_by_division < _max_index)
						{
							if (freq_count != umax)
							{
								if (std::find(frequencies, frequencies + freq_count, attrib.frequency) == frequencies + freq_count)
								{
									frequencies[freq_count++] = attrib.frequency;
								}
							}
						}
					}
					else
					{
						// Same as having no modulo
						_max_index = max_index;
						freq_count = umax;
					}
				}
				else
				{
					// Division operator
					_min_index = std::min(_min_index, first / attrib.frequency);
					_max_index = std::max<u32>(_max_index, utils::aligned_div(max_index, attrib.frequency));

					if (freq_count > 0 && freq_count != umax)
					{
						const u32 max = utils::aligned_div(max_index, attrib.frequency);
						max_result_by_division = std::max<u32>(max_result_by_division, max);

						// Discard lower frequencies because it has been proven that there are indices higher than them
						const usz discard_cnt = frequencies + freq_count - std::remove_if(frequencies, frequencies + freq_count, [&max_result_by_division](u32 freq)
						{
							return freq <= max_result_by_division;
						});

						freq_count -= static_cast<u32>(discard_cnt);
					}
				}
			}
		}

		while (freq_count > 0 && freq_count != umax)
		{
			const rsx::index_array_type index_type = regs.current_draw_clause.is_immediate_draw ?
				rsx::index_array_type::u32 :
				regs.index_type();

			const u32 index_size = index_type == rsx::index_array_type::u32 ? 4 : 2;

			const auto render = rsx::get_current_renderer();

			// If we can access a bit a more memory than required - do it
			// The alternative would be re-iterating again over all of them
			if (get_location(real_offset_address) == CELL_GCM_LOCATION_LOCAL)
			{
				if (utils::add_saturate<u32>(real_offset_address - rsx::constants::local_mem_base, (_max_index + 1) * attribute_stride) <= render->local_mem_size)
				{
					break;
				}
			}
			else if (real_offset_address % 0x100000 + (_max_index + 1) * attribute_stride <= 0x100000)//(vm::check_addr(real_offset_address, vm::page_readable, (_max_index + 1) * attribute_stride))
			{
				break;
			}

			_max_index = 0;

			const auto re_evaluate = [&] <typename T> (const std::byte* ptr, T)
			{
				const u64 restart = regs.restart_index_enabled() ? regs.restart_index() : u64{umax};

				for (u32 _index = first; _index < first + count; _index++)
				{
					const auto value = read_from_ptr_unsafe<be_t<T>>(ptr, _index * sizeof(T));

					if (value == restart)
					{
						continue;
					}

					for (u32 freq_it = 0; freq_it < freq_count; freq_it++)
					{
						const auto res = value % frequencies[freq_it];

						if (res > _max_index)
						{
							_max_index = res;
						}
					}
				}
			};

			const auto element_push_buffer = render->draw_processor()->element_push_buffer();
			if (index_size == 4)
			{
				if (!element_push_buffer.empty()) [[unlikely]]
				{
					// Indices provided via immediate mode
					re_evaluate(reinterpret_cast<const std::byte*>(element_push_buffer.data()), u32{});
				}
				else
				{
					const u32 address = (0 - index_size) & get_address(regs.index_array_address(), regs.index_array_location());
					re_evaluate(vm::get_super_ptr<std::byte>(address), u32{});
				}
			}
			else
			{
				if (!element_push_buffer.empty()) [[unlikely]]
				{
					// Indices provided via immediate mode
					re_evaluate(reinterpret_cast<const std::byte*>(element_push_buffer.data()), u16{});
				}
				else
				{
					const u32 address = (0 - index_size) & get_address(regs.index_array_address(), regs.index_array_location());
					re_evaluate(vm::get_super_ptr<std::byte>(address), u16{});
				}
			}

			break;
		}

		ensure(_max_index >= _min_index);
		vertex_range = { _min_index, (_max_index - _min_index) + 1 };
		return vertex_range;
	}

	u32 get_vertex_type_size_on_host(vertex_base_type type, u32 size)
	{
		switch (type)
		{
		case vertex_base_type::s1:
		case vertex_base_type::s32k:
			switch (size)
			{
			case 1:
			case 2:
			case 4:
				return sizeof(u16) * size;
			case 3:
				return sizeof(u16) * 4;
			default:
				break;
			}
			fmt::throw_exception("Wrong vector size");
		case vertex_base_type::f: return sizeof(f32) * size;
		case vertex_base_type::sf:
			switch (size)
			{
			case 1:
			case 2:
			case 4:
				return sizeof(f16) * size;
			case 3:
				return sizeof(f16) * 4;
			default:
				break;
			}
			fmt::throw_exception("Wrong vector size");
		case vertex_base_type::ub:
			switch (size)
			{
			case 1:
			case 2:
			case 4:
				return sizeof(u8) * size;
			case 3:
				return sizeof(u8) * 4;
			default:
				break;
			}
			fmt::throw_exception("Wrong vector size");
		case vertex_base_type::cmp: return 4;
		case vertex_base_type::ub256: ensure(size == 4); return sizeof(u8) * 4;
		default:
			break;
		}
		fmt::throw_exception("Bad vertex data type (%d)!", static_cast<u8>(type));
	}

	void tiled_region::write(const void *src, u32 width, u32 height, u32 pitch)
	{
		if (!tile)
		{
			memcpy(ptr, src, height * pitch);
			return;
		}

		const u32 offset_x = base % tile->pitch;
		const u32 offset_y = base / tile->pitch;

		switch (tile->comp)
		{
		case CELL_GCM_COMPMODE_C32_2X1:
		case CELL_GCM_COMPMODE_DISABLED:
			for (u32 y = 0; y < height; ++y)
			{
				memcpy(ptr + (offset_y + y) * tile->pitch + offset_x, static_cast<const u8*>(src) + pitch * y, pitch);
			}
			break;
			/*
		case CELL_GCM_COMPMODE_C32_2X1:
			for (u32 y = 0; y < height; ++y)
			{
				const u32* src_line = reinterpret_cast<const u32*>(static_cast<const u8*>(src) + pitch * y);
				u32* dst_line = reinterpret_cast<u32*>(ptr + (offset_y + y) * tile->pitch + offset_x);

				for (u32 x = 0; x < width; ++x)
				{
					u32 value = src_line[x];

					dst_line[x * 2 + 0] = value;
					dst_line[x * 2 + 1] = value;
				}
			}
			break;
			*/
		case CELL_GCM_COMPMODE_C32_2X2:
			for (u32 y = 0; y < height; ++y)
			{
				const u32* src_line = reinterpret_cast<const u32*>(static_cast<const u8*>(src) + pitch * y);
				u32* line_0 = reinterpret_cast<u32*>(ptr + (offset_y + y * 2 + 0) * tile->pitch + offset_x);
				u32* line_1 = reinterpret_cast<u32*>(ptr + (offset_y + y * 2 + 1) * tile->pitch + offset_x);

				for (u32 x = 0; x < width; ++x)
				{
					u32 value = src_line[x];

					line_0[x * 2 + 0] = value;
					line_0[x * 2 + 1] = value;
					line_1[x * 2 + 0] = value;
					line_1[x * 2 + 1] = value;
				}
			}
			break;
		default:
			fmt::throw_exception("Bad tile compression type (%d)!", tile->comp);
		}
	}

	void tiled_region::read(void *dst, u32 width, u32 height, u32 pitch)
	{
		if (!tile)
		{
			memcpy(dst, ptr, height * pitch);
			return;
		}

		u32 offset_x = base % tile->pitch;
		u32 offset_y = base / tile->pitch;

		switch (tile->comp)
		{
		case CELL_GCM_COMPMODE_C32_2X1:
		case CELL_GCM_COMPMODE_DISABLED:
			for (u32 y = 0; y < height; ++y)
			{
				memcpy(static_cast<u8*>(dst) + pitch * y, ptr + (offset_y + y) * tile->pitch + offset_x, pitch);
			}
			break;
			/*
		case CELL_GCM_COMPMODE_C32_2X1:
			for (u32 y = 0; y < height; ++y)
			{
				const u32* src_line = reinterpret_cast<const u32*>(ptr + (offset_y + y) * tile->pitch + offset_x);
				u32* dst_line = reinterpret_cast<u32*>(static_cast<u8*>(dst) + pitch * y);

				for (u32 x = 0; x < width; ++x)
				{
					dst_line[x] = src_line[x * 2 + 0];
				}
			}
			break;
			*/
		case CELL_GCM_COMPMODE_C32_2X2:
			for (u32 y = 0; y < height; ++y)
			{
				const u32* src_line = reinterpret_cast<const u32*>(ptr + (offset_y + y * 2 + 0) * tile->pitch + offset_x);
				u32* dst_line = reinterpret_cast<u32*>(static_cast<u8*>(dst) + pitch * y);

				for (u32 x = 0; x < width; ++x)
				{
					dst_line[x] = src_line[x * 2 + 0];
				}
			}
			break;
		default:
			fmt::throw_exception("Bad tile compression type (%d)!", tile->comp);
		}
	}

	thread::~thread()
	{
		g_access_violation_handler = nullptr;
	}

	void thread::save(utils::serial& ar)
	{
		[[maybe_unused]] const s32 version = GET_OR_USE_SERIALIZATION_VERSION(ar.is_writing(), rsx);

		ar(rsx::method_registers);

		for (auto& v : m_draw_processor.m_vertex_push_buffers)
		{
			ar(v.attr, v.size, v.type, v.vertex_count, v.dword_count, v.data);
		}

		ar(m_draw_processor.m_element_push_buffer, fifo_ret_addr, saved_fifo_ret, zcull_surface_active, m_surface_info, m_depth_surface_info, m_framebuffer_layout);
		ar(dma_address, iomap_table, restore_point, tiles, zculls, display_buffers, display_buffers_count, current_display_buffer);
		ar(enable_second_vhandler, requested_vsync);
		ar(device_addr, label_addr, main_mem_size, local_mem_size, rsx_event_port, driver_info);
		ar(in_begin_end);
		ar(display_buffers, display_buffers_count, current_display_buffer);
		ar(unsent_gcm_events, rsx::method_registers.current_draw_clause);

		if (ar.is_writing() || version >= 2)
		{
			ar(vblank_count);

			b8 flip_pending{};

			if (ar.is_writing())
			{
				flip_pending = !!(async_flip_requested & flip_request::emu_requested);
			}

			ar(flip_pending);

			if (flip_pending)
			{
				ar(vblank_at_flip);
				ar(async_flip_buffer);

				if (!ar.is_writing())
				{
					async_flip_requested |= flip_request::emu_requested;
					flip_notification_count = 1;
				}
			}
		}

		if (ar.is_writing())
		{
			if (fifo_ctrl && state & cpu_flag::again)
			{
				ar(fifo_ctrl->get_remaining_args_count() + 1);
				ar(fifo_ctrl->last_cmd());
			}
			else
			{
				ar(u32{0});
			}
		}
		else if (u32 count{ar})
		{
			restore_fifo_count = count;
			ar(restore_fifo_cmd);
		}
	}

	thread::thread(utils::serial* _ar)
		: cpu_thread(0x5555'5555)
	{
		g_access_violation_handler = [this](u32 address, bool is_writing)
		{
			if (rsx::nv308a::vd1_in_copy) [[unlikely]] // vanillad1: X548.3 NV308A 10s: a fault inside the inline image copy
			{
				const u64 t0 = utils::get_tsc();
				const bool r = on_access_violation(address, is_writing);
				rsx::nv308a::vd1_fault(utils::get_tsc() - t0);
				return r;
			}
			return on_access_violation(address, is_writing);
		};

		m_textures_dirty.fill(true);
		m_vertex_textures_dirty.fill(true);

		m_graphics_state |= pipeline_state::all_dirty;

		g_user_asked_for_frame_capture = false;

		// TODO: Proper context management in the driver
		s_ctx.rsxthr = this;
		m_ctx = &s_ctx;
		vd1_halves::g_back_ctx = m_ctx; // vanillad1: X548.3 S1: the back half's context (inline = the thread's; S2: B's own)
		vd1_halves::g_a_ctx = m_ctx;    // vanillad1: X548.3 S2.1: the command side's (mode 1 -> 0 comes back to it)
		vd1_halves::g_b_ctx.rsxthr = this; // vanillad1: X548.3 S2.1: B's own context (its register_state is B's file)

		m_draw_processor.init(m_ctx);

		if (g_cfg.misc.use_native_interface && (g_cfg.video.renderer == video_renderer::opengl || g_cfg.video.renderer == video_renderer::vulkan))
		{
			m_overlay_manager = g_fxo->init<rsx::overlays::display_manager>(0);

			if (g_cfg.misc.play_music_during_boot)
			{
				if (const std::string audio_path = rpcs3::utils::get_game_content_path(game_content_type::content_sound); !audio_path.empty())
				{
					m_overlay_manager->start_audio(audio_path);
				}
			}
		}

		if (!_ar)
		{
			add_remove_flags({}, cpu_flag::stop); // TODO: Remove workaround
			return;
		}

		add_remove_flags(cpu_flag::suspend, cpu_flag::stop);

		serialized = true;
		save(*_ar);

		if (dma_address)
		{
			ctrl = vm::_ptr<RsxDmaControl>(dma_address);
			rsx_thread_running = true;
		}

		if (g_cfg.savestate.start_paused)
		{
			// Allow to render a whole frame within this emulation session so there won't be missing graphics
			m_pause_after_x_flips = 2;
		}
	}

	avconf::avconf(utils::serial& ar)
	{
		save(ar);
	}

	void avconf::save(utils::serial& ar)
	{
		[[maybe_unused]] const s32 version = GET_OR_USE_SERIALIZATION_VERSION(ar.is_writing(), rsx);

		if (!ar.is_writing() && version < 3)
		{
			// Be compatible with previous bitwise serialization
			ar(std::span<u8>(reinterpret_cast<u8*>(this), ::offset32(&avconf::scan_mode)));
			ar.pos += utils::align<usz>(::offset32(&avconf::scan_mode), alignof(avconf)) - ::offset32(&avconf::scan_mode);
			return;
		}

		ar(stereo_enabled, format, aspect, resolution_id, scanline_pitch, gamma, resolution_x, resolution_y, state, scan_mode);
	}

	void thread::capture_frame(const std::string& name) const
	{
		frame_trace_data::draw_state draw_state{};

		draw_state.programs = get_programs();
		draw_state.name = name;
		frame_debug.draw_calls.emplace_back(std::move(draw_state));
	}

	void thread::begin()
	{
		// vanillad1: X548.3 S1 (S1's event, mode 0: on_event returns at once in modes 1 and 2). T2 cut: mode 2's B draw flag is
		// set by the executor from the begin event (vd1_s2::execute), no longer here
		if (vd1_ticket::g_on) [[unlikely]] vd1_ticket::on_event(rsx::method_registers, vd1_ticket::event::begin);

		auto& regs = rsx::back_regs(); // vanillad1: X548.3 S1 G2: the back half's register file
		if (cond_render_ctrl.hw_cond_active)
		{
			if (!cond_render_ctrl.eval_pending())
			{
				// End conditional rendering if still active
				end_conditional_rendering();
			}

			// If hw cond render is enabled and evalutation is still pending, do nothing
		}
		else if (cond_render_ctrl.eval_pending())
		{
			// Evaluate conditional rendering test or enable hw cond render until results are available
			if (backend_config.supports_hw_conditional_render)
			{
				// In this mode, it is possible to skip the cond render while the backend is still processing data.
				// The backend guarantees that any draw calls emitted during this time will NOT generate any ROP writes
				ensure(!cond_render_ctrl.hw_cond_active);

				// Pending evaluation, use hardware test
				begin_conditional_rendering(cond_render_ctrl.eval_sources);
			}
			else
			{
				// NOTE: eval_sources list is reversed with newest query first
				zcull_ctrl->read_barrier(this, cond_render_ctrl.eval_address, cond_render_ctrl.eval_sources.front());
				ensure(!cond_render_ctrl.eval_pending());
			}
		}

		if (!backend_config.supports_normalized_barycentrics)
		{
			// Check for mode change between rasterized polys vs lines and points
			// Luckily this almost never happens in real games
			const auto current_mode = regs.current_draw_clause.classify_mode();
			if (current_mode != m_current_draw_mode)
			{
				m_graphics_state |= (rsx::vertex_program_state_dirty | rsx::fragment_program_state_dirty);
				m_current_draw_mode = current_mode;
			}
		}

		// vanillad1: X548.3 T2: modes 3-4: in_begin_end is A's (A's handlers set it on A's thread); B's flag is set by the
		// executor from the event (vd1_s2::execute)
		if (!vd1_halves::threaded()) [[likely]] in_begin_end = true;
	}

	void thread::end()
	{
		// vanillad1: X548.3 S1 (S1's event, mode 0: on_event returns at once in modes 1 and 2). T2 cut: mode 2's B draw flag is
		// cleared by the executor from the end / abort_draw event (vd1_s2::execute), no longer here
		if (vd1_ticket::g_on) [[unlikely]] vd1_ticket::on_event(rsx::method_registers, vd1_ticket::event::end);

		auto& regs = rsx::back_regs(); // vanillad1: X548.3 S1 G2: the back half's register file
		if (capture_current_frame)
		{
			capture::capture_draw_memory(this);
		}

		// vanillad1: X515.10 p30: VANILLAD1_DRAW_SYNC=<lo>-<hi> (hex guest addresses, hi exclusive; read once, logged once; unset = as
		// before): after each draw, one byte of every page of each enabled fragment texture that starts in the range is read from guest
		// memory (the pages inside the range only), as a frame capture does (rsx_capture.cpp capture_draw_memory): a Write Color Buffers
		// surface there is written back to guest memory at once. A probe (it costs readbacks), not a fix.
		static const std::pair<u32, u32> s_vd1_draw_sync = []() -> std::pair<u32, u32>
		{
			const char* env = std::getenv("VANILLAD1_DRAW_SYNC");
			if (!env || !*env)
			{
				return { 0u, 0u };
			}

			char* rest = nullptr;
			const u32 lo = static_cast<u32>(std::strtoul(env, &rest, 16));
			const u32 hi = (rest && *rest == '-') ? static_cast<u32>(std::strtoul(rest + 1, nullptr, 16)) : 0u;
			if (hi <= lo)
			{
				rsx_log.error("vanillad1: VANILLAD1_DRAW_SYNC=%s not understood; off", env);
				return { 0u, 0u };
			}

			rsx_log.notice("vanillad1: draw sync: sampled textures in 0x%x-0x%x are read from guest memory after each draw (VANILLAD1_DRAW_SYNC)", lo, hi);
			return { lo, hi };
		}();

		if (s_vd1_draw_sync.second && !capture_current_frame) [[unlikely]]
		{
			static volatile u32 s_vd1_draw_sync_sink = 0;
			u32 acc = 0;

			for (const auto& tex : regs.fragment_textures)
			{
				if (!tex.enabled())
				{
					continue;
				}

				const u32 addr = rsx::get_address(tex.offset(), tex.location());
				if (addr < s_vd1_draw_sync.first || addr >= s_vd1_draw_sync.second)
				{
					continue;
				}

				const u64 length = u64{tex.pitch()} * tex.height();
				const u64 last = std::min<u64>(u64{addr} + length, u64{s_vd1_draw_sync.second});
				for (u64 page = addr; page < last; page += 4096)
				{
					acc += *static_cast<const volatile u8*>(vm::base(static_cast<u32>(page)));
				}
			}

			s_vd1_draw_sync_sink = acc;
		}

		if (!vd1_halves::threaded()) [[likely]] in_begin_end = false; // vanillad1: X548.3 T2: modes 3-4: A's member (as begin)
		m_frame_stats.draw_calls++;

		regs.current_draw_clause.post_execute_cleanup(rsx::back_ctx()); // vanillad1: X548.3 S1

		m_graphics_state |= rsx::pipeline_state::framebuffer_reads_dirty;
		m_eng_interrupt_mask |= rsx::backend_interrupt;
		ROP_sync_timestamp = rsx::get_shared_tag();

		m_draw_processor.clear_push_buffers();

		zcull_ctrl->on_draw();

		if (capture_current_frame)
		{
			const u32 element_count = regs.current_draw_clause.get_elements_count();
			capture_frame(fmt::format("Draw %s %d", regs.current_draw_clause.primitive, element_count));
		}
	}

	void thread::execute_nop_draw()
	{
		auto& regs = rsx::back_regs(); // vanillad1: X548.3 S1 G2: the back half's register file
		regs.current_draw_clause.begin();
		do
		{
			regs.current_draw_clause.execute_pipeline_dependencies(rsx::back_ctx()); // vanillad1: X548.3 S1
		}
		while (regs.current_draw_clause.next());
	}

	// vanillad1: X548.3 S2.1 (vd1_halves.h): mode 1's safety net. back_regs() / back_ctx() reached while the command side holds
	// marks no ticket carried = a sync point missed: counted with its site (TICKET 10s; the first 32 also logged one by one) and,
	// on the RSX thread, repaired by a ticket of kind "missed" (B's copy then reads what a sync point here would have given it).
	// On another thread it is only counted (the marks are the RSX thread's).
	// vanillad1: X548.3 s2b: reached only with the net's bool set (mode 1, or SP66 on). In mode 0 the reads are named, not
	// repaired: an upper bound (B's own in-draw barrier replays mark the global in mode 0, so a read after one inside the same
	// draw counts too; q1: ~0 in play); mode 1's count is the exact one.
	void vd1_halves::missed_sync(const std::source_location& where, bool via_ctx)
	{
		const auto thr = get_current_renderer();
		if (!thr || !thr->is_current_thread())
		{
			vd1_ticket::g_missed_foreign.fetch_add(1, std::memory_order_relaxed);
			return;
		}

		auto& c = vd1_ticket::g_ctr;
		const u32 reg = vd1_ticket::first_marked_word();
		c.missed++;
		vd1_ticket::g_missed_total++;

		// The file's name without its folders
		const char* file = where.file_name();
		for (const char* p = file; *p; ++p)
		{
			if (*p == '/' || *p == 0x5c) // a slash or a backslash
			{
				file = p + 1;
			}
		}

		if (c.missed_n < 4)
		{
			c.missed_file[c.missed_n] = file;
			c.missed_line[c.missed_n] = static_cast<u32>(where.line());
			c.missed_reg[c.missed_n] = reg;
			c.missed_n++;
		}

		if (vd1_ticket::g_missed_total <= 32)
		{
			rsx_log.warning("vanillad1: X548.3 S2: missed sync (mode %u%s): %s read with marks pending at %s:%u (%s); first marked register 0x%x%s",
				vd1_halves::g_mode, vd1_halves::g_mode ? ", repaired" : ", SP66's net: named, not repaired", via_ctx ? "back_ctx()" : "back_regs()",
				file, static_cast<u32>(where.line()), where.function_name(), reg, vd1_ticket::g_marks.full ? " (a full copy pending)" : "");
		}

		// vanillad1: X548.3 s2b: mode 0 (the net on by SP66): B is the global, nothing to carry; the flag only, so a run of reads
		// counts once
		// vanillad1: X548.3 T1: mode 2: repaired as in mode 1 (the ticket also carries A's carry when due)
		vd1_s2::sync_net(vd1_ticket::event::missed, false);
	}

	// vanillad1: X548.3 T1 (vd1_halves.h): mode 2's second net. A back-half read on the RSX thread outside B (the executor and
	// B's own work, g_in_b) = command-side code still calling the back half itself: counted with its site (TICKET 10s; the
	// first 32 since boot also one by one). Nothing to repair on one thread (B's file is current at every ticket); the count
	// is what T2 must bring to 0. On other threads: counted only.
	void vd1_halves::outside_b(const std::source_location& where, bool via_ctx)
	{
		const auto thr = get_current_renderer();
		if (!thr || !thr->is_current_thread())
		{
			vd1_ticket::g_outside_foreign.fetch_add(1, std::memory_order_relaxed);
			return;
		}

		auto& c = vd1_ticket::g_ctr;
		c.outside++;
		vd1_ticket::g_outside_total++;

		const char* file = where.file_name();
		for (const char* p = file; *p; ++p)
		{
			if (*p == '/' || *p == 0x5c) // a slash or a backslash
			{
				file = p + 1;
			}
		}

		if (c.outside_n < 4)
		{
			c.outside_file[c.outside_n] = file;
			c.outside_line[c.outside_n] = static_cast<u32>(where.line());
			c.outside_n++;
		}

		if (vd1_ticket::g_outside_total <= 32)
		{
			rsx_log.warning("vanillad1: X548.3 T1: back-half read outside the executor (mode 2): %s at %s:%u (%s)",
				via_ctx ? "back_ctx()" : "back_regs()", file, static_cast<u32>(where.line()), where.function_name());
		}
	}

	// vanillad1: X548.3 T1: the executor's cases for B's own kinds (vd1_split.h execute, flag_b; dispatch() has A's): what stock
	// ran inline at the same point
	void vd1_s2::exec_b(context* ctx, vd1_ticket::event kind)
	{
		thread* const thr = ctx->rsxthr;
		switch (kind)
		{
		case vd1_ticket::event::abort_draw:
			// recover_fifo's open clause (the ticket carried it): the nop draw on B's copy, then the shell's end
			thr->execute_nop_draw();
			thr->rsx::thread::end();
			break;
		default:
			rsx_log.error("vanillad1: X548.3 T1: an event of B's own of kind %s has no case in exec_b: not run",
				vd1_ticket::event_names[std::min<u32>(static_cast<u32>(kind), static_cast<u32>(vd1_ticket::event::count) - 1)]);
			break;
		}
	}

	// ---- vanillad1: X548.3 T2 (SP80=3 / 4, the two threads; s2t_brief.md "T2, the threads"; re/notes/X548.3/t2tb_builder.md) ----

	bool thread::vd1_b_in_draw() const
	{
		return vd1_halves::threaded() ? vd1_s2::g_b.in_draw : in_begin_end;
	}

	// B's local work (on_task's block, B's parts): the local tasks (flush requests, async flips, the invalidation queue, the
	// pipe flush; not the FIFO reset), the zcull unit, the host DMA control
	void thread::vd1_b_local(FIFO::state st)
	{
		rsx::vd1_wait::local_scope vd1_local;
		{ rsx::scoped_stat_timer vd1_timer(m_profiler.enabled, m_frame_stats.vd1_local); do_local_task(st); }
		zcull_ctrl->update(this);
		if (m_host_dma_ctrl)
		{
			m_host_dma_ctrl->update();
		}
	}

	// B's pause ack in modes 3-4 (vd1_athread.h: "load a_quiet() FIRST, then drain the stream to empty, then set the ack;
	// re-check a_quiet() before every ack"): A is parked (for this pause or for a switch) and posts nothing; B has run the stream.
	// Then stock's wait_pause, but a second ack (the lock taken again at once) only if A is still quiet and the stream still run;
	// else B returns to its loop and acks on a later turn. False: not now (A not yet quiet, or the stream not run).
	// vanillad1: X548.3 T2 review finding 3: inside an event (g_exec_depth > 0: cpu_wait called mid-event, e.g. a transfer's
	// reservation stripe an iomap holds while it waits for this ack) B cannot drain the stream, so it acks with A quiet whatever
	// the ring holds: the entries behind the running event have not run, stock's own state when its RSX thread acks mid-handler
	// (the later commands not yet read). At B's loop top (depth 0) the ring must still be empty.
	bool thread::vd1_b_try_pause()
	{
		const bool vd1_mid_event = vd1_s2::g_exec_depth != 0;
		if (!vd1_at::a_quiet() || (!vd1_mid_event && !vd1_s2::b_caught_up()))
		{
			return false;
		}

		rsx::vd1_wait::scope vd1_ws(rsx::vd1_wait::k_lock, rsx::vd1_wait::ls_pause, rsx::vd1_wait::m_spin); // vanillad1: X548.1 instruments
		for (;;)
		{
			if (g_cfg.video.multithreaded_rsx)
			{
				g_fxo->get<rsx::dma_manager>().sync();
			}

			external_interrupt_ack.store(true);

			while (external_interrupt_lock && (cpu_flag::ret - state))
			{
				utils::pause();
			}

			external_interrupt_ack.store(false);

			if (!(external_interrupt_lock && (cpu_flag::ret - state)) || !vd1_at::a_quiet() || (!vd1_mid_event && !vd1_s2::b_caught_up()))
			{
				return true;
			}
		}
	}

	// B's loop in modes 3-4 (the RSX thread, after loop_point switched; returns when the mode leaves 3-4 or the thread stops).
	// Each turn: the pause (acked only with A parked and the stream run), a switch out (once A parked and the stream run), up to
	// eight entries taken and run, then (caught up) A's fault and A's stop answered, and the local work every 64th turn or when
	// the interrupt mask asks (a game thread's flush request, a flip, the invalidation queue), or B waits for A (spin, yield).
	void thread::vd1_b_run()
	{
		auto& t = vd1_s2::g_thr;
		auto& sc = vd1_stream::g_ctr;
		vd1_halves::tl_role = vd1_halves::role_b;
		u32 idle_n = 0;
		bool switch_asked = false;

		// vanillad1: X548.3 T2 review finding 4: B never leaves its loop with A running. When the thread stops (the emulator's
		// stop, or cpu_flag::ret from sys_rsx_context_free, which is_stopped() and so A's give-up do not include) or the context
		// is gone after a pause: A is told to exit and joined (vd1_b_shutdown: A may sit quiet in a_pause under the freeing
		// thread's pause, which only ends after this thread leaves, so A cannot be asked to park and waited for), whatever A
		// still posted is thrown away (stock reads no further command once ret is seen), then the split goes to mode 0, so
		// on_task's loop (and a later on_task after a new context) runs inline with no second FIFO reader.
		const auto vd1_leave = [&]()
		{
			vd1_b_shutdown();
			vd1_s2::b_take_some(1u << 16); // discard is still set: posts A made after vd1_b_shutdown's last take
			vd1_s2::g_switch_want = vd1_s2::no_switch;
			vd1_s2::switch_mode(0, ctrl ? +ctrl->get : 0u);
		};

		while (vd1_halves::threaded())
		{
			if (test_stopped())
			{
				vd1_leave();
				return;
			}

			if (external_interrupt_lock) [[unlikely]]
			{
				if (vd1_b_try_pause())
				{
					if (!rsx_thread_running)
					{
						vd1_leave();
						return; // on_task returns as stock does after this pause
					}
					continue;
				}
			}

			if (switch_asked && vd1_s2::g_switch_want == vd1_s2::no_switch) [[unlikely]]
			{
				// SP80 went back to this mode before A parked (on_flip cleared the wish): A runs on (start again: A's cmd_run)
				vd1_at::start(this);
				switch_asked = false;
			}

			if (vd1_s2::g_switch_want != vd1_s2::no_switch) [[unlikely]]
			{
				// vd1_athread.h: ask A to park; keep taking until A is parked, take once more, then switch
				if (!switch_asked)
				{
					vd1_at::ask_park();
					switch_asked = true;
				}

				if (vd1_at::a_parked() && vd1_s2::b_caught_up() && !t.fault_req.load(std::memory_order_acquire))
				{
					const u32 want = vd1_s2::g_switch_want;
					vd1_s2::g_switch_want = vd1_s2::no_switch;
					switch_asked = false;
					vd1_s2::switch_mode(want, ctrl ? +ctrl->get : 0u);
					if (!vd1_halves::threaded())
					{
						return; // modes 0-2: on_task's loop runs the FIFO on this thread again
					}
					continue; // 3 <-> 4 went through 0: A runs again
				}
			}

			const u32 n = vd1_s2::b_take_some(8);

			if (!n)
			{
				// Caught up: A's fault (A is stopped in it, so this is A's place)
				if (t.fault_req.load(std::memory_order_acquire)) [[unlikely]]
				{
					sc.b_faults++;
					const bool handled = on_access_violation(t.fault_addr, t.fault_write);
					t.fault_res.store(handled ? 1u : 0u, std::memory_order_relaxed);
					t.fault_req.store(0, std::memory_order_release);
				}
			}

			// vanillad1: X548.3 T2 review finding 11: the FIFO-reset bit is A's (do_local_task leaves it set in 3-4 until A's loop
			// top takes it): not a reason for B's local work on every turn
			// vanillad1: X548.3 T2 (e) (STREAM "B waiting for A"): with the ring empty, B's wait (the local tasks below and the idle
			// step) is booked by what A is doing (vd1_athread.h a_doing_t: A's own word, read once a turn)
			const u32 vd1_doing = n ? 0u : std::min<u32>(vd1_at::g_a_doing.load(std::memory_order_relaxed), 7u);

			if ((++m_vd1_b_cycles & 63) == 0 || (static_cast<u32>(m_eng_interrupt_mask.load()) & ~static_cast<u32>(rsx::dma_control_interrupt)))
			{
				const u64 tl = utils::get_tsc();
				vd1_b_local(n ? FIFO::state::running : FIFO::state::empty);
				sc.b_locals++;
				const u64 dl = utils::get_tsc() - tl;
				sc.tsc_b_local += dl;
				if (!n)
				{
					sc.tsc_b_local_idle += dl;
					sc.tsc_b_wait_by[vd1_doing] += dl;
				}
			}

			if (n)
			{
				idle_n = 0;
				continue;
			}

			// Waiting for A: spin, then yield (B's core is its own; A's posts are microseconds apart in play)
			const u64 ti = utils::get_tsc();
			sc.b_idle++;
			if (idle_n++ < 256)
			{
				utils::pause();
			}
			else
			{
				std::this_thread::yield();
			}
			const u64 di = utils::get_tsc() - ti;
			sc.tsc_b_idle += di;
			sc.tsc_b_wait_by[vd1_doing] += di;
		}
	}

	// The RSX thread stops (on_exit): A is told to exit (A's waits give up; a full ring's wait drops A's posts from then on);
	// meanwhile B throws away what A still posts and answers A's fault (A never gives that up), until A's loop has ended; then
	// A's thread is joined (vd1_at::shutdown)
	void thread::vd1_b_shutdown()
	{
		auto& t = vd1_s2::g_thr;
		if (!t.a_started)
		{
			return;
		}

		t.discard.store(true, std::memory_order_release);
		vd1_at::ask_exit(); // vanillad1: X548.3 T2 review finding 1: the one word (command half)
		for (u32 st = vd1_at::a_state(); st != vd1_at::st_exited && st != vd1_at::st_none; st = vd1_at::a_state())
		{
			vd1_s2::b_take_some(1u << 16);
			if (t.fault_req.load(std::memory_order_acquire))
			{
				const bool handled = on_access_violation(t.fault_addr, t.fault_write);
				t.fault_res.store(handled ? 1u : 0u, std::memory_order_relaxed);
				t.fault_req.store(0, std::memory_order_release);
			}
			std::this_thread::yield();
		}

		vd1_at::shutdown();
		t.a_started = false;
	}

	// vanillad1: X548.3 T2 review (the lead): the threaded modes refuse under "Accurate RSX reservation access" (vd1_split.h
	// threaded_gate). The lock rule's proof (t2_review.md) needs B's reservation-stripe waits (nv0039 / nv3089 / nv308a, the
	// texture flush) and iomap's own stripe lock gated off; with them on, finding 3's family of hangs is live.
	u32 vd1_s2::threaded_gate(u32 sp, u32 want)
	{
		u32& refused = vd1_s2::g_refused_sp; // the flip's thread only
		if (!g_cfg.core.rsx_accurate_res_access)
		{
			refused = 0;
			return want;
		}

		const u32 from = vd1_halves::g_mode;
		const u32 keep = vd1_halves::threaded() ? 0u : from;
		if (refused != sp)
		{
			refused = sp;
			rsx_log.warning("vanillad1: X548.3 split: SP80=%u refused: the two threads (modes 3-4) do not run with \"Accurate RSX reservation access\" on "
				"(the lock rule holds only with it off); %s mode %u", sp, keep == from ? "staying in" : "leaving to", keep);
		}

		return keep;
	}

	// B at A's fence (vd1_split.h execute, before exec_fence lets A go on; A waits there, so the global and in_begin_end are
	// still): SP66 on and no marks pending (post_raw sends them with the fence then) = B's file against the global; and B's
	// draw flag against A's
	void vd1_s2::b_check_at_fence(context* ctx)
	{
		auto& sc = vd1_stream::g_ctr;
		sc.flag_checks++;
		sc.flag_diffs += g_b.in_draw != ctx->rsxthr->in_begin_end;

		if (vd1_ticket::check_mode() && !vd1_halves::g_pending.load(std::memory_order_acquire)) [[unlikely]]
		{
			const u64 t0 = utils::get_tsc();
			sc.b_bar_compares++;
			vd1_ticket::g_ctr.compares++;
			if (const u64 d = vd1_ticket::compare(vd1_halves::g_b_regs, rsx::method_registers))
			{
				sc.b_bar_diffs += d;
				vd1_ticket::g_ctr.diff_events++;
				vd1_ticket::g_ctr.diff_words += d;
				resync_b();
			}
			sc.tsc_compare += utils::get_tsc() - t0;
		}
	}

	// ---- vanillad1: X548.3 T2 (mode 4): the late-read check's two sides (vd1_lateread.h) ----
	// vanillad1: X548.3 T2 late-read (s2t_brief.md "T2's next pieces" (a); t2lr_builder.md): slots with their ranges, whole
	// ranges within a budget, the counts by kind, B's own writes (to tell a difference B was behind for), the first three
	// unexplained differences, the self-test

	// What the budget does, for the lines
	static std::string vd1_lr_budget()
	{
		const u64 rate = vd1_lr::g_q.rate;
		return rate == umax ? std::string("on every entry (VD1_LRFULL=all)") : !rate ? std::string("off (VD1_LRFULL=0: windows only)") :
			fmt::format("within %llu MB a second (VD1_LRFULL)", rate >> 20);
	}

	// A slot's name: what, and the unit where there are several
	static std::string vd1_lr_slot(u8 id)
	{
		const u32 what = id >> 4;
		if (what >= vd1_lr::s_count)
		{
			return "?";
		}
		if (what == vd1_lr::s_vertex || what == vd1_lr::s_ftex || what == vd1_lr::s_vtex)
		{
			return fmt::format("%s %u", vd1_lr::slot_names[what], id & 15u);
		}
		return vd1_lr::slot_names[what];
	}

	// The switch into mode 4 (thr_enter, on the RSX thread, before A starts): the queue new, the knobs read, the counters zero
	void vd1_s2::lr_init()
	{
		vd1_lr::g_q.init();
		vd1_lr::reset_counters();
		rsx_log.notice("vanillad1: LATEREAD: mode 4 on: whole ranges %s; self-test %s; a difference B was behind for is B's own only when writes of "
			"events B ran in between lie over every differing part of the slot (16 parts by bytes read; ranges differ: its whole span, or an "
			"indexed draw's vertex array after its own index slot)", vd1_lr_budget(),
			vd1_lr::g_q.test_n ? fmt::format("on: every %u hashed events spoiled on purpose (VD1_LRTEST)", vd1_lr::g_q.test_n) : std::string("off"));

		// vanillad1: X548.3 T2 early-read (vd1_earlyread.h): its queue and counters new, its self-test read (A parked or not started)
		vd1_er::reset(vd1_er::test_knob());
		rsx_log.notice("vanillad1: EARLYREAD: mode 4 on: A's reads of guest memory (packet words, handler spans, the cache refill, the "
			"look-ahead, the RET look; pointers: the self-jump header, the acquire's word) compared by B at their stream position; self-test %s",
			vd1_er::g_a.test_n ? fmt::format("on: every %u records spoiled on purpose (VD1_ERTEST)", vd1_er::g_a.test_n) : std::string("off"));
	}

	// A, at the post (the stock moment of the back half): the event's guest reads hashed into the queue's next entry for B
	void vd1_s2::lr_note_a(vd1_ticket::event kind, const void* payload, u32 words)
	{
		// vanillad1: X548.3 T2 early-read (vd1_earlyread.h): every post in mode 4 comes here first: A's open record (its reads at
		// the position this post ends) goes to B's queue before the post can be run
		vd1_er::a_close();

		const u32 ki = vd1_lr::kind_index(kind);
		if (ki == vd1_lr::k_count)
		{
			return;
		}

		auto& q = vd1_lr::g_q;
		auto& c = vd1_lr::g_ca;
		const u64 t0 = utils::get_tsc();
		const u64 seq = ++q.a_seq; // every hashed event counts, a dropped one too (the self-test's spacing)

		// The event's stream position (A's own head: nothing else is posted between here and the post) and B's at A's moment,
		// read BEFORE the hash: B behind = something A posted before this has not been run (B's own guest writes may still
		// come); read after, B could have run (and written) while A was hashing and the entry would pass as caught up
		const u64 key = vd1_stream::g_ring.head.load(std::memory_order_relaxed);
		const u64 b_at = g_thr.retired.load(std::memory_order_acquire);

		const u64 w = q.w.load(std::memory_order_relaxed);
		if (w - q.r.load(std::memory_order_acquire) >= vd1_lr::queue_size)
		{
			c.dropped[ki]++; // not hashed: B finds no entry for it ("missing")
			c.tsc += utils::get_tsc() - t0;
			return;
		}

		// Built in place: B reads the entry only once w has moved past it
		vd1_lr::entry_t& e = q.data[w % vd1_lr::queue_size];
		const bool whole = q.take_whole(t0);
		vd1_lr::builder_t b(e, whole);
		thread* const thr = get_current_renderer();
		if (kind == vd1_ticket::event::end)
		{
			vd1_lr::hash_draw(b, thr, rsx::method_registers);
		}
		else
		{
			vd1_lr::hash_payload(b, thr, kind, static_cast<const u32*>(payload), words);
		}
		if (whole)
		{
			q.spend(b.bytes);
		}

		e.key = key;
		e.a_seq = seq;
		e.b_at_a = b_at;
		e.kind = ki;
		e.bytes = static_cast<u32>(std::min<u64>(b.bytes, u32{umax}));
		e.behind = b_at != key;
		e.whole = whole;

		// The self-test (VD1_LRTEST=N): every Nth hashed event's first slot spoiled (every entry has one: the program, the source)
		e.forced = q.test_n && seq % q.test_n == 0 && e.n;
		if (e.forced)
		{
			e.s[0].h ^= 0x5e1f7e575e1f7e57ull;
		}

		q.w.store(w + 1, std::memory_order_release);

		c.noted[ki]++;
		c.whole[ki] += whole;
		c.bytes[ki] += b.bytes;
		c.forced[ki] += e.forced;
		c.capped[ki] += b.capped;
		c.tsc += utils::get_tsc() - t0;
	}

	// B, at its moment (execute, before the back half; called for every payload event in mode 4): the event's own guest write
	// logged; for a hashed kind the same reads from B's file, slot by slot against A's entry
	void vd1_s2::lr_check_b(vd1_ticket::event kind, const u32* payload, u32 words)
	{
		// This event's stream position: B's retired (B's own: stored after each entry b_take_some ran, so it is the end of the
		// entry before this one, i.e. A's head before this event's post: vd1_lateread.h "The queue")
		const u64 key = g_thr.retired.load(std::memory_order_relaxed);
		thread* const thr = get_current_renderer();
		vd1_lr::note_b_write(thr, kind, payload, words, key);

		const u32 ki = vd1_lr::kind_index(kind);
		if (ki == vd1_lr::k_count)
		{
			return;
		}

		auto& q = vd1_lr::g_q;
		auto& c = vd1_lr::g_cb;
		const u64 t0 = utils::get_tsc();

		// A's entry for this event (A pushed it before the post; a dropped one leaves a gap: the next key is higher)
		u64 r = q.r.load(std::memory_order_relaxed);
		const vd1_lr::entry_t* e = nullptr;
		while (r != q.w.load(std::memory_order_acquire))
		{
			const vd1_lr::entry_t& x = q.data[r % vd1_lr::queue_size];
			if (x.key < key)
			{
				q.r.store(++r, std::memory_order_release); // stale: A hashed it, the post never reached B (the RSX thread stopping)
				c.stale++;
				continue;
			}
			if (x.key == key)
			{
				e = &x;
			}
			break;
		}

		if (!e)
		{
			c.missing[ki]++;
			c.tsc += utils::get_tsc() - t0;
			return;
		}

		// B's own slots, the way A chose (whole or windows)
		const auto build_b = [&](vd1_lr::builder_t& bb)
		{
			if (kind == vd1_ticket::event::end)
			{
				vd1_lr::hash_draw(bb, thr, vd1_halves::g_b_regs);
			}
			else
			{
				vd1_lr::hash_payload(bb, thr, kind, payload, words);
			}
		};
		thread_local vd1_lr::entry_t mine;
		vd1_lr::builder_t b(mine, e->whole != 0);
		build_b(b);

		// The slots that differ: in their ranges (what, where, how long) or else in their bytes. A difference B was behind for
		// is B's own when, for every differing slot, the writes of the events B ran between A's moment and this one ([b_at_a,
		// key)) lie over the differing bytes; else it is unexplained, as a clean one is.
		// vanillad1: X548.3 T2 review L8: "over the differing bytes" = every byte B read in every part whose fingerprint differs
		// (B's second pass, cover); a slot whose ranges differ: A's and B's whole span under the writes, or an indexed draw's vertex
		// array whose index slot was B's own (its ranges come from the index data). Before L8 one write overlapping the slot was
		// enough, which also filed a game write elsewhere in the slot as B's own
		const bool behind = e->behind != 0;
		u32 first = umax; // the first differing slot
		u32 shown = umax; // the first differing slot no write of B's own covers
		bool ranges = false;
		bool log_known = true;
		thread_local vd1_lr::cover_t cover;
		thread_local vd1_lr::entry_t cover_scratch;
		bool cover_built = false, pass_done = false, idx_own = false;
		u16 unc[vd1_lr::max_slots]{};
		const auto build_cover = [&]()
		{
			if (!cover_built)
			{
				cover.build(e->b_at_a, key);
				cover_built = true;
				log_known = cover.known;
			}
		};
		const auto cover_pass = [&]()
		{
			if (!pass_done)
			{
				build_cover();
				vd1_lr::builder_t cb(cover_scratch, e->whole != 0, &cover);
				build_b(cb);
				std::memcpy(unc, cb.uncovered, sizeof(unc));
				pass_done = true;
			}
		};
		for (u32 i = 0, n = std::max<u32>(mine.n, e->n); i < n; ++i)
		{
			const bool a_has = i < e->n, b_has = i < mine.n;
			const bool same = a_has && b_has && mine.ids[i] == e->ids[i] && mine.s[i].ea == e->s[i].ea && mine.s[i].len == e->s[i].len;
			if (same && mine.s[i].h == e->s[i].h)
			{
				continue;
			}
			if (!same)
			{
				ranges = true;
			}

			if (first == umax)
			{
				first = i;
			}

			bool own = false;
			if (behind && shown == umax)
			{
				build_cover();
				if (same)
				{
					u32 dmask = 0; // the parts that differ (none: only the self-test's spoil, or a fingerprint collision: not B's own)
					for (u32 k = 0; k < vd1_lr::parts; ++k)
					{
						dmask |= e->fp[i][k] != mine.fp[i][k] ? 1u << k : 0u;
					}
					if (dmask)
					{
						cover_pass();
						own = (dmask & unc[i]) == 0;
					}
				}
				else if (a_has && b_has)
				{
					if (mine.ids[i] == e->ids[i] && (mine.ids[i] >> 4) == vd1_lr::s_vertex && idx_own)
					{
						own = true;
					}
					else if (e->s[i].ea && mine.s[i].ea)
					{
						const u64 lo = std::min<u64>(e->s[i].ea, mine.s[i].ea);
						const u64 hi = std::max<u64>(u64{e->s[i].ea} + e->s[i].len, u64{mine.s[i].ea} + mine.s[i].len);
						own = cover.covers(lo, hi);
					}
				}

				if (a_has && e->ids[i] == vd1_lr::slot_id(vd1_lr::s_index, 0))
				{
					idx_own = own;
				}
			}
			if (!own && shown == umax)
			{
				shown = i;
			}
		}

		c.compared[ki]++;
		c.bytes[ki] += b.bytes;
		const bool forced = e->forced != 0;
		if (first != umax)
		{
			const bool own = shown == umax;
			(behind ? c.behind : c.clean)[ki]++;
			c.behind_own[ki] += own;
			c.ranges[ki] += ranges;
			c.wlog_short += behind && !own && !log_known;
			if (forced)
			{
				c.forced_seen++;
			}
			else if (q.test_n)
			{
				c.off_spacing++;
			}

			// The slot named: the first one B's own writes do not explain (or the first differing one when they all are)
			const u32 at = own ? first : shown;
			const u64 a_head = vd1_stream::g_ring.head.load(std::memory_order_acquire);
			const bool a_has = at < e->n, b_has = at < mine.n;
			const u8 id = a_has ? e->ids[at] : mine.ids[at];
			const u32 a_ea = a_has ? e->s[at].ea : 0, a_len = a_has ? e->s[at].len : 0;
			const u32 b_ea = b_has ? mine.s[at].ea : 0, b_len = b_has ? mine.s[at].len : 0;
			if (!own && vd1_lr::g_first_n < std::size(vd1_lr::g_first))
			{
				vd1_lr::g_first[vd1_lr::g_first_n++] = { key, e->b_at_a, a_head, e->a_seq, ki, a_ea, a_len, b_ea, b_len, id, a_has, b_has, e->forced,
					static_cast<u8>(ranges) };
			}

			// vanillad1: X548.3 (f) 2: an unexplained one (not the self-test's): its slot's type, the texture cache over the slot's
			// range now (B's moment: before this event's back half), and the window's tally by address
			if (!own && !forced)
			{
				if (const u32 what = id >> 4u; what < vd1_lr::s_count)
				{
					c.unexpl_slot[what]++;
				}
				const u32 t_ea = b_has && b_ea ? b_ea : a_ea, t_len = b_has && b_ea ? b_len : a_len;
				u32 tcr = 0;
				if (t_ea && t_len && rsx::vd1_tcq::g_owner.load(std::memory_order_acquire) == thr)
				{
					if (const auto probe = rsx::vd1_tcq::g_probe.load(std::memory_order_relaxed))
					{
						tcr = probe(thr, t_ea, t_len);
					}
				}
				if (!(tcr & rsx::vd1_tcq::r_ran))
				{
					c.tc_unasked++;
				}
				else if (!(tcr & rsx::vd1_tcq::r_ctx_mask))
				{
					c.tc_none++;
				}
				else
				{
					((tcr & rsx::vd1_tcq::r_inside) ? c.tc_inside : c.tc_overlap)++;
					c.tc_target += (tcr & (rsx::texture_upload_context::framebuffer_storage | rsx::texture_upload_context::blit_engine_dst)) != 0;
					c.tc_flushable += (tcr & rsx::vd1_tcq::r_flushable) != 0;
					c.tc_locked += (tcr & rsx::vd1_tcq::r_locked) != 0;
				}
				vd1_lr::g_lr_tally.add((u64{t_ea} << 32) | (u64{id} << 8) | (u64{ki} << 4) | 1u, t_len, tcr, behind ? 1u : 0u);
			}

			static u32 s_logged = 0;
			if (s_logged++ < 16)
			{
				rsx_log.warning("vanillad1: X548.3 T2: late read differs: %s, %s (%s): A 0x%x+0x%x, B 0x%x+0x%x; %s; A posted at stream position %llu "
					"with B at %llu, B ran it with A at %llu; hashed event %llu%s",
					vd1_lr::kind_names[ki], vd1_lr_slot(id), ranges ? "ranges differ" : "bytes differ", a_ea, a_len, b_ea, b_len,
					!behind ? "B caught up at A's moment" : own ? "B behind at A's moment, its own writes in between cover it" :
					"B behind at A's moment, no write of its own in between covers it", key, e->b_at_a, a_head, e->a_seq,
					forced ? " (the self-test's)" : "");
			}
		}
		else if (forced)
		{
			c.forced_missed++;
		}

		q.r.store(r + 1, std::memory_order_release);
		c.tsc += utils::get_tsc() - t0;
	}

	// B's 10-s line (log_10s, on B): A's counters since the last line (A writes them on its thread: at worst a field a step
	// behind), B's own, by kind; nothing outside mode 4 once both are quiet
	// ---- vanillad1: X548.3 T2 early-read (s2t_brief.md "T2's next pieces" (d); vd1_earlyread.h): B's side ----

	// One difference named (the first three since mode 4, and the first 16 as warnings)
	static std::string vd1_er_name(const vd1_er::first_t& f)
	{
		static constexpr const char* cls_names[3] = { "early: B's own write in between lies over it", "clean: B had run everything before (another thread, or B's work outside the stream)",
			"behind: no write of B's own in between lies over it" };
		return fmt::format("%s 0x%08x (word %u of %u at 0x%08x): A 0x%08x, B 0x%08x; %s%s; A read at stream position %llu with B at %llu (%llu words behind), "
			"B compared it there with A at %llu (%llu words on); record %llu%s", vd1_er::site_names[std::min<u32>(f.site, vd1_er::s_count - 1)], f.ea,
			(f.ea - f.rec_ea) / 4, u32{f.n}, f.rec_ea, f.a_val, f.b_val, f.forced ? "the self-test's" : cls_names[std::min<u32>(f.cls, 2)],
			f.w_pos ? fmt::format(" (%s at stream position %llu)", vd1_ticket::event_names[std::min<u32>(f.w_kind, static_cast<u32>(vd1_ticket::event::count) - 1)],
			f.w_pos) : std::string(), f.key, f.b_at_a, f.key - f.b_at_a, f.a_head, f.a_head - f.key, f.a_seq, f.forced ? " (spoiled on purpose)" : "");
	}

	// B at stream position pos (b_take_some: before the entry that starts there, and when the batch ends): every record A made of
	// its reads at pos is compared with guest memory now. Records below pos arrived after B had passed them (late, not compared)
	void vd1_s2::er_check_b(u64 pos)
	{
		auto& q = vd1_er::g_q;
		u64 r = q.r.load(std::memory_order_relaxed);
		const u64 w = q.w.load(std::memory_order_acquire);
		if (r == w || !q.data) [[likely]]
		{
			return;
		}

		auto& c = vd1_er::g_cb;
		const u64 t0 = utils::get_tsc();
		thread_local vd1_lr::cover_t cover;
		for (; r != w; ++r)
		{
			const vd1_er::rec_t& x = q.data[r % vd1_er::queue_size];
			if (x.key > pos)
			{
				break;
			}
			if (x.key < pos)
			{
				c.late++;
				continue;
			}

			const u32 site = std::min<u32>(x.site, vd1_er::s_count - 1);
			c.compared[site]++;
			const u32 bytes = u32{x.n} * 4;
			if (!x.n || !vm::check_addr(x.ea, 0, bytes))
			{
				c.unmapped++;
				continue;
			}

			const u8* const p = vm::get_super_ptr<u8>(x.ea);
			u32 diff = 0, first_i = umax, b_val = 0;
			for (u32 i = 0; i < x.n; ++i)
			{
				const u32 v = vd1_er::be_word(p + i * 4);
				if (v != x.v[i])
				{
					diff |= 1u << i;
					if (first_i == umax)
					{
						first_i = i;
						b_val = v;
					}
				}
			}

			if (!diff)
			{
				c.forced_missed += x.forced;
				continue;
			}

			// The class (the self-test's spoiled ones only counted as seen): B caught up at A's read = not B's; else B's own
			// when the writes of the events B ran in between ([b_at_a, key), by their named ranges) lie over every differing word
			u8 cls = 1;
			const vd1_lr::b_write_t* wr = nullptr;
			if (x.b_at_a < x.key)
			{
				cover.build(x.b_at_a, x.key);
				bool all = true;
				for (u32 i = 0; i < x.n && all; ++i)
				{
					all = !((diff >> i) & 1) || cover.covers(u64{x.ea} + i * 4, u64{x.ea} + i * 4 + 4);
				}
				cls = all ? 0 : 2;
				if (all)
				{
					wr = vd1_lr::b_write_over(x.b_at_a, x.key, u64{x.ea} + first_i * 4, u64{x.ea} + first_i * 4 + 4);
				}
				else if (!cover.known && !x.forced)
				{
					c.wlog_short++;
				}
			}

			if (x.forced)
			{
				c.forced_seen++;
			}
			else
			{
				(cls == 0 ? c.early : cls == 1 ? c.clean : c.behind)[site]++;
				c.off_spacing += vd1_er::g_a.test_n != 0;
				// vanillad1: X548.3 (f) 2: the window's tally by the first differing word, the gate's and the pointers' apart
				vd1_lr::g_er_tally.add((u64{x.ea + first_i * 4} << 32) | (u64{site} << 8) | (vd1_er::gated(site, cls) ? 2u : 0u) | 1u, x.v[first_i], b_val, cls);
			}

			const vd1_er::first_t f{ x.key, x.b_at_a, vd1_stream::g_ring.head.load(std::memory_order_acquire), x.a_seq, wr ? wr->pos : 0,
				static_cast<u32>(x.ea + first_i * 4), x.ea, x.v[first_i], b_val, wr ? wr->kind : 0u, static_cast<u8>(site), x.n, cls, x.forced };
			if (vd1_er::g_first_n < std::size(vd1_er::g_first))
			{
				vd1_er::g_first[vd1_er::g_first_n++] = f;
			}
			static u32 s_logged = 0;
			if (s_logged++ < 16)
			{
				rsx_log.warning("vanillad1: X548.3 T2: early read differs: %s", vd1_er_name(f));
			}
		}
		q.r.store(r, std::memory_order_release);
		c.tsc += utils::get_tsc() - t0;
	}

	// The EARLYREAD 10s line (B, from lr_log: log_10s): A's counters since the last line, B's own, by site; nothing outside mode
	// 4 once both are quiet
	static void vd1_er_log(f64 secs)
	{
		using vd1_er::a_ctr_t;
		constexpr usz nw = sizeof(a_ctr_t) / sizeof(u64);
		static_assert(sizeof(a_ctr_t) % sizeof(u64) == 0 && std::is_trivially_copyable_v<a_ctr_t>);
		u64 cur[nw], last[nw], diff[nw];
		std::memcpy(cur, &vd1_er::g_ca, sizeof(cur));
		std::memcpy(last, &vd1_er::g_ca_last, sizeof(last));
		for (usz i = 0; i < nw; ++i)
		{
			diff[i] = cur[i] - last[i];
		}
		std::memcpy(&vd1_er::g_ca_last, cur, sizeof(cur));
		a_ctr_t a;
		std::memcpy(&a, diff, sizeof(diff));
		const vd1_er::b_ctr_t bc = vd1_er::g_cb;
		vd1_er::g_cb = {};

		u64 activity = a.dropped + bc.late + bc.unmapped;
		for (u32 s = 0; s < vd1_er::s_count; ++s)
		{
			activity += a.recs[s] + bc.compared[s];
		}
		if (vd1_halves::g_mode != vd1_halves::mode_lateread && !activity)
		{
			return;
		}

		u64 gate = 0, pointers = 0;
		std::string sites;
		for (u32 s = 0; s < vd1_er::s_count; ++s)
		{
			const u64 d = bc.early[s] + bc.clean[s] + bc.behind[s];
			// vanillad1: X548.3 T2 review E1: by vd1_er::gated (the acquire's "behind" gates; only its "clean" is the game's own)
			const u64 g = (vd1_er::gated(s, 0) ? bc.early[s] : 0) + (vd1_er::gated(s, 1) ? bc.clean[s] : 0) + (vd1_er::gated(s, 2) ? bc.behind[s] : 0);
			gate += g;
			pointers += d - g;
			if (a.recs[s] || bc.compared[s])
			{
				fmt::append(sites, "; %s%s: A recorded %llu (%llu words), B compared %llu: different %llu (early %llu, clean %llu, behind %llu)",
					vd1_er::site_names[s], vd1_er::is_pointer(s) ? " (a pointer)" : "", a.recs[s], a.words[s], bc.compared[s], d, bc.early[s],
					bc.clean[s], bc.behind[s]);
			}
		}

		const u32 test_n = vd1_er::g_a.test_n;
		const std::string test = test_n ? fmt::format("every %u: forced %llu, seen %llu, missed %llu, differences off the spacing %llu", test_n, a.forced,
			bc.forced_seen, bc.forced_missed, bc.off_spacing) : std::string("off");

		std::string first;
		for (u32 i = 0; i < vd1_er::g_first_n; ++i)
		{
			fmt::append(first, " [%u] %s;", i + 1, vd1_er_name(vd1_er::g_first[i]));
		}

		// vanillad1: X548.3 (f) 2: this window's addresses (the first differing word of each record), the gate's and the pointers'
		// apart, the top 8 by count: the word, its site, A's and B's values (the first pair seen; "pairs varied" = later ones with
		// another pair), the class of the first one
		static constexpr const char* er_cls[3] = { "early", "clean", "behind" };
		auto& t = vd1_lr::g_er_tally;
		const auto er_top = [&](bool gated)
		{
			const vd1_lr::tally_t::cell_t* top[8]{};
			const u32 n = t.top(8, top, [&](const vd1_lr::tally_t::cell_t& x) { return ((x.key & 2u) != 0) == gated; });
			std::string out;
			for (u32 i = 0; i < n; ++i)
			{
				const auto& x = *top[i];
				fmt::append(out, " 0x%08x %s: A 0x%08x, B 0x%08x, x%u%s (%s);", static_cast<u32>(x.key >> 32),
					vd1_er::site_names[std::min<u32>(static_cast<u32>(x.key >> 8) & 0xffu, vd1_er::s_count - 1)], x.a, x.b, x.count,
					x.varied ? fmt::format(", pairs varied %u", x.varied) : std::string(), er_cls[std::min<u32>(x.c, 2)]);
			}
			return out.empty() ? std::string(" none") : out;
		};
		const std::string addrs = fmt::format("; this window's addresses (%u, untallied %llu): the gate's top 8:%s the pointers' top 8:%s", t.used, t.untallied,
			er_top(true), er_top(false));
		t.clear();

		rsx_log.notice("vanillad1: EARLYREAD 10s: SP80 mode %u; the gate (every difference of the words, spans, cache, look-ahead and RET look; the "
			"self-jump header's early ones; the acquire's early and behind ones) %llu; the pointers' other differences (the game's own) %llu; self-test %s%s; dropped %llu, not mapped at A %llu; late "
			"%llu, not mapped at B %llu; B's write log too short %llu; B %.2f ms a second%s; the first differences since mode 4:%s",
			vd1_halves::g_mode, gate, pointers, test, sites.empty() ? std::string("; nothing recorded") : sites, a.dropped, a.unmapped, bc.late, bc.unmapped,
			bc.wlog_short, static_cast<f64>(bc.tsc) * 1000. / static_cast<f64>(utils::get_tsc_freq()) / secs, addrs, first.empty() ? std::string(" none") : first);
	}

	void vd1_s2::lr_log(f64 secs)
	{
		vd1_er_log(secs); // vanillad1: X548.3 T2 early-read: its own line, beside this one

		using vd1_lr::a_ctr_t;
		constexpr usz nw = sizeof(a_ctr_t) / sizeof(u64);
		u64 cur[nw], last[nw], diff[nw];
		std::memcpy(cur, &vd1_lr::g_ca, sizeof(cur));
		std::memcpy(last, &vd1_lr::g_ca_last, sizeof(last));
		for (usz i = 0; i < nw; ++i)
		{
			diff[i] = cur[i] - last[i];
		}
		std::memcpy(&vd1_lr::g_ca_last, cur, sizeof(cur));
		a_ctr_t a;
		std::memcpy(&a, diff, sizeof(diff));
		const vd1_lr::b_ctr_t bc = vd1_lr::g_cb;
		vd1_lr::g_cb = {};

		u64 activity = bc.stale;
		u64 forced = 0;
		for (u32 k = 0; k < vd1_lr::k_count; ++k)
		{
			activity += a.noted[k] + a.dropped[k] + bc.compared[k] + bc.missing[k];
			forced += a.forced[k];
		}
		if (vd1_halves::g_mode != vd1_halves::mode_lateread && !activity)
		{
			return;
		}

		const f64 mb = 1. / (1024. * 1024.) / secs;
		const f64 ms = 1000. / static_cast<f64>(utils::get_tsc_freq()) / secs;
		const u32 test_n = vd1_lr::g_q.test_n;

		std::string kinds;
		for (u32 k = 0; k < vd1_lr::k_count; ++k)
		{
			fmt::append(kinds, "; %s: A hashed %llu (whole %llu, slots capped %llu, %.1f MB a second; dropped %llu), B compared %llu (%.1f MB a second): "
				"different %llu clean, %llu behind (of those B's own writes in between cover %llu, the rest %llu unexplained; of all ranges differ "
				"%llu); missing %llu",
				vd1_lr::kind_names[k], a.noted[k], a.whole[k], a.capped[k], static_cast<f64>(a.bytes[k]) * mb, a.dropped[k], bc.compared[k],
				static_cast<f64>(bc.bytes[k]) * mb, bc.clean[k], bc.behind[k], bc.behind_own[k], bc.behind[k] - bc.behind_own[k], bc.ranges[k],
				bc.missing[k]);
		}

		const std::string test = test_n ? fmt::format("every %u: forced %llu, seen %llu, missed %llu, differences off the spacing %llu", test_n, forced,
			bc.forced_seen, bc.forced_missed, bc.off_spacing) : std::string("off");

		// vanillad1: X548.3 (f) 2: the unexplained ones (the self-test's left out) by slot type, the texture cache over them at B's
		// moment, and this window's top 8 addresses (kind, slot, B's range else A's, count, of them behind, the cache's answer at the
		// first one)
		std::string by_slot;
		u64 unexpl = 0;
		for (u32 k = 0; k < vd1_lr::s_count; ++k)
		{
			unexpl += bc.unexpl_slot[k];
			fmt::append(by_slot, "%s %s %llu", k ? "," : "", vd1_lr::slot_names[k], bc.unexpl_slot[k]);
		}
		const auto tc_name = [](u32 r) -> std::string
		{
			if (!(r & rsx::vd1_tcq::r_ran))
			{
				return "not asked";
			}
			if (!(r & rsx::vd1_tcq::r_ctx_mask))
			{
				return "no section";
			}
			static constexpr const char* ctx[6] = { "texture", "blit source", "blit destination", "render target", "DMA", "vertex watch" };
			std::string out = (r & rsx::vd1_tcq::r_inside) ? "inside a section (" : "sections over part (";
			bool any = false;
			for (u32 b = 0; b < 6; ++b)
			{
				if (r & (1u << b))
				{
					fmt::append(out, "%s%s", any ? " + " : "", ctx[b]);
					any = true;
				}
			}
			fmt::append(out, "%s%s)", (r & rsx::vd1_tcq::r_locked) ? ", locked" : "", (r & rsx::vd1_tcq::r_flushable) ? ", flushable" : "");
			return out;
		};
		auto& lt = vd1_lr::g_lr_tally;
		const vd1_lr::tally_t::cell_t* top[8]{};
		const u32 top_n = lt.top(8, top, [](const vd1_lr::tally_t::cell_t&) { return true; });
		std::string addrs;
		for (u32 i = 0; i < top_n; ++i)
		{
			const auto& x = *top[i];
			fmt::append(addrs, " %s, %s 0x%x+0x%x x%u (the first with %s%s), texture cache %s;", vd1_lr::kind_names[std::min<u32>(static_cast<u32>(x.key >> 4) & 0xfu, vd1_lr::k_count - 1)],
				vd1_lr_slot(static_cast<u8>(x.key >> 8)), static_cast<u32>(x.key >> 32), x.a, x.count, x.c ? "B behind" : "B caught up",
				x.varied ? fmt::format(", %u others differ in length or cache answer", x.varied) : std::string(), tc_name(x.b));
		}
		const std::string unexpl_line = fmt::format("; the unexplained ones (not the self-test's) %llu by slot:%s; the texture cache over their slot at B's moment: "
			"no section %llu, over part %llu, the whole range inside one %llu (of those a render target or blit destination %llu, flushable %llu, locked %llu), "
			"not asked %llu; this window's addresses (%u, untallied %llu), the top 8:%s", unexpl, by_slot, bc.tc_none, bc.tc_overlap, bc.tc_inside,
			bc.tc_target, bc.tc_flushable, bc.tc_locked, bc.tc_unasked, lt.used, lt.untallied, addrs.empty() ? std::string(" none") : addrs);
		lt.clear();

		std::string first;
		for (u32 i = 0; i < vd1_lr::g_first_n; ++i)
		{
			const auto& f = vd1_lr::g_first[i];
			fmt::append(first, " [%u] %s, %s (%s): A 0x%x+0x%x, B 0x%x+0x%x; A posted at stream position %llu with B at %llu (%llu words behind), B "
				"ran it with A at %llu (%llu words on); hashed event %llu%s;", i + 1, vd1_lr::kind_names[f.kind], vd1_lr_slot(f.id),
				f.ranges ? "ranges differ" : "bytes differ", f.a_ea, f.a_len, f.b_ea, f.b_len, f.key, f.b_at_a, f.key - f.b_at_a, f.a_head,
				f.a_head - f.key, f.a_seq, f.forced ? " (the self-test's)" : "");
		}

		rsx_log.notice("vanillad1: LATEREAD 10s: SP80 mode %u; whole ranges %s (caps: program %u KB, index %u KB, vertex array %u KB, texture %u KB, "
			"transfer source %u KB; else %u-byte windows); self-test %s%s; stale entries %llu; B's write log too short %llu; ms a second: A %.2f, "
			"B %.2f%s; the first unexplained differences since mode 4 (clean, or behind with no write of B's own there):%s",
			vd1_halves::g_mode, vd1_lr_budget(), vd1_lr::cap_program >> 10, vd1_lr::cap_index >> 10, vd1_lr::cap_vertex >> 10,
			vd1_lr::cap_texture >> 10, vd1_lr::cap_source >> 10, vd1_lr::win, test, kinds, bc.stale, bc.wlog_short, static_cast<f64>(a.tsc) * ms,
			static_cast<f64>(bc.tsc) * ms, unexpl_line, first.empty() ? std::string(" none") : first);
	}

	void thread::cpu_task()
	{
		while (Emu.IsReady())
		{
			Emu.WaitReady();
		}

		// vanillad1: X548.3 (the lead): the split's boot line, once when the RSX thread starts, whatever SP80 is: which split
		// source this exe carries, SP80 at the start, the compile-time switches (VD1_NOINSTR: "not defined" in a source without
		// the V1 guards), and whether the threaded modes may run (refused under accurate reservation access)
		{
#ifdef VD1_NOINSTR
			const std::string vd1_noinstr = std::to_string(VD1_NOINSTR);
#else
			const std::string vd1_noinstr = "not defined";
#endif
			rsx_log.notice("vanillad1: X548.3 split: T2 review fixes; SP80 %u at the start; VD1_NOSPLIT %d, VD1_NOINSTR %s as compiled; "
				"accurate RSX reservation access %s (modes 3-4 %s)", vd1::live(vd1::lf::SP80), VD1_NOSPLIT, vd1_noinstr,
				g_cfg.core.rsx_accurate_res_access ? "on" : "off", g_cfg.core.rsx_accurate_res_access ? "refused" : "allowed");
		}

		do
		{
			on_task();

			state -= cpu_flag::ret;
		}
		while (!is_stopped());

		on_exit();
	}

	void thread::cpu_wait(bs_t<cpu_flag> old)
	{
		vd1_s2::sync(vd1_ticket::event::position); // vanillad1: X548.3 S2.1: the local task below is back-half work (mode 1 only)
		// vanillad1: X548.3 T2 cut: mode 2: the sync above builds no ticket for A's carry alone; the thread waits here, so a GET
		// A recorded goes to the guest now (a stop record; one test with SP80=0)
		vd1_s2::stop_get('C');

		if (external_interrupt_lock)
		{
			if (vd1_halves::threaded()) [[unlikely]]
			{
				// vanillad1: X548.3 T2: modes 3-4: the ack only with A parked and the stream run (else the caller asks again; B does
				// not take the stream here: this thread is held by check_state)
				vd1_b_try_pause();
			}
			else
			{
				rsx::vd1_wait::scope vd1_ws(rsx::vd1_wait::k_lock, rsx::vd1_wait::ls_pause, rsx::vd1_wait::m_spin); // vanillad1: X548.1 instruments
				wait_pause();
			}
		}

		if ((state & (cpu_flag::dbg_global_pause + cpu_flag::exit)) == cpu_flag::dbg_global_pause)
		{
			// Wait 16ms during emulation pause. This reduces cpu load while still giving us the chance to render overlays.
			do_local_task(rsx::FIFO::state::paused);
			rsx::vd1_wait::scope vd1_ws(rsx::vd1_wait::k_lock, rsx::vd1_wait::ls_emu_pause, rsx::vd1_wait::m_sleep); // vanillad1: X548.1 instruments
			thread_ctrl::wait_on(state, old, 16000);
		}
		else
		{
			on_semaphore_acquire_wait();
			std::this_thread::yield();
		}
	}

	void thread::post_vblank_event(u64 post_event_time)
	{
		vblank_count++;

		if (isHLE)
		{
			if (auto ptr = vblank_handler)
			{
				intr_thread->cmd_list
				({
					{ ppu_cmd::set_args, 1 }, u64{1},
					{ ppu_cmd::lle_call, ptr },
					{ ppu_cmd::sleep, 0 }
				});

				intr_thread->cmd_notify.store(1);
				intr_thread->cmd_notify.notify_one();
			}
		}
		else
		{
			sys_rsx_context_attribute(0x55555555, 0xFED, 1, get_guest_system_time(post_event_time), 0, 0);
		}
	}

	namespace nv4097
	{
		void set_render_mode(context* rsx, u32, u32 arg);
	}

	void thread::on_task()
	{
		rsx::vd1_wait::tl_rsx = true; // vanillad1: X548.1 instruments: FRAME / RSXWAIT / TEXTIME count on this thread only
		vd1_halves::tl_role = vd1_halves::role_b; // vanillad1: X548.3 T2: this thread is B in modes 3-4 (read only there)

		g_tls_log_prefix = []
		{
			const auto rsx = get_current_renderer();
			return fmt::format("RSX [0x%07x]", rsx->ctrl ? +rsx->ctrl->get : 0);
		};

		if (!serialized) method_registers.init();

		rsx::overlays::reset_performance_overlay();
		rsx::overlays::reset_debug_overlay();

		if (!is_initialized)
		{
			g_fxo->get<rsx::dma_manager>().init();
			on_init_thread();

			if (in_begin_end)
			{
				// on_init_thread should have prepared the backend resources
				// Run draw call warmup again if the savestate happened mid-draw
				ensure(serialized);
				begin();
			}
		}

		is_initialized = true;
		is_initialized.notify_all();

		if (!zcull_ctrl)
		{
			// Backend did not provide an implementation, provide NULL object
			zcull_ctrl = std::make_unique<::rsx::reports::ZCULL_control>();
		}

		check_zcull_status(false);
		nv4097::set_render_mode(m_ctx, 0, method_registers.registers[NV4097_SET_RENDER_ENABLE]);

		performance_counters.state = FIFO::state::empty;

		const u64 event_flags = unsent_gcm_events.exchange(0);

		if (Emu.IsStarting())
		{
			Emu.CallFromMainThread([]
			{
				Emu.RunPPU();
			});
		}

		// Wait for startup (TODO)
		while (!rsx_thread_running || Emu.IsPausedOrReady())
		{
			// Execute backend-local tasks first
			do_local_task(performance_counters.state);

			// Update sub-units
			zcull_ctrl->update(this);

			if (is_stopped())
			{
				return;
			}

			thread_ctrl::wait_for(1000);
		}

		performance_counters.state = FIFO::state::running;

		fifo_ctrl = std::make_unique<::rsx::FIFO::FIFO_control>(this);
		fifo_ctrl->set_get(ctrl->get);

		resolution_scaling_config =
		{
			.scale_percent = static_cast<u16>(g_cfg.video.resolution_scale_percent),
			.min_scalable_dimension = static_cast<u16>(g_cfg.video.min_scalable_dimension),
		};

		last_guest_flip_timestamp = get_system_time() - 1000000;

		vblank_count = 0;

		if (restore_fifo_count)
		{
			fifo_ctrl->restore_state(restore_fifo_cmd, restore_fifo_count);
		}

		if (!send_event(0, event_flags, 0))
		{
			return;
		}

		g_fxo->get<vblank_thread>().set_thread(std::shared_ptr<named_thread<std::function<void()>>>(new named_thread<std::function<void()>>("VBlank Thread"sv, [this]() -> void
		{
#ifdef __linux__
			constexpr u32 host_min_quantum = 10;
#else
			constexpr u32 host_min_quantum = 500;
#endif
			u64 start_time = get_system_time();

			u64 vblank_rate = g_cfg.video.vblank_rate;
			u64 vblank_period = 1'000'000 + u64{g_cfg.video.vblank_ntsc.get()} * 1000;

			u64 local_vblank_count = 0;

			// TODO: exit condition
			while (!is_stopped() && !unsent_gcm_events && thread_ctrl::state() != thread_state::aborting)
			{
				// Get current time
				const u64 current = get_system_time();

				// Calculate the time at which we need to send a new VBLANK signal
				const u64 post_event_time = start_time + (local_vblank_count + 1) * vblank_period / vblank_rate;

				// Calculate time remaining to that time (0 if we passed it)
				const u64 wait_for = current >= post_event_time ? 0 : post_event_time - current;

#ifdef __linux__
				const u64 wait_sleep = wait_for;
#else
				// Substract host operating system min sleep quantom to get sleep time
				const u64 wait_sleep = wait_for - u64{wait_for >= host_min_quantum} * host_min_quantum;
#endif

				if (!wait_for)
				{
					{
						local_vblank_count++;

						if (local_vblank_count == vblank_rate)
						{
							// Advance start_time to the moment of the current VBLANK
							// Which is the last VBLANK event in this period
							// This is in order for multiplication by ratio above to use only small numbers
							start_time += vblank_period;
							local_vblank_count = 0;

							// We have a rare chance to update settings without losing precision whenever local_vblank_count is 0
							vblank_rate = g_cfg.video.vblank_rate;
							vblank_period = 1'000'000 + u64{g_cfg.video.vblank_ntsc.get()} * 1000;
						}

						post_vblank_event(post_event_time);
					}
				}
				else if (wait_sleep)
				{
					thread_ctrl::wait_for(wait_sleep);
				}
				else if (wait_for >= host_min_quantum / 3 * 2)
				{
					std::this_thread::yield();
				}

				if (Emu.IsPaused())
				{
					// Save the difference before pause
					start_time = get_system_time() - start_time;

					while (Emu.IsPaused() && !is_stopped())
					{
						thread_ctrl::wait_for(5'000);
					}

					// Restore difference
					start_time = get_system_time() - start_time;
				}
			}
		})));

		struct join_vblank
		{
			~join_vblank() noexcept
			{
				g_fxo->get<vblank_thread>() = thread_state::finished;
			}

		} join_vblank_obj{};

		// Raise priority above other threads
		thread_ctrl::scoped_priority high_prio(+1);

		if (g_cfg.core.thread_scheduler != thread_scheduler_mode::os)
		{
			thread_ctrl::set_thread_affinity_mask(thread_ctrl::get_affinity_mask(thread_class::rsx));
		}

		if (auto manager = g_fxo->try_get<rsx::overlays::display_manager>())
		{
			manager->stop_audio();
		}

		while (!test_stopped())
		{
			// Wait for external pause events
			if (external_interrupt_lock)
			{
				// vanillad1: X548.3 T2 cut: mode 2: a GET A recorded goes to the guest before the thread pauses (t1_review.md finding
				// 7's window: the pausing thread may read ctrl->get; a stop record, between two commands; nothing with SP80=0)
				vd1_s2::stop_get('P');

				{ rsx::vd1_wait::scope vd1_ws(rsx::vd1_wait::k_lock, rsx::vd1_wait::ls_pause, rsx::vd1_wait::m_spin); wait_pause(); } // vanillad1: X548.1 instruments

				if (!rsx_thread_running)
				{
					return;
				}
			}

			// Note a possible rollback address
			if (sync_point_request && !in_begin_end)
			{
				// vanillad1: X548.3 T1: mode 2 publishes GET late (B, from the next ticket's carry): A's own position is the rollback
				restore_point = vd1_ev::t1() ? fifo_ctrl->get_pos() : +ctrl->get;
				saved_fifo_ret = fifo_ret_addr;
				sync_point_request.release(false);
			}

			// Update sub-units every 64 cycles. The local handler is invoked for other functions externally on-demand anyway.
			// This avoids expensive calls to check timestamps which involves reading some values from TLS storage on windows.
			// If something is going on in the backend that requires an update, set the interrupt bit explicitly.
			if ((m_cycles_counter++ & 63) == 0 || m_eng_interrupt_mask)
			{
				// vanillad1: X548.1 instruments: while an idle wait is open, this block is work taken out of it
				rsx::vd1_wait::local_scope vd1_local;

				// vanillad1: X548.3 S2.1: the local task (flush requests, async flips, the zcull unit) is back-half work: the
				// command side's writes since the last sync point go first (mode 1 only; one branch with SP80=0)
				// vanillad1: X548.3 T1: loop_point in place of that sync: also the switch into / out of mode 2 (made here, between
				// two commands, never inside a handler) and mode 2's B draw flag check (vd1_split.h); with SP80=0 and SP66=0 two
				// loads and a branch
				if (vd1_s2::loop_due()) [[unlikely]]
				{
					vd1_s2::loop_point(in_begin_end, ctrl ? +ctrl->get : 0u);

					// vanillad1: X548.3 T2: switched into modes 3-4 just now (SP80=3 / 4): A runs the FIFO on its own thread from here;
					// this thread is B (vd1_b_run returns when the mode leaves 3-4, or the thread stops)
					if (vd1_halves::threaded()) [[unlikely]]
					{
						vd1_b_run();

						// vanillad1: X548.3 T2 review finding 4: B left after a pause with the context gone (A joined, mode 0): as
						// stock's return after its pause above
						if (!rsx_thread_running)
						{
							return;
						}
						continue;
					}
				}

				// vanillad1: X548.3 T1: B's own work (mode 2's net counts back-half reads outside it; one branch otherwise)
				const vd1_halves::b_scope vd1_bs;

				// Execute backend-local tasks first
				{ rsx::scoped_stat_timer vd1_timer(m_profiler.enabled, m_frame_stats.vd1_local); do_local_task(performance_counters.state); } // vanillad1: RSX timers (P3)

				// Update other sub-units
				zcull_ctrl->update(this);

				if (m_host_dma_ctrl)
				{
					m_host_dma_ctrl->update();
				}
			}

			// Execute FIFO queue
			{ rsx::scoped_stat_timer vd1_timer(m_profiler.enabled, m_frame_stats.vd1_fifo); run_FIFO(); } // vanillad1: RSX timers (P3)
		}
	}

	void thread::on_exit()
	{
		vd1_b_shutdown(); // vanillad1: X548.3 T2: A's thread leaves first (nothing if it never ran)

		if (zcull_ctrl)
		{
			zcull_ctrl->sync(this);
		}

		// Deregister violation handler
		g_access_violation_handler = nullptr;

		// Clear any pending flush requests to release threads
		std::this_thread::sleep_for(10ms);
		do_local_task(rsx::FIFO::state::lock_wait);

		g_fxo->get<rsx::dma_manager>().join();
		g_fxo->get<vblank_thread>() = thread_state::finished;
		state += cpu_flag::exit;
	}

	u64 thread::timestamp()
	{
		const u64 freq = sys_time_get_timebase_frequency();

		auto get_time_ns = [freq]()
		{
			const u64 t = get_timebased_time();
			return (t / freq * 1'000'000'000 + t % freq * 1'000'000'000 / freq);
		};

		const u64 t = get_time_ns();
		if (t != timestamp_ctrl)
		{
			timestamp_ctrl = t;
			timestamp_subvalue = 0;
			return t;
		}

		// Check if we passed the limit of what fixed increments is legal for
		// Wait for the next time value reported if we passed the limit
		if ((1'000'000'000 / freq) - timestamp_subvalue <= 2)
		{
			u64 now = get_time_ns();

			for (; t == now; now = get_time_ns())
			{
				utils::pause();
			}

			timestamp_ctrl = now;
			timestamp_subvalue = 0;
			return now;
		}

		timestamp_subvalue += 2;
		return t + timestamp_subvalue;
	}

	void thread::do_local_task(FIFO::state state)
	{
		m_eng_interrupt_mask.clear(rsx::backend_interrupt);

		if (async_flip_requested & flip_request::emu_requested)
		{
			// NOTE: This has to be executed immediately
			// Delaying this operation can cause desync due to the delay in firing the flip event
			handle_emu_flip(async_flip_buffer);
		}

		if (state != FIFO::state::lock_wait)
		{
			if (!vd1_b_in_draw() && atomic_storage<u32>::load(m_invalidated_memory_range.end) != 0) // vanillad1: X548.3 T2: B's flag in modes 3-4
			{
				std::lock_guard lock(m_mtx_task);

				if (m_invalidated_memory_range.valid())
				{
					handle_invalidated_memory_range();
				}
			}

			// vanillad1: X548.3 T2: modes 3-4: the FIFO reset is A's (run_FIFO's mode-3 block on A, after a fence); the bit stays for A
			if (m_eng_interrupt_mask & rsx::dma_control_interrupt && !is_stopped() && !vd1_halves::threaded())
			{
				if (const u64 get_put = new_get_put.exchange(u64{umax});
					get_put != umax)
				{
					vm::_ptr<atomic_be_t<u64>>(dma_address + ::offset32(&RsxDmaControl::put))->release(get_put);
					fifo_ctrl->set_get(static_cast<u32>(get_put));
					fifo_ctrl->abort();
					fifo_ret_addr = RSX_CALL_STACK_EMPTY;
					last_known_code_start = static_cast<u32>(get_put);
					sync_point_request.release(true);
				}

				m_eng_interrupt_mask.clear(rsx::dma_control_interrupt);
			}
		}

		if (m_eng_interrupt_mask & rsx::pipe_flush_interrupt)
		{
			sync();
		}

		if (is_stopped())
		{
			std::lock_guard lock(m_mtx_task);

			m_invalidated_memory_range = utils::address_range32::start_end(0x2 << 28, constants::local_mem_base + local_mem_size - 1);
			handle_invalidated_memory_range();
		}
	}

	std::array<u32, 4> thread::get_color_surface_addresses() const
	{
		auto& regs = rsx::back_regs(); // vanillad1: X548.3 S1 G2: the back half's register file
		u32 offset_color[] =
		{
			regs.surface_offset(0),
			regs.surface_offset(1),
			regs.surface_offset(2),
			regs.surface_offset(3),
		};
		u32 context_dma_color[] =
		{
			regs.surface_dma(0),
			regs.surface_dma(1),
			regs.surface_dma(2),
			regs.surface_dma(3),
		};
		return
		{
			rsx::get_address(offset_color[0], context_dma_color[0]),
			rsx::get_address(offset_color[1], context_dma_color[1]),
			rsx::get_address(offset_color[2], context_dma_color[2]),
			rsx::get_address(offset_color[3], context_dma_color[3]),
		};
	}

	u32 thread::get_zeta_surface_address() const
	{
		auto& regs = rsx::back_regs(); // vanillad1: X548.3 S1 G2: the back half's register file
		u32 m_context_dma_z = regs.surface_z_dma();
		u32 offset_zeta = regs.surface_z_offset();
		return rsx::get_address(offset_zeta, m_context_dma_z);
	}

	void thread::get_framebuffer_layout(rsx::framebuffer_creation_context context, framebuffer_layout &layout)
	{
		auto& regs = rsx::back_regs(); // vanillad1: X548.3 S1 G2: the back half's register file
		layout = {};

		layout.ignore_change = true;
		layout.width = regs.surface_clip_width();
		layout.height = regs.surface_clip_height();

		m_graphics_state.clear(rsx::rtt_config_contested | rsx::rtt_config_valid);
		m_current_framebuffer_context = context;

		// vanillad1: X467.2 p28 (a): VANILLAD1_WPOS_RULE: WPOS follows the clip's side of the scale rule, so a clip that flips it
		// re-uploads the fragment state (a register change of the shader window alone signals that in stock)
		if (vd1_wpos_rule())
		{
			static bool s_vd1_scaled = false;
			const bool scaled = std::max<u32>(layout.width, layout.height) > resolution_scaling_config.min_scalable_dimension;
			if (scaled != s_vd1_scaled)
			{
				s_vd1_scaled = scaled;
				m_graphics_state.set(rsx::fragment_state_dirty);
			}
		}

		if (layout.width == 0 || layout.height == 0)
		{
			rsx_log.trace("Invalid framebuffer setup, w=%d, h=%d", layout.width, layout.height);
			return;
		}

		//const u16 clip_x = regs.surface_clip_origin_x();
		//const u16 clip_y = regs.surface_clip_origin_y();

		layout.color_addresses = get_color_surface_addresses();
		layout.zeta_address = get_zeta_surface_address();
		layout.zeta_pitch = regs.surface_z_pitch();
		layout.color_pitch =
		{
			regs.surface_pitch(0),
			regs.surface_pitch(1),
			regs.surface_pitch(2),
			regs.surface_pitch(3),
		};

		layout.color_format = regs.surface_color();
		layout.depth_format = regs.surface_depth_fmt();
		layout.target = regs.surface_color_target();

		const auto mrt_buffers = rsx::utility::get_rtt_indexes(layout.target);
		const auto aa_mode = regs.surface_antialias();
		const u32 aa_factor_u = (aa_mode == rsx::surface_antialiasing::center_1_sample) ? 1 : 2;
		const u32 aa_factor_v = (aa_mode == rsx::surface_antialiasing::center_1_sample || aa_mode == rsx::surface_antialiasing::diagonal_centered_2_samples) ? 1 : 2;
		const u8 sample_count = get_format_sample_count(aa_mode);

		const auto depth_texel_size = get_format_block_size_in_bytes(layout.depth_format) * aa_factor_u;
		const auto color_texel_size = get_format_block_size_in_bytes(layout.color_format) * aa_factor_u;
		const bool stencil_test_enabled = is_depth_stencil_format(layout.depth_format) && regs.stencil_test_enabled();
		const bool depth_test_enabled = regs.depth_test_enabled();

		// Check write masks
		layout.zeta_write_enabled = (depth_test_enabled && regs.depth_write_enabled());
		if (!layout.zeta_write_enabled && stencil_test_enabled)
		{
			// Check if stencil data is modified
			auto mask = regs.stencil_mask();
			bool active_write_op = (regs.stencil_op_zpass() != rsx::stencil_op::keep ||
				regs.stencil_op_fail() != rsx::stencil_op::keep ||
				regs.stencil_op_zfail() != rsx::stencil_op::keep);

			if ((!mask || !active_write_op) && regs.two_sided_stencil_test_enabled())
			{
				mask |= regs.back_stencil_mask();
				active_write_op |= (regs.back_stencil_op_zpass() != rsx::stencil_op::keep ||
					regs.back_stencil_op_fail() != rsx::stencil_op::keep ||
					regs.back_stencil_op_zfail() != rsx::stencil_op::keep);
			}

			layout.zeta_write_enabled = (mask && active_write_op);
		}

		// NOTE: surface_target_a is index 1 but is not MRT since only one surface is active
		bool color_write_enabled = false;
		for (uint i = 0; i < mrt_buffers.size(); ++i)
		{
			if (regs.color_write_enabled(i))
			{
				const auto real_index = mrt_buffers[i];
				layout.color_write_enabled[real_index] = true;
				color_write_enabled = true;
			}
		}

		bool depth_buffer_unused = false, color_buffer_unused = false;

		switch (context)
		{
		case rsx::framebuffer_creation_context::context_clear_all:
			break;
		case rsx::framebuffer_creation_context::context_clear_depth:
			color_buffer_unused = true;
			break;
		case rsx::framebuffer_creation_context::context_clear_color:
			depth_buffer_unused = true;
			break;
		case rsx::framebuffer_creation_context::context_draw:
			// NOTE: As with all other hw, depth/stencil writes involve the corresponding depth/stencil test, i.e No test = No write
			// NOTE: Depth test is not really using the memory if its set to always or never
			// TODO: Perform similar checks for stencil test
			if (!stencil_test_enabled)
			{
				if (!depth_test_enabled)
				{
					depth_buffer_unused = true;
				}
				else if (!regs.depth_write_enabled())
				{
					// Depth test is enabled but depth write is disabled
					switch (regs.depth_func())
					{
					default:
						break;
					case rsx::comparison_function::never:
					case rsx::comparison_function::always:
						// No access to depth buffer memory
						depth_buffer_unused = true;
						break;
					}
				}

				if (depth_buffer_unused) [[unlikely]]
				{
					// Check if depth bounds is active. Depth bounds test does NOT need depth test to be enabled to access the Z buffer
					// Bind Z buffer in read mode for bounds check in this case
					if (regs.depth_bounds_test_enabled() &&
						(regs.depth_bounds_min() > 0.f || regs.depth_bounds_max() < 1.f))
					{
						depth_buffer_unused = false;
					}
				}
			}

			color_buffer_unused = !color_write_enabled || layout.target == rsx::surface_target::none;
			if (color_buffer_unused || depth_buffer_unused)
			{
				m_graphics_state.set(rsx::rtt_config_contested);
			}
			break;
		default:
			fmt::throw_exception("Unknown framebuffer context 0x%x", static_cast<u32>(context));
		}

		// Swizzled render does tight packing of bytes
		bool packed_render = false;
		u32 minimum_color_pitch = 64u;
		u32 minimum_zeta_pitch = 64u;

		switch (layout.raster_type = regs.surface_type())
		{
		default:
			rsx_log.error("Unknown raster mode 0x%x", static_cast<u32>(layout.raster_type));
			[[fallthrough]];
		case rsx::surface_raster_type::linear:
			break;
		case rsx::surface_raster_type::swizzle:
			packed_render = true;
			break;
		}

		if (!packed_render)
		{
			// Well, this is a write operation either way (clearing or drawing)
			// We can deduce a minimum pitch for which this operation is guaranteed to require by checking for the lesser of scissor or clip
			const u32 write_limit_x = std::min<u32>(layout.width, regs.scissor_origin_x() + regs.scissor_width());

			minimum_color_pitch = color_texel_size * write_limit_x;
			minimum_zeta_pitch = depth_texel_size * write_limit_x;

			// Check for size fit and attempt to correct incorrect inputs.
			// BLUS30072 is misconfigured here and renders fine on PS3. The width fails to account for AA being active in that engine.
			u16 corrected_width = umax;
			std::vector<u32*> pitch_fixups;

			if (!depth_buffer_unused)
			{
				if (layout.zeta_pitch < minimum_zeta_pitch)
				{
					// Observed in CoD3 where the depth buffer is clearly misconfigured.
					if (layout.zeta_pitch > 64)
					{
						corrected_width = layout.zeta_pitch / depth_texel_size;
						layout.zeta_pitch = depth_texel_size;
						pitch_fixups.push_back(&layout.zeta_pitch);
					}
					else
					{
						rsx_log.warning("Misconfigured surface could not fit a depth buffer. Dropping.");
						layout.zeta_address = 0;
					}
				}
				else if (layout.width * depth_texel_size > layout.zeta_pitch)
				{
					// This is ok, misconfigured raster dimensions, but we're only writing the pitch as determined by the scissor
					corrected_width = layout.zeta_pitch / depth_texel_size;
				}
			}

			if (!color_buffer_unused)
			{
				for (const auto& index : rsx::utility::get_rtt_indexes(layout.target))
				{
					if (layout.color_pitch[index] < minimum_color_pitch)
					{
						if (layout.color_pitch[index] > 64)
						{
							corrected_width = std::min<u16>(corrected_width, layout.color_pitch[index] / color_texel_size);
							layout.color_pitch[index] = color_texel_size;
							pitch_fixups.push_back(&layout.color_pitch[index]);
						}
						else
						{
							rsx_log.warning("Misconfigured surface could not fit color buffer %d. Dropping.", index);
							layout.color_addresses[index] = 0;
						}

						continue;
					}

					if (layout.width * color_texel_size > layout.color_pitch[index])
					{
						// This is ok, misconfigured raster dimensions, but we're only writing the pitch as determined by the scissor
						corrected_width = std::min<u16>(corrected_width, layout.color_pitch[index] / color_texel_size);
					}
				}
			}

			if (corrected_width != umax)
			{
				layout.width = corrected_width;

				for (auto& value : pitch_fixups)
				{
					*value = *value * layout.width;
				}
			}
		}

		if (depth_buffer_unused)
		{
			layout.zeta_address = 0;
		}
		else if (packed_render)
		{
			layout.actual_zeta_pitch = (layout.width * depth_texel_size);
		}
		else
		{
			layout.actual_zeta_pitch = layout.zeta_pitch;
		}

		for (const auto &index : rsx::utility::get_rtt_indexes(layout.target))
		{
			if (color_buffer_unused)
			{
				layout.color_addresses[index] = 0;
				continue;
			}

			if (layout.color_pitch[index] < minimum_color_pitch)
			{
				// Unlike the depth buffer, when given a color target we know it is intended to be rendered to
				rsx_log.warning("Framebuffer setup error: Color target failed pitch check, Pitch=[%d, %d, %d, %d] + %d, target=%d, context=%d",
					layout.color_pitch[0], layout.color_pitch[1], layout.color_pitch[2], layout.color_pitch[3],
					layout.zeta_pitch, static_cast<u32>(layout.target), static_cast<u32>(context));

				// Some games (COD4) are buggy and set incorrect width + AA + pitch combo. Force fit in such scenarios.
				if (layout.color_pitch[index] > 64)
				{
					layout.width = layout.color_pitch[index] / color_texel_size;
				}
				else
				{
					layout.color_addresses[index] = 0;
					continue;
				}
			}

			if (layout.color_addresses[index] == layout.zeta_address)
			{
				rsx_log.warning("Framebuffer at 0x%X has aliasing color/depth targets, color_index=%d, zeta_pitch = %d, color_pitch=%d, context=%d",
					layout.zeta_address, index, layout.zeta_pitch, layout.color_pitch[index], static_cast<u32>(context));

				m_graphics_state.set(rsx::rtt_config_contested);

				if (g_cfg.video.fb_aliasing_bias == framebuffer_aliasing_bias::prefer_color
					&& layout.color_write_enabled[index]
					&& !layout.zeta_write_enabled)
				{
					// Use address for color data
					layout.zeta_address = 0;
				}
				else
				{
					// TODO: Research clearing both depth AND color
					// TODO: If context is creation_draw, deal with possibility of a lost buffer clear
					if (depth_test_enabled || stencil_test_enabled || (!layout.color_write_enabled[index] && layout.zeta_write_enabled))
					{
						// Use address for depth data
						layout.color_addresses[index] = 0;
						continue;
					}
					else
					{
						// Use address for color data
						layout.zeta_address = 0;
					}
				}
			}

			ensure(layout.color_addresses[index]);

			const auto packed_pitch = (layout.width * color_texel_size);
			if (packed_render)
			{
				layout.actual_color_pitch[index] = packed_pitch;
			}
			else
			{
				layout.actual_color_pitch[index] = layout.color_pitch[index];
			}

			m_graphics_state.set(rsx::rtt_config_valid);
		}

		if (!m_graphics_state.test(rsx::rtt_config_valid) && !layout.zeta_address)
		{
			rsx_log.warning("Framebuffer setup failed. Draw calls may have been lost");
			return;
		}

		// At least one attachment exists
		m_graphics_state.set(rsx::rtt_config_valid);

		// Window (raster) offsets
		const auto window_offset_x = regs.window_offset_x();
		const auto window_offset_y = regs.window_offset_y();
		const auto window_clip_width = regs.window_clip_horizontal();
		const auto window_clip_height = regs.window_clip_vertical();

		if (window_offset_x || window_offset_y)
		{
			// Window offset is what affects the raster position!
			// Tested with Turbo: Super stunt squad that only changes the window offset to declare new framebuffers
			// Sampling behavior clearly indicates the addresses are expected to have changed
			if (auto clip_type = regs.window_clip_type())
				rsx_log.error("Unknown window clip type 0x%X", clip_type);

			for (const auto &index : rsx::utility::get_rtt_indexes(layout.target))
			{
				if (layout.color_addresses[index])
				{
					const u32 window_offset_bytes = (layout.actual_color_pitch[index] * window_offset_y) + (color_texel_size * window_offset_x);
					layout.color_addresses[index] += window_offset_bytes;
				}
			}

			if (layout.zeta_address)
			{
				layout.zeta_address += (layout.actual_zeta_pitch * window_offset_y) + (depth_texel_size * window_offset_x);
			}
		}

		if ((window_clip_width && window_clip_width < layout.width) ||
			(window_clip_height && window_clip_height < layout.height))
		{
			rsx_log.error("Unexpected window clip dimensions: window_clip=%dx%d, surface_clip=%dx%d",
				window_clip_width, window_clip_height, layout.width, layout.height);
		}

		layout.aa_mode = aa_mode;
		layout.aa_factors[0] = aa_factor_u;
		layout.aa_factors[1] = aa_factor_v;

		// Log this to frame stats
		if (layout.target != rsx::surface_target::none)
		{
			m_frame_stats.framebuffer_stats.add(layout.width, layout.height, aa_mode);
		}

		// Check if anything has changed
		bool really_changed = false;

		for (u8 i = 0; i < rsx::limits::color_buffers_count; ++i)
		{
			if (m_surface_info[i].address != layout.color_addresses[i])
			{
				really_changed = true;
				break;
			}

			if (layout.color_addresses[i])
			{
				if (m_surface_info[i].width != layout.width ||
					m_surface_info[i].height != layout.height ||
					m_surface_info[i].color_format != layout.color_format ||
					m_surface_info[i].samples != sample_count)
				{
					really_changed = true;
					break;
				}
			}
		}

		if (!really_changed)
		{
			if (layout.zeta_address == m_depth_surface_info.address &&
				layout.depth_format == m_depth_surface_info.depth_format &&
				sample_count == m_depth_surface_info.samples)
			{
				// Same target is reused
				return;
			}
		}

		layout.ignore_change = false;
	}

	void thread::on_framebuffer_options_changed(u32 opt)
	{
		const rsx_state& vd1_r = vd1_halves::b_file(); // vanillad1: X548.3 T2: B's file in modes 3-4 (exec_fb_options runs on B); the global before
		if (m_graphics_state & rsx::rtt_config_dirty)
		{
			// Nothing to do
			return;
		}

		auto set_zeta_write_enabled = [&](bool state)
		{
			if (state == m_framebuffer_layout.zeta_write_enabled)
			{
				return;
			}

			if (m_graphics_state & rsx::zeta_address_is_cyclic)
			{
				m_graphics_state |= rsx::fragment_program_state_dirty;
			}
			m_framebuffer_layout.zeta_write_enabled = state;
		};

		auto evaluate_depth_buffer_state = [&]()
		{
			const bool zeta_write_en = (vd1_r.depth_test_enabled() && vd1_r.depth_write_enabled());
			set_zeta_write_enabled(zeta_write_en);
		};

		auto evaluate_stencil_buffer_state = [&]()
		{
			if (!m_framebuffer_layout.zeta_write_enabled &&
				vd1_r.stencil_test_enabled() &&
				is_depth_stencil_format(m_framebuffer_layout.depth_format))
			{
				// Check if stencil data is modified
				auto mask = vd1_r.stencil_mask();
				bool active_write_op = (vd1_r.stencil_op_zpass() != rsx::stencil_op::keep ||
					vd1_r.stencil_op_fail() != rsx::stencil_op::keep ||
					vd1_r.stencil_op_zfail() != rsx::stencil_op::keep);

				if ((!mask || !active_write_op) && vd1_r.two_sided_stencil_test_enabled())
				{
					mask |= vd1_r.back_stencil_mask();
					active_write_op |= (vd1_r.back_stencil_op_zpass() != rsx::stencil_op::keep ||
						vd1_r.back_stencil_op_fail() != rsx::stencil_op::keep ||
						vd1_r.back_stencil_op_zfail() != rsx::stencil_op::keep);
				}

				set_zeta_write_enabled(mask && active_write_op);
			}
		};

		auto evaluate_color_buffer_state = [&]() -> bool
		{
			const auto mrt_buffers = rsx::utility::get_rtt_indexes(m_framebuffer_layout.target);
			bool any_found = false;

			for (uint i = 0; i < mrt_buffers.size(); ++i)
			{
				if (vd1_r.color_write_enabled(i))
				{
					const auto real_index = mrt_buffers[i];
					m_framebuffer_layout.color_write_enabled[real_index] = true;
					any_found = true;
				}
			}

			on_framebuffer_layout_updated();
			return any_found;
		};

		auto evaluate_depth_buffer_contested = [&]()
		{
			if (m_framebuffer_layout.zeta_address) [[likely]]
			{
				// Nothing to do, depth buffer already exists
				return false;
			}

			// Check if depth read/write is enabled
			if (m_framebuffer_layout.zeta_write_enabled ||
				vd1_r.depth_test_enabled())
			{
				return true;
			}

			// Check if stencil read is enabled
			if (is_depth_stencil_format(m_framebuffer_layout.depth_format) &&
				vd1_r.stencil_test_enabled())
			{
				return true;
			}

			return false;
		};

		switch (opt)
		{
		case NV4097_SET_DEPTH_TEST_ENABLE:
		case NV4097_SET_DEPTH_MASK:
		case NV4097_SET_DEPTH_FUNC:
		{
			evaluate_depth_buffer_state();

			if (m_graphics_state.test(rsx::rtt_config_contested) && evaluate_depth_buffer_contested())
			{
				m_graphics_state.set(rsx::rtt_config_dirty);
			}
			break;
		}
		case NV4097_SET_TWO_SIDED_STENCIL_TEST_ENABLE:
		case NV4097_SET_STENCIL_TEST_ENABLE:
		case NV4097_SET_STENCIL_MASK:
		case NV4097_SET_STENCIL_OP_ZPASS:
		case NV4097_SET_STENCIL_OP_FAIL:
		case NV4097_SET_STENCIL_OP_ZFAIL:
		case NV4097_SET_BACK_STENCIL_MASK:
		case NV4097_SET_BACK_STENCIL_OP_ZPASS:
		case NV4097_SET_BACK_STENCIL_OP_FAIL:
		case NV4097_SET_BACK_STENCIL_OP_ZFAIL:
		{
			// Stencil takes a back seat to depth buffer stuff
			evaluate_depth_buffer_state();

			if (!m_framebuffer_layout.zeta_write_enabled)
			{
				evaluate_stencil_buffer_state();
			}

			if (m_graphics_state.test(rsx::rtt_config_contested) && evaluate_depth_buffer_contested())
			{
				m_graphics_state.set(rsx::rtt_config_dirty);
			}
			break;
		}
		case NV4097_SET_COLOR_MASK:
		case NV4097_SET_COLOR_MASK_MRT:
		{
			if (!m_graphics_state.test(rsx::rtt_config_contested)) [[likely]]
			{
				// Update write masks and continue
				evaluate_color_buffer_state();
			}
			else
			{
				bool old_state = false;
				for (const auto& enabled : m_framebuffer_layout.color_write_enabled)
				{
					if (old_state = enabled; old_state) break;
				}

				const auto new_state = evaluate_color_buffer_state();
				if (!old_state && new_state)
				{
					// Color buffers now in use
					m_graphics_state.set(rsx::rtt_config_dirty);
				}
			}
			break;
		}
		default:
			rsx_log.fatal("Unhandled framebuffer option changed 0x%x", opt);
			break;
		}
	}

	void thread::on_framebuffer_layout_updated()
	{
		const rsx_state& vd1_r = vd1_halves::b_file(); // vanillad1: X548.3 T2: B's file in modes 3-4 (exec_fb_options runs on B); the global before
		if (m_graphics_state.test(rsx::fragment_program_state_dirty))
		{
			return;
		}

		const auto target = vd1_r.surface_color_target();
		if (rsx::utility::get_mrt_buffers_count(target) == current_fragment_program.mrt_buffers_count)
		{
			return;
		}

		m_graphics_state |= rsx::fragment_program_state_dirty;
	}

	bool thread::get_scissor(areau& region, bool clip_viewport)
	{
		if (!m_graphics_state.test(rsx::pipeline_state::scissor_config_state_dirty))
		{
			if (clip_viewport == m_graphics_state.test(rsx::pipeline_state::scissor_setup_clipped))
			{
				// Nothing to do
				return false;
			}
		}

		m_graphics_state.clear(rsx::pipeline_state::scissor_config_state_dirty | rsx::pipeline_state::scissor_setup_clipped);

		u16 x1, x2, y1, y2;

		auto& regs = rsx::back_regs(); // vanillad1: X548.3 S1 G2: the back half's register file
		u16 scissor_x = regs.scissor_origin_x();
		u16 scissor_w = regs.scissor_width();
		u16 scissor_y = regs.scissor_origin_y();
		u16 scissor_h = regs.scissor_height();

		if (clip_viewport)
		{
			u16 raster_x = regs.viewport_origin_x();
			u16 raster_w = regs.viewport_width();
			u16 raster_y = regs.viewport_origin_y();
			u16 raster_h = regs.viewport_height();

			// Get the minimum area between these two
			x1 = std::max(scissor_x, raster_x);
			y1 = std::max(scissor_y, raster_y);
			x2 = std::min(scissor_x + scissor_w, raster_x + raster_w);
			y2 = std::min(scissor_y + scissor_h, raster_y + raster_h);

			m_graphics_state |= rsx::pipeline_state::scissor_setup_clipped;
		}
		else
		{
			x1 = scissor_x;
			x2 = scissor_x + scissor_w;
			y1 = scissor_y;
			y2 = scissor_y + scissor_h;
		}

		if (x2 <= x1 ||
			y2 <= y1 ||
			x1 >= regs.window_clip_horizontal() ||
			y1 >= regs.window_clip_vertical())
		{
			m_graphics_state |= rsx::pipeline_state::scissor_setup_invalid;
			m_graphics_state.clear(rsx::rtt_config_valid);
			return false;
		}

		if (m_graphics_state & rsx::pipeline_state::scissor_setup_invalid)
		{
			m_graphics_state.clear(rsx::pipeline_state::scissor_setup_invalid);
			m_graphics_state.set(rsx::rtt_config_valid);
		}

		std::tie(region.x1, region.y1) = rsx::apply_resolution_scale<false>(resolution_scaling_config, x1, y1, m_framebuffer_layout.width, m_framebuffer_layout.height);
		std::tie(region.x2, region.y2) = rsx::apply_resolution_scale<true>(resolution_scaling_config, x2, y2, m_framebuffer_layout.width, m_framebuffer_layout.height);

		return true;
	}

	rsx::flags32_t thread::get_fragment_program_export_config()
	{
		context* const vd1_b = rsx::back_ctx(); // vanillad1: X548.3 S2.1: taken once (its safety-net check once a call)
		u32 expected_ctrl = 0;

		// Programmable blending
		if (backend_config.supports_programmable_blending)
		{
			expected_ctrl = current_fragment_program.ctrl & RSX_SHADER_CONTROL_PROGRAMMABLE_BLENDING;

			if (m_graphics_state.test(rsx::pipeline_config_dirty))
			{
				evaluate_programmable_blending_state(vd1_b, expected_ctrl); // vanillad1: X548.3 S1
			}
		}

		// Resolve MSAA here if needed
		if (!!(expected_ctrl & RSX_SHADER_CONTROL_PROGRAMMABLE_BLENDING) &&
			REGS(vd1_b)->surface_antialias() != rsx::surface_antialiasing::center_1_sample &&
			backend_config.supports_hw_msaa)
		{
			expected_ctrl |= RSX_SHADER_CONTROL_ROP_MULTISAMPLED;
		}

		// Depth compare
		if (!g_cfg.video.emulate_depth_compare) [[ likely ]]
		{
			return expected_ctrl;
		}

		if (REGS(vd1_b)->current_draw_clause.classify_mode() != primitive_class::polygon)
		{
			return expected_ctrl;
		}

		if (m_framebuffer_layout.zeta_address &&
			REGS(vd1_b)->depth_test_enabled() &&
			REGS(vd1_b)->depth_func() == rsx::comparison_function::equal)
		{
			expected_ctrl |= RSX_SHADER_CONTROL_EMULATE_DEPTH_COMPARE;
		}

		// Resolve MSAA here if needed
		if ((expected_ctrl & (RSX_SHADER_CONTROL_EMULATE_DEPTH_COMPARE | RSX_SHADER_CONTROL_ROP_MULTISAMPLED)) == RSX_SHADER_CONTROL_EMULATE_DEPTH_COMPARE &&
			REGS(vd1_b)->surface_antialias() != rsx::surface_antialiasing::center_1_sample &&
			backend_config.supports_hw_msaa)
		{
			expected_ctrl |= RSX_SHADER_CONTROL_ROP_MULTISAMPLED;
		}

		return expected_ctrl;
	}

	// vanillad1: depth-only draws. RPCS3's NOP fragment program: one instruction, opcode 0, END bit
	// set (analyse_fragment_program's is_nop_shader case).
	alignas(16) static u8 s_nop_fragment_program[16] = { 0x00, 0x01 };

	// vanillad1: a draw that writes no colour (no colour target, or every channel of every bound target
	// masked), can't discard (KIL, alpha test, texture alpha kill, stipple, alpha to coverage) and
	// doesn't export depth ignores its fragment program's output. Destiny (BLUS31181) points such draws
	// at a per-frame constant block holding a clock, which RPCS3 compiled as a new program every tick.
	bool thread::fragment_program_output_is_unused()
	{
		context* const vd1_b = rsx::back_ctx(); // vanillad1: X548.3 S2.1: taken once (its safety-net check once a call)
		const u32 mrt_count = rsx::utility::get_mrt_buffers_count(REGS(vd1_b)->surface_color_target());
		for (u32 i = 0; i < mrt_count; ++i)
		{
			if (REGS(vd1_b)->color_mask_r(i) || REGS(vd1_b)->color_mask_g(i) || REGS(vd1_b)->color_mask_b(i) || REGS(vd1_b)->color_mask_a(i))
			{
				return false;
			}
		}

		if ((REGS(vd1_b)->shader_control() & (CELL_GCM_SHADER_CONTROL_DEPTH_EXPORT | RSX_SHADER_CONTROL_USES_KIL)) ||
			REGS(vd1_b)->alpha_test_enabled() ||
			REGS(vd1_b)->msaa_alpha_to_coverage_enabled() ||
			REGS(vd1_b)->polygon_stipple_enabled())
		{
			return false;
		}

		for (u32 textures_ref = m_fp_original_textures_mask, i = 0; textures_ref; textures_ref >>= 1, ++i)
		{
			if ((textures_ref & 1) && REGS(vd1_b)->fragment_textures[i].enabled() && REGS(vd1_b)->fragment_textures[i].alpha_kill_enabled())
			{
				return false;
			}
		}

		return true;
	}

	namespace
	{
		// vanillad1: X527 FPMRU (live): the last 8 fragment programs by guest address, with the bytes the analysis read. A
		// prefetch whose bytes are equal (the prefix before the start and every instruction slot through END; the inline
		// constant slots skipped, as the analysis, the X302 hash and fragment_program_compare skip them) reuses the analysis,
		// and, when the properties also equal those its last lookup ran with, seeds the program hint with the program that
		// lookup found (the same map entry search_fragment_program would find). A state change after the prefetch still runs
		// get_current_fragment_program, whose invalidate_fragment_program drops a hint whose properties differ. Never cached:
		// FPSCAN's long scans, the NOP substitute. FPMRU=2: check mode (stock analysis and lookup, differences counted).
		struct vd1_fp_props_t
		{
			decltype(RSXFragmentProgram::ucode_length) ucode_length{};
			decltype(RSXFragmentProgram::ctrl) ctrl{};
			decltype(RSXFragmentProgram::texture_state) texture_state{};
			decltype(RSXFragmentProgram::texcoord_control_mask) texcoord_control_mask{};
			decltype(RSXFragmentProgram::two_sided_lighting) two_sided_lighting{};
			decltype(RSXFragmentProgram::mrt_buffers_count) mrt_buffers_count{};

			static vd1_fp_props_t of(const RSXFragmentProgram& p)
			{
				vd1_fp_props_t r;
				r.ucode_length = p.ucode_length;
				r.ctrl = p.ctrl;
				r.texture_state = p.texture_state;
				r.texcoord_control_mask = p.texcoord_control_mask;
				r.two_sided_lighting = p.two_sided_lighting;
				r.mrt_buffers_count = p.mrt_buffers_count;
				return r;
			}

			bool operator==(const vd1_fp_props_t& o) const
			{
				return ucode_length == o.ucode_length && ctrl == o.ctrl && texture_state == o.texture_state &&
					texcoord_control_mask == o.texcoord_control_mask && two_sided_lighting == o.two_sided_lighting &&
					mrt_buffers_count == o.mrt_buffers_count;
			}
		};

		struct vd1_fpmru_t
		{
			u32 addr = 0;
			std::vector<u8> bytes;
			program_hash_util::fragment_program_utils::fragment_program_metadata meta{};
			void* prog = nullptr;
			vd1_fp_props_t props{};
		};

		// vanillad1: X527 VPHINT (live, with E20 on): E20's entries also keep the program the last lookup found for their
		// words and the properties it ran with (vertex_program_compare::compare_properties' fields); an E20 hit with equal
		// properties seeds the vertex hint, so search_vertex_program's hash and compare are skipped. E20's word compare
		// covers the map key's data, jump table and mask. VPHINT=2: check mode.
		struct vd1_vp_entry
		{
			u32 entry = umax;
			u32 base_address = 0;
			std::vector<u32> raw;
			std::vector<u32> data;
			std::set<u32> jump_table;
			bit_set<rsx::max_vertex_program_instructions> instruction_mask;
			program_hash_util::vertex_program_utils::vertex_program_metadata metadata{};
			void* prog = nullptr;
			u32 out_mask = 0, ctrl = 0;
			decltype(RSXVertexProgram::texture_state) tex{};
			u32 vd1_id = 0; // vanillad1: X536 PREC: this entry's content identity (never reused while records live), 0 = none
		};

		// vanillad1: X536 PREC (live SP60): a fragment program's content identity, made in prefetch_fragment_program. 256 sets
		// of 4 candidates (X536 record r2; 256 direct-mapped before), the set chosen by the first 16 ucode bytes (X536 record: no longer the shader control word); a candidate holds the bytes its analysis
		// read (the prefix before the start and every instruction slot through END) and that analysis. One slot-by-slot compare
		// (the inline constant slots skipped, as the analysis, the X302 hash and fragment_program_compare skip them) takes the
		// candidate's metadata and its identity, and the analysis pass is not run (SP60=1; SP60=2 runs it and compares). X536
		// record: a candidate miss takes the identity the by-content table (fpi) holds for those bytes, else a new one.
		struct vd1_fpcand_t
		{
			u32 id = 0; // 0 = empty
			std::vector<u8> bytes;
			program_hash_util::fragment_program_utils::fragment_program_metadata meta{};
		};

		// vanillad1: X536 PREC: a referenced fragment unit's inputs to get_current_fragment_program: the five texture register
		// words it reads (X536 record: FORMAT, ADDRESS, CONTROL0, CONTROL1, FILTER in regs[1..5]; regs[0], [6..8] stay 0) and
		// the descriptor fields that function reads (image type, format class, samples, cyclic, texcoord transform, format_ex).
		// Interned to a small identity: equal inputs, one identity while its entry lives.
		struct vd1_unit_in_t
		{
			u32 regs[9];
			u32 cls;      // image_type | format_class << 8 | samples << 16 | is_cyclic_reference << 24; 0xffffffff = no descriptor
			u32 xform[11]; // texcoord_xform (41 packed bytes), zero padded
			u32 fex[2];   // format_ex.features, format_ex.texel_remap_control
			u32 unit;

			bool operator==(const vd1_unit_in_t& o) const { return std::memcmp(this, &o, sizeof(*this)) == 0; }
		};
		static_assert(sizeof(vd1_unit_in_t) == 24 * sizeof(u32));

		struct vd1_unit_intern_t
		{
			struct entry_t
			{
				u32 id = 0; // 0 = empty
				u64 hash = 0;
				vd1_unit_in_t in{};
			};
			std::array<entry_t, 1024> e{}; // 256 sets x 4 ways
			std::array<u8, 256> way{};
			std::array<vd1_unit_in_t, 16> last_in{}; // per unit: the inputs it had at its last identity
			std::array<u32, 16> last_id{};
		};

		// vanillad1: X536 record (r2): an E20 program's content (its entry point, base address and the raw words E20 compares)
		// and the identity it was given
		struct vd1_vpi_t
		{
			u32 id = 0; // 0 = empty
			u32 entry = 0;
			u32 base = 0;
			u64 hash = 0;
			std::vector<u32> raw;
		};

		struct vd1_prog_cache_t
		{
			std::array<vd1_fpmru_t, 256> fp{}; // X527 build 7: direct-mapped by address (build 6's 8 slots hit 0.1 %)
			s32 fp_cur = -1;               // the entry of the last prefetch's bytes, -1 none
			void* fp_would = nullptr;      // check mode: the hint a seed would have set
			vd1_fp_props_t fp_would_props{};
			u32 fp_changed = 0;            // a slot's address seen again with other bytes
			std::array<vd1_vp_entry, 16> vp{};
			u32 vp_next = 0;
			vd1_vp_entry* vp_cur = nullptr;
			void* vp_would = nullptr;
			u32 vp_would_out = 0, vp_would_ctrl = 0;
			decltype(RSXVertexProgram::texture_state) vp_would_tex{};
			u32 fp_hit = 0, fp_miss = 0, fp_seed = 0, fp_bad = 0, vp_seed = 0, vp_bad = 0;
			// vanillad1: X536 PREC
			// X536 record (r2): 1,024 candidates, 256 sets of 4 ways (were 256 direct-mapped: 147k of 158k misses a 10 s at the
			// plaza went into an occupied slot, each one a second analysis pass); the set is build 1's slot index
			std::array<vd1_fpcand_t, 1024> fpc{};
			std::array<u8, 256> fpc_way{};
			// vanillad1: X536 record: the fragment identities by content (2,048 entries, 512 sets of 4 ways, chosen by the
			// analysis' X302 hash, start and length): a candidate miss whose bytes were seen before takes their identity back
			// instead of a new one (build 1 made a new identity at every candidate miss: 138k a 10 s at the plaza)
			std::array<vd1_fpcand_t, 2048> fpi{};
			std::array<u8, 512> fpi_way{};
			// vanillad1: X536 record (r2): the vertex identities by content (1,024 entries, 256 sets of 4 ways): an E20 miss whose
			// program was in E20 before (its 16 entries turn over: 58k new vertex identities a 10 s at the plaza) takes its
			// identity back
			std::array<vd1_vpi_t, 1024> vpi{};
			std::array<u8, 256> vpi_way{};
			vd1_unit_intern_t units{};
			u32 next_id = 2;               // identities of every kind; 1 = the NOP substitute; never reused
			bool exhausted = false;        // vanillad1: X536 record: next_id reached its limit: no identity is issued again (0 = not keyed)
			vd1_vp_entry* vp_lent = nullptr; // the E20 entry whose data and jump table current_vertex_program holds (swapped in)
		};

		vd1_prog_cache_t& vd1_pc()
		{
			static auto* s = new vd1_prog_cache_t(); // the RSX thread only; never freed (as E20's array was)
			return *s;
		}

		u32 vd1_fpmru_slot(u32 addr)
		{
			return ((addr >> 4) ^ (addr >> 12) ^ (addr >> 20)) & 255u;
		}

		bool vd1_fpmru_match(const void* ptr, const vd1_fpmru_t& e)
		{
			const u32 start = e.meta.program_start_offset;
			const u8* g = static_cast<const u8*>(ptr);
			const u8* c = e.bytes.data();
			if (start && std::memcmp(g, c, start) != 0)
			{
				return false;
			}
			for (u32 off = start, end = start + e.meta.program_ucode_length; off < end; off += 16)
			{
				if (std::memcmp(g + off, c + off, 16) != 0)
				{
					return false;
				}
				if (program_hash_util::fragment_program_utils::is_any_src_constant(v128::loadu(g, off / 16)))
				{
					off += 16; // the inline constant: free to differ
				}
			}
			return true;
		}

		// vanillad1: X536 PREC: a new identity (never 1), or 0 = "not keyed". X536 record: once the counter reaches its limit no
		// identity is issued again for the rest of the session (no restart: an identity still held by a candidate, the
		// by-content table, a unit entry, an E20 entry or a record could otherwise be issued for other content). Every holder
		// reads 0 as empty / unknown and the backend's key refuses it, so from then on nothing is keyed or stored.
		u32 vd1_prec_new_id(vd1_prog_cache_t& pc)
		{
			if (pc.exhausted || pc.next_id >= 0xffffff00u) [[unlikely]]
			{
				if (!pc.exhausted)
				{
					pc.exhausted = true;
					rsx_log.warning("vanillad1: PREC: the record's identities are exhausted: the record is off for the rest of the session");
				}
				return 0;
			}
			return pc.next_id++;
		}

		// vanillad1: X536 PREC: the candidate's bytes against the guest's, one 16-byte slot at a time from the start of the
		// block: every slot the candidate's analysis read (the prefix, then each instruction through END), the slot after an
		// instruction that reads an inline constant skipped. It stops at the first slot that differs, so it reads no guest slot
		// the stock analysis of these guest bytes would not read (a differing prefix or instruction slot is one the analysis
		// reads too, and equal instructions skip the same constant slots and end at the same END).
		bool vd1_fpcand_match(const void* ptr, const vd1_fpcand_t& c)
		{
			const u32 start = c.meta.program_start_offset;
			const u32 end = start + c.meta.program_ucode_length;
			if (c.bytes.size() < end)
			{
				return false;
			}
			const u8* g = static_cast<const u8*>(ptr);
			const u8* b = c.bytes.data();
			for (u32 off = 0; off < start; off += 16)
			{
				if (std::memcmp(g + off, b + off, 16) != 0)
				{
					return false;
				}
			}
			for (u32 off = start; off < end; off += 16)
			{
				if (std::memcmp(g + off, b + off, 16) != 0)
				{
					return false;
				}
				if (program_hash_util::fragment_program_utils::is_any_src_constant(v128::loadu(b, off / 16)))
				{
					off += 16; // the inline constant: free to differ
				}
			}
			return true;
		}

		// vanillad1: X536 record: the first 16 ucode bytes only (the shader control word is no input of the analysis; with it in
		// the index one program under two control words took two slots)
		u32 vd1_fpcand_slot(const void* ptr)
		{
			u32 w[4];
			std::memcpy(w, ptr, sizeof(w));
			u64 h = 0xC2B2AE3D27D4EB4Full;
			for (u32 v : w) h = (h ^ v) * 0x100000001B3ull;
			return static_cast<u32>((h ^ (h >> 29) ^ (h >> 47)) & 255);
		}

		// vanillad1: X536 record: the by-content table's set for an analysis (its X302 hash, start and length)
		u32 vd1_fpi_set(const program_hash_util::fragment_program_utils::fragment_program_metadata& m)
		{
			u64 h = static_cast<u64>(m.ucode_hash) ^ (u64{m.program_start_offset} * 0x9E3779B97F4A7C15ull) ^
				(u64{m.program_ucode_length} * 0xC2B2AE3D27D4EB4Full);
			h ^= h >> 31;
			return static_cast<u32>((h ^ (h >> 17)) & 511);
		}

		u64 vd1_hash_words(const u32* w, usz count)
		{
			u64 h = 0xcbf29ce484222325ull;
			for (usz i = 0; i < count; i++) h = (h ^ w[i]) * 0x100000001b3ull;
			return h ^ (h >> 31);
		}

		// vanillad1: X536 record (r2): the identity of an E20 entry's content. Exact for E20's own reason (X302): the analysis
		// depends only on the entry point and the words it walked, which are the entry's raw words from its base address; equal
		// (entry, base, raw) is equal content, so an earlier identity for them names this program. Else a new identity, filed
		// here (0 once the identities are exhausted: nothing filed, the caller's identity 0 = not keyed). born: a new one.
		u32 vd1_vp_ident(vd1_prog_cache_t& pc, const vd1_vp_entry& v, bool& born)
		{
			const u64 h = vd1_hash_words(v.raw.data(), v.raw.size()) ^ (u64{v.entry} * 0x9E3779B97F4A7C15ull) ^
				(u64{v.base_address} * 0xC2B2AE3D27D4EB4Full);
			const u32 set = static_cast<u32>((h ^ (h >> 23)) & 255);
			u32 pick = 4;
			for (u32 w = 0; w < 4; w++)
			{
				const auto& c = pc.vpi[set * 4 + w];
				if (c.id && c.hash == h && c.entry == v.entry && c.base == v.base_address && c.raw == v.raw)
				{
					return c.id;
				}
				if (!c.id && pick == 4) pick = w;
			}
			const u32 id = vd1_prec_new_id(pc);
			if (id)
			{
				if (pick == 4) pick = pc.vpi_way[set]++ & 3;
				auto& c = pc.vpi[set * 4 + pick];
				c.id = id;
				c.entry = v.entry;
				c.base = v.base_address;
				c.hash = h;
				c.raw = v.raw;
				born = true;
			}
			return id;
		}

		bool vd1_meta_equal(const program_hash_util::fragment_program_utils::fragment_program_metadata& a,
			const program_hash_util::fragment_program_utils::fragment_program_metadata& b)
		{
			return a.program_start_offset == b.program_start_offset && a.program_ucode_length == b.program_ucode_length &&
				a.program_constants_buffer_length == b.program_constants_buffer_length &&
				a.referenced_textures_mask == b.referenced_textures_mask && a.bx2_texture_reads_mask == b.bx2_texture_reads_mask &&
				a.has_pack_instructions == b.has_pack_instructions && a.has_branch_instructions == b.has_branch_instructions &&
				a.is_nop_shader == b.is_nop_shader && a.ucode_hash == b.ucode_hash && a.vd1_long_scan == b.vd1_long_scan;
		}
	}

	void thread::vd1_prog_note(const void* vertex_program, const void* fragment_program)
	{
		auto& pc = vd1_pc();
		if (pc.fp_cur >= 0 && fragment_program)
		{
			if (pc.fp_would && pc.fp_would != fragment_program && pc.fp_would_props == vd1_fp_props_t::of(current_fragment_program)) pc.fp_bad++;
			auto& e = pc.fp[pc.fp_cur];
			e.prog = const_cast<void*>(fragment_program);
			e.props = vd1_fp_props_t::of(current_fragment_program);
		}
		if (pc.vp_cur && vertex_program)
		{
			if (pc.vp_would && pc.vp_would != vertex_program && pc.vp_would_out == current_vertex_program.output_mask &&
				pc.vp_would_ctrl == current_vertex_program.ctrl && pc.vp_would_tex == current_vertex_program.texture_state)
				pc.vp_bad++; // a state change after the prefetch is not a miss: real mode's invalidate drops that seed too
			pc.vp_cur->prog = const_cast<void*>(vertex_program);
			pc.vp_cur->out_mask = current_vertex_program.output_mask;
			pc.vp_cur->ctrl = current_vertex_program.ctrl;
			pc.vp_cur->tex = current_vertex_program.texture_state;
		}
		pc.fp_would = nullptr;
		pc.vp_would = nullptr;
	}

	void thread::prefetch_fragment_program()
	{
		if (!m_graphics_state.test(rsx::pipeline_state::fragment_program_ucode_dirty))
		{
			return;
		}

		m_graphics_state.clear(rsx::pipeline_state::fragment_program_ucode_dirty);

		// Request for update of fragment constants if the program block is invalidated
		m_graphics_state |= rsx::pipeline_state::fragment_constants_dirty;

		auto& regs = rsx::back_regs(); // vanillad1: X548.3 S1 G2: the back half's register file
		const auto [program_offset, program_location] = regs.shader_program_address();
		const auto prev_textures_reference_mask = current_fp_metadata.referenced_textures_mask;

		auto data_ptr = vm::base(rsx::get_address(program_offset, program_location));

		// vanillad1: start scan cap (X301.1). Live switch FPSCAN: 0 = the stock scan, however long. 1 = a register that
		// points at no program within vd1_fp_scan_cap instructions is the NOP program when the draw ignores the
		// program's output (the result those draws had anyway, without the scan); a draw that uses the output gets
		// the stock scan. 2 = the NOP program for every such draw.
		const u32 vd1_fpscan = vd1::live(vd1::lf::FPSCAN);
		// vanillad1: X527 FPMRU (see vd1_fpmru_t)
		auto& vd1_p = vd1_pc();
		const u32 vd1_mru = vd1::live(vd1::lf::FPMRU);
		const u32 vd1_addr = rsx::get_address(program_offset, program_location);
		vd1_p.fp_cur = -1;
		vd1_p.fp_would = nullptr;
		if (vd1_mru)
		{
			const u32 vd1_slot = vd1_fpmru_slot(vd1_addr);
			if (!vd1_p.fp[vd1_slot].bytes.empty() && vd1_p.fp[vd1_slot].addr == vd1_addr)
			{
				vd1_p.fp_cur = static_cast<s32>(vd1_slot);
			}
		}
		const bool vd1_mru_hit = vd1_p.fp_cur >= 0 && vd1_fpmru_match(data_ptr, vd1_p.fp[vd1_p.fp_cur]);

		// vanillad1: X536 PREC (live SP60, vd1_fpcand_t): the content identity's candidate, compared once
		const u32 vd1_prec = vd1::live(vd1::lf::SP60);
		m_vd1_prec_fp_ident = 0;
		vd1_fpcand_t* vd1_cand = nullptr;
		bool vd1_cand_hit = false;
		if (vd1_prec)
		{
			// vanillad1: X536 record (r2): 4 ways; a miss's store goes to a free way, else the set's next in turn
			const u32 vd1_cset = vd1_fpcand_slot(data_ptr);
			vd1_fpcand_t* vd1_free = nullptr;
			for (u32 w = 0; w < 4 && !vd1_cand_hit; w++)
			{
				auto& c = vd1_p.fpc[vd1_cset * 4 + w];
				if (c.id && vd1_fpcand_match(data_ptr, c))
				{
					vd1_cand = &c;
					vd1_cand_hit = true;
				}
				else if (!c.id && !vd1_free)
				{
					vd1_free = &c;
				}
			}
			m_vd1_prec_fp_stats[vd1_cand_hit ? 0 : 1]++;
			if (!vd1_cand_hit)
			{
				m_vd1_prec_fp_stats[vd1_free ? 4 : 3]++; // vanillad1: X536 record: a miss into a full set (an eviction) / a free way
				vd1_cand = vd1_free ? vd1_free : &vd1_p.fpc[vd1_cset * 4 + (vd1_p.fpc_way[vd1_cset]++ & 3)];
			}
		}

		if (vd1_cand_hit && vd1_prec == 1)
		{
			// vanillad1: X536 PREC: the candidate's analysis; FPMRU keeps no entry for this prefetch (its slot is not these bytes)
			current_fp_metadata = vd1_cand->meta;
			vd1_p.fp_cur = -1;
		}
		else if (vd1_mru_hit && vd1_mru == 1)
		{
			current_fp_metadata = vd1_p.fp[vd1_p.fp_cur].meta;
			vd1_p.fp_hit++;
		}
		else
		{
			current_fp_metadata = program_hash_util::fragment_program_utils::analyse_fragment_program(data_ptr, vd1_fpscan != 0);
			if (vd1_mru_hit)
			{
				vd1_p.fp_hit++;
				if (!vd1_meta_equal(current_fp_metadata, vd1_p.fp[vd1_p.fp_cur].meta)) vd1_p.fp_bad++; // check mode
			}
			else if (vd1_mru && current_fp_metadata.vd1_long_scan)
			{
				if (vd1_p.fp_cur >= 0) vd1_p.fp[vd1_p.fp_cur].bytes.clear(); // never cached: FPSCAN's path stays stock
				vd1_p.fp_cur = -1;
			}
			else if (vd1_mru)
			{
				vd1_p.fp_miss++;
				if (vd1_p.fp_cur >= 0) vd1_p.fp_changed++; // the same address, other bytes
				vd1_p.fp_cur = static_cast<s32>(vd1_fpmru_slot(vd1_addr));
				auto& e = vd1_p.fp[vd1_p.fp_cur];
				const auto* p = static_cast<const u8*>(data_ptr);
				e.addr = vd1_addr;
				e.meta = current_fp_metadata;
				e.prog = nullptr;
				e.bytes.assign(p, p + current_fp_metadata.program_start_offset + current_fp_metadata.program_ucode_length);
			}
		}

		// vanillad1: X536 PREC: check mode compares the candidate's analysis with this one; a miss (or a differing candidate)
		// stores these bytes and their analysis under the identity the by-content table holds for them (X536 record), else a
		// new one (0 once the identities are exhausted: the candidate is then empty). A long scan (FPSCAN's, X301.1) is never a candidate.
		if (vd1_cand && !(vd1_cand_hit && vd1_prec == 1))
		{
			if (vd1_cand_hit && !vd1_meta_equal(current_fp_metadata, vd1_cand->meta))
			{
				m_vd1_prec_fp_stats[2]++;
				vd1_cand_hit = false;
			}

			if (!vd1_cand_hit)
			{
				if (current_fp_metadata.vd1_long_scan)
				{
					vd1_cand = nullptr;
				}
				else
				{
					// vanillad1: X536 record: the identity by content. These bytes' own analysis has just run, so a by-content
					// entry with an equal analysis (start, length, X302 hash and the rest) covers exactly the slots that
					// analysis read; the slot-by-slot compare then proves the bytes equal (constants skipped) and the old
					// identity names this content. Not found: a new identity, filed by content (round-robin in its set).
					const auto* p = static_cast<const u8*>(data_ptr);
					const u32 fpi_set = vd1_fpi_set(current_fp_metadata);
					u32 id = 0;
					for (u32 w = 0; w < 4 && !id; w++)
					{
						const auto& e = vd1_p.fpi[fpi_set * 4 + w];
						if (e.id && vd1_meta_equal(e.meta, current_fp_metadata) && vd1_fpcand_match(data_ptr, e))
						{
							id = e.id;
						}
					}
					if (id)
					{
						m_vd1_prec_fp_stats[5]++;
					}
					else
					{
						id = vd1_prec_new_id(vd1_p);
						m_vd1_prec_fp_stats[6]++;
						if (id) // 0: the identities are exhausted: nothing filed, the candidate left empty (id 0), the prefetch's identity 0
						{
							m_vd1_prec_fp_born = true;
							auto& e = vd1_p.fpi[fpi_set * 4 + (vd1_p.fpi_way[fpi_set]++ & 3)];
							e.id = id;
							e.meta = current_fp_metadata;
							e.bytes.assign(p, p + current_fp_metadata.program_start_offset + current_fp_metadata.program_ucode_length);
						}
					}
					vd1_cand->id = id;
					vd1_cand->meta = current_fp_metadata;
					vd1_cand->bytes.assign(p, p + current_fp_metadata.program_start_offset + current_fp_metadata.program_ucode_length);
				}
			}
		}

		bool vd1_capped = vd1_fpscan != 0 && current_fp_metadata.vd1_long_scan;
		auto& vd1_fs = m_vd1_fpscan;
		vd1_fs.prefetch++;
		vd1_fs.longscan += current_fp_metadata.vd1_long_scan;
		if (vd1_capped)
		{
			m_fp_original_textures_mask = 0;
			if (vd1_fpscan == 1 && !fragment_program_output_is_unused())
			{
				current_fp_metadata = program_hash_util::fragment_program_utils::analyse_fragment_program(data_ptr);
				vd1_capped = false;
				vd1_fs.full++;
			}
			else
			{
				vd1_fs.capped++;
			}
		}

		if (!(++vd1_fs.ticks & 0xff))
		{
			const u64 now = get_system_time() / 1000;
			if (!vd1_fs.last_ms)
			{
				vd1_fs.last_ms = now;
			}
			else if (now - vd1_fs.last_ms >= 10000)
			{
				rsx_log.notice("vanillad1: fp scan 10s: FPSCAN=%u prefetch=%u long=%u capped=%u full=%u dirty by: set=%u flip=%u write=%u; "
					"FPMRU=%u hits %u misses %u (same address, other bytes %u) seeds %u bad %u; VPHINT=%u seeds %u bad %u",
					vd1_fpscan, vd1_fs.prefetch, vd1_fs.longscan, vd1_fs.capped, vd1_fs.full, vd1_fs.by_set, vd1_fs.by_flip, vd1_fs.by_write,
					vd1_mru, vd1_p.fp_hit, vd1_p.fp_miss, vd1_p.fp_changed, vd1_p.fp_seed, vd1_p.fp_bad, vd1::live(vd1::lf::VPHINT), vd1_p.vp_seed, vd1_p.vp_bad);
				vd1_fs = {};
				vd1_p.fp_hit = vd1_p.fp_miss = vd1_p.fp_changed = vd1_p.fp_seed = vd1_p.fp_bad = vd1_p.vp_seed = vd1_p.vp_bad = 0;
				vd1_fs.last_ms = now;

#ifdef __linux__
				// vanillad1 (X550 R3): the training build's periodic profile write (see the declaration)
				if (__llvm_profile_write_file)
				{
					static const u64 s_dump_ms = []() -> u64
					{
						const char* e = ::getenv("VANILLAD1_PGO_DUMP_S");
						const long n = e ? std::strtol(e, nullptr, 10) : 0;
						return n > 0 ? static_cast<u64>(n < 10 ? 10 : n) * 1000 : 0;
					}();
					static u64 s_dump_last = now;

					if (s_dump_ms && now - s_dump_last >= s_dump_ms)
					{
						s_dump_last = now;
						const u64 t0 = get_system_time();
						const int rc = __llvm_profile_write_file();
						rsx_log.warning("vanillad1: x550 pgo: the profile written (rc %d, %u ms; VANILLAD1_PGO_DUMP_S=%u)", rc,
							static_cast<u32>((get_system_time() - t0) / 1000), static_cast<u32>(s_dump_ms / 1000));
					}
				}
#endif

				// vanillad1 (X466.2): the SPU return shortcut's lookups (VANILLAD1_SPU_MIRROR_STATS=1; unlocked counters)
				if (const u64 hits = std::exchange(vd1::g_spu_mirror_stats[0], 0), misses = std::exchange(vd1::g_spu_mirror_stats[1], 0); hits | misses)
				{
					rsx_log.notice("vanillad1: spu mirror 10s hits=%u misses=%u", hits, misses);
				}

				// vanillad1 (X550 R1): the SPU recompiler's check counters (SP90=2: the insertion masks on $sp)
				if (const u64 masks = std::exchange(vd1::g_spu_x550_stats[0], 0), unal = vd1::g_spu_x550_stats[1]; masks | unal) // [1]: a running total, never reset
				{
					rsx_log.notice("vanillad1: x550 spu 10s: SPUMASK check: masks on $sp %u, $sp not a multiple of 16 %u (a running total)", masks, unal);
				}

				// vanillad1 (X550 R1a): the entry memo's check (SP89=2): "wrong" must stay 0
				if (const u64 ent = std::exchange(vd1::g_spu_x550_stats[2], 0), hit = std::exchange(vd1::g_spu_x550_stats[3], 0), wrong = vd1::g_spu_x550_stats[4]; ent | hit | wrong) // [4]: a running total, never reset
				{
					rsx_log.notice("vanillad1: x550 spu 10s: SPUENT check: entries with a memo %u, memo said unchanged %u, of those the real check failed %u (a running total)", ent, hit, wrong);
				}
			}
		}

		// vanillad1: depth-only draws that ignore the program's output key and compile the NOP program.
		// total_length keeps covering the real ucode, so writes to it still trigger a new prefetch.
		const u32 real_total_length = vd1_capped ? program_hash_util::fragment_program_utils::vd1_fp_scan_cap * 16 :
			current_fp_metadata.program_ucode_length + current_fp_metadata.program_start_offset;
		if (!vd1_capped)
		{
			m_fp_original_textures_mask = current_fp_metadata.referenced_textures_mask;
		}
		m_fp_nop_substituted = fragment_program_output_is_unused();
		if (m_fp_nop_substituted || vd1_capped)
		{
			data_ptr = s_nop_fragment_program;
			current_fp_metadata = program_hash_util::fragment_program_utils::analyse_fragment_program(data_ptr);
		}

		// vanillad1: X536 PREC: this prefetch's identity: the NOP substitute's fixed one, else the candidate's (0 = unknown: off,
		// or a long scan; the record is then not used for this program)
		if (vd1_prec)
		{
			m_vd1_prec_fp_ident = (m_fp_nop_substituted || vd1_capped) ? 1u : (vd1_cand ? vd1_cand->id : 0u);
		}

		current_fragment_program.data = (static_cast<u8*>(data_ptr) + current_fp_metadata.program_start_offset);
		current_fragment_program.offset = program_offset + current_fp_metadata.program_start_offset;
		current_fragment_program.ucode_length = current_fp_metadata.program_ucode_length;
		current_fragment_program.ucode_hash = vd1::live(vd1::lf::E21) ? current_fp_metadata.ucode_hash : 0; // vanillad1: fragment hash (X302)
		current_fragment_program.total_length = real_total_length;
		current_fragment_program.texture_state.import(current_fp_texture_state, current_fp_metadata.referenced_textures_mask);
		current_fragment_program.valid = true;

		if (!m_graphics_state.test(rsx::pipeline_state::fragment_program_state_dirty))
		{
			// Verify current texture state is valid
			for (u32 textures_ref = current_fp_metadata.referenced_textures_mask, i = 0; textures_ref; textures_ref >>= 1, ++i)
			{
				if (!(textures_ref & 1)) continue;

				if (m_textures_dirty[i])
				{
					m_graphics_state |= rsx::pipeline_state::fragment_program_state_dirty;
					break;
				}
			}
		}

		if (!m_graphics_state.test(rsx::pipeline_state::fragment_program_state_dirty) &&
			(prev_textures_reference_mask != current_fp_metadata.referenced_textures_mask))
		{
			// If different textures are used, upload their coefficients.
			// The texture parameters transfer routine is optimized and only writes data for textures consumed by the ucode.
			m_graphics_state |= rsx::pipeline_state::fragment_texture_state_dirty;
		}

		// vanillad1: X527 FPMRU: the seed (the NOP substitute is not these bytes: no entry for it)
		if (vd1_p.fp_cur >= 0)
		{
			auto& e = vd1_p.fp[vd1_p.fp_cur];
			if (m_fp_nop_substituted || vd1_capped)
			{
				vd1_p.fp_cur = -1;
			}
			else if (vd1_mru_hit && e.prog && e.props == vd1_fp_props_t::of(current_fragment_program))
			{
				if (vd1_mru == 1)
				{
					rsx::program_cache_hint_t::cache_fragment_program(&m_program_cache_hint, current_fragment_program, e.prog);
					vd1_p.fp_seed++;
				}
				else
				{
					vd1_p.fp_would = e.prog; // check mode: compared with the lookup's own answer in vd1_prog_note
					vd1_p.fp_would_props = e.props;
				}
			}
		}
	}

	void thread::prefetch_vertex_program()
	{
		if (!m_graphics_state.test(rsx::pipeline_state::vertex_program_ucode_dirty))
		{
			return;
		}

		m_graphics_state.clear(rsx::pipeline_state::vertex_program_ucode_dirty);

		// Reload transform constants unconditionally for now
		m_graphics_state |= rsx::pipeline_state::transform_constants_dirty;

		auto& regs = rsx::back_regs(); // vanillad1: X548.3 S1 G2: the back half's register file
		const u32 transform_program_start = regs.transform_program_start();

		// vanillad1: X536 PREC: an E20 hit under SP60 swaps the entry's data and jump table in instead of copying them (the jump
		// table is a std::set: a copy allocates every node). Before anything here touches current_vertex_program's buffers, the
		// entry they belong to gets them back: the content is the entry's own (nothing but this function writes those two
		// fields of current_vertex_program), so the entry is whole again and current_vertex_program holds its own buffers.
		auto& vd1_p = vd1_pc();
		if (vd1_p.vp_lent)
		{
			std::swap(vd1_p.vp_lent->data, current_vertex_program.data);
			std::swap(vd1_p.vp_lent->jump_table, current_vertex_program.jump_table);
			vd1_p.vp_lent = nullptr;
		}
		const u32 vd1_prec = vd1::live(vd1::lf::SP60);
		m_vd1_prec_vp_ident = 0;

		current_vertex_program.data.reserve(512 * 4);
		current_vertex_program.jump_table.clear();

		// vanillad1: vertex program cache (X302): the analysis depends only on the entry point and the words it walked, so an
		// exact match of those words repeats its result. ~65 % of the game's program switches hit 16 entries.
		// (vd1_vp_entry: with FPMRU above; X527 VPHINT adds the program its last lookup found)
		auto* s_vd1_vp_cache = &vd1_p.vp;
		u32& s_vd1_vp_next = vd1_p.vp_next;
		vd1_p.vp_cur = nullptr;
		vd1_p.vp_would = nullptr;

		const bool vd1_vp_on = vd1::live(vd1::lf::E20) != 0;
		bool vd1_vp_hit = false;
		if (vd1_vp_on)
		{
			for (auto& e : *s_vd1_vp_cache)
			{
				if (e.entry == transform_program_start &&
					std::memcmp(regs.transform_program.data() + (e.base_address * 4), e.raw.data(), e.raw.size() * sizeof(u32)) == 0)
				{
					current_vertex_program.base_address = e.base_address;
					current_vertex_program.entry = e.entry;
					if (vd1_prec)
					{
						// vanillad1: X536 PREC: the entry's identity (made here for an entry stored while SP60 was off)
						if (!e.vd1_id)
						{
							// X536 record (r2): by content (0 once exhausted: the identity below is then 0, not keyed)
							bool born = false;
							e.vd1_id = vd1_vp_ident(vd1_p, e, born);
							m_vd1_prec_vp_born = m_vd1_prec_vp_born || born; // vanillad1: X536 record: the miss diagnostic
						}
						m_vd1_prec_vp_ident = e.vd1_id;
					}
					if (vd1_prec == 1)
					{
						// vanillad1: X536 PREC: swapped in, given back at the next prefetch (above)
						std::swap(current_vertex_program.data, e.data);
						std::swap(current_vertex_program.jump_table, e.jump_table);
						vd1_p.vp_lent = &e;
					}
					else
					{
						current_vertex_program.data = e.data;
						current_vertex_program.jump_table = e.jump_table;
					}
					current_vertex_program.instruction_mask = e.instruction_mask;
					current_vp_metadata = e.metadata;
					vd1_vp_hit = true;
					vd1_p.vp_cur = &e;
					break;
				}
			}
		}

		if (!vd1_vp_hit)
		{
			current_vp_metadata = program_hash_util::vertex_program_utils::analyse_vertex_program
			(
				regs.transform_program.data(),  // Input raw block
				transform_program_start,                    // Address of entry point
				current_vertex_program                      // [out] Program object
			);

			if (vd1_vp_on)
			{
				auto& e = (*s_vd1_vp_cache)[s_vd1_vp_next];
				s_vd1_vp_next = (s_vd1_vp_next + 1) % ::size32(*s_vd1_vp_cache);
				const u32* raw = regs.transform_program.data() + (current_vertex_program.base_address * 4);
				e.entry = transform_program_start;
				e.base_address = current_vertex_program.base_address;
				e.raw.assign(raw, raw + (current_vp_metadata.ucode_length / sizeof(u32)));
				e.data = current_vertex_program.data;
				e.jump_table = current_vertex_program.jump_table;
				e.instruction_mask = current_vertex_program.instruction_mask;
				e.metadata = current_vp_metadata;
				e.prog = nullptr; // vanillad1: X527 VPHINT: set by the next lookup (vd1_prog_note)
				vd1_p.vp_cur = &e;
				// vanillad1: X536 PREC: new content: its identity by content, an old one for equal words else a new one (0 while
				// SP60 is off: made at the entry's first hit with it on)
				// X536 record (r2): the identity by content: the same program re-analysed after E20 pushed it out takes its old one
				bool born = false;
				e.vd1_id = vd1_prec ? vd1_vp_ident(vd1_p, e, born) : 0;
				m_vd1_prec_vp_born = m_vd1_prec_vp_born || born; // vanillad1: X536 record: the miss diagnostic (0: off or exhausted)
				m_vd1_prec_vp_ident = e.vd1_id;
			}
		}

		current_vertex_program.texture_state.import(current_vp_texture_state, current_vp_metadata.referenced_textures_mask);

		// vanillad1: X527 VPHINT: the seed
		if (const u32 vd1_vh = vd1::live(vd1::lf::VPHINT); vd1_vh && vd1_vp_hit && vd1_p.vp_cur && vd1_p.vp_cur->prog &&
			vd1_p.vp_cur->out_mask == current_vertex_program.output_mask && vd1_p.vp_cur->ctrl == current_vertex_program.ctrl &&
			vd1_p.vp_cur->tex == current_vertex_program.texture_state)
		{
			if (vd1_vh == 1)
			{
				rsx::program_cache_hint_t::cache_vertex_program(&m_program_cache_hint, current_vertex_program, vd1_p.vp_cur->prog);
				vd1_p.vp_seed++;
			}
			else
			{
				vd1_p.vp_would = vd1_p.vp_cur->prog;
				vd1_p.vp_would_out = vd1_p.vp_cur->out_mask;
				vd1_p.vp_would_ctrl = vd1_p.vp_cur->ctrl;
				vd1_p.vp_would_tex = vd1_p.vp_cur->tex;
			}
		}

		if (!m_graphics_state.test(rsx::pipeline_state::vertex_program_state_dirty))
		{
			// Verify current texture state is valid
			for (u32 textures_ref = current_vp_metadata.referenced_textures_mask, i = 0; textures_ref; textures_ref >>= 1, ++i)
			{
				if (!(textures_ref & 1)) continue;

				if (m_vertex_textures_dirty[i])
				{
					m_graphics_state |= rsx::pipeline_state::vertex_program_state_dirty;
					break;
				}
			}
		}
	}

	void thread::analyse_current_rsx_pipeline()
	{
		// vanillad1: depth-only draws. Redo the fragment program prefetch when the NOP decision flips on
		// state alone (colour targets, alpha test, KIL/depth export, alpha kill...). Mark the program state
		// dirty too: the prefetch clears the ucode bit, and load_program() must not keep the old pipeline.
		if (current_fragment_program.valid &&
			!m_graphics_state.test(rsx::pipeline_state::fragment_program_ucode_dirty) &&
			fragment_program_output_is_unused() != m_fp_nop_substituted)
		{
			m_vd1_fpscan.by_flip++;
			m_graphics_state |= rsx::pipeline_state::fragment_program_ucode_dirty | rsx::pipeline_state::fragment_program_state_dirty;
		}

		m_program_cache_hint.invalidate(m_graphics_state.load());

		if (u32 export_ctrl = get_fragment_program_export_config();
			(current_fragment_program.ctrl & fs_export_config_mask) != export_ctrl)
		{
			// Update control bits for immediate consumers
			current_fragment_program.ctrl &= ~fs_export_config_mask;
			current_fragment_program.ctrl |= export_ctrl;

			// Signal backend to reload pipeline
			m_graphics_state.set(rsx::pipeline_state::fragment_program_state_dirty);
		}

		prefetch_vertex_program();
		prefetch_fragment_program();
	}

	void thread::get_current_vertex_program(const std::array<std::unique_ptr<rsx::sampled_image_descriptor_base>, rsx::limits::vertex_textures_count>& sampler_descriptors)
	{
		auto& regs = rsx::back_regs(); // vanillad1: X548.3 S1 G2: the back half's register file
		if (m_graphics_state.test(rsx::pipeline_state::xform_instancing_state_dirty))
		{
			current_vertex_program.ctrl &= ~RSX_SHADER_CONTROL_INSTANCED_CONSTANTS;
			if (regs.current_draw_clause.is_trivial_instanced_draw)
			{
				current_vertex_program.ctrl |= RSX_SHADER_CONTROL_INSTANCED_CONSTANTS;
			}

			m_graphics_state.clear(rsx::pipeline_state::xform_instancing_state_dirty);

			// Emit invalidate here in case ucode is actually clean
			m_program_cache_hint.invalidate_vertex_program(current_vertex_program);
		}

		if (!m_graphics_state.test(rsx::pipeline_state::vertex_program_dirty))
		{
			return;
		}

		ensure(!m_graphics_state.test(rsx::pipeline_state::vertex_program_ucode_dirty));
		current_vertex_program.output_mask = regs.vertex_attrib_output_mask();

		current_vertex_program.ctrl &= ~RSX_SHADER_CONTROL_FLAT_SHADING;
		if (regs.shade_mode() == rsx::shading_mode::flat &&
			backend_config.supports_last_provoking_vertex)
		{
			current_vertex_program.ctrl |= RSX_SHADER_CONTROL_FLAT_SHADING;
		}

		for (u32 textures_ref = current_vp_metadata.referenced_textures_mask, i = 0; textures_ref; textures_ref >>= 1, ++i)
		{
			if (!(textures_ref & 1)) continue;

			const auto &tex = regs.vertex_textures[i];
			if (tex.enabled() && (current_vp_metadata.referenced_textures_mask & (1 << i)))
			{
				current_vp_texture_state.clear(i);
				current_vp_texture_state.set_dimension(sampler_descriptors[i]->image_type, i);

				if (backend_config.supports_hw_msaa &&
					sampler_descriptors[i]->samples > 1)
				{
					current_vp_texture_state.multisampled_textures |= (1 << i);
				}
			}
		}

		current_vertex_program.texture_state.import(current_vp_texture_state, current_vp_metadata.referenced_textures_mask);

		m_program_cache_hint.invalidate_vertex_program(current_vertex_program);
	}

	void thread::get_current_fragment_program(const std::array<std::unique_ptr<rsx::sampled_image_descriptor_base>, rsx::limits::fragment_textures_count>& sampler_descriptors)
	{
		if (!m_graphics_state.test(rsx::pipeline_state::fragment_program_dirty))
		{
			return;
		}

		ensure(!m_graphics_state.test(rsx::pipeline_state::fragment_program_ucode_dirty));

		m_graphics_state.clear(rsx::pipeline_state::fragment_program_dirty);
		context* const vd1_b = rsx::back_ctx(); // vanillad1: X548.3 S2.1: taken once (its safety-net check once a call)

		current_fragment_program.ctrl &= fs_export_config_mask;
		current_fragment_program.ctrl |= REGS(vd1_b)->shader_control() & (CELL_GCM_SHADER_CONTROL_32_BITS_EXPORTS | CELL_GCM_SHADER_CONTROL_DEPTH_EXPORT | RSX_SHADER_CONTROL_USES_KIL);
		current_fragment_program.texcoord_control_mask = REGS(vd1_b)->texcoord_control_mask();
		current_fragment_program.two_sided_lighting = REGS(vd1_b)->two_side_light_en();
		current_fragment_program.mrt_buffers_count = rsx::utility::get_mrt_buffers_count(REGS(vd1_b)->surface_color_target());

		if (REGS(vd1_b)->shade_mode() == rsx::shading_mode::flat &&
			backend_config.supports_last_provoking_vertex)
		{
			current_fragment_program.ctrl |= RSX_SHADER_CONTROL_FLAT_SHADING;
		}

		if (REGS(vd1_b)->current_draw_clause.classify_mode() == primitive_class::polygon)
		{
			if (!backend_config.supports_normalized_barycentrics)
			{
				current_fragment_program.ctrl |= RSX_SHADER_CONTROL_ATTRIBUTE_INTERPOLATION;
			}

			if (REGS(vd1_b)->polygon_stipple_enabled())
			{
				current_fragment_program.ctrl |= RSX_SHADER_CONTROL_POLYGON_STIPPLE;
			}
		}
		else if (REGS(vd1_b)->point_sprite_enabled() &&
			REGS(vd1_b)->current_draw_clause.primitive == primitive_type::points)
		{
			// Set high word of the control mask to store point sprite control
			current_fragment_program.texcoord_control_mask |= u32(REGS(vd1_b)->point_sprite_control_mask()) << 16;
		}

		if (REGS(vd1_b)->alpha_test_enabled())
		{
			current_fragment_program.ctrl |= RSX_SHADER_CONTROL_ALPHA_TEST;
		}

		if (REGS(vd1_b)->msaa_alpha_to_coverage_enabled())
		{
			const bool is_multiple_samples = REGS(vd1_b)->surface_antialias() != rsx::surface_antialiasing::center_1_sample;
			if (!backend_config.supports_hw_a2c || (!is_multiple_samples && !backend_config.supports_hw_a2c_1spp))
			{
				// Emulation required
				current_fragment_program.ctrl |= RSX_SHADER_CONTROL_ALPHA_TO_COVERAGE;
			}
		}

		// Check if framebuffer is actually an XRGB format and not a WZYX format
		switch (REGS(vd1_b)->surface_color())
		{
		case rsx::surface_color_format::w16z16y16x16:
		case rsx::surface_color_format::w32z32y32x32:
		case rsx::surface_color_format::x32:
			// These behave very differently from "normal" formats.
			break;
		default:
			// Integer framebuffer formats. These can support sRGB output as well as some special rules for output quantization.
			current_fragment_program.ctrl |= RSX_SHADER_CONTROL_8BIT_FRAMEBUFFER;
			if (!(current_fragment_program.ctrl & CELL_GCM_SHADER_CONTROL_32_BITS_EXPORTS) && // Cannot output sRGB from 32-bit registers
				REGS(vd1_b)->framebuffer_srgb_enabled())
			{
				current_fragment_program.ctrl |= RSX_SHADER_CONTROL_SRGB_FRAMEBUFFER;
			}
			if (REGS(vd1_b)->surface_is_swizzle_remapped())
			{
				current_fragment_program.ctrl |= RSX_SHADER_CONTROL_ROP_OUTPUT_REMAP;
			}
			break;
		}

		const bool zeta_was_cyclic = m_graphics_state & rsx::zeta_address_is_cyclic;
		m_graphics_state.clear(rsx::zeta_address_is_cyclic);

		for (u32 textures_ref = current_fp_metadata.referenced_textures_mask, i = 0; textures_ref; textures_ref >>= 1, ++i)
		{
			if (!(textures_ref & 1)) continue;

			auto &tex = REGS(vd1_b)->fragment_textures[i];
			current_fp_texture_state.clear(i);

			if (!tex.enabled() || sampler_descriptors[i]->format_class == RSX_FORMAT_CLASS_UNDEFINED)
			{
				continue;
			}

			std::memcpy(
				current_fragment_program.texture_params[i].scale,
				sampler_descriptors[i]->texcoord_xform.scale,
				sizeof(sampler_descriptors[i]->texcoord_xform.scale) * 2); // Copy scale and bias together

			current_fragment_program.texture_params[i].remap = tex.remap();

			m_graphics_state |= rsx::pipeline_state::fragment_texture_state_dirty;

			u32 texture_control = 0;
			current_fp_texture_state.set_dimension(sampler_descriptors[i]->image_type, i);

			if (sampler_descriptors[i]->texcoord_xform.clamp)
			{
				std::memcpy(
					current_fragment_program.texture_params[i].clamp_min,
					sampler_descriptors[i]->texcoord_xform.clamp_min,
					sizeof(sampler_descriptors[i]->texcoord_xform.clamp_min) * 2); // Copy clamp_min and clamp_max together

				texture_control |= (1 << rsx::texture_control_bits::CLAMP_TEXCOORDS_BIT);
			}

			if (tex.alpha_kill_enabled())
			{
				//alphakill can be ignored unless a valid comparison function is set
				texture_control |= (1 << texture_control_bits::ALPHAKILL);
				current_fragment_program.ctrl |= RSX_SHADER_CONTROL_TEXTURE_ALPHA_KILL;
			}

			//const u32 texaddr = rsx::get_address(tex.offset(), tex.location());
			const u32 raw_format = tex.format();
			const u32 format = raw_format & ~(CELL_GCM_TEXTURE_LN | CELL_GCM_TEXTURE_UN);

			if (raw_format & CELL_GCM_TEXTURE_UN)
			{
				if (tex.min_filter() == rsx::texture_minify_filter::nearest ||
					tex.mag_filter() == rsx::texture_magnify_filter::nearest)
				{
					// Subpixel offset so that (X + bias) * scale will round correctly.
					// This is done to work around fdiv precision issues in some GPUs (NVIDIA)
					// We apply the simplification where (x + bias) * z = xz + zbias here.
					constexpr auto subpixel_bias = 0.01f;
					current_fragment_program.texture_params[i].bias[0] += (subpixel_bias * current_fragment_program.texture_params[i].scale[0]);
					current_fragment_program.texture_params[i].bias[1] += (subpixel_bias * current_fragment_program.texture_params[i].scale[1]);
					current_fragment_program.texture_params[i].bias[2] += (subpixel_bias * current_fragment_program.texture_params[i].scale[2]);
				}
			}

			if (backend_config.supports_hw_msaa && sampler_descriptors[i]->samples > 1)
			{
				current_fp_texture_state.multisampled_textures |= (1 << i);
				texture_control |= (static_cast<u32>(tex.zfunc()) << texture_control_bits::DEPTH_COMPARE_OP);
				texture_control |= (static_cast<u32>(tex.mag_filter() != rsx::texture_magnify_filter::nearest) << texture_control_bits::FILTERED_MAG);
				texture_control |= (static_cast<u32>(tex.min_filter() != rsx::texture_minify_filter::nearest) << texture_control_bits::FILTERED_MIN);
				texture_control |= (((tex.format() & CELL_GCM_TEXTURE_UN) >> 6) << texture_control_bits::UNNORMALIZED_COORDS);

				if (rsx::is_texcoord_wrapping_mode(tex.wrap_s()))
				{
					texture_control |= (1 << texture_control_bits::WRAP_S);
				}

				if (rsx::is_texcoord_wrapping_mode(tex.wrap_t()))
				{
					texture_control |= (1 << texture_control_bits::WRAP_T);
				}

				if (rsx::is_texcoord_wrapping_mode(tex.wrap_r()))
				{
					texture_control |= (1 << texture_control_bits::WRAP_R);
				}
			}

			if (sampler_descriptors[i]->format_class != RSX_FORMAT_CLASS_COLOR)
			{
				switch (sampler_descriptors[i]->format_class)
				{
				case RSX_FORMAT_CLASS_DEPTH16_FLOAT:
				case RSX_FORMAT_CLASS_DEPTH24_FLOAT_X8_PACK32:
					texture_control |= (1 << texture_control_bits::DEPTH_FLOAT);
					break;
				default:
					break;
				}

				switch (format)
				{
				case CELL_GCM_TEXTURE_A8R8G8B8:
				case CELL_GCM_TEXTURE_D8R8G8B8:
				{
					// Emulate bitcast in shader
					current_fp_texture_state.redirected_textures |= (1 << i);
					const auto float_en = (sampler_descriptors[i]->format_class == RSX_FORMAT_CLASS_DEPTH24_FLOAT_X8_PACK32)? 1 : 0;
					texture_control |= (float_en << texture_control_bits::DEPTH_FLOAT);
					break;
				}
				case CELL_GCM_TEXTURE_X16:
				{
					// A simple way to quickly read DEPTH16 data without shadow comparison
					break;
				}
				case CELL_GCM_TEXTURE_DEPTH16:
				case CELL_GCM_TEXTURE_DEPTH24_D8:
				case CELL_GCM_TEXTURE_DEPTH16_FLOAT:
				case CELL_GCM_TEXTURE_DEPTH24_D8_FLOAT:
				{
					// Natively supported Z formats with shadow comparison feature
					const auto compare_mode = tex.zfunc();
					if (!tex.alpha_kill_enabled() &&
						compare_mode < rsx::comparison_function::always &&
						compare_mode > rsx::comparison_function::never)
					{
						current_fp_texture_state.shadow_textures |= (1 << i);
					}
					break;
				}
				default:
					rsx_log.error("Depth texture bound to pipeline with unexpected format 0x%X", format);
				}

				if (sampler_descriptors[i]->is_cyclic_reference &&
					m_framebuffer_layout.zeta_address != 0 &&
					!g_cfg.video.strict_rendering_mode &&
					g_cfg.video.shader_precision != gpu_preset_level::low)
				{
					m_graphics_state |= rsx::zeta_address_is_cyclic;

					if (!(current_fragment_program.ctrl & (CELL_GCM_SHADER_CONTROL_DEPTH_EXPORT | RSX_SHADER_CONTROL_META_USES_DISCARD | RSX_SHADER_CONTROL_EMULATE_DEPTH_COMPARE)) &&
						m_framebuffer_layout.zeta_write_enabled)
					{
						current_fragment_program.ctrl |= RSX_SHADER_CONTROL_DISABLE_EARLY_Z;
					}
				}
			}
			else if (!backend_config.supports_hw_renormalization /* &&
				tex.min_filter() == rsx::texture_minify_filter::nearest &&
				tex.mag_filter() == rsx::texture_magnify_filter::nearest*/)
			{
				// FIXME: This check should only apply to point-sampled textures. However, it severely regresses some games (id tech 5).
				// This is because even when filtering is active, the error from the PS3 texture expansion still applies.
				// A proper fix is to expand these formats into BGRA8 when high texture precision is required. That requires different GUI settings and inflation shaders, so it will be handled separately.

				switch (format)
				{
				case CELL_GCM_TEXTURE_A1R5G5B5:
				case CELL_GCM_TEXTURE_A4R4G4B4:
				case CELL_GCM_TEXTURE_D1R5G5B5:
				case CELL_GCM_TEXTURE_R5G5B5A1:
				case CELL_GCM_TEXTURE_R5G6B5:
				case CELL_GCM_TEXTURE_R6G5B5:
					texture_control |= (1 << texture_control_bits::RENORMALIZE);
					current_fragment_program.ctrl |= RSX_SHADER_CONTROL_TEXTURE_FORMAT_CONVERT;
					break;
				default:
					break;
				}
			}

			if (const auto& format_ex = sampler_descriptors[i]->format_ex; format_ex.features != 0)
			{
				texture_control |= format_ex.texel_remap_control;
				texture_control |= format_ex.features << texture_control_bits::FORMAT_FEATURES_OFFSET;

				if (format_ex.texel_remap_control)
				{
					current_fragment_program.ctrl |= RSX_SHADER_CONTROL_TEXTURE_FORMAT_CONVERT;
				}

				if (current_fp_metadata.bx2_texture_reads_mask)
				{
					current_fragment_program.ctrl |= RSX_SHADER_CONTROL_TEXTURE_FORMAT_CONVERT;

					const u32 remap_hi = tex.decoded_remap().shuffle_mask_bits(0xFu);
					current_fragment_program.texture_params[i].remap &= ~(0xFu << 16u);
					current_fragment_program.texture_params[i].remap |= (remap_hi << 16u);
				}
			}

			current_fragment_program.texture_params[i].control = texture_control;
		}

		// Update texture configuration
		current_fragment_program.texture_state.import(current_fp_texture_state, current_fp_metadata.referenced_textures_mask);

		//Sanity checks
		if (current_fragment_program.ctrl & CELL_GCM_SHADER_CONTROL_DEPTH_EXPORT)
		{
			//Check that the depth stage is not disabled
			if (!REGS(vd1_b)->depth_test_enabled())
			{
				rsx_log.trace("FS exports depth component but depth test is disabled (INVALID_OPERATION)");
			}
		}

		m_program_cache_hint.invalidate_fragment_program(current_fragment_program);

		if (zeta_was_cyclic && zeta_was_cyclic != m_graphics_state.test(rsx::zeta_address_is_cyclic))
		{
			// Forced "fall-out" barrier. This is a special case for Z buffers because they can be cyclic without writes.
			// That condition can cause early-Z in a later call to introduce data hazard in previous cyclic draws.
			m_graphics_state |= rsx::zeta_address_cyclic_barrier;
		}
	}

	// vanillad1: X536 PREC (live SP60; VKGSRender::load_program): the program record's key reads what get_current_fragment_program
	// and get_current_vertex_program read, without running them. Kept next to them: a change there must change these.

	// vanillad1: X536 record: true once the identities are exhausted (vd1_prec_new_id): the backend keys nothing from then on
	bool thread::vd1_prec_exhausted() const
	{
		return vd1_pc().exhausted;
	}

	// get_current_fragment_program's inputs outside the units, 6 words (the export bits it keeps, the registers it reads, the
	// depth surface and cyclic state it reads, the two settings)
	void thread::vd1_prec_fp_inputs(u32* out) const
	{
		const auto* r = REGS(rsx::back_ctx());
		const bool polygon = r->current_draw_clause.classify_mode() == primitive_class::polygon;
		const bool points = r->current_draw_clause.primitive == primitive_type::points;
		out[0] = current_fragment_program.ctrl & fs_export_config_mask;
		out[1] = r->shader_control() & (CELL_GCM_SHADER_CONTROL_32_BITS_EXPORTS | CELL_GCM_SHADER_CONTROL_DEPTH_EXPORT | RSX_SHADER_CONTROL_USES_KIL);
		out[2] = u32{r->texcoord_control_mask()} | (u32{r->point_sprite_control_mask()} << 16);
		out[3] = (r->two_side_light_en() ? 1u : 0u) |
			(r->shade_mode() == rsx::shading_mode::flat ? 2u : 0u) |
			(polygon ? 4u : 0u) |
			(points ? 8u : 0u) |
			(r->polygon_stipple_enabled() ? 0x10u : 0u) |
			(r->point_sprite_enabled() ? 0x20u : 0u) |
			(r->alpha_test_enabled() ? 0x40u : 0u) |
			(r->msaa_alpha_to_coverage_enabled() ? 0x80u : 0u) |
			(r->framebuffer_srgb_enabled() ? 0x100u : 0u) |
			(r->surface_is_swizzle_remapped() ? 0x200u : 0u) |
			(m_framebuffer_layout.zeta_address != 0 ? 0x400u : 0u) |
			(m_framebuffer_layout.zeta_write_enabled ? 0x800u : 0u) |
			((m_graphics_state.load() & rsx::zeta_address_is_cyclic) ? 0x1000u : 0u) |
			(g_cfg.video.strict_rendering_mode ? 0x2000u : 0u) |
			(g_cfg.video.shader_precision == gpu_preset_level::low ? 0x4000u : 0u);
		out[4] = static_cast<u32>(r->surface_antialias()) | (static_cast<u32>(r->surface_color()) << 8);
		out[5] = static_cast<u32>(r->surface_color_target());
	}

	// Each referenced fragment unit's identity (16 words, 0 for a unit the program does not reference): equal inputs, equal
	// identity, by a one-entry memory per unit, then a 1,024-entry intern table (256 sets of 4 ways, the hash compared first,
	// then the whole 96 bytes)
	// vanillad1: X536 merge: a unit whose resolve mark is clear (m_vd1_prec_unit_marks: no point in load_texture_env that can
	// change its registers or descriptor fields was passed since this function last read it) keeps its identity without the
	// 96-byte compare (SP60=1). SP60=2 compares every unit and counts a changed unit that had no mark (should read 0).
	// vanillad1: X536 record: false = a referenced unit has no identity (0: the identities are exhausted); its word would read
	// as an unreferenced unit's, so the backend keys nothing for this step
	bool thread::vd1_prec_unit_ids(u32* out, u32 mode)
	{
		bool all = true;
		auto& pc = vd1_pc();
		auto& t = pc.units;
		const u32 ref = current_fp_metadata.referenced_textures_mask;
		const u32 marks = m_vd1_prec_unit_marks;
		m_vd1_prec_unit_marks = static_cast<u16>(marks & ~ref); // the units read here; unread units keep their marks
		const rsx_state* const vd1_r = REGS(rsx::back_ctx()); // vanillad1: X548.3 s2b: taken once (was once a unit)
		for (u32 i = 0; i < 16; i++)
		{
			if (!(ref & (1u << i)))
			{
				out[i] = 0;
				continue;
			}

			const bool marked = (marks & (1u << i)) != 0;
			if (!marked && t.last_id[i] && mode != 2)
			{
				out[i] = t.last_id[i];
				m_vd1_prec_unit_stats[2]++;
				continue;
			}

			vd1_unit_in_t in{};
			// vanillad1: X536 record: only the five words get_current_fragment_program reads through rsx::fragment_texture (FORMAT:
			// format, location, UN; ADDRESS: wraps, zfunc; CONTROL0: enable, alpha kill; CONTROL1: remap, decoded_remap's override;
			// FILTER: min / mag filter). OFFSET, IMAGE_RECT, BORDER_COLOR and CONTROL3 stay 0: nothing the record keys or stores reads
			// them (what the texture's address and size change reaches the function through the descriptor, below). An identity
			// per sampling set-up, not per texture.
			std::memcpy(&in.regs[1], &vd1_r->registers[NV4097_SET_TEXTURE_FORMAT + (i * 8)], 5 * sizeof(u32));
			in.unit = i;
			if (const auto* d = fs_sampler_state[i].get())
			{
				in.cls = static_cast<u32>(d->image_type) | (static_cast<u32>(d->format_class) << 8) | (u32{d->samples} << 16) |
					((d->is_cyclic_reference ? 1u : 0u) << 24);
				static_assert(sizeof(d->texcoord_xform) <= sizeof(in.xform));
				std::memcpy(in.xform, &d->texcoord_xform, sizeof(d->texcoord_xform));
				if (!d->texcoord_xform.clamp)
				{
					// vanillad1: X536 record: clamp_min / clamp_max are never set by a resolve that clears clamp (both
					// sampled_image_descriptor constructors, texture_cache.h): stack bytes, other ones at every resolve, which made a
					// new identity per resolve. get_current_fragment_program reads them only when clamp is set: zeroed here.
					const auto* x0 = reinterpret_cast<const u8*>(&d->texcoord_xform);
					const usz off = static_cast<usz>(reinterpret_cast<const u8*>(&d->texcoord_xform.clamp_min) - x0);
					std::memset(reinterpret_cast<u8*>(in.xform) + off, 0, sizeof(d->texcoord_xform.clamp_min) + sizeof(d->texcoord_xform.clamp_max));
				}
				in.fex[0] = d->format_ex.features;
				in.fex[1] = d->format_ex.texel_remap_control;
			}
			else
			{
				in.cls = 0xffffffffu;
			}

			if (t.last_id[i] && t.last_in[i] == in)
			{
				out[i] = t.last_id[i];
				m_vd1_prec_unit_stats[0]++;
				continue;
			}

			if (!marked && t.last_id[i])
			{
				m_vd1_prec_unit_stats[3]++; // check mode: inputs changed and no resolve mark said so (SP60=1 would have kept a stale identity)
			}

			const u64 h = vd1_hash_words(reinterpret_cast<const u32*>(&in), sizeof(in) / sizeof(u32));
			const u32 set = static_cast<u32>(h & 255);
			u32 id = 0;
			for (u32 w = 0; w < 4; w++)
			{
				auto& e = t.e[set * 4 + w];
				if (e.id && e.hash == h && e.in == in)
				{
					id = e.id;
					m_vd1_prec_unit_stats[4]++; // vanillad1: X536 record: found in the intern table
					break;
				}
			}
			if (!id)
			{
				u32 pick = 4;
				for (u32 w = 0; w < 4 && pick == 4; w++)
				{
					if (!t.e[set * 4 + w].id) pick = w;
				}
				if (pick == 4) pick = t.way[set]++ & 3;
				id = vd1_prec_new_id(pc);
				if (id) // vanillad1: X536 record: 0 once exhausted: nothing filed, last_id 0 (unknown), the step not keyed
				{
					auto& e = t.e[set * 4 + pick];
					e.id = id;
					e.hash = h;
					e.in = in;
					m_vd1_prec_unit_stats[1]++;
					m_vd1_prec_unit_born = true; // vanillad1: X536 record: the miss diagnostic
				}
			}
			t.last_in[i] = in;
			t.last_id[i] = id;
			out[i] = id;
			all = all && id != 0;
		}
		return all;
	}

	// The units get_current_fragment_program writes texture parameters for: referenced, enabled, a defined format class
	u16 thread::vd1_prec_fp_written_mask() const
	{
		u16 mask = 0;
		const rsx_state* const vd1_r = REGS(rsx::back_ctx()); // vanillad1: X548.3 s2b: taken once (was once a unit)
		for (u32 ref = current_fp_metadata.referenced_textures_mask, i = 0; ref; ref >>= 1, ++i)
		{
			if (!(ref & 1)) continue;
			if (!vd1_r->fragment_textures[i].enabled() || !fs_sampler_state[i] || fs_sampler_state[i]->format_class == RSX_FORMAT_CLASS_UNDEFINED) continue;
			mask |= static_cast<u16>(1u << i);
		}
		return mask;
	}

	// What get_current_vertex_program leaves in current_vertex_program's ctrl, output mask and texture state (4 words), worked
	// out from its inputs. False when the vertex program references a texture unit (stock then keeps a disabled unit's old
	// state: not keyed, the record is not used).
	bool thread::vd1_prec_vp_post(u32* out) const
	{
		auto& regs = rsx::back_regs(); // vanillad1: X548.3 S1 G2: the back half's register file
		u32 ctrl = current_vertex_program.ctrl;
		u32 out_mask = current_vertex_program.output_mask;
		auto ts = current_vertex_program.texture_state;
		if (m_graphics_state.load() & rsx::pipeline_state::xform_instancing_state_dirty)
		{
			ctrl &= ~RSX_SHADER_CONTROL_INSTANCED_CONSTANTS;
			if (regs.current_draw_clause.is_trivial_instanced_draw)
			{
				ctrl |= RSX_SHADER_CONTROL_INSTANCED_CONSTANTS;
			}
		}
		if (m_graphics_state.load() & rsx::pipeline_state::vertex_program_dirty)
		{
			if (current_vp_metadata.referenced_textures_mask)
			{
				return false;
			}
			out_mask = regs.vertex_attrib_output_mask();
			ctrl &= ~RSX_SHADER_CONTROL_FLAT_SHADING;
			if (regs.shade_mode() == rsx::shading_mode::flat && backend_config.supports_last_provoking_vertex)
			{
				ctrl |= RSX_SHADER_CONTROL_FLAT_SHADING;
			}
			ts = {}; // texture_state.import(current_vp_texture_state, 0)
		}
		out[0] = ctrl;
		out[1] = out_mask;
		out[2] = ts.texture_dimensions;
		out[3] = ts.multisampled_textures;
		return true;
	}

	bool thread::invalidate_fragment_program(u32 dst_dma, u32 dst_offset, u32 size)
	{
		if (!current_fragment_program.total_length)
		{
			// No shader loaded
			return false;
		}

		const auto [shader_offset, shader_dma] = vd1_halves::b_file().shader_program_address(); // vanillad1: X548.3 T2: B's file in modes 3-4
		if ((dst_dma & CELL_GCM_LOCATION_MAIN) != shader_dma)
		{
			// Shader not loaded in XDR memory
			return false;
		}

		const auto current_fragment_shader_range = address_range32::start_length(shader_offset, current_fragment_program.total_length);
		if (!current_fragment_shader_range.overlaps(address_range32::start_length(dst_offset, size)))
		{
			// No range overlap
			return false;
		}

		// Data overlaps. Force ucode reload.
		m_vd1_fpscan.by_write++;
		m_graphics_state |= rsx::pipeline_state::fragment_program_ucode_dirty;
		return true;
	}

	void thread::reset()
	{
		rsx::method_registers.reset();
		// vanillad1: X536 merge: reset() rewrites every fragment unit's ADDRESS, CONTROL0, FILTER and BORDER_COLOR words directly
		// (no handler, no m_textures_dirty; HLE flip_command calls it every frame): four of the record's nine unit registers.
		// Every unit marked, so PREC's next record step compares them all (stock relies on the flip's m_samplers_dirty here).
		m_vd1_prec_unit_marks = 0xffff;
		check_zcull_status(false);
		if (vd1_halves::posting()) [[unlikely]] // vanillad1: X548.3 T2: modes 2-4
		{
			// vanillad1: X548.3 T1: mode 2 (HLE flip_command's reset, cold): the bound handler is mode 2's twin, which posts the
			// render mode as an event (the stock handler would call the back half outside the executor)
			rsx::methods[NV4097_SET_RENDER_ENABLE](m_ctx, NV4097_SET_RENDER_ENABLE, method_registers.registers[NV4097_SET_RENDER_ENABLE]);
		}
		else
		{
			nv4097::set_render_mode(m_ctx, 0, method_registers.registers[NV4097_SET_RENDER_ENABLE]);
		}
		m_graphics_state |= pipeline_state::all_dirty;
	}

	void thread::init(u32 ctrlAddress)
	{
		dma_address = ctrlAddress;
		ctrl = vm::_ptr<RsxDmaControl>(ctrlAddress);
		flip_status = CELL_GCM_DISPLAY_FLIP_STATUS_DONE;
		fifo_ret_addr = RSX_CALL_STACK_EMPTY;

		vm::write32(device_addr + 0x30, 1);
		std::memset(display_buffers, 0, sizeof(display_buffers));

		rsx_thread_running = true;
	}

	std::pair<u32, u32> thread::calculate_memory_requirements(const vertex_input_layout& layout, u32 first_vertex, u32 vertex_count)
	{
		auto& regs = rsx::back_regs(); // vanillad1: X548.3 S1 G2: the back half's register file
		u32 persistent_memory_size = 0;
		u32 volatile_memory_size = 0;

		volatile_memory_size += ::size32(layout.referenced_registers) * 16u;

		if (regs.current_draw_clause.command == rsx::draw_command::inlined_array)
		{
			for (const auto &block : layout.interleaved_blocks)
			{
				volatile_memory_size += block->attribute_stride * vertex_count;
			}
		}
		else
		{
			//NOTE: Immediate commands can be index array only or both index array and vertex data
			//Check both - but only check volatile blocks if immediate_draw flag is set
			if (regs.current_draw_clause.is_immediate_draw)
			{
				for (const auto &info : layout.volatile_blocks)
				{
					volatile_memory_size += info.second;
				}
			}

			persistent_memory_size = layout.calculate_interleaved_memory_requirements(first_vertex, vertex_count);
		}

		return std::make_pair(persistent_memory_size, volatile_memory_size);
	}

	// vanillad1: X527 delay switches (live, plan E): a known delay added to the graphics thread, read as FPS lost per ms.
	// DLYRSX=<n>: n x 100 us of busy work once per game frame, at the emu flip. DLYGPU=<n>: n x 100 us added once per game frame
	// to the RSX thread's first wait for the card (vk::wait_for_event / vk::wait_for_fence, after the wait), holding the thread
	// as a slower card would. Both spin on the TSC (the steady clock without a TSC frequency), never sleep. 0 = stock.
	// RSX thread only, so the counters need no lock; one "vanillad1: dly 10s" line while either is on or added time.
	namespace
	{
		struct vd1_dly_t
		{
			u64 frame = 0;           // emu flips seen (the frame number DLYGPU keys on)
			u64 gpu_frame = umax;    // the frame DLYGPU last delayed
			u64 frames = 0;          // in this window
			u64 rsx_n = 0, rsx_us = 0;
			u64 gpu_n = 0, gpu_us = 0, gpu_waits = 0;
			u64 last_ms = 0;
		};

		vd1_dly_t& vd1_dly()
		{
			static vd1_dly_t s;
			return s;
		}

		// Busy work for <us> microseconds; returns the time it actually took (us)
		u64 vd1_dly_burn(u64 us)
		{
			const auto t0 = std::chrono::steady_clock::now();
			u64 acc = static_cast<u64>(t0.time_since_epoch().count()) | 1;
			const u64 freq = utils::get_tsc_freq();

			if (freq >= 1'000'000)
			{
				const u64 stop = utils::get_tsc() + us * (freq / 1'000'000);
				while (utils::get_tsc() < stop)
				{
					for (u32 i = 0; i < 64; i++)
					{
						acc ^= acc << 13; acc ^= acc >> 7; acc ^= acc << 17; // xorshift: real ALU work, not a pause
					}
				}
			}
			else
			{
				const auto stop = t0 + std::chrono::microseconds(us);
				while (std::chrono::steady_clock::now() < stop)
				{
					for (u32 i = 0; i < 64; i++)
					{
						acc ^= acc << 13; acc ^= acc >> 7; acc ^= acc << 17;
					}
				}
			}

			static volatile u64 s_sink = 0;
			s_sink = acc; // keep the loop

			return static_cast<u64>(std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - t0).count());
		}
	}

	// Called by the Vulkan backend after the RSX thread's waits for the card (vkutils/sync.cpp)
	void vd1_dly_gpu_wait()
	{
		if (!cpu_thread::get_current<rsx::thread>())
		{
			return;
		}

		auto& d = vd1_dly();
		d.gpu_waits++;

		const u32 n = vd1::live(vd1::lf::DLYGPU);
		if (!n || d.gpu_frame == d.frame)
		{
			return;
		}

		d.gpu_frame = d.frame;
		d.gpu_n++;
		d.gpu_us += vd1_dly_burn(u64{std::min<u32>(n, 1000)} * 100);
	}

	static void vd1_dly_on_flip()
	{
		auto& d = vd1_dly();
		d.frame++;
		d.frames++;

		if (const u32 n = vd1::live(vd1::lf::DLYRSX))
		{
			d.rsx_n++;
			d.rsx_us += vd1_dly_burn(u64{std::min<u32>(n, 1000)} * 100);
		}

		const u64 now = get_system_time() / 1000;
		if (!d.last_ms)
		{
			d.last_ms = now;
		}
		else if (now - d.last_ms >= 10000)
		{
			const u32 dly_rsx = vd1::live(vd1::lf::DLYRSX), dly_gpu = vd1::live(vd1::lf::DLYGPU);
			if (dly_rsx || dly_gpu || d.rsx_n || d.gpu_n)
			{
				rsx_log.notice("vanillad1: dly 10s: frames %llu; DLYRSX=%u delayed %llu frames, added %.1f ms (%.2f ms a frame); "
					"DLYGPU=%u delayed %llu frames, added %.1f ms (%.2f ms a frame), card waits %llu",
					d.frames, dly_rsx, d.rsx_n, d.rsx_us / 1000., d.frames ? d.rsx_us / 1000. / d.frames : 0.,
					dly_gpu, d.gpu_n, d.gpu_us / 1000., d.frames ? d.gpu_us / 1000. / d.frames : 0., d.gpu_waits);
			}

			d.frames = d.rsx_n = d.rsx_us = d.gpu_n = d.gpu_us = d.gpu_waits = 0;
			d.last_ms = now;
		}
	}

	void thread::flip(const display_flip_info_t& info)
	{
		if (vd1_ticket::g_on) [[unlikely]] vd1_ticket::on_event(rsx::method_registers, vd1_ticket::event::flip); // vanillad1: X548.3 S1
		vd1_s2::on_flip(vd1_b_in_draw()); // vanillad1: X548.3 S2.1: SP80's switch (a live read a flip) and mode 1's flip work (T2: B's flag in modes 3-4)
		rsx::vd1_wait::refresh_xc(); // vanillad1: X548.3 s2b: the census split's gate; s2c: RSXWAIT's bool (SP62=1), one live read a flip

		m_eng_interrupt_mask.clear(rsx::display_interrupt);

		if (async_flip_requested & flip_request::any)
		{
			// Deferred flip
			if (info.emu_flip)
			{
				async_flip_requested.clear(flip_request::emu_requested);
			}
			else
			{
				async_flip_requested.clear(flip_request::native_ui);
			}
		}

		if (info.emu_flip)
		{
			performance_counters.sampled_frames++;

			vd1_dly_on_flip(); // vanillad1: X527 DLYRSX / DLYGPU
			rsx::vd1_wait::on_flip(); // vanillad1: X548.1 instruments: FRAME 5s (always on), RSXWAIT 10s (SP62=1)
			rsx::vd1_textime::on_flip(); // vanillad1: X548.1 instruments: TEXTIME 10s (SP65=1)

			if (m_pause_after_x_flips && m_pause_after_x_flips-- == 1)
			{
				Emu.Pause();
			}
		}

		last_host_flip_timestamp = get_system_time();
	}

	void thread::check_zcull_status(bool framebuffer_swap)
	{
		const rsx_state& vd1_r = vd1_halves::b_file(); // vanillad1: X548.3 T2: B's file in modes 3-4, the global before
		const bool zcull_rendering_enabled = !!vd1_r.registers[NV4097_SET_ZCULL_EN];
		const bool zcull_stats_enabled = !!vd1_r.registers[NV4097_SET_ZCULL_STATS_ENABLE];
		const bool zcull_pixel_cnt_enabled = !!vd1_r.registers[NV4097_SET_ZPASS_PIXEL_COUNT_ENABLE];

		if (framebuffer_swap)
		{
			zcull_surface_active = false;
			const u32 zeta_address = m_depth_surface_info.address;

			if (zeta_address)
			{
				//Find zeta address in bound zculls
				for (const auto& zcull : zculls)
				{
					if (zcull.bound &&
						rsx::to_surface_depth_format(zcull.zFormat) == m_depth_surface_info.depth_format &&
						rsx::to_surface_antialiasing(zcull.aaFormat) == vd1_r.surface_antialias())
					{
						const u32 rsx_address = rsx::get_address(zcull.offset, CELL_GCM_LOCATION_LOCAL);
						if (rsx_address == zeta_address)
						{
							zcull_surface_active = true;
							break;
						}
					}
				}
			}
		}

		zcull_ctrl->set_enabled(this, zcull_rendering_enabled);
		zcull_ctrl->set_status(this, zcull_surface_active, zcull_pixel_cnt_enabled, zcull_stats_enabled);
	}

	void thread::clear_zcull_stats(u32 type)
	{
		zcull_ctrl->clear(this, type);
	}

	void thread::get_zcull_stats(u32 type, vm::addr_t sink)
	{
		u32 value = 0;
		if (!g_cfg.video.disable_zcull_queries)
		{
			switch (type)
			{
			case CELL_GCM_ZPASS_PIXEL_CNT:
			case CELL_GCM_ZCULL_STATS:
			case CELL_GCM_ZCULL_STATS1:
			case CELL_GCM_ZCULL_STATS2:
			case CELL_GCM_ZCULL_STATS3:
			{
				zcull_ctrl->read_report(this, sink, type);
				return;
			}
			default:
				rsx_log.error("Unknown zcull stat type %d", type);
				break;
			}
		}

		rsx::reservation_lock<true> lock(sink, 16);
		vm::_ptr<atomic_t<CellGcmReportData>>(sink)->store({timestamp(), value, 0});
	}

	u32 thread::copy_zcull_stats(u32 memory_range_start, u32 memory_range, u32 destination)
	{
		return zcull_ctrl->copy_reports_to(memory_range_start, memory_range, destination);
	}

	void thread::enable_conditional_rendering(vm::addr_t ref)
	{
		cond_render_ctrl.enable_conditional_render(this, ref);

		auto result = zcull_ctrl->find_query(ref, true);
		if (result.found)
		{
			if (!result.queries.empty())
			{
				cond_render_ctrl.set_eval_sources(result.queries);
				sync_hint(FIFO::interrupt_hint::conditional_render_eval, { .query = cond_render_ctrl.eval_sources.front(), .address = ref });
			}
			else
			{
				bool failed = (result.raw_zpass_result == 0);
				cond_render_ctrl.set_eval_result(this, failed);
			}
		}
		else
		{
			cond_render_ctrl.eval_result(this);
		}
	}

	void thread::disable_conditional_rendering()
	{
		cond_render_ctrl.disable_conditional_render(this);
	}

	void thread::begin_conditional_rendering(const std::vector<reports::occlusion_query_info*>& /*sources*/)
	{
		cond_render_ctrl.hw_cond_active = true;
		cond_render_ctrl.eval_sources.clear();
	}

	void thread::end_conditional_rendering()
	{
		cond_render_ctrl.hw_cond_active = false;
	}

	void thread::sync()
	{
		rsx::scoped_stat_timer vd1_timer(m_profiler.enabled, m_frame_stats.vd1_sync); // vanillad1: RSX timers (P3)
		m_eng_interrupt_mask.clear(rsx::pipe_flush_interrupt);

		mm_flush();

		if (zcull_ctrl->has_pending())
		{
			zcull_ctrl->sync(this);
		}

		// Fragment constants may have been updated
		m_graphics_state |= rsx::pipeline_state::fragment_constants_dirty;

		// DMA sync; if you need this, don't use MTRSX
		// g_fxo->get<rsx::dma_manager>().sync();

		//TODO: On sync every sub-unit should finish any pending tasks
		//Might cause zcull lockup due to zombie 'unclaimed reports' which are not forcefully removed currently
		//ensure(async_tasks_pending.load() == 0);
	}

	void thread::sync_hint(FIFO::interrupt_hint /*hint*/, rsx::reports::sync_hint_payload_t payload)
	{
		zcull_ctrl->on_sync_hint(payload);
	}

	bool thread::is_fifo_idle() const
	{
		return ctrl == nullptr || ctrl->get == (ctrl->put & ~3);
	}

	void thread::flush_fifo()
	{
		// Make sure GET value is exposed before sync points
		fifo_ctrl->sync_get();
		fifo_ctrl->invalidate_cache();
	}

	std::pair<u32, u32> thread::try_get_pc_of_x_cmds_backwards(s32 count, u32 get) const
	{
		if (!ctrl || state & cpu_flag::exit)
		{
			return {0, umax};
		}

		if (!count)
		{
			return {0, get};
		}

		u32 true_get = ctrl->get;
		u32 start = last_known_code_start;

		RSXDisAsm disasm(cpu_disasm_mode::survey_cmd_size, vm::g_sudo_addr, 0, this);

		std::vector<u32> pcs_of_valid_cmds;

		if (get > start)
		{
			pcs_of_valid_cmds.reserve(std::min<u32>((get - start) / 16, 0x4000)); // Rough estimation of final array size
		}

		auto probe_code_region = [&](u32 probe_start) -> std::pair<u32, u32>
		{
			if (probe_start > get)
			{
				return {0, get};
			}

			pcs_of_valid_cmds.clear();
			pcs_of_valid_cmds.push_back(probe_start);

			usz index_of_get = umax;
			usz until = umax;

			while (pcs_of_valid_cmds.size() < until)
			{
				if (u32 advance = disasm.disasm(pcs_of_valid_cmds.back()))
				{
					pcs_of_valid_cmds.push_back(utils::add_saturate<u32>(pcs_of_valid_cmds.back(), advance));
				}
				else
				{
					break;
				}

				if (index_of_get == umax && pcs_of_valid_cmds.back() >= get)
				{
					index_of_get = pcs_of_valid_cmds.size() - 1;
					until = index_of_get + 1;

					if (count < 0 && pcs_of_valid_cmds.back() == get)
					{
						until -= count;
					}
				}
			}

			if (index_of_get == umax || pcs_of_valid_cmds[index_of_get] != get)
			{
				return {0, get};
			}

			if (count < 0)
			{
				const u32 found_cmds_count = static_cast<u32>(std::min<s64>(-count, pcs_of_valid_cmds.size() - 1LL - index_of_get));

				return {found_cmds_count, pcs_of_valid_cmds[index_of_get + found_cmds_count]};
			}

			const u32 found_cmds_count = std::min<u32>(count, ::size32(pcs_of_valid_cmds) - 1);

			return {found_cmds_count, *(pcs_of_valid_cmds.end() - 1 - found_cmds_count)};
		};

		auto pair = probe_code_region(start);

		if (!pair.first)
		{
			pair = probe_code_region(true_get);
		}

		return pair;
	}

	void thread::recover_fifo(std::source_location src_loc)
	{
		// vanillad1: X548.3 T2 (modes 3-4, on A; q2: recovery is A's, only after B drained): A stops until B ran everything A
		// posted before it moves its read position back
		if (vd1_halves::threaded() && vd1_at::is_a()) [[unlikely]]
		{
			vd1_at::fence('V', false); // vd1_athread.h: 'V' recovery
		}

		bool kill_itself = g_cfg.core.rsx_fifo_accuracy == rsx_fifo_mode::as_ps3;

		const u64 current_time = get_system_time();

		if (recovered_fifo_cmds_history.size() == 20u)
		{
			const auto cmd_info = recovered_fifo_cmds_history.front();

			// Check timestamp of last tracked cmd
			// Shorten the range of forbidden difference if driver wake-up delay is used
			if (current_time - cmd_info.timestamp < 2'000'000u - std::min<u32>(g_cfg.video.driver_wakeup_delay * 700, 1'400'000))
			{
				// Probably hopeless
				kill_itself = true;
			}

			// Erase the last command from history, keep the size of the queue the same
			recovered_fifo_cmds_history.pop();
		}

		if (kill_itself)
		{
			fmt::throw_exception("Dead FIFO commands queue state has been detected!"
				"\nTry increasing \"Driver Wake-Up Delay\" setting or setting \"RSX FIFO Accuracy\" to \"%s\", both in Advanced settings. Called from %s", std::min<rsx_fifo_mode>(rsx_fifo_mode{static_cast<u32>(g_cfg.core.rsx_fifo_accuracy.get()) + 1}, rsx_fifo_mode::atomic_ordered), src_loc);
		}

		// Error. Should reset the queue
		fifo_ctrl->set_get(restore_point);
		fifo_ret_addr = saved_fifo_ret;
		std::this_thread::sleep_for(2ms);
		fifo_ctrl->abort();

		// vanillad1: X548.3 T2 cut: A's flag read and cleared as stock's exchange did (vd1_was), so mode 2 can tell B's flag
		const bool vd1_was = std::exchange(in_begin_end, false);
		if (vd1_was && !rsx::method_registers.current_draw_clause.empty())
		{
			// vanillad1: X548.3 S2.1: the open clause goes to B (abort draw); the command side replays its barriers after
			const u32 vd1_b = vd1_halves::g_mode;
			if (vd1_b >= vd1_ev::mode_t1) [[unlikely]] // vanillad1: X548.3 T2: modes 2-4
			{
				// vanillad1: X548.3 T1: mode 2: the nop draw and the end are B's, run by the executor from the ticket (exec_b)
				vd1_s2::post_b(vd1_ticket::event::abort_draw);
				// vanillad1: X548.3 T2 review finding 6: B's end() for the abort clears the push buffers, as at a drawn END: A's next
				// clause fences at its first append again (false always in mode 2: only mode 3 sets it)
				vd1_ev::g_a.push_used = false;
			}
			else
			{
				vd1_s2::sync(vd1_ticket::event::abort_draw, true);
				execute_nop_draw();
				rsx::thread::end();
			}
			if (vd1_b) [[unlikely]] vd1_s2::after_draw(m_ctx);
		}
		else if (vd1_was && vd1_halves::posting()) [[unlikely]] // vanillad1: X548.3 T2: modes 2-4
		{
			// vanillad1: X548.3 T2 cut: an open draw with an empty clause: A's flag went down with no draw for B (stock calls no
			// end), so B's flag follows it by the draw_flag event, as A's empty END posts it (B's flag stayed up here in T1)
			vd1_s2::post(vd1_ticket::event::draw_flag, vd1_ev::draw_flag_t{ 0 });
		}

		recovered_fifo_cmds_history.push({fifo_ctrl->last_cmd(), current_time});
	}

	void thread::dump_misc(std::string& ret, std::any& custom_data) const
	{
		cpu_thread::dump_misc(ret, custom_data);

		const auto flags = +state;

		if (is_paused(flags) && flags & cpu_flag::wait)
		{
			fmt::append(ret, "\nFragment Program Hash: %X.fp", current_fragment_program.get_data() ? program_hash_util::fragment_program_utils::get_fragment_program_ucode_hash(current_fragment_program) : 0);
			fmt::append(ret, "\nVertex Program Hash: %X.vp", current_vertex_program.data.empty() ? 0 : program_hash_util::vertex_program_utils::get_vertex_program_ucode_hash(current_vertex_program));
		}
		else
		{
			fmt::append(ret, "\n");
		}
	}

	std::vector<std::pair<u32, u32>> thread::dump_callstack_list() const
	{
		std::vector<std::pair<u32, u32>> result;

		if (u32 addr = fifo_ret_addr; addr != RSX_CALL_STACK_EMPTY)
		{
			result.emplace_back(addr, 0);
		}

		return result;
	}

	void thread::fifo_wake_delay(u64 div)
	{
		// TODO: Nanoseconds accuracy
		u64 remaining = g_cfg.video.driver_wakeup_delay;

		if (!remaining)
		{
			return;
		}

		// Some cases do not need full delay
		remaining = utils::aligned_div(remaining, div);
		const u64 until = get_system_time() + remaining;

		while (true)
		{
#ifdef __linux__
			// NOTE: Assumption that timer initialization has succeeded
			constexpr u64 host_min_quantum = 10;
#else
			// Host scheduler quantum for windows (worst case)
			// NOTE: On ps3 this function has very high accuracy
			constexpr u64 host_min_quantum = 500;
#endif
			if (remaining >= host_min_quantum)
			{
#ifdef __linux__
				thread_ctrl::wait_for(remaining, false);
#else
				// Wait on multiple of min quantum for large durations to avoid overloading low thread cpus
				thread_ctrl::wait_for(remaining - (remaining % host_min_quantum), false);
#endif
			}
			// TODO: Determine best value for yield delay
			else if (remaining >= host_min_quantum / 2)
			{
				std::this_thread::yield();
			}
			else
			{
				busy_wait(100);
			}

			const u64 current = get_system_time();

			if (current >= until)
			{
				break;
			}

			remaining = until - current;
		}
	}

	u32 thread::get_fifo_cmd() const
	{
		// Last fifo cmd for logging and utility
		return fifo_ctrl->last_cmd();
	}

	void invalid_method(context*, u32, u32);

	void thread::dump_regs(std::string& result, std::any& /*custom_data*/) const
	{
		if (ctrl)
		{
			fmt::append(result, "FIFO: GET=0x%07x, PUT=0x%07x, REF=0x%08x\n", +ctrl->get, +ctrl->put, +ctrl->ref);
		}

		for (u32 i = 0; i < 1 << 14; i++)
		{
			if (rsx::methods[i] == &invalid_method)
			{
				continue;
			}

			switch (i)
			{
			case NV4097_NO_OPERATION:
			case NV4097_INVALIDATE_L2:
			case NV4097_INVALIDATE_VERTEX_FILE:
			case NV4097_INVALIDATE_VERTEX_CACHE_FILE:
			case NV4097_INVALIDATE_ZCULL:
			case NV4097_WAIT_FOR_IDLE:
			case NV4097_PM_TRIGGER:
			case NV4097_ZCULL_SYNC:
				continue;

			case NV308A_COLOR:
			{
				i = NV3089_SET_OBJECT;
				continue;
			}
			default:
			{
				break;
			}
			}

			fmt::append(result, "[%04x] ", i);
			ensure(rsx::get_pretty_printing_function(i))(result, i, method_registers.registers[i]);
			result += '\n';
		}
	}

	flags32_t thread::read_barrier(u32 memory_address, u32 memory_range, bool unconditional)
	{
		flags32_t zcull_flags = (unconditional)? reports::sync_none : reports::sync_defer_copy;
		return zcull_ctrl->read_barrier(this, memory_address, memory_range, zcull_flags);
	}

	void thread::notify_zcull_info_changed()
	{
		check_zcull_status(false);
	}

	void thread::on_notify_memory_mapped(u32 address, u32 size)
	{
		rsx::vd1_wait::site_tag vd1_st("map"); // vanillad1: X548.3 build W: the texture cache lock's holder census
		// In the case where an unmap is followed shortly after by a remap of the same address space
		// we must block until RSX has invalidated the memory
		// or lock m_mtx_task and do it ourselves

		if (!rsx_thread_running)
			return;

		reader_lock lock(m_mtx_task);

		const auto map_range = address_range32::start_length(address, size);

		if (!m_invalidated_memory_range.valid())
			return;

		if (m_invalidated_memory_range.overlaps(map_range))
		{
			lock.upgrade();
			handle_invalidated_memory_range();
		}
	}

	void thread::on_notify_pre_memory_unmapped(u32 address, u32 size, std::vector<std::pair<u64, u64>>& event_data)
	{
		rsx::vd1_wait::site_tag vd1_st("unmap"); // vanillad1: X548.3 build W: the texture cache lock's holder census
		// Always flush MM if memory mapping is going to change.
		rsx::mm_flush();

		if (rsx_thread_running && address < rsx::constants::local_mem_base)
		{
			// Each bit represents io entry to be unmapped
			u64 unmap_status[512 / 64]{};

			for (u32 ea = address >> 20, end = ea + (size >> 20); ea < end; ea++)
			{
				const u32 io = std::rotl<u32>(iomap_table.io[ea], 32 - 20);

				if (io + 1)
				{
					unmap_status[io / 64] |= 1ull << (io & 63);
					iomap_table.io[ea].release(-1);
					iomap_table.ea[io].release(-1);
				}
			}

			auto& cfg = g_fxo->get<gcm_config>();

			std::optional<std::unique_lock<shared_mutex>> hle_lock;

			for (u32 i = 0; i < std::size(unmap_status); i++)
			{
				// TODO: Check order when sending multiple events
				if (u64 to_unmap = unmap_status[i])
				{
					if (isHLE)
					{
						if (!hle_lock)
						{
							hle_lock = std::unique_lock{cfg.gcmio_mutex};
						}

						int bit = 0;

						while (to_unmap)
						{
							bit = (std::countr_zero<u64>(std::rotl<u64>(to_unmap, 0 - bit)) + bit);
							to_unmap &= ~(1ull << bit);

							constexpr u16 null_entry = 0xFFFF;
							const u32 ea = std::exchange(cfg.offsetTable.eaAddress[(i * 64 + bit)], null_entry);

							if (ea < (rsx::constants::local_mem_base >> 20))
							{
								cfg.offsetTable.eaAddress[ea] = null_entry;
							}
						}

						continue;
					}

					// Each 64 entries are grouped by a bit
					const u64 io_event = SYS_RSX_EVENT_UNMAPPED_BASE << i;
					event_data.emplace_back(io_event, to_unmap);
				}
			}

			if (hle_lock)
			{
				hle_lock->unlock();
			}

			// Pause RSX thread momentarily to handle unmapping
			eng_lock elock(this);

			// Queue up memory invalidation
			std::lock_guard lock(m_mtx_task);
			const bool existing_range_valid = m_invalidated_memory_range.valid();
			const auto unmap_range = address_range32::start_length(address, size);

			if (existing_range_valid && m_invalidated_memory_range.touches(unmap_range))
			{
				// Merge range-to-invalidate in case of consecutive unmaps
				m_invalidated_memory_range.set_min_max(unmap_range);
			}
			else
			{
				if (existing_range_valid)
				{
					// We can only delay consecutive unmaps.
					// Otherwise, to avoid VirtualProtect failures, we need to do the invalidation here
					handle_invalidated_memory_range();
				}

				m_invalidated_memory_range = unmap_range;
			}

			m_eng_interrupt_mask |= rsx::memory_config_interrupt;
		}
	}

	void thread::on_notify_post_memory_unmapped(u64 event_data1, u64 event_data2)
	{
		if (!isHLE)
		{
			send_event(0, event_data1, event_data2);
		}
	}

	// NOTE: m_mtx_task lock must be acquired before calling this method
	void thread::handle_invalidated_memory_range()
	{
		AUDIT(!m_mtx_task.is_free());
		m_eng_interrupt_mask.clear(rsx::memory_config_interrupt);

		if (!m_invalidated_memory_range.valid())
		{
			return;
		}

		if (is_stopped())
		{
			// We only need to commit host-resident memory to the guest in case of savestates or captures.
			on_invalidate_memory_range(m_invalidated_memory_range, rsx::invalidation_cause::read);
		}

		// Host sync
		rsx::mm_flush();

		on_invalidate_memory_range(m_invalidated_memory_range, rsx::invalidation_cause::unmap);
		m_invalidated_memory_range.invalidate();
	}

	void thread::renderctl(u32 request_code, void* /*args*/)
	{
		switch (request_code)
		{
		case rsx::mm_backend_ctrl::cmd_mm_flush:
			rsx::mm_flush();
			break;
		default:
			fmt::throw_exception("Unknown backend request: 0x%x", request_code);
		}
	}

	//Pause/cont wrappers for FIFO ctrl. Never call this from rsx thread itself!
	void thread::pause()
	{
		external_interrupt_lock++;

		// vanillad1: X548.3 T2 review finding 12: modes 3-4: the wait from this request to B's ack is timed (A's stops line);
		// one load in the other modes (a pause is rare: iomap, unmap, the FIFO set)
		const bool vd1_timed = vd1_halves::threaded();
		const u64 vd1_t0 = vd1_timed ? utils::get_tsc() : 0;

		while (!external_interrupt_ack && !is_stopped())
		{
			utils::pause();
		}

		if (vd1_timed) [[unlikely]]
		{
			vd1_at::note_pause_wait(utils::get_tsc() - vd1_t0);
		}
	}

	void thread::unpause()
	{
		// TODO: Clean this shit up
		external_interrupt_lock--;
	}

	void thread::wait_pause()
	{
		do
		{
			if (g_cfg.video.multithreaded_rsx)
			{
				g_fxo->get<rsx::dma_manager>().sync();
			}

			external_interrupt_ack.store(true);

			while (external_interrupt_lock && (cpu_flag::ret - state))
			{
				// TODO: Investigate non busy-spinning method
				utils::pause();
			}

			external_interrupt_ack.store(false);
		}
		while (external_interrupt_lock && (cpu_flag::ret - state));
	}

	u32 thread::get_load()
	{
		// Average load over around 30 frames
		if (!performance_counters.last_update_timestamp || performance_counters.sampled_frames > 30)
		{
			const auto timestamp = get_system_time();
			const auto idle = performance_counters.idle_time.load();
			const auto elapsed = timestamp - performance_counters.last_update_timestamp;

			if (elapsed > idle)
				performance_counters.approximate_load = static_cast<u32>((elapsed - idle) * 100 / elapsed);
			else
				performance_counters.approximate_load = 0u;

			performance_counters.vd1_idle_total += idle; // vanillad1: RSX timers (P3)
			performance_counters.idle_time = 0;
			performance_counters.sampled_frames = 0;
			performance_counters.last_update_timestamp = timestamp;
		}

		return performance_counters.approximate_load;
	}

	void thread::on_frame_end(u32 buffer, bool forced)
	{
		bool pause_emulator = false;

		// MM sync. This is a pre-emptive operation, so we can use a deferred request.
		rsx::mm_flush_lazy();

		// Marks the end of a frame scope GPU-side
		if (g_user_asked_for_frame_capture.exchange(false) && !capture_current_frame)
		{
			capture_current_frame = true;
			frame_debug.reset();
			frame_capture.reset();

			// random number just to jumpstart the size
			frame_capture.replay_commands.reserve(8000);

			// capture first tile state with nop cmd
			rsx::frame_capture_data::replay_command replay_cmd;
			replay_cmd.rsx_command = std::make_pair(NV4097_NO_OPERATION, 0);
			frame_capture.replay_commands.push_back(std::move(replay_cmd));
			capture::capture_display_tile_state(this, frame_capture.replay_commands.back());
		}
		else if (capture_current_frame)
		{
			capture_current_frame = false;

			const std::string file_path = fs::get_config_dir() + "captures/" + (Emu.GetTitleID().empty() ? Emu.GetTitle() : Emu.GetTitleID()) + "_" + date_time::current_time_narrow() + "_capture.rrc.gz";

			fs::pending_file temp(file_path);

			utils::serial save_manager;

			if (temp.file)
			{
				save_manager.m_file_handler = make_compressed_serialization_file_handler(temp.file);
				save_manager(frame_capture);

				save_manager.m_file_handler->finalize(save_manager);

				if (temp.commit(false))
				{
					rsx_log.success("Capture successful: %s", file_path);
					frame_capture.reset();
					pause_emulator = true;
				}
				else
				{
					rsx_log.error("Capture failed: %s (%s)", file_path, fs::g_tls_error);
				}
			}
			else
			{
				rsx_log.fatal("Capture failed: %s (%s)", file_path, fs::g_tls_error);
			}
		}

		if (zcull_ctrl->has_pending())
		{
			// NOTE: This is a workaround for buggy games.
			// Some applications leave the zpass/stats gathering active but don't use the information.
			// This can lead to the zcull unit using up all the memory queueing up operations that never get consumed.
			// Seen in Diablo III and Yakuza 5
			zcull_ctrl->clear(this, CELL_GCM_ZPASS_PIXEL_CNT | CELL_GCM_ZCULL_STATS);
		}

		// vanillad1: RSX timers (P3): this frame's wall time and RSX idle time
		if (m_profiler.enabled)
		{
			const u64 vd1_now = get_system_time();
			const u64 vd1_idle = performance_counters.vd1_idle_total + performance_counters.idle_time.load();
			m_frame_stats.vd1_frame = m_vd1_last_flip ? static_cast<s64>(vd1_now - m_vd1_last_flip) : 0;
			m_frame_stats.vd1_idle = m_vd1_last_flip ? static_cast<s64>(vd1_idle - m_vd1_last_idle) : 0;
			m_vd1_last_flip = vd1_now;
			m_vd1_last_idle = vd1_idle;
		}

		// Save current state
		m_frame_stats.vd1_collapsed = m_flattener.get_collapsed(); // vanillad1: flatten repeat draws (P8)
		m_queued_flip.stats = m_frame_stats;
		m_queued_flip.push(buffer);
		m_queued_flip.skip_frame = skip_current_frame;

		// vanillad1: X548.3 T1: the flattener is A's (the FIFO reader's): inside mode 2's executor (exec_queue_event, exec_flip_command)
		// its evaluation is handed to A, which runs it once the executor is done, before the posting handler goes on
		// (vd1_s2::run_a_tail; nothing between reads the flattener). Elsewhere (and in modes 0 / 1) inline as stock.
		const bool vd1_defer = is_current_thread() && vd1_s2::defer_a_part(); // t1_review.md finding 2: the RSX thread first (g_exec_depth is its own)
		const auto vd1_a_part = [](void* self, u32 draws, bool forced_end)
		{
			thread* const t = static_cast<thread*>(self);
			if (forced_end) t->m_flattener.force_disable();
			else t->m_flattener.evaluate_performance(draws);
		};

		if (!forced) [[likely]]
		{
			if (!g_cfg.video.disable_FIFO_reordering)
			{
				// Try to enable FIFO optimizations
				// Only rarely useful for some games like RE4
				if (vd1_defer) [[unlikely]] vd1_s2::set_a_tail(vd1_a_part, this, m_frame_stats.draw_calls, false);
				else m_flattener.evaluate_performance(m_frame_stats.draw_calls);
			}

			if (g_cfg.video.frame_skip_enabled)
			{
				m_skip_frame_ctr++;

				if (m_skip_frame_ctr >= g_cfg.video.consecutive_frames_to_draw)
					m_skip_frame_ctr = -g_cfg.video.consecutive_frames_to_skip;

				skip_current_frame = (m_skip_frame_ctr < 0);
			}
		}
		else
		{
			if (!g_cfg.video.disable_FIFO_reordering)
			{
				// Flattener is unusable due to forced random flips
				if (vd1_defer) [[unlikely]] vd1_s2::set_a_tail(vd1_a_part, this, 0, true); // vanillad1: X548.3 T1
				else m_flattener.force_disable();
			}

			if (g_cfg.video.frame_skip_enabled)
			{
				rsx_log.error("Frame skip is not compatible with this application");
			}
		}

		if (pause_emulator)
		{
			Emu.Pause();
			thread_ctrl::wait_for(30'000);
		}

		// Reset current stats
		m_frame_stats = {};
		m_profiler.enabled = !!g_cfg.video.debug_overlay;
	}

	f64 thread::get_cached_display_refresh_rate()
	{
		constexpr u64 uses_per_query = 512;

		f64 result = m_cached_display_rate;
		u64 count = m_display_rate_fetch_count++;

		while (true)
		{
			if (count % 512 == 0)
			{
				result = get_display_refresh_rate();
				m_cached_display_rate.store(result);
				m_display_rate_fetch_count += uses_per_query; // Notify users of the new value
				break;
			}

			const u64 new_count = m_display_rate_fetch_count;
			const f64 new_cached = m_cached_display_rate;

			if (result == new_cached && count / uses_per_query == new_count / uses_per_query)
			{
				break;
			}

			// An update might have gone through
			count = new_count;
			result = new_cached;
		}

		return result;
	}

	bool thread::request_emu_flip(u32 buffer)
	{
		if (is_current_thread()) // requested through command buffer
		{
			// NOTE: The flip will clear any queued flip requests
			handle_emu_flip(buffer);
		}
		else // requested 'manually' through ppu syscall
		{
			if (async_flip_requested & flip_request::emu_requested)
			{
				// ignore multiple requests until previous happens
				return true;
			}

			async_flip_buffer = buffer;
			async_flip_requested |= flip_request::emu_requested;

			m_eng_interrupt_mask |= rsx::display_interrupt;

			if (state & cpu_flag::exit)
			{
				// Resubmit possibly-ignored flip on savestate load
				return false;
			}
		}

		return true;
	}

	void thread::handle_emu_flip(u32 buffer)
	{
		if (m_queued_flip.in_progress)
		{
			// Rescursion not allowed!
			return;
		}

		if (!m_queued_flip.pop(buffer))
		{
			// Frame was not queued before flipping
			on_frame_end(buffer, true);
			ensure(m_queued_flip.pop(buffer));
		}

		double limit = 0.;
		const auto frame_limit = g_disable_frame_limit ? frame_limit_type::none : g_cfg.video.frame_limit;

		switch (frame_limit)
		{
		case frame_limit_type::none: limit = g_cfg.core.max_cpu_preempt_count_per_frame ? static_cast<double>(g_cfg.video.vblank_rate) : 0.; break;
		case frame_limit_type::_30: limit = 30.; break;
		case frame_limit_type::_50: limit = 50.; break;
		case frame_limit_type::_60: limit = 60.; break;
 		case frame_limit_type::_120: limit = 120.; break;
		case frame_limit_type::display_rate: limit = get_cached_display_refresh_rate(); break;
		case frame_limit_type::_auto: limit = static_cast<double>(g_cfg.video.vblank_rate); break;
		case frame_limit_type::_ps3: limit = 0.; break;
		case frame_limit_type::infinite: limit = 0.; break;
		default:
			break;
		}

		if (double limit2 = g_cfg.video.second_frame_limit; limit2 >= 0.1 && (limit2 < limit || !limit))
		{
			// Apply a second limit
			limit = limit2;
		}

		if (limit)
		{
			const u64 needed_us = static_cast<u64>(1000000 / limit);
			const u64 time = std::max<u64>(get_system_time(), target_rsx_flip_time > needed_us ? target_rsx_flip_time - needed_us : 0);

			if (int_flip_index)
			{
				if (target_rsx_flip_time > time + 1000)
				{
					const auto delay_us = target_rsx_flip_time - time;
					lv2_obj::wait_timeout(delay_us, nullptr, false);
					performance_counters.idle_time += delay_us;
				}
			}

			target_rsx_flip_time = std::max(time, target_rsx_flip_time) + needed_us;
			flip_notification_count = 1;
		}
		else if (frame_limit == frame_limit_type::_ps3)
		{
			bool exit = false;

			if (vblank_at_flip == umax)
			{
				vblank_at_flip = +vblank_count;
				flip_notification_count = 1;
				exit = true;
			}

			if (requested_vsync && (exit || vblank_at_flip == vblank_count))
			{
				// Not yet signaled, handle it later
				async_flip_requested |= flip_request::emu_requested;
				async_flip_buffer = buffer;
				return;
			}

			vblank_at_flip = umax;
		}
		else
		{
			flip_notification_count = 1;
		}

		int_flip_index += flip_notification_count;

		current_display_buffer = buffer;
		m_queued_flip.emu_flip = true;
		m_queued_flip.in_progress = true;
		m_queued_flip.skip_frame |= g_cfg.video.disable_video_output && !g_cfg.video.perf_overlay.enabled;

		flip(m_queued_flip);

		last_guest_flip_timestamp = get_system_time() - 1000000;
		flip_status = CELL_GCM_DISPLAY_FLIP_STATUS_DONE;
		m_queued_flip.in_progress = false;

		while (flip_notification_count--)
		{
			if (!isHLE)
			{
				sys_rsx_context_attribute(0x55555555, 0xFEC, buffer, 0, 0, 0);

				if (unsent_gcm_events)
				{
					// TODO: A proper fix
					return;
				}

				continue;
			}

			if (auto ptr = flip_handler)
			{
				intr_thread->cmd_list
				({
					{ ppu_cmd::set_args, 1 }, u64{ 1 },
					{ ppu_cmd::lle_call, ptr },
					{ ppu_cmd::sleep, 0 }
				});

				intr_thread->cmd_notify.store(1);
				intr_thread->cmd_notify.notify_one();
			}
		}
	}

	void thread::evaluate_cpu_usage_reduction_limits()
	{
		const u64 max_preempt_count = g_cfg.core.max_cpu_preempt_count_per_frame;

		if (!max_preempt_count)
		{
			frame_times.clear();
			lv2_obj::set_yield_frequency(0, 0);
			return;
		}

		const u64 current_time = get_system_time();
		const u64 current_tsc = utils::get_tsc();
		u64 preempt_count = 0;

		if (frame_times.size() >= 60)
		{
			u64 diffs = 0;

			for (usz i = 1; i < frame_times.size(); i++)
			{
				const u64 cur_diff = frame_times[i].timestamp - frame_times[i - 1].timestamp;
				diffs += cur_diff;
			}

			const usz avg_frame_time = diffs / 59;

			u32 lowered_delay = 0;
			u32 raised_delay = 0;
			bool can_reevaluate = true;
			u64 prev_preempt_count = umax;

			for (usz i = frame_times.size() - 30; i < frame_times.size(); i++)
			{
				if (prev_preempt_count == umax)
				{
					prev_preempt_count = frame_times[i].preempt_count;
					continue;
				}

				if (prev_preempt_count != frame_times[i].preempt_count)
				{
					if (prev_preempt_count > frame_times[i].preempt_count)
					{
						lowered_delay++;
					}
					else if (prev_preempt_count < frame_times[i].preempt_count)
					{
						raised_delay++;
					}

					if (i > frame_times.size() - 30)
					{
						// Slow preemption count increase
						can_reevaluate = false;
					}
				}

				prev_preempt_count = frame_times[i].preempt_count;
			}

			preempt_count = std::min<u64>(frame_times.back().preempt_count, max_preempt_count);

			u32 fails = 0;
			u32 hard_fails = 0;
			bool is_last_frame_a_fail = false;

			auto abs_dst = [](u64 a, u64 b)
			{
				return a >= b ? a - b : b - a;
			};

			for (u32 i = 1; i <= frame_times.size(); i++)
			{
				const u64 cur_diff = (i == frame_times.size() ? current_time : frame_times[i].timestamp) - frame_times[i - 1].timestamp;

				if (const u64 diff_of_diff = abs_dst(cur_diff, avg_frame_time);
					diff_of_diff >= avg_frame_time / 7)
				{
					if (diff_of_diff >= avg_frame_time / 3)
					{
						raised_delay++;
						hard_fails++;

						if (i == frame_times.size())
						{
							is_last_frame_a_fail = true;
						}
					}

					if (fails != umax)
					{
						fails++;
					}
				}
			}

			bool hard_measures_taken = false;
			const usz fps_10 = 10'000'000 / avg_frame_time;

			auto lower_preemption_count = [&]()
			{
				if (preempt_count >= 10)
				{
					preempt_count -= 10;
				}
				else
				{
					preempt_count = 0;
				}

				if ((hard_fails > 2 || fails > 20) && is_last_frame_a_fail)
				{
					hard_measures_taken = preempt_count > 1;
					preempt_count = preempt_count * 7 / 8;
					prevent_preempt_increase_tickets = 10;
				}
				else
				{
					prevent_preempt_increase_tickets = std::max<u32>(7, prevent_preempt_increase_tickets);
				}
			};

			const u64 vblank_rate_10 = g_cfg.video.vblank_rate * 10;

			if (can_reevaluate)
			{
				const bool is_avg_fps_ok = (abs_dst(fps_10, 300) < 3 || abs_dst(fps_10, 600) < 4 || abs_dst(fps_10, vblank_rate_10) < 4 || abs_dst(fps_10, vblank_rate_10 / 2) < 3);

				if (!hard_fails && fails < 6 && is_avg_fps_ok)
				{
					if (prevent_preempt_increase_tickets)
					{
						prevent_preempt_increase_tickets--;
					}
					else
					{
						preempt_count = std::min<u64>(preempt_count + 4, max_preempt_count);
					}
				}
				else
				{
					lower_preemption_count();
				}
			}
			// Sudden FPS drop detection
			else if ((fails > 13 || hard_fails > 2 || !(abs_dst(fps_10, 300) < 20 || abs_dst(fps_10, 600) < 30 || abs_dst(fps_10, g_cfg.video.vblank_rate * 10) < 30 || abs_dst(fps_10, g_cfg.video.vblank_rate * 10 / 2) < 20)) && lowered_delay < raised_delay && is_last_frame_a_fail)
			{
				lower_preemption_count();
			}

			perf_log.trace("CPU preemption control: reeval=%d, preempt_count=%llu, fails=%u, hard=%u, avg_frame_time=%llu, highered=%u, lowered=%u, taken=%u", can_reevaluate, preempt_count, fails, hard_fails, avg_frame_time, raised_delay, lowered_delay, ::g_lv2_preempts_taken.load());

			if (hard_measures_taken)
			{
				preempt_fail_old_preempt_count = std::max<u64>(preempt_fail_old_preempt_count, std::min<u64>(frame_times.back().preempt_count, max_preempt_count));
			}
			else if (preempt_fail_old_preempt_count)
			{
				perf_log.error("Lowering current preemption count significantly due to a performance drop, if this issue persists frequently consider lowering max preemptions count to 'new-count' or lower. (old-count=%llu, new-count=%llu)", preempt_fail_old_preempt_count, preempt_count);
				preempt_fail_old_preempt_count = 0;
			}

			const u64 tsc_diff = (current_tsc - frame_times.back().tsc);
			const u64 time_diff = (current_time - frame_times.back().timestamp);
			const u64 preempt_diff = tsc_diff * (1'000'000 / 30) / (time_diff * std::max<u64>(preempt_count, 1ull));

			if (!preempt_count)
			{
				lv2_obj::set_yield_frequency(0, 0);
			}
			else if (abs_dst(fps_10, 300) < 30)
			{
				// Set an upper limit so a backoff technique would be taken if there is a sudden performance drop
				// Allow 4% of no yield to reduce significantly the risk of stutter
				lv2_obj::set_yield_frequency(preempt_diff, current_tsc + (tsc_diff * (1'000'000 * 96 / (30 * 100)) / time_diff));
			}
			else if (abs_dst(fps_10, 600) < 40)
			{
				// 5% for 60fps
				lv2_obj::set_yield_frequency(preempt_diff, current_tsc + (tsc_diff * (1'000'000 * 94 / (60 * 100)) / time_diff));
			}
			else if (abs_dst(fps_10, vblank_rate_10) < 40)
			{
				lv2_obj::set_yield_frequency(preempt_diff, current_tsc + (tsc_diff * (1'000'000 * 94 / (vblank_rate_10 * 10)) / time_diff));
			}
			else if (abs_dst(fps_10, vblank_rate_10 / 2) < 30)
			{
				lv2_obj::set_yield_frequency(preempt_diff, current_tsc + (tsc_diff * (1'000'000 * 96 / ((vblank_rate_10 / 2) * 10)) / time_diff));
			}
			else
			{
				// Undetected case, last 12% is with no yield
				lv2_obj::set_yield_frequency(preempt_diff, current_tsc + (tsc_diff * 88 / 100));
			}

			frame_times.pop_front();
		}
		else
		{
			lv2_obj::set_yield_frequency(0, 0);
		}

		frame_times.push_back(frame_time_t{preempt_count, current_time, current_tsc});
	}

	void vblank_thread::set_thread(std::shared_ptr<named_thread<std::function<void()>>> thread)
	{
		std::swap(m_thread, thread);
	}

	vblank_thread& vblank_thread::operator=(thread_state state)
	{
		if (m_thread)
		{
			*m_thread = state;
		}

		return *this;
	}
} // namespace rsx
