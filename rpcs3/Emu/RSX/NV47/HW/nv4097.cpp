#include "stdafx.h"
#include "nv4097.h"
#include "nv47_sync.hpp"

#include "Emu/RSX/RSXThread.h"
#include "Emu/RSX/Common/BufferUtils.h"
#include "Emu/system_config.h"
#include "Emu/RSX/vd1_ticket.h" // vanillad1: X548.3 S1
#include "Emu/RSX/vd1_split.h" // vanillad1: X548.3 S2.1: the sync points (vd1_s2::sync: one branch with SP80=0)
#include "Emu/RSX/vd1_earlyread.h" // vanillad1: X548.3 T2 review E2: the mid-draw constants copy recorded (SP80=4)
// vanillad1: X548.3 T2: the stock handlers that run on A in mode 3 write and test the graphics-state flags through VD1_GS(ctx)
// (vd1_events.h): A's own there, carried to B in stream order; the thread's member otherwise (one test of the mode)

#define RSX(ctx) ctx->rsxthr
#define REGS(ctx) ctx->register_state // vanillad1: X548.3 S1 step 0: the context's register file (inline = the global)
#define RSX_CAPTURE_EVENT(name) if (RSX(ctx)->capture_current_frame) { RSX(ctx)->capture_frame(name); }

namespace rsx
{
	namespace nv4097
	{
		///// Program management

		void set_shader_program_dirty(context* ctx, u32, u32)
		{
			RSX(ctx)->m_vd1_fpscan.by_set++; // vanillad1: start scan cap (X301.1)
			VD1_GS(ctx) |= rsx::pipeline_state::fragment_program_ucode_dirty;
		}

		void set_transform_constant::decode_one([[maybe_unused]] context* ctx, u32 reg, u32 arg)
		{
			const u32 index = reg - NV4097_SET_TRANSFORM_CONSTANT;
			const u32 constant_id = index / 4;
			const u8 subreg = index % 4;
			const u32 load = REGS(ctx)->transform_constant_load();

			REGS(ctx)->transform_constants[load + constant_id][subreg] = arg;
			if (vd1_ticket::g_on) [[unlikely]] vd1_ticket::mark_slots(load + constant_id, 1); // vanillad1: X548.3 S1
		}

		void set_transform_constant::batch_decode(context* ctx, u32 reg, const std::span<const u32>& args, const std::function<bool(context*, u32, u32)>& notify)
		{
			const u32 index = reg - NV4097_SET_TRANSFORM_CONSTANT;
			const u32 constant_id = index / 4;
			const u8 subreg = index % 4;
			const u32 load = REGS(ctx)->transform_constant_load();

			auto dst = &REGS(ctx)->transform_constants[load + constant_id][subreg];
			copy_data_swap_u32(dst, args.data(), ::size32(args));

			// Notify
			const u32 last_constant_id = ((reg + ::size32(args) + 3) - NV4097_SET_TRANSFORM_CONSTANT) / 4; // Aligned div
			const u32 load_index = load + constant_id;
			const u32 load_count = last_constant_id - constant_id;
			// vanillad1: X548.3 S1; S2.1: the command side's file only (mode 1: B's replay writes B's copy, unmarked)
			if (vd1_ticket::g_on && REGS(ctx) == &rsx::method_registers) [[unlikely]] vd1_ticket::mark_slots(load_index, load_count);

			if (!notify || !notify(ctx, load_index, load_count))
			{
				RSX(ctx)->patch_transform_constants(ctx, load_index, load_count);
			}
		}

		void set_transform_constant::impl(context* ctx, u32 reg, [[maybe_unused]] u32 arg)
		{
			const u32 index = reg - NV4097_SET_TRANSFORM_CONSTANT;
			const u32 constant_id = index / 4;
			const u8 subreg = index % 4;

			// FIFO args count including this one
			const u32 fifo_args_cnt = RSX(ctx)->fifo_ctrl->get_remaining_args_count() + 1;

			// The range of methods this function resposible to
			const u32 method_range = 32 - index;

			// Get limit imposed by FIFO PUT (if put is behind get it will result in a number ignored by min)
			const u32 fifo_read_limit = static_cast<u32>(((RSX(ctx)->ctrl->put & ~3ull) - (RSX(ctx)->fifo_ctrl->get_pos())) / 4);

			const u32 count = std::min<u32>({ fifo_args_cnt, fifo_read_limit, method_range });

			const u32 load = REGS(ctx)->transform_constant_load();

			u32 rcount = count;
			if (const u32 max = (load + constant_id) * 4 + count + subreg, limit = 468 * 4; max > limit)
			{
				// Ignore addresses outside the usable [0, 467] range
				rsx_log.warning("Invalid transform register index (load=%u, index=%u, count=%u)", load, index, count);

				if ((max - count) < limit)
					rcount -= max - limit;
				else
					rcount = 0;
			}

			if (rcount == 0)
			{
				// Out-of-bounds write is a NOP
				rsx_log.trace("Out of bounds write for transform constant block.");
				RSX(ctx)->fifo_ctrl->skip_methods(fifo_args_cnt - 1);
				return;
			}

			if (RSX(ctx)->in_begin_end && !REGS(ctx)->current_draw_clause.empty())
			{
				// Updating constants mid-draw is messy. Defer the writes
				// vanillad1: X548.3 S1 step 0: every clause keeps its own copy of the words (was: an SP40 clause only, X527.17j
				// DMERGE review 2), taken now from the address stock's replay read them later (vm::base of
				// translate_address(get_pos()), rcount words): the same bytes, and the back half never reads command memory.
				// (SP40's copy came from get_current_arg_ptr, which zero-pads a short span; this one matches stock exactly.)
				{
					const u32 vd1_ea = RSX(ctx)->fifo_ctrl->translate_address(RSX(ctx)->fifo_ctrl->get_pos());
					// vanillad1: X548.3 T2 review E2 (modes 3-4): A reads these rcount words from command memory itself and skips them (never
					// dispatched, never handed out by get_current_arg_ptr): the lazy fences' net over them, and in mode 4 the early-read
					// check's copy (a span, at this read's stream position)
					if (vd1_ev::t2()) [[unlikely]]
					{
						vd1_at::lz_net(vd1_ea, rcount * 4, 'a');
						if (vd1_er::on())
						{
							vd1_er::a_span(vd1_ea, rcount * 4, vd1_er::s_span);
						}
					}
					const auto vd1_src = static_cast<const u32*>(vm::base(vd1_ea));
					REGS(ctx)->current_draw_clause.vd1_insert_constants_copy(
						std::span<const u32>(vd1_src, rcount), rcount, reg - NV4097_SET_TRANSFORM_CONSTANT);
				}

				RSX(ctx)->fifo_ctrl->skip_methods(rcount - 1);
				return;
			}

			const auto values = &REGS(ctx)->transform_constants[load + constant_id][subreg];

			const auto fifo_span = RSX(ctx)->fifo_ctrl->get_current_arg_ptr(rcount);

			if (fifo_span.size() < rcount)
			{
				rcount = ::size32(fifo_span);
			}

			if (vd1_ticket::g_on) [[unlikely]] vd1_ticket::mark_slots(load + constant_id, (subreg + rcount + 3) / 4); // vanillad1: X548.3 S1

			if (VD1_GS(ctx) & rsx::pipeline_state::transform_constants_dirty)
			{
				// Minor optimization: don't compare values if we already know we need invalidation
				copy_data_swap_u32(values, fifo_span.data(), rcount);
			}
			else
			{
				if (copy_data_swap_u32_cmp(values, fifo_span.data(), rcount))
				{
					// Transform constants invalidation is expensive (~8k bytes per update)
					VD1_GS(ctx) |= rsx::pipeline_state::transform_constants_dirty;
				}
			}

			RSX(ctx)->fifo_ctrl->skip_methods(rcount - 1);
		}

		void set_transform_program::impl(context* ctx, u32 reg, u32 /*arg*/)
		{
			const u32 index = reg - NV4097_SET_TRANSFORM_PROGRAM;

			// FIFO args count including this one
			const u32 fifo_args_cnt = RSX(ctx)->fifo_ctrl->get_remaining_args_count() + 1;

			// The range of methods this function resposible to
			const u32 method_range = 32 - index;

			// Get limit imposed by FIFO PUT (if put is behind get it will result in a number ignored by min)
			const u32 fifo_read_limit = static_cast<u32>(((RSX(ctx)->ctrl->put & ~3ull) - (RSX(ctx)->fifo_ctrl->get_pos())) / 4);

			const u32 count = std::min<u32>({ fifo_args_cnt, fifo_read_limit, method_range });

			const u32 load_pos = REGS(ctx)->transform_program_load();

			u32 rcount = count;

			if (const u32 max = load_pos * 4 + rcount + (index % 4);
				max > max_vertex_program_instructions * 4)
			{
				rsx_log.warning("Program buffer overflow! Attempted to write %u VP instructions.", max / 4);
				rcount -= max - (max_vertex_program_instructions * 4);
			}

			if (!rcount)
			{
				// Out-of-bounds write is a NOP
				rsx_log.trace("Out of bounds write for transform program block.");
				RSX(ctx)->fifo_ctrl->skip_methods(fifo_args_cnt - 1);
				return;
			}

			const auto fifo_span = RSX(ctx)->fifo_ctrl->get_current_arg_ptr(rcount);

			if (fifo_span.size() < rcount)
			{
				rcount = ::size32(fifo_span);
			}

			const auto out_ptr = &REGS(ctx)->transform_program[load_pos * 4 + index % 4];

			pipeline_state to_set_dirty = rsx::pipeline_state::vertex_program_ucode_dirty;

			if (rcount >= 4 && !VD1_GS(ctx).test(rsx::pipeline_state::vertex_program_ucode_dirty))
			{
				// Assume clean
				to_set_dirty = {};

				const usz first_index_off = 0;
				const usz second_index_off = (((rcount / 4) - 1) / 2) * 4;

				const u64 src_op1_2 = read_from_ptr<be_t<u64>>(fifo_span, first_index_off);
				const u64 src_op2_2 = read_from_ptr<be_t<u64>>(fifo_span, second_index_off);

				// Fast comparison
				if (src_op1_2 != read_from_ptr_unsafe<u64>(out_ptr, first_index_off) || src_op2_2 != read_from_ptr_unsafe<u64>(out_ptr, second_index_off))
				{
					to_set_dirty = rsx::pipeline_state::vertex_program_ucode_dirty;
				}
			}

			if (to_set_dirty)
			{
				copy_data_swap_u32(out_ptr, fifo_span.data(), rcount);
			}
			else if (copy_data_swap_u32_cmp(out_ptr, fifo_span.data(), rcount))
			{
				to_set_dirty = rsx::pipeline_state::vertex_program_ucode_dirty;
			}

			VD1_GS(ctx) |= to_set_dirty;
			REGS(ctx)->transform_program_load_set(load_pos + ((rcount + index % 4) / 4));
			if (vd1_ticket::g_on) [[unlikely]] // vanillad1: X548.3 S1: the program words and the load advance
			{
				vd1_ticket::mark_prog(load_pos * 4 + index % 4, load_pos * 4 + index % 4 + rcount);
				vd1_ticket::mark_word(NV4097_SET_TRANSFORM_PROGRAM_LOAD);
			}
			RSX(ctx)->fifo_ctrl->skip_methods(rcount - 1);
		}

		///// Texture management

		///// Surface management

		void set_surface_dirty_bit(context* ctx, u32 reg, u32 arg)
		{
			if (arg == REGS(ctx)->latch)
			{
				return;
			}

			switch (reg)
			{
			case NV4097_SET_SURFACE_COLOR_TARGET:
				VD1_GS(ctx) |= rsx::pipeline_state::pipeline_config_dirty;
				break;
			case NV4097_SET_SURFACE_CLIP_VERTICAL:
			case NV4097_SET_SURFACE_CLIP_HORIZONTAL:
				VD1_GS(ctx) |= rsx::pipeline_state::vertex_state_dirty;
				break;
			default:
				break;
			}

			VD1_GS(ctx).set(rtt_config_dirty);
			// vanillad1: X548.3 T2 (mode 3): A clears its own (carried: B clears then sets, in stream order)
			if (vd1_ev::a_gs_here()) [[unlikely]] vd1_ev::a_gs_clear(rtt_config_contested);
			else RSX(ctx)->m_graphics_state.clear(rtt_config_contested);
		}

		void set_surface_format(context* ctx, u32 reg, u32 arg)
		{
			// The high bits of this register are just log2(dimension), ignore them
			if ((arg & 0xFFFF) == (REGS(ctx)->latch & 0xFFFF))
			{
				return;
			}

			// The important parameters have changed (format, type, antialias)
			VD1_GS(ctx) |= rsx::pipeline_state::pipeline_config_dirty;

			// Check if we need to also update fragment state
			const auto current = REGS(ctx)->decode<NV4097_SET_SURFACE_FORMAT>(arg);
			const auto previous = REGS(ctx)->decode<NV4097_SET_SURFACE_FORMAT>(REGS(ctx)->latch);

			// Check for different ROP emulation
			if (current.is_integer_color_format() != previous.is_integer_color_format())
			{
				VD1_GS(ctx) |= rsx::pipeline_state::fragment_program_state_dirty;
			}

			// If swizzle remap changed, we have to flag both the shader and the ROP parameters
			if (current.is_remapped_format() != previous.is_remapped_format())
			{
				VD1_GS(ctx) |=
					rsx::pipeline_state::fragment_program_state_dirty |
					rsx::pipeline_state::fragment_state_dirty;
			}
			// If we're still remapping outputs but the format changed, reload ROP params
			else if ((current.is_remapped_format() && *current.color_fmt() != *previous.color_fmt()))
			{
				VD1_GS(ctx) |= rsx::pipeline_state::fragment_state_dirty;
			}
			// If antialias control has changed, also update ROP parameters
			else if (*current.antialias() != *previous.antialias())
			{
				VD1_GS(ctx) |= rsx::pipeline_state::fragment_state_dirty;
			}

			set_surface_dirty_bit(ctx, reg, arg);
		}

		void set_surface_options_dirty_bit(context* ctx, u32 reg, u32 arg)
		{
			if (arg != REGS(ctx)->latch)
			{
				RSX(ctx)->on_framebuffer_options_changed(reg);
				RSX(ctx)->m_graphics_state |= rsx::pipeline_config_dirty;
			}
		}

		void set_color_mask(context* ctx, u32 reg, u32 arg)
		{
			if (arg == REGS(ctx)->latch)
			{
				return;
			}

			if (REGS(ctx)->decode<NV4097_SET_COLOR_MASK>(arg).is_invalid()) [[ unlikely ]]
			{
				// Rollback
				REGS(ctx)->decode(reg, REGS(ctx)->latch);
				return;
			}

			set_surface_options_dirty_bit(ctx, reg, arg);
		}

		void set_stencil_op(context* ctx, u32 reg, u32 arg)
		{
			if (arg == REGS(ctx)->latch)
			{
				return;
			}

			if (to_stencil_op(arg)) [[ likely ]]
			{
				set_surface_options_dirty_bit(ctx, reg, arg);
				return;
			}

			// Rollback
			REGS(ctx)->decode(reg, REGS(ctx)->latch);
		}

		void set_aa_control(context* ctx, u32 /*reg*/, u32 arg)
		{
			const auto latch = REGS(ctx)->latch;
			if (arg == latch)
			{
				return;
			}

			// Reconfigure pipeline.
			VD1_GS(ctx) |= rsx::pipeline_config_dirty;

			// If we support A2C in hardware, leave the rest upto the hardware. The pipeline config should take care of it.
			const auto& backend_config = RSX(ctx)->get_backend_config();
			if (backend_config.supports_hw_a2c &&
				backend_config.supports_hw_a2c_1spp)
			{
				return;
			}

			// No A2C hardware support or partial hardware support. Invalidate the current program if A2C state changed.
			const auto a2c_old = REGS(ctx)->decode<NV4097_SET_ANTI_ALIASING_CONTROL>(latch).msaa_alpha_to_coverage();
			const auto a2c_new = REGS(ctx)->decode<NV4097_SET_ANTI_ALIASING_CONTROL>(arg).msaa_alpha_to_coverage();
			if (a2c_old != a2c_new)
			{
				VD1_GS(ctx) |= rsx::fragment_program_state_dirty;
			}
		}

		///// Draw call setup (vertex, etc)

		void set_array_element16(context* ctx, u32, u32 arg)
		{
			if (RSX(ctx)->in_begin_end)
			{
				util::vd1_push_gate(); // vanillad1: X548.3 T2 (mode 3): the push buffers are B's too
				RSX(ctx)->GRAPH_frontend().append_array_element(arg & 0xFFFF);
				RSX(ctx)->GRAPH_frontend().append_array_element(arg >> 16);
			}
		}

		void set_array_element32(context* ctx, u32, u32 arg)
		{
			if (RSX(ctx)->in_begin_end)
			{
				util::vd1_push_gate(); // vanillad1: X548.3 T2 (mode 3): the push buffers are B's too
				RSX(ctx)->GRAPH_frontend().append_array_element(arg);
			}
		}

		void draw_arrays(context* ctx, u32 /*reg*/, u32 arg) // vanillad1: X548.3 S1 step 0: REGS(ctx) is the context's file now
		{
			REGS(ctx)->current_draw_clause.command = rsx::draw_command::array;
			rsx::registers_decoder<NV4097_DRAW_ARRAYS>::decoded_type v(arg);

			REGS(ctx)->current_draw_clause.append(v.start(), v.count());
		}

		void draw_index_array(context* ctx, u32 /*reg*/, u32 arg) // vanillad1: X548.3 S1 step 0: REGS(ctx) is the context's file now
		{
			REGS(ctx)->current_draw_clause.command = rsx::draw_command::indexed;
			rsx::registers_decoder<NV4097_DRAW_INDEX_ARRAY>::decoded_type v(arg);

			REGS(ctx)->current_draw_clause.append(v.start(), v.count());
		}

		void draw_inline_array(context* ctx, u32 /*reg*/, u32 arg) // vanillad1: X548.3 S1 step 0: REGS(ctx) is the context's file now
		{
			arg = std::bit_cast<u32, be_t<u32>>(arg);
			REGS(ctx)->current_draw_clause.command = rsx::draw_command::inlined_array;
			REGS(ctx)->current_draw_clause.inline_vertex_array.push_back(arg);
		}

		void set_transform_program_start(context* ctx, u32 reg, u32)
		{
			if (REGS(ctx)->registers[reg] != REGS(ctx)->latch)
			{
				VD1_GS(ctx) |= rsx::pipeline_state::vertex_program_ucode_dirty;
			}
		}

		void set_vertex_attribute_output_mask(context* ctx, u32 reg, u32)
		{
			if (REGS(ctx)->registers[reg] != REGS(ctx)->latch)
			{
				VD1_GS(ctx) |= rsx::pipeline_state::vertex_program_state_dirty;
			}
		}

		void set_vertex_base_offset(context* ctx, u32 reg, u32 arg)
		{
			util::push_draw_parameter_change(ctx, vertex_base_modifier_barrier, reg, arg);
		}

		void set_index_base_offset(context* ctx, u32 reg, u32 arg)
		{
			util::push_draw_parameter_change(ctx, index_base_modifier_barrier, reg, arg);
		}

		void check_index_array_dma(context* ctx, u32 reg, u32 arg)
		{
			// Check if either location or index type are invalid
			if (arg & ~(CELL_GCM_LOCATION_MAIN | (CELL_GCM_DRAW_INDEX_ARRAY_TYPE_16 << 4)))
			{
				// Ignore invalid value, recover
				REGS(ctx)->registers[reg] = REGS(ctx)->latch;
				RSX(ctx)->recover_fifo();

				rsx_log.error("Invalid NV4097_SET_INDEX_ARRAY_DMA value: 0x%x", arg);
				return;
			}

			vd1_set_index_array(ctx, reg, arg); // vanillad1: X527.17k DMERGE SP40=4
		}

		// vanillad1: X527.17k DMERGE SP40=4: in a clause SP40 built, a change of the index array (address, or DMA / type) while
		// the RSX is still in begin/end (the flattener chained across it) is deferred as a barrier, as the vertex offsets are:
		// the register keeps its value until the subdraw that follows the change. Any other clause: nothing (stock)
		void vd1_set_index_array(context* ctx, u32 reg, u32 arg)
		{
			if (!RSX(ctx)->in_begin_end || !REGS(ctx)->current_draw_clause.vd1_dmerge) [[likely]]
			{
				return;
			}
			util::push_draw_parameter_change(ctx, vd1_index_array_barrier, reg, arg, 0, reg == NV4097_SET_INDEX_ARRAY_DMA ? 1 : 0);
		}

		///// Drawing

		void set_begin_end(context* ctx, u32 /*reg*/, u32 arg)
		{
			// Ignore upper bits
			if (const u8 prim = static_cast<u8>(arg))
			{
				const auto primitive_type = to_primitive_type(prim);
				if (!primitive_type)
				{
					RSX(ctx)->in_begin_end = true;

					rsx_log.warning("Invalid NV4097_SET_BEGIN_END value: 0x%x", arg);
					return;
				}

				REGS(ctx)->current_draw_clause.reset(primitive_type);
				vd1_s2::sync(vd1_ticket::event::begin, true); // vanillad1: X548.3 S2.1: the begin ticket carries the fresh clause
				RSX(ctx)->begin();
				return;
			}

			// Check if we have immediate mode vertex data in a driver-local buffer
			if (REGS(ctx)->current_draw_clause.command == rsx::draw_command::none)
			{
				const u32 push_buffer_vertices_count = RSX(ctx)->GRAPH_frontend().get_push_buffer_vertex_count();
				const u32 push_buffer_index_count = RSX(ctx)->GRAPH_frontend().get_push_buffer_index_count();

				// Need to set this flag since it overrides some register contents
				REGS(ctx)->current_draw_clause.is_immediate_draw = true;

				if (push_buffer_index_count)
				{
					REGS(ctx)->current_draw_clause.command = rsx::draw_command::indexed;
					REGS(ctx)->current_draw_clause.append(0, push_buffer_index_count);
				}
				else if (push_buffer_vertices_count)
				{
					REGS(ctx)->current_draw_clause.command = rsx::draw_command::array;
					REGS(ctx)->current_draw_clause.append(0, push_buffer_vertices_count);
				}
			}
			else
			{
				REGS(ctx)->current_draw_clause.is_immediate_draw = false;
			}

			if (!REGS(ctx)->current_draw_clause.empty())
			{
				REGS(ctx)->current_draw_clause.compile();

				// vanillad1: X548.3 S2.1: the end ticket carries the compiled clause; B draws (and walks) its own copy, then the
				// command side replays the clause's barriers into its own file (mode 1 only; the mode is the draw's own)
				const u32 vd1_b = vd1_halves::g_mode;
				vd1_s2::sync(vd1_ticket::event::end, true);

				if (g_cfg.video.disable_video_output)
				{
					RSX(ctx)->execute_nop_draw();
					RSX(ctx)->rsx::thread::end();
					if (vd1_b) [[unlikely]] vd1_s2::after_draw(ctx);
					return;
				}

				// Notify the backend if the drawing style changes (instanced vs non-instanced)
				if (REGS(ctx)->current_draw_clause.is_trivial_instanced_draw != RSX(ctx)->is_current_vertex_program_instanced())
				{
					RSX(ctx)->m_graphics_state |= rsx::pipeline_state::xform_instancing_state_dirty;
				}

				RSX(ctx)->end();
				if (vd1_b) [[unlikely]] vd1_s2::after_draw(ctx);
			}
			else
			{
				RSX(ctx)->in_begin_end = false;
			}

			if (RSX(ctx)->pause_on_draw && RSX(ctx)->pause_on_draw.exchange(false))
			{
				RSX(ctx)->state -= cpu_flag::dbg_step;
				RSX(ctx)->state += cpu_flag::dbg_pause;
				RSX(ctx)->check_state();
			}
		}

		void clear(context* ctx, u32 /*reg*/, u32 arg)
		{
			vd1_s2::sync(vd1_ticket::event::clear); // vanillad1: X548.3 S2.1: a sync point (one branch with SP80=0)
			RSX(ctx)->clear_surface(arg);

			RSX_CAPTURE_EVENT("clear");
		}

		void clear_zcull(context* ctx, u32 /*reg*/, u32 /*arg*/)
		{
			RSX_CAPTURE_EVENT("clear zcull memory");
		}

		void set_face_property(context* ctx, u32 reg, u32 arg)
		{
			if (arg == REGS(ctx)->latch)
			{
				return;
			}

			bool valid;
			switch (reg)
			{
			case NV4097_SET_CULL_FACE:
				valid = !!to_cull_face(arg); break;
			case NV4097_SET_FRONT_FACE:
				valid = !!to_front_face(arg); break;
			default:
				valid = false; break;
			}

			if (valid) [[ likely ]]
			{
				VD1_GS(ctx) |= rsx::pipeline_config_dirty;
			}
			else
			{
				REGS(ctx)->registers[reg] = REGS(ctx)->latch;
			}
		}

		void set_blend_equation(context* ctx, u32 reg, u32 arg)
		{
			if (arg == REGS(ctx)->latch)
			{
				return;
			}

			if (to_blend_equation(arg & 0xFFFF) &&
				to_blend_equation((arg >> 16) & 0xFFFF)) [[ likely ]]
			{
				VD1_GS(ctx) |= rsx::pipeline_config_dirty;
				return;
			}

			// Rollback
			REGS(ctx)->decode(reg, REGS(ctx)->latch);
		}

		void set_blend_factor(context* ctx, u32 reg, u32 arg)
		{
			if (arg == REGS(ctx)->latch)
			{
				return;
			}

			if (to_blend_factor(arg & 0xFFFF) &&
				to_blend_factor((arg >> 16) & 0xFFFF)) [[ likely ]]
			{
				VD1_GS(ctx) |= rsx::pipeline_config_dirty;
				return;
			}

			// Rollback
			REGS(ctx)->decode(reg, REGS(ctx)->latch);
		}

		void set_transform_constant_load(context* ctx, u32 reg, u32 arg)
		{
			util::push_draw_parameter_change(ctx, rsx::transform_constant_load_modifier_barrier, reg, arg);
		}

		///// Reports

		void get_report(context* ctx, u32 /*reg*/, u32 arg)
		{
			vd1_s2::sync(vd1_ticket::event::report_get); // vanillad1: X548.3 S2.1: a sync point
			u8 type = arg >> 24;
			u32 offset = arg & 0xffffff;

			auto address_ptr = util::get_report_data_impl(ctx, offset);
			if (!address_ptr)
			{
				rsx_log.error("Bad argument passed to NV4097_GET_REPORT, arg=0x%X", arg);
				return;
			}

			switch (type)
			{
			case CELL_GCM_ZPASS_PIXEL_CNT:
			case CELL_GCM_ZCULL_STATS:
			case CELL_GCM_ZCULL_STATS1:
			case CELL_GCM_ZCULL_STATS2:
			case CELL_GCM_ZCULL_STATS3:
				RSX(ctx)->get_zcull_stats(type, vm::cast(address_ptr));
				break;
			default:
				rsx_log.error("NV4097_GET_REPORT: Bad type %d", type);

				vm::_ptr<atomic_t<CellGcmReportData>>(address_ptr)->atomic_op([&](CellGcmReportData& data)
				{
					data.timer = RSX(ctx)->timestamp();
					data.padding = 0;
				});
				break;
			}
		}

		void clear_report_value(context* ctx, u32 /*reg*/, u32 arg)
		{
			vd1_s2::sync(vd1_ticket::event::report_clear); // vanillad1: X548.3 S2.1: a sync point
			switch (arg)
			{
			case CELL_GCM_ZPASS_PIXEL_CNT:
			case CELL_GCM_ZCULL_STATS:
				break;
			default:
				rsx_log.error("NV4097_CLEAR_REPORT_VALUE: Bad type: %d", arg);
				break;
			}

			RSX(ctx)->clear_zcull_stats(arg);
		}

		void set_render_mode(context* ctx, u32, u32 arg)
		{
			vd1_s2::sync(vd1_ticket::event::render_mode); // vanillad1: X548.3 S2.1: a sync point
			const u32 mode = arg >> 24;
			switch (mode)
			{
			case 1:
				RSX(ctx)->disable_conditional_rendering();
				return;
			case 2:
				break;
			default:
			{
				struct logged_t
				{
					atomic_t<u8> logged_cause[256]{};
				};

				const auto& is_error = ::at32(g_fxo->get<logged_t>().logged_cause, mode).try_inc(10);
				(is_error ? rsx_log.error : rsx_log.trace)("Unknown render mode %d", mode);
				return;
			}
			}

			const u32 offset = arg & 0xffffff;
			auto address_ptr = util::get_report_data_impl(ctx, offset);

			if (!address_ptr)
			{
				rsx_log.error("Bad argument passed to NV4097_SET_RENDER_ENABLE, arg=0x%X", arg);
				return;
			}

			// Defer conditional render evaluation
			RSX(ctx)->enable_conditional_rendering(vm::cast(address_ptr));
		}

		void set_shading_mode(context* ctx, u32 reg, u32 arg)
		{
			if (arg == REGS(ctx)->latch)
			{
				return;
			}

			if (to_shading_mode(arg))
			{
				VD1_GS(ctx) |= rsx::vertex_program_state_dirty | rsx::fragment_program_state_dirty;
				return;
			}

			// Rollback
			REGS(ctx)->decode(reg, REGS(ctx)->latch);
		}

		void set_zcull_render_enable(context* ctx, u32, u32)
		{
			vd1_s2::sync(vd1_ticket::event::zcull_state); // vanillad1: X548.3 S2.1: a sync point
			RSX(ctx)->notify_zcull_info_changed();
		}

		void set_zcull_stats_enable(context* ctx, u32, u32)
		{
			vd1_s2::sync(vd1_ticket::event::zcull_state); // vanillad1: X548.3 S2.1: a sync point
			RSX(ctx)->notify_zcull_info_changed();
		}

		void set_zcull_pixel_count_enable(context* ctx, u32, u32)
		{
			vd1_s2::sync(vd1_ticket::event::zcull_state); // vanillad1: X548.3 S2.1: a sync point
			RSX(ctx)->notify_zcull_info_changed();
		}

		///// Misc (sync objects, etc)

		void set_notify(context* ctx, u32 /*reg*/, u32 /*arg*/)
		{
			vd1_s2::sync(vd1_ticket::event::notify); // vanillad1: X548.3 S2.1: a sync point
			const u32 location = REGS(ctx)->context_dma_notify();
			const u32 index = (location & 0x7) ^ 0x7;

			if ((location & ~7) != (CELL_GCM_CONTEXT_DMA_NOTIFY_MAIN_0 & ~7))
			{
				if (rsx_log.trace)
					rsx_log.trace("NV4097_NOTIFY: invalid context = 0x%x", REGS(ctx)->context_dma_notify());
				return;
			}

			const u32 addr = RSX(ctx)->iomap_table.get_addr(0xf100000 + (index * 0x40));
			ensure(addr != umax);

			// Notify ticks are strongly ordered
			RSX(ctx)->sync();

			vm::_ptr<atomic_t<RsxNotify>>(addr)->store(
			{
				RSX(ctx)->timestamp(),
				0
			});
		}

		void texture_read_semaphore_release(context* ctx, u32 reg, u32 arg)
		{
			vd1_s2::sync(vd1_ticket::event::label_texread); // vanillad1: X548.3 S2.1: a sync point
			// Pipeline barrier seems to be equivalent to a SHADER_READ stage barrier.
			// Ideally the GPU only needs to have cached all textures declared up to this point before writing the label.

			// lle-gcm likes to inject system reserved semaphores, presumably for system/vsh usage
			// Avoid calling render to avoid any havoc(flickering) they may cause from invalid flush/write
			const u32 offset = REGS(ctx)->semaphore_offset_4097();

			if (offset % 16)
			{
				rsx_log.error("NV4097 semaphore using unaligned offset, recovering. (offset=0x%x)", offset);
				RSX(ctx)->recover_fifo();
				return;
			}

			const u32 addr = get_address(offset, REGS(ctx)->semaphore_context_dma_4097());

			if (RSX(ctx)->label_addr >> 28 != addr >> 28)
			{
				rsx_log.error("NV4097 semaphore unexpected address. Please report to the developers. (offset=0x%x, addr=0x%x)", offset, addr);
			}

			if (g_cfg.video.strict_rendering_mode) [[ unlikely ]]
			{
				util::write_gcm_label<true, true>(ctx, reg, addr, arg);
			}
			else
			{
				util::write_gcm_label<true, false>(ctx, reg, addr, arg);
			}
		}

		void back_end_write_semaphore_release(context* ctx, u32 reg, u32 arg)
		{
			vd1_s2::sync(vd1_ticket::event::label_backend); // vanillad1: X548.3 S2.1: a sync point
			// Full pipeline barrier. GPU must flush pipeline before writing the label

			const u32 offset = REGS(ctx)->semaphore_offset_4097();

			if (offset % 16)
			{
				rsx_log.error("NV4097 semaphore using unaligned offset, recovering. (offset=0x%x)", offset);
				RSX(ctx)->recover_fifo();
				return;
			}

			const u32 addr = get_address(offset, REGS(ctx)->semaphore_context_dma_4097());

			if (RSX(ctx)->label_addr >> 28 != addr >> 28)
			{
				rsx_log.error("NV4097 semaphore unexpected address. Please report to the developers. (offset=0x%x, addr=0x%x)", offset, addr);
			}

			const u32 val = (arg & 0xff00ff00) | ((arg & 0xff) << 16) | ((arg >> 16) & 0xff);
			util::write_gcm_label<true, true>(ctx, reg, addr, val);
		}

		void sync(context* ctx, u32, u32)
		{
			vd1_s2::sync(vd1_ticket::event::sync); // vanillad1: X548.3 S2.1: a sync point (NV4097_WAIT_FOR_IDLE)
			RSX(ctx)->sync();
		}

		// vanillad1: X548.3 T1 (SP80=2, vd1_events.h; re/notes/X548.3/s2t_brief.md): mode 2's handlers, bound by vd1_ev::bind_t1
		// in place of the ones above (which stay as they are: modes 0 and 1). Each does A's part (A's file, A's translations,
		// A's own in_begin_end, recovery) and posts its event; B's part is vd1_ev::exec_* below, run by the executor. One
		// thread in T1: post returns after B ran the event.
		namespace vd1_t1
		{
			void set_begin_end(context* ctx, u32 /*reg*/, u32 arg)
			{
				// Ignore upper bits
				if (const u8 prim = static_cast<u8>(arg))
				{
					const auto primitive_type = to_primitive_type(prim);
					if (!primitive_type)
					{
						// vanillad1: X548.3 T2 cut: no begin for B here (stock calls none), but A's flag changes: B's follows it
						vd1_s2::post(vd1_ticket::event::draw_flag, vd1_ev::draw_flag_t{ 1 });
						RSX(ctx)->in_begin_end = true;

						rsx_log.warning("Invalid NV4097_SET_BEGIN_END value: 0x%x", arg);
						return;
					}

					REGS(ctx)->current_draw_clause.reset(primitive_type);
					vd1_s2::post(vd1_ticket::event::begin, vd1_ev::begin_t{ prim }); // B: thread::begin() (the ticket: the fresh clause)
					RSX(ctx)->in_begin_end = true; // A's own flag at BEGIN (B's begin sets the same member in T1)
					return;
				}

				// Check if we have immediate mode vertex data in a driver-local buffer
				if (REGS(ctx)->current_draw_clause.command == rsx::draw_command::none)
				{
					// vanillad1: X548.3 T2 (mode 3): B clears the push buffers at its drawn END, which may not have run yet: the counts
					// are A's own appends since its last drawn END (each clause's first append fenced: util::vd1_push_gate), else 0 as
					// stock reads them after that clear
					const bool vd1_push_read = !vd1_ev::t2() || vd1_ev::g_a.push_used;
					const u32 push_buffer_vertices_count = vd1_push_read ? RSX(ctx)->GRAPH_frontend().get_push_buffer_vertex_count() : 0u;
					const u32 push_buffer_index_count = vd1_push_read ? RSX(ctx)->GRAPH_frontend().get_push_buffer_index_count() : 0u;

					// Need to set this flag since it overrides some register contents
					REGS(ctx)->current_draw_clause.is_immediate_draw = true;

					if (push_buffer_index_count)
					{
						REGS(ctx)->current_draw_clause.command = rsx::draw_command::indexed;
						REGS(ctx)->current_draw_clause.append(0, push_buffer_index_count);
					}
					else if (push_buffer_vertices_count)
					{
						REGS(ctx)->current_draw_clause.command = rsx::draw_command::array;
						REGS(ctx)->current_draw_clause.append(0, push_buffer_vertices_count);
					}
				}
				else
				{
					REGS(ctx)->current_draw_clause.is_immediate_draw = false;
				}

				if (!REGS(ctx)->current_draw_clause.empty())
				{
					REGS(ctx)->current_draw_clause.compile();

					// B: the instancing mark (B's vertex program), then end() or the nop draw, on its own copy of the clause (the
					// ticket carries the compiled clause); A: its own flag, then the clause's barriers replayed into A's file
					vd1_s2::post(vd1_ticket::event::end, vd1_ev::end_t{ 0 });
					RSX(ctx)->in_begin_end = false; // A's own flag at END (B's end clears the same member in T1)
					vd1_ev::g_a.push_used = false; // vanillad1: X548.3 T2: B clears the push buffers at this END (its end())
					vd1_s2::after_draw(ctx);

					if (g_cfg.video.disable_video_output)
					{
						return; // stock's order: the nop-draw path returns before the debugger's pause_on_draw
					}
				}
				else
				{
					// vanillad1: X548.3 T2 cut: the empty END (nothing to draw: stock calls no end), A's flag goes down: B's follows
					// it (a record). In T1 B's flag stayed up here until the next drawn END: likely T1's 36 k differences a 10 s (begin
					// posts outnumbered end posts by ~40 k a 10 s in T1's read)
					vd1_s2::post(vd1_ticket::event::draw_flag, vd1_ev::draw_flag_t{ 0 });
					RSX(ctx)->in_begin_end = false;
				}

				if (RSX(ctx)->pause_on_draw && RSX(ctx)->pause_on_draw.exchange(false))
				{
					RSX(ctx)->state -= cpu_flag::dbg_step;
					RSX(ctx)->state += cpu_flag::dbg_pause;

					// vanillad1: X548.3 T2 (mode 3): A is not the cpu thread: A parks at its loop top on dbg_pause (RSXFIFO.cpp),
					// B in its own check_state
					if (!vd1_ev::t2())
					{
						RSX(ctx)->check_state();
					}
				}
			}

			void clear(context* /*ctx*/, u32 /*reg*/, u32 arg)
			{
				vd1_s2::post(vd1_ticket::event::clear, vd1_ev::clear_t{ arg }); // B: clear_surface(arg), the capture event
			}

			void get_report(context* ctx, u32 /*reg*/, u32 arg)
			{
				const u8 type = arg >> 24;
				const u32 offset = arg & 0xffffff;

				const u32 address_ptr = util::get_report_data_impl(ctx, offset);
				if (!address_ptr)
				{
					rsx_log.error("Bad argument passed to NV4097_GET_REPORT, arg=0x%X", arg);
					return;
				}

				vd1_s2::post(vd1_ticket::event::report_get, vd1_ev::report_get_t{ type, address_ptr }); // B: the stats into the report
				if (vd1_ev::t2()) [[unlikely]]
				{
					vd1_at::lz_add('R', address_ptr, u64{address_ptr} + 16); // vanillad1: X548.3 T2 lazy (vd1_athread.h): the report B writes
				}
			}

			void clear_report_value(context* /*ctx*/, u32 /*reg*/, u32 arg)
			{
				vd1_s2::post(vd1_ticket::event::report_clear, vd1_ev::report_clear_t{ arg }); // B: the bad-type log, clear_zcull_stats
			}

			void set_render_mode(context* ctx, u32, u32 arg)
			{
				const u32 mode = arg >> 24;
				switch (mode)
				{
				case 1:
					vd1_s2::post(vd1_ticket::event::render_mode, vd1_ev::render_mode_t{ 1, 0 }); // B: disable_conditional_rendering()
					return;
				case 2:
					break;
				default:
				{
					struct logged_t
					{
						atomic_t<u8> logged_cause[256]{};
					};

					const auto& is_error = ::at32(g_fxo->get<logged_t>().logged_cause, mode).try_inc(10);
					(is_error ? rsx_log.error : rsx_log.trace)("Unknown render mode %d", mode);
					return;
				}
				}

				const u32 offset = arg & 0xffffff;
				const u32 address_ptr = util::get_report_data_impl(ctx, offset);

				if (!address_ptr)
				{
					rsx_log.error("Bad argument passed to NV4097_SET_RENDER_ENABLE, arg=0x%X", arg);
					return;
				}

				// Defer conditional render evaluation (B: enable_conditional_rendering)
				vd1_s2::post(vd1_ticket::event::render_mode, vd1_ev::render_mode_t{ 2, address_ptr });
			}

			void set_zcull_enable(context* /*ctx*/, u32 reg, u32 /*arg*/)
			{
				vd1_s2::post(vd1_ticket::event::zcull_state, vd1_ev::zcull_state_t{ reg }); // B: notify_zcull_info_changed()
			}

			void set_notify(context* ctx, u32 /*reg*/, u32 /*arg*/)
			{
				const u32 location = REGS(ctx)->context_dma_notify();
				const u32 index = (location & 0x7) ^ 0x7;

				if ((location & ~7) != (CELL_GCM_CONTEXT_DMA_NOTIFY_MAIN_0 & ~7))
				{
					if (rsx_log.trace)
						rsx_log.trace("NV4097_NOTIFY: invalid context = 0x%x", REGS(ctx)->context_dma_notify());
					return;
				}

				const u32 addr = RSX(ctx)->iomap_table.get_addr(0xf100000 + (index * 0x40));
				ensure(addr != umax);

				vd1_s2::post(vd1_ticket::event::notify, vd1_ev::notify_t{ addr }); // B: sync, then the notify (strongly ordered)
				if (vd1_ev::t2()) [[unlikely]]
				{
					vd1_at::lz_add('R', addr, u64{addr} + 16); // vanillad1: X548.3 T2 lazy (vd1_athread.h): the notify B writes
				}
			}

			void texture_read_semaphore_release(context* ctx, u32 reg, u32 arg)
			{
				const u32 offset = REGS(ctx)->semaphore_offset_4097();

				if (offset % 16)
				{
					rsx_log.error("NV4097 semaphore using unaligned offset, recovering. (offset=0x%x)", offset);
					RSX(ctx)->recover_fifo();
					return;
				}

				const u32 addr = get_address(offset, REGS(ctx)->semaphore_context_dma_4097());

				if (RSX(ctx)->label_addr >> 28 != addr >> 28)
				{
					rsx_log.error("NV4097 semaphore unexpected address. Please report to the developers. (offset=0x%x, addr=0x%x)", offset, addr);
				}

				// B: write_gcm_label<true, strict> (stock's choice by strict_rendering_mode, taken here)
				const u32 flags = vd1_ev::label_write | (g_cfg.video.strict_rendering_mode ? vd1_ev::label_strict : 0u);
				vd1_s2::post(vd1_ticket::event::label_texread, vd1_ev::label_t{ reg, addr, arg, flags });
				if (vd1_ev::t2()) [[unlikely]]
				{
					vd1_at::lz_add_label(addr, arg, true); // vanillad1: X548.3 T2 lazy (vd1_athread.h): pending until B has run it and its flush (Q-pass: its value)
				}
				vd1_ev::g_a.label_maybe = true; // B may batch it (RSXFIFO.cpp's label-flush markers)
			}

			void back_end_write_semaphore_release(context* ctx, u32 reg, u32 arg)
			{
				const u32 offset = REGS(ctx)->semaphore_offset_4097();

				if (offset % 16)
				{
					rsx_log.error("NV4097 semaphore using unaligned offset, recovering. (offset=0x%x)", offset);
					RSX(ctx)->recover_fifo();
					return;
				}

				const u32 addr = get_address(offset, REGS(ctx)->semaphore_context_dma_4097());

				if (RSX(ctx)->label_addr >> 28 != addr >> 28)
				{
					rsx_log.error("NV4097 semaphore unexpected address. Please report to the developers. (offset=0x%x, addr=0x%x)", offset, addr);
				}

				const u32 val = (arg & 0xff00ff00) | ((arg & 0xff) << 16) | ((arg >> 16) & 0xff);
				vd1_s2::post(vd1_ticket::event::label_backend, vd1_ev::label_t{ reg, addr, val, vd1_ev::label_write }); // B: write_gcm_label<true, true>
				if (vd1_ev::t2()) [[unlikely]]
				{
					vd1_at::lz_add_label(addr, val, true); // vanillad1: X548.3 T2 lazy (vd1_athread.h): pending until B has run it and its flush (Q-pass: its value)
				}
				vd1_ev::g_a.label_maybe = true; // B may batch it (RSXFIFO.cpp's label-flush markers)
			}

			void sync(context* /*ctx*/, u32, u32)
			{
				vd1_s2::post(vd1_ticket::event::sync, vd1_ev::sync_t{ 0 }); // B: thread::sync()
			}

			// The surface options: on_framebuffer_options_changed reads and writes B's state (the framebuffer layout, the
			// graphics state's rtt bits) with the register file as it is at this word: an event per changed word (the ticket
			// gives B the word), B runs it and marks pipeline_config_dirty, in stock's order
			void set_surface_options_dirty_bit(context* ctx, u32 reg, u32 arg)
			{
				if (arg != REGS(ctx)->latch)
				{
					vd1_s2::post(vd1_ticket::event::fb_options, vd1_ev::fb_options_t{ reg });
				}
			}

			void set_color_mask(context* ctx, u32 reg, u32 arg)
			{
				if (arg == REGS(ctx)->latch)
				{
					return;
				}

				if (REGS(ctx)->decode<NV4097_SET_COLOR_MASK>(arg).is_invalid()) [[ unlikely ]]
				{
					// Rollback
					REGS(ctx)->decode(reg, REGS(ctx)->latch);
					return;
				}

				set_surface_options_dirty_bit(ctx, reg, arg);
			}

			void set_stencil_op(context* ctx, u32 reg, u32 arg)
			{
				if (arg == REGS(ctx)->latch)
				{
					return;
				}

				if (to_stencil_op(arg)) [[ likely ]]
				{
					set_surface_options_dirty_bit(ctx, reg, arg);
					return;
				}

				// Rollback
				REGS(ctx)->decode(reg, REGS(ctx)->latch);
			}
		}
	}

	// vanillad1: X548.3 T1 (vd1_events.h): B's halves of the handlers above (ctx = B's context: REGS(ctx) is B's file)
	void vd1_ev::exec_begin(context* ctx, const begin_t& /*p*/)
	{
		RSX(ctx)->begin();
	}

	void vd1_ev::exec_end(context* ctx, const end_t& /*p*/)
	{
		if (g_cfg.video.disable_video_output)
		{
			RSX(ctx)->execute_nop_draw();
			RSX(ctx)->rsx::thread::end();
			return;
		}

		// Notify the backend if the drawing style changes (instanced vs non-instanced): B's vertex program, B's clause
		if (REGS(ctx)->current_draw_clause.is_trivial_instanced_draw != RSX(ctx)->is_current_vertex_program_instanced())
		{
			RSX(ctx)->m_graphics_state |= rsx::pipeline_state::xform_instancing_state_dirty;
		}

		RSX(ctx)->end();
	}

	void vd1_ev::exec_clear(context* ctx, const clear_t& p)
	{
		RSX(ctx)->clear_surface(p.arg);

		RSX_CAPTURE_EVENT("clear");
	}

	void vd1_ev::exec_report_get(context* ctx, const report_get_t& p)
	{
		const u8 type = static_cast<u8>(p.type);
		const u32 address_ptr = p.address;

		switch (type)
		{
		case CELL_GCM_ZPASS_PIXEL_CNT:
		case CELL_GCM_ZCULL_STATS:
		case CELL_GCM_ZCULL_STATS1:
		case CELL_GCM_ZCULL_STATS2:
		case CELL_GCM_ZCULL_STATS3:
			RSX(ctx)->get_zcull_stats(type, vm::cast(address_ptr));
			break;
		default:
			rsx_log.error("NV4097_GET_REPORT: Bad type %d", type);

			vm::_ptr<atomic_t<CellGcmReportData>>(address_ptr)->atomic_op([&](CellGcmReportData& data)
			{
				data.timer = RSX(ctx)->timestamp();
				data.padding = 0;
			});
			break;
		}
	}

	void vd1_ev::exec_report_clear(context* ctx, const report_clear_t& p)
	{
		switch (p.arg)
		{
		case CELL_GCM_ZPASS_PIXEL_CNT:
		case CELL_GCM_ZCULL_STATS:
			break;
		default:
			rsx_log.error("NV4097_CLEAR_REPORT_VALUE: Bad type: %d", p.arg);
			break;
		}

		RSX(ctx)->clear_zcull_stats(p.arg);
	}

	void vd1_ev::exec_render_mode(context* ctx, const render_mode_t& p)
	{
		if (p.mode == 1)
		{
			RSX(ctx)->disable_conditional_rendering();
			return;
		}

		RSX(ctx)->enable_conditional_rendering(vm::cast(p.address));
	}

	void vd1_ev::exec_zcull_state(context* ctx, const zcull_state_t& /*p*/)
	{
		RSX(ctx)->notify_zcull_info_changed();
	}

	void vd1_ev::exec_notify(context* ctx, const notify_t& p)
	{
		// Notify ticks are strongly ordered
		RSX(ctx)->sync();

		vm::_ptr<atomic_t<RsxNotify>>(p.addr)->store(
		{
			RSX(ctx)->timestamp(),
			0
		});
	}

	void vd1_ev::exec_sync(context* ctx, const sync_t& /*p*/)
	{
		RSX(ctx)->sync();
	}

	void vd1_ev::exec_fb_options(context* ctx, const fb_options_t& p)
	{
		RSX(ctx)->on_framebuffer_options_changed(p.reg);
		RSX(ctx)->m_graphics_state |= rsx::pipeline_config_dirty;
	}

	// vanillad1: X548.3 T2 cut: B's own draw flag where A's changes with no begin / end (vd1_s2::g_b: B's state, vd1_split.h)
	void vd1_ev::exec_draw_flag(context* /*ctx*/, const draw_flag_t& p)
	{
		vd1_s2::g_b.in_draw = p.in_draw != 0;
	}
}
