#include "stdafx.h"
#include "common.h"

#include "Emu/RSX/Common/TextureUtils.h"
#include "Emu/RSX/RSXThread.h"
#include "Emu/RSX/vd1_ticket.h" // vanillad1: X548.3 S1
#include "Emu/RSX/vd1_events.h" // vanillad1: X548.3 T1: the carry (the texture dirty marks, GET)

#include <bit>

#define RSX(ctx) ctx->rsxthr
#define REGS(ctx) ctx->register_state // vanillad1: X548.3 S1 step 0: the context's register file (inline = the global)

namespace rsx
{
	namespace util
	{
		bool is_volatile_TIU(rsx::context* ctx, u32 index)
		{
			if (!RSX(ctx)->fs_sampler_state[index])
			{
				return false;
			}

			return RSX(ctx)->fs_sampler_state[index]->upload_context != rsx::texture_upload_context::shader_read;
		}

		void push_vertex_data(rsx::context* ctx, u32 attrib_index, u32 channel_select, int count, rsx::vertex_base_type vtype, u32 value)
		{
			if (RSX(ctx)->in_begin_end)
			{
				// Update to immediate mode register/array
				// NOTE: Push buffers still behave like register writes.
				// You do not need to specify each attribute for each vertex, the register is referenced instead.
				// This is classic OpenGL 1.x behavior as I remember.
				vd1_push_gate(); // vanillad1: X548.3 T2 (mode 3): the push buffers are B's too
				RSX(ctx)->GRAPH_frontend().append_to_push_buffer(attrib_index, count, channel_select, vtype, value);
			}

			auto& info = REGS(ctx)->register_vertex_info[attrib_index];

			info.type = vtype;
			info.size = count;
			info.frequency = 0;
			info.stride = 0;
			REGS(ctx)->register_vertex_info[attrib_index].data[channel_select] = value;
			if (vd1_ticket::g_on) [[unlikely]] vd1_ticket::mark_vinfo(attrib_index); // vanillad1: X548.3 S1
		}

		void push_draw_parameter_change(rsx::context* ctx, rsx::command_barrier_type type, u32 reg, u32 arg0, u32 arg1, u32 index)
		{
			// NOTE: We can't test against latch here, since a previous change may be buffered in a pending barrier.
			if (!RSX(ctx)->in_begin_end || REGS(ctx)->current_draw_clause.empty())
			{
				return;
			}

			// Defer the change. Rollback...
			REGS(ctx)->decode(reg, REGS(ctx)->latch);

			// Insert barrier to reinsert the value later
			REGS(ctx)->current_draw_clause.insert_command_barrier(type, arg0, arg1, index);
		}

		u32 get_report_data_impl([[maybe_unused]] rsx::context* ctx, u32 offset)
		{
			blit_engine::context_dma report_dma = REGS(ctx)->context_dma_report();
			return vm::cast(get_address(offset, static_cast<u32>(report_dma)));
		}

		void set_fragment_texture_dirty_bit(rsx::context* ctx, u32 arg, u32 index)
		{
			if (REGS(ctx)->latch == arg && !is_volatile_TIU(ctx, index))
			{
				return;
			}

			RSX(ctx)->m_textures_dirty[index] = true;

			if (RSX(ctx)->current_fp_metadata.referenced_textures_mask & (1 << index))
			{
				RSX(ctx)->m_graphics_state |= rsx::pipeline_state::fragment_program_state_dirty;
			}
		}

		void set_vertex_texture_dirty_bit(rsx::context* ctx, u32 index)
		{
			RSX(ctx)->m_vertex_textures_dirty[index] = true;

			if (RSX(ctx)->current_vp_metadata.referenced_textures_mask & (1 << index))
			{
				RSX(ctx)->m_graphics_state |= rsx::pipeline_state::vertex_program_state_dirty;
			}
		}

		// vanillad1: X548.3 T1 (mode 2): the handler's test reads B's state (the unit's sampler: volatile or not; the program's
		// texture mask), so A only records the unit, split by what A can see (a new value, or the value the register held),
		// and B decides at the next ticket with the state it has then (no B work runs between: the same state stock read)
		void vd1_t1_fragment_texture_dirty_bit(rsx::context* ctx, u32 arg, u32 index)
		{
			auto& c = vd1_ev::g_carry;
			if (REGS(ctx)->latch == arg)
			{
				c.tex_same |= 1u << index;
			}
			else
			{
				c.tex_changed |= 1u << index;
			}
			c.flags |= vd1_ev::carry_tex;
		}

		void vd1_t1_vertex_texture_dirty_bit(rsx::context* /*ctx*/, u32 index)
		{
			auto& c = vd1_ev::g_carry;
			c.vtex |= 1u << index;
			c.flags |= vd1_ev::carry_tex;
		}

		void vd1_push_gate()
		{
			if (!vd1_ev::a_gs_here()) [[likely]]
			{
				return;
			}

			vd1_at::g_stops.push_appends++;
			if (!vd1_ev::g_a.push_used)
			{
				vd1_ev::g_a.push_used = true;
				vd1_at::fence('U', false); // given up only when the emulator stops (A leaves at its loop then)
			}
		}
	}

	// vanillad1: X548.3 T1 (mode 2, vd1_events.h): B takes A's carry at a ticket, before the ticket's event: GET as A published
	// it (FIFO_control::sync_get's store), then the texture units A recorded, decided as the stock handlers above decide
	void vd1_ev::apply_carry(context* ctx, const carry_t& c)
	{
		thread* const rthr = RSX(ctx);

		if (c.flags & carry_get)
		{
			rthr->ctrl->get.release(c.get);
		}

		if (c.flags & carry_tex)
		{
			for (u32 m = c.tex_changed | c.tex_same; m; m &= m - 1)
			{
				const u32 index = static_cast<u32>(std::countr_zero(m));
				if (!(c.tex_changed & (1u << index)) && !util::is_volatile_TIU(ctx, index))
				{
					continue; // the same value on a unit that is not volatile: stock returns here
				}

				rthr->m_textures_dirty[index] = true;

				if (rthr->current_fp_metadata.referenced_textures_mask & (1 << index))
				{
					rthr->m_graphics_state |= rsx::pipeline_state::fragment_program_state_dirty;
				}
			}

			for (u32 m = c.vtex; m; m &= m - 1)
			{
				const u32 index = static_cast<u32>(std::countr_zero(m));
				rthr->m_vertex_textures_dirty[index] = true;

				if (rthr->current_vp_metadata.referenced_textures_mask & (1 << index))
				{
					rthr->m_graphics_state |= rsx::pipeline_state::vertex_program_state_dirty;
				}
			}
		}

		// vanillad1: X548.3 T2 (mode 3): the graphics-state bits A's handlers wrote since the last carry (vd1_events.h g_a_gs):
		// the clears, then the sets, as A made them (a bit A set after clearing it is in both: set wins, as in stock's order)
		if (c.flags & carry_gs)
		{
			if (c.gs_clear)
			{
				rthr->m_graphics_state.clear(c.gs_clear);
			}

			rthr->m_graphics_state |= c.gs_set;
		}
	}
}
