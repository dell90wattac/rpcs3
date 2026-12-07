#pragma once

// vanillad1: X548.3 S1 (docs/plans/windows_frame/split.md, re/notes/X548.3/s1_plan.md): the back half's register file.
// Inline mode (today, and the default until S4) it is the global rsx::method_registers; S2's threaded mode points it at
// B's own copy, kept by the draw ticket (vd1_ticket.h). The pointer move (S1's groups G1 and G2): every back-half read
// of rsx::method_registers goes through back_regs(), taken once a function (auto& regs = rsx::back_regs();) so a hot
// path pays one load. The command side (the handlers, NV47/, RSXFIFO.cpp) keeps REGS(ctx) / its context.
//
// vanillad1: X548.3 S2.1 (re/notes/X548.3/s2a_brief.md): the live switch SP80 picks the split's mode (vd1_split.h):
//   0 = inline (the default, what is played): back_regs() is the global, back_ctx() the thread's m_ctx; nothing else runs.
//   1 = copy on one thread: the command side's writes travel as tickets (vd1_ticket.h) through the stream (vd1_stream.h)
//       into B's own file g_b_regs, and back_regs() / back_ctx() name B's file and B's context g_b_ctx. Still one thread.
// The safety net (mode 1 only): back_regs() / back_ctx() reached while the command side holds marks no ticket carried yet
// is a missed sync point: counted with its site (TICKET 10s), and repaired on the RSX thread by a ticket of kind "missed".
// Its cost with SP80=0: the pointer this function loads anyway compared with B's address, one branch never taken.

#include "Emu/RSX/rsx_methods.h"
#include "Emu/RSX/NV47/HW/context.h"

#include <atomic>
#include <source_location>

namespace rsx
{
	namespace vd1_halves
	{
		// The back half's register file; RSX thread only. S2 swaps it at a quiet point (never while a draw runs).
		inline rsx_state* g_back_regs = &method_registers;

		// vanillad1: X548.3 S2.1: B's own file (a constructed rsx_state: its texture-unit and vertex-array views read its own
		// words, rsx_state::vd1_views_bound_here) and B's own context. Written only by tickets and by B's own replay.
		inline rsx_state g_b_regs;
		inline context g_b_ctx{ .rsxthr = nullptr, .register_state = &g_b_regs };

		// The split's active mode (0 inline, 1 copy on one thread): changed only by vd1_s2::switch_mode at the flip
		inline u32 g_mode = 0;

		// Mode 1: the command side holds marks no ticket has carried yet (set by vd1_ticket's marks, cleared by a ticket)
		inline std::atomic<bool> g_pending{ false };

		// Mode 1: a back-half read with marks pending (RSXThread.cpp): counted, its site kept, repaired on the RSX thread
		void missed_sync(const std::source_location& where, bool via_ctx);
	}

	inline rsx_state& back_regs(const std::source_location where = std::source_location::current())
	{
		rsx_state* const r = vd1_halves::g_back_regs;
		if (r == &vd1_halves::g_b_regs) [[unlikely]] // vanillad1: X548.3 S2.1: mode 1's safety net
		{
			if (vd1_halves::g_pending.load(std::memory_order_relaxed))
			{
				vd1_halves::missed_sync(where, false);
			}
		}
		return *r;
	}

	namespace vd1_halves
	{
		// The back half's context (the lead, 2026-12-07: in S2 B owns its own rsx::context whose register_state is B's
		// copy, a constructed rsx_state). Inline it is the thread's m_ctx (set in rsx::thread's constructor, kept in g_a_ctx).
		inline context* g_back_ctx = nullptr;
		inline context* g_a_ctx = nullptr; // vanillad1: X548.3 S2.1: the thread's m_ctx (the command side's), for the way back to mode 0
	}

	inline context* back_ctx(const std::source_location where = std::source_location::current())
	{
		context* const c = vd1_halves::g_back_ctx;
		if (c == &vd1_halves::g_b_ctx) [[unlikely]] // vanillad1: X548.3 S2.1: mode 1's safety net
		{
			if (vd1_halves::g_pending.load(std::memory_order_relaxed))
			{
				vd1_halves::missed_sync(where, true);
			}
		}
		return c;
	}
}
