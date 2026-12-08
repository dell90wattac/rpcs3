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
// The safety net: back_regs() / back_ctx() reached while the command side holds marks no ticket carried yet is a missed sync
// point: counted with its site (TICKET 10s), and in mode 1 repaired on the RSX thread by a ticket of kind "missed".
// vanillad1: X548.3 s2b (s2b_brief.md part b): the net runs only behind one global bool, g_net (SP80's mode 1, or SP66 on:
// set at the flip where SP80 is read and once a FIFO run where SP66 is read, vd1_split.h). rsx::back_regs() / rsx::back_ctx()
// are macros (below) so the call site's std::source_location is taken only when g_net is set; with it clear a read is the
// bool's test and one pointer load (no compare with B's address, no source_location argument). Mode 0 with SP66 on: the net
// names back-half reads with command-side writes since the last sync point (the sites mode 1 would repair), nothing repaired.

#include "Emu/RSX/vd1_build.h" // vanillad1: X548.3 s2b: VD1_NOSPLIT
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

#if VD1_NOSPLIT
		// vanillad1: X548.3 s2b part c: the split compiled out: mode 0 and no net, as constants (every test of them folds away)
		inline constexpr u32 g_mode = 0;
		inline constexpr bool g_net = false;
#else
		// The split's active mode (0 inline, 1 copy on one thread): changed only by vd1_s2::switch_mode at the flip
		inline u32 g_mode = 0;

		// vanillad1: X548.3 s2b: the safety net's gate (mode 1, or SP66 on); RSX thread writes it (vd1_s2::set_net)
		inline bool g_net = false;
#endif

		// vanillad1: X548.3 s2b: the two writers (nothing with VD1_NOSPLIT)
		inline void set_mode([[maybe_unused]] u32 m)
		{
#if !VD1_NOSPLIT
			g_mode = m;
#endif
		}

		inline void set_net_flag([[maybe_unused]] bool on)
		{
#if !VD1_NOSPLIT
			g_net = on;
#endif
		}

		// The command side holds marks no sync point has carried yet (set by vd1_ticket's marks; cleared by a ticket, by S1's
		// events, and in mode 0 with the net on by every sync point)
		inline std::atomic<bool> g_pending{ false };

		// A back-half read with marks pending (RSXThread.cpp): counted, its site kept, repaired on the RSX thread in mode 1
		void missed_sync(const std::source_location& where, bool via_ctx);

		// The back half's context (the lead, 2026-12-07: in S2 B owns its own rsx::context whose register_state is B's
		// copy, a constructed rsx_state). Inline it is the thread's m_ctx (set in rsx::thread's constructor, kept in g_a_ctx).
		inline context* g_back_ctx = nullptr;
		inline context* g_a_ctx = nullptr; // vanillad1: X548.3 S2.1: the thread's m_ctx (the command side's), for the way back to mode 0

		// vanillad1: X548.3 s2b: the reads with the net on (g_net set): the check, then the same pointer
		inline rsx_state& net_regs(const std::source_location& where)
		{
			if (g_pending.load(std::memory_order_relaxed))
			{
				missed_sync(where, false);
			}
			return *g_back_regs;
		}

		inline context* net_ctx(const std::source_location& where)
		{
			if (g_pending.load(std::memory_order_relaxed))
			{
				missed_sync(where, true);
			}
			return g_back_ctx;
		}
	}

	// vanillad1: X548.3 s2b: the macros' carriers (an identity, so "rsx::back_regs()" still names a function in rsx)
	inline rsx_state& vd1_back_regs_of(rsx_state& r) { return r; }
	inline context* vd1_back_ctx_of(context* c) { return c; }
}

#if VD1_NOSPLIT
namespace rsx
{
	// vanillad1: X548.3 s2b part c: the split compiled out: the global itself (as the plain control's code) and the thread's
	// context (one load, as S0's back_ctx)
	inline rsx_state& back_regs() { return method_registers; }
	inline context* back_ctx() { return vd1_halves::g_back_ctx; }
}
#else
// vanillad1: X548.3 s2b: rsx::back_regs() / rsx::back_ctx(): with g_net clear, the bool's test and one pointer load; with it
// set, the net with this call site's file, line and function. Callers write rsx::back_regs() / rsx::back_ctx() as before.
#define back_regs() vd1_back_regs_of(::rsx::vd1_halves::g_net ? ::rsx::vd1_halves::net_regs(std::source_location::current()) : *::rsx::vd1_halves::g_back_regs)
#define back_ctx() vd1_back_ctx_of(::rsx::vd1_halves::g_net ? ::rsx::vd1_halves::net_ctx(std::source_location::current()) : ::rsx::vd1_halves::g_back_ctx)
#endif
