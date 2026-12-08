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
// vanillad1: X548.3 T1 (s2t_brief.md): mode 2 (SP80=2) = the executor on one thread (vd1_split.h): back_regs() / back_ctx() name B
// as in mode 1; the net also counts a read on the RSX thread outside B (g_in_b: the executor and B's own work), see outside_b.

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
		// The split's active mode (0 inline, 1 copy on one thread, 2 the executor on one thread: X548.3 T1): changed only by
		// vd1_s2::switch_mode (0 <-> 1 at the flip; into or out of 2 at the FIFO loop's point after the flip, vd1_s2::loop_point)
		inline u32 g_mode = 0;

		// vanillad1: X548.3 s2b: the safety net's gate (mode 1 or 2 (T1), or SP66 on); RSX thread writes it (vd1_s2::set_net)
		inline bool g_net = false;
#endif

		// vanillad1: X548.3 T2 (s2t_brief.md "T2, the threads"; re/notes/X548.3/t2tb_builder.md): SP80=3 = the two threads (A, a
		// thread of its own, runs the FIFO reader and the handlers and posts; B, the rsx::thread, runs the stream, the executor,
		// the local tasks and the flips), SP80=4 = the same plus the late-read check (vd1_lateread.h). Modes 2-4 post events
		// (posting()); modes 3-4 run them on the other thread (threaded()).
		inline constexpr u32 mode_thr = 3;
		inline constexpr u32 mode_lateread = 4;
		inline bool posting() { return g_mode >= 2; }
		inline bool threaded() { return g_mode >= mode_thr; }

		// vanillad1: X548.3 T2: B's code that stock wrote against the global directly (rsx::method_registers / REGS(m_ctx): the
		// surface options, the zcull status, the program invalidation, VKGSRender's clear and viewport): B's file in modes 3-4
		// (the global is A's, moving on its own thread); the global in modes 0-2 as before (no net, no new count: in modes 1-2
		// B's file equals the global at every event, so these reads were exact there). One load and branch.
		inline rsx_state& b_file() { return g_mode >= mode_thr ? g_b_regs : method_registers; }

		// vanillad1: X548.3 T2: who runs on this thread in modes 3-4 (B's loop sets role_b on the RSX thread; A's thread sets
		// role_a at its start). 0 = neither (a game thread, or modes 0-2, where it is not read).
		inline constexpr u8 role_b = 1, role_a = 2;
		inline thread_local u8 tl_role = 0;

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

		// vanillad1: X548.3 T1 (mode 2, SP80=2): B is running on the RSX thread: the executor (vd1_s2::execute) or B's own work
		// (do_local_task, the on_task block's sub-units; vd1_s2::b_scope). A depth (they nest); RSX thread only.
		inline u32 g_in_b = 0;

		// vanillad1: X548.3 T1: mode 2's second net: a back-half read on the RSX thread with g_in_b at 0 is command-side code
		// still calling the back half itself (RSXThread.cpp: counted with its site; nothing to repair on one thread)
		void outside_b(const std::source_location& where, bool via_ctx);

		// vanillad1: X548.3 T1: B's own work on the RSX thread (VKGSRender::do_local_task, on_task's sub-unit block): counted in
		// g_in_b in mode 2 only (one load and branch otherwise; nothing with VD1_NOSPLIT)
		struct b_scope
		{
			const bool on;
			b_scope() : on(g_mode == 2) { if (on) [[unlikely]] g_in_b++; }
			~b_scope() { if (on) [[unlikely]] g_in_b--; }
			b_scope(const b_scope&) = delete;
			b_scope& operator=(const b_scope&) = delete;
		};

		// The back half's context (the lead, 2026-12-07: in S2 B owns its own rsx::context whose register_state is B's
		// copy, a constructed rsx_state). Inline it is the thread's m_ctx (set in rsx::thread's constructor, kept in g_a_ctx).
		inline context* g_back_ctx = nullptr;
		inline context* g_a_ctx = nullptr; // vanillad1: X548.3 S2.1: the thread's m_ctx (the command side's), for the way back to mode 0

		// vanillad1: X548.3 s2b: the reads with the net on (g_net set): the check, then the same pointer
		// vanillad1: X548.3 T2: modes 3-4 (the net on only with SP66): the marks are A's (no missed sync: B's file is current at
		// B's own place in the stream by construction); a read on any thread but B is counted (outside_b: "on other threads")
		inline rsx_state& net_regs(const std::source_location& where)
		{
			if (g_mode >= mode_thr) [[unlikely]]
			{
				if (tl_role != role_b)
				{
					outside_b(where, false);
				}
				return *g_back_regs;
			}
			if (g_pending.load(std::memory_order_relaxed))
			{
				missed_sync(where, false);
			}
			if (g_mode == 2 && !g_in_b) [[unlikely]] // vanillad1: X548.3 T1: mode 2 (vd1_ev::mode_t1): a read outside B
			{
				outside_b(where, false);
			}
			return *g_back_regs;
		}

		inline context* net_ctx(const std::source_location& where)
		{
			if (g_mode >= mode_thr) [[unlikely]] // vanillad1: X548.3 T2: as net_regs
			{
				if (tl_role != role_b)
				{
					outside_b(where, true);
				}
				return g_back_ctx;
			}
			if (g_pending.load(std::memory_order_relaxed))
			{
				missed_sync(where, true);
			}
			if (g_mode == 2 && !g_in_b) [[unlikely]] // vanillad1: X548.3 T1: mode 2 (vd1_ev::mode_t1): a read outside B
			{
				outside_b(where, true);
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
