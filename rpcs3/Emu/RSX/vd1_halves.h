#pragma once

// vanillad1: X548.3 S1 (docs/plans/windows_frame/split.md, re/notes/X548.3/s1_plan.md): the back half's register file.
// Inline mode (today, and the default until S4) it is the global rsx::method_registers; S2's threaded mode points it at
// B's own copy, kept by the draw ticket (vd1_ticket.h). The pointer move (S1's groups G1 and G2): every back-half read
// of rsx::method_registers goes through back_regs(), taken once a function (auto& regs = rsx::back_regs();) so a hot
// path pays one load. The command side (the handlers, NV47/, RSXFIFO.cpp) keeps REGS(ctx) / its context.

#include "Emu/RSX/rsx_methods.h"

namespace rsx
{
	namespace vd1_halves
	{
		// The back half's register file; RSX thread only in S1. S2 swaps it at a quiet point (never while a draw runs).
		inline rsx_state* g_back_regs = &method_registers;
	}

	inline rsx_state& back_regs()
	{
		return *vd1_halves::g_back_regs;
	}

	struct context;
	namespace vd1_halves
	{
		// The back half's context (the lead, 2026-12-07: in S2 B owns its own rsx::context whose register_state is B's
		// copy, a constructed rsx_state). Inline it is the thread's m_ctx (set in rsx::thread's constructor).
		inline context* g_back_ctx = nullptr;
	}

	inline context* back_ctx()
	{
		return vd1_halves::g_back_ctx;
	}
}
