#pragma once

// vanillad1: X548.3 S2.1 + S2.2 (re/notes/X548.3/s2a_brief.md, s2_plan.md; the lead's order A, three modes): the split's mode
// on one thread. The live switch SP80, read at the flip (the quiet point where the mode changes; never inside a draw):
//   0 = inline (the default, what is played): B's file is the global, back_ctx() the thread's m_ctx, no ticket is built and
//       no stream is touched. What it costs: one branch at each sync point below (a back-half event), one live read a flip,
//       and the net's bool test in back_regs() / back_ctx() (vd1_halves.h; s2b: no compare, no source_location).
//   1 = copy on one thread: at every sync point (a command-side call into back-half code) the marks since the last one become
//       a ticket with their VALUES (vd1_ticket.h build; s2c: sized and written in one pass), put into the stream (vd1_stream.h)
//       and taken at once by B on the same thread (vd1_ticket.h apply into vd1_halves::g_b_regs). Every back-half read goes to B's copy. The draw's clause rides
//       the end ticket (the begin carries the fresh clause as two words, s2b); B draws and walks its own clause; the command side then replays the clause's barriers
//       into its own file (after_draw), so the global stays what stock has. SP66=2 compares B's file with the global at
//       every ticket (1: at the flip); SP67 / mode 1: the lines "TICKET 10s" and "STREAM 10s".
// Switching: 0 -> 1 = a full copy of the global into B's file (registers, program, constants, vertex info, the clause) as
// one ticket of kind full_copy; 1 -> 0 = back to the global and m_ctx (the global is always complete). RSX thread only.

#include "Emu/RSX/vd1_halves.h"
#include "Emu/RSX/vd1_ticket.h"
#include "Emu/RSX/vd1_stream.h"
#include "Emu/vd1_live.h"
#include "util/logs.hpp"
#include "util/sysinfo.hpp"
#include "util/tsc.hpp"

#include <algorithm>
#include <string>
#include <vector>

namespace rsx::vd1_s2
{
	using vd1_ticket::event;
	static_assert(static_cast<u32>(event::count) <= sizeof(vd1_stream::counters_t::by_kind) / sizeof(u64));

	// B: every ticket in the stream, in order, into B's file
	inline void drain()
	{
		auto& ring = vd1_stream::g_ring;
		while (const u32* t = ring.peek())
		{
			vd1_ticket::apply(t, vd1_halves::g_b_regs);
			ring.pop(t[0]);
		}
	}

	// B's file made the global again (the check found a difference: a write the marks missed; logged by the TICKET line)
	inline void resync_b()
	{
		vd1_halves::g_b_regs = rsx::method_registers; // rsx_state::operator=: registers, program, constants, vertex info
	}

	// A sync point, mode 1: the marks (and the clause when asked) as one ticket in the stream; B, the same thread, takes it
	// at once. A sync with nothing to carry builds nothing.
	inline void sync_slow(event kind, bool clause)
	{
		auto& sc = vd1_stream::g_ctr;
		if (!vd1_halves::g_pending.load(std::memory_order_relaxed) && !clause)
		{
			sc.empty_syncs++;
			return;
		}

		const rsx_state& live = rsx::method_registers;
		auto& ring = vd1_stream::g_ring;
		u64 t1 = 0;

		// vanillad1: X548.3 s2b: one ticket in 16 timed by parts (the STREAM line's "A's parts")
		const bool timed = (sc.sample++ & 15) == 0;
		u64 st[6]{}; // build's stamps: the sizing's end, the reservation's end, the registers, constants, program + vertex info, clause

		// vanillad1: X548.3 s2c: the measure folded into build: build sizes the ticket (a few additions), asks for exactly that
		// many words here, and writes it in one pass. More than the ring takes in one piece (only a huge inline-array clause can
		// be) goes to `big`, applied after the tickets before it.
		std::vector<u32> big;
		const auto reserve = [&](u32 n) -> u32*
		{
			if (n > vd1_stream::ring_words / 2) [[unlikely]]
			{
				big.resize(n);
				return big.data();
			}
			u32* out = ring.begin_write(n);
			if (!out) [[unlikely]]
			{
				// Back-pressure: on one thread the producer lets the consumer run first
				sc.stop_full++;
				drain();
				out = ensure(ring.begin_write(n));
			}
			return out;
		};

		const u64 t0 = utils::get_tsc();
		const vd1_ticket::shape_t s = vd1_ticket::build(reserve, live, clause, kind, timed ? st : nullptr);
		vd1_ticket::clear_marks();

		if (!big.empty()) [[unlikely]]
		{
			t1 = utils::get_tsc();
			drain();
			vd1_ticket::apply(big.data(), vd1_halves::g_b_regs);
			sc.oversize++;
		}
		else
		{
			ring.commit();
			sc.high_water = std::max<u64>(sc.high_water, ring.used());
			t1 = utils::get_tsc();
			drain();

			if (timed)
			{
				using vd1_stream::counters_t;
				sc.timed++;
				sc.tsc_part[counters_t::pt_measure] += st[0] - t0;
				sc.tsc_part[counters_t::pt_reserve] += st[1] - st[0];
				sc.tsc_part[counters_t::pt_regs] += st[2] - st[1];
				sc.tsc_part[counters_t::pt_consts] += st[3] - st[2];
				sc.tsc_part[counters_t::pt_prog] += st[4] - st[3];
				sc.tsc_part[counters_t::pt_clause] += st[5] - st[4];
				sc.tsc_part[counters_t::pt_clear] += t1 - st[5];
			}
		}

		const u64 t2 = utils::get_tsc();
		sc.tsc_build += t1 - t0;
		sc.tsc_apply += t2 - t1;
		sc.tickets++;
		sc.words += s.total;
		sc.words_max = std::max<u64>(sc.words_max, s.total);
		sc.clauses += s.clause != 0 && !s.fresh;
		sc.fresh += s.fresh;
		sc.fulls += s.full;
		sc.by_kind[static_cast<u32>(kind)]++;

		// S1's TICKET counters, the same meaning in both modes
		auto& c = vd1_ticket::g_ctr;
		c.events++;
		if (kind == event::begin) c.ev_begin++;
		else if (kind == event::end) c.ev_end++;
		c.words += s.regs;
		c.slots += s.slots;
		c.progw += s.prog_n;
		c.vinfo += s.vinfo;
		c.bytes += u64{s.total} * 4;
		c.bytes_max = std::max<u64>(c.bytes_max, u64{s.total} * 4);
		c.full += s.full;

		// The check (SP66=2): B's file against the live global after every ticket
		if (vd1_ticket::check_mode() >= 2) [[unlikely]]
		{
			c.compares++;
			if (const u64 d = vd1_ticket::compare(vd1_halves::g_b_regs, live))
			{
				c.diff_events++;
				c.diff_words += d;
				resync_b();
			}
			sc.tsc_compare += utils::get_tsc() - t2;
		}
	}

	// vanillad1: X548.3 s2b: a sync point with the net on: mode 1's ticket, or in mode 0 (SP66 on) only the net's flag (S1's
	// marks stay for its begin / end / flip events; B is the global, nothing to carry)
	inline void sync_net(event kind, bool clause)
	{
		if (vd1_halves::g_mode)
		{
			sync_slow(kind, clause);
		}
		else
		{
			vd1_halves::g_pending.store(false, std::memory_order_relaxed);
		}
	}

	// A sync point on the command side: before code that reads the back half's state is called (one branch with SP80=0 and
	// SP66=0: the net's bool, set in mode 1 and with SP66 on)
	inline void sync([[maybe_unused]] event kind, [[maybe_unused]] bool clause = false)
	{
#if !VD1_NOSPLIT
		if (vd1_halves::g_net) [[unlikely]]
		{
			sync_net(kind, clause);
		}
#endif // VD1_NOSPLIT (s2b part c): a sync point is nothing
	}

	// vanillad1: X548.3 s2b: the net's bool (mode 1, or SP66 on). Turned on: no earlier mark counts as missed.
	inline void set_net(bool sp66)
	{
		const bool on = vd1_halves::g_mode != 0 || sp66;
		if (on != vd1_halves::g_net) [[unlikely]]
		{
			if (on)
			{
				vd1_halves::g_pending.store(false, std::memory_order_relaxed);
			}
			vd1_halves::set_net_flag(on);
		}
	}

	// vanillad1: X548.3 s2b: each FIFO run (RSXFIFO.cpp run_FIFO): S1's g_on (SP66 | SP67 | the mode's bit 2) and the net's bool
	inline void on_fifo_run()
	{
#if !VD1_NOSPLIT // s2b part c: nothing (SP66 / SP67 do nothing; S1's marks and the net compiled out)
		const u32 chk = vd1::live(vd1::lf::SP66);
		vd1_ticket::set_on(chk | vd1::live(vd1::lf::SP67) | (vd1_halves::g_mode << 2));
		set_net(chk != 0);
#endif
	}

	// The command side after B drew a clause on its copy (mode 1): the clause's barriers replayed into the command side's own
	// file (ctx = the handlers' context, the global), as stock's draw left the global. Called only if the draw began in mode 1.
	inline void after_draw(context* ctx)
	{
		const u64 t0 = utils::get_tsc();
		ctx->register_state->current_draw_clause.vd1_replay_registers(ctx);
		auto& sc = vd1_stream::g_ctr;
		sc.replays++;
		sc.tsc_replay += utils::get_tsc() - t0;
	}

	inline void log_10s(u64 now_us)
	{
		auto& sc = vd1_stream::g_ctr;
		const f64 secs = static_cast<f64>(now_us - sc.t_last_us) / 1e6;
		const f64 ms_tick = 1000. / static_cast<f64>(utils::get_tsc_freq());
		const auto ms = [&](u64 t) { return static_cast<f64>(t) * ms_tick / secs; };

		std::string kinds;
		for (u32 k = 0; k < static_cast<u32>(event::count); ++k)
		{
			if (sc.by_kind[k])
			{
				fmt::append(kinds, " %s %llu", vd1_ticket::event_names[k], sc.by_kind[k]);
			}
		}

		// vanillad1: X548.3 s2b: A's parts, from the timed tickets scaled to all of them
		using vd1_stream::counters_t;
		const f64 scale = sc.timed ? static_cast<f64>(sc.tickets) / static_cast<f64>(sc.timed) : 0.;
		const auto pms = [&](u32 k) { return ms(sc.tsc_part[k]) * scale; };

		rsx_log.notice("vanillad1: STREAM 10s: SP80 mode %u; tickets %.0f a second (%.1f KB a second, max %llu B; with the whole clause %llu, the begin's "
			"fresh clause %llu, full copies %llu, oversize %llu); the ring's high water %llu B of %u B; ms a second: A building %.2f + B applying %.2f = "
			"%.2f (the mark: under 40); A's parts (%llu tickets timed, scaled): measure %.2f, reserve %.2f, registers %.2f, constants %.2f, program and "
			"vertex info %.2f, clause %.2f, clear and commit %.2f; A's replay after a draw %.2f (%llu), the check %.2f; stops: ring full %llu; syncs "
			"with nothing to carry %llu; tickets by kind:%s",
			vd1_halves::g_mode, static_cast<f64>(sc.tickets) / secs, static_cast<f64>(sc.words) * 4. / 1024. / secs, sc.words_max * 4, sc.clauses, sc.fresh,
			sc.fulls, sc.oversize, sc.high_water * 4, vd1_stream::ring_words * 4, ms(sc.tsc_build), ms(sc.tsc_apply), ms(sc.tsc_build + sc.tsc_apply),
			sc.timed, pms(counters_t::pt_measure), pms(counters_t::pt_reserve), pms(counters_t::pt_regs), pms(counters_t::pt_consts),
			pms(counters_t::pt_prog), pms(counters_t::pt_clause), pms(counters_t::pt_clear),
			ms(sc.tsc_replay), sc.replays, ms(sc.tsc_compare), sc.stop_full, sc.empty_syncs, kinds);

		sc = {};
		sc.t_last_us = now_us;
	}

	// The way between the modes (at the flip, never inside a draw)
	inline void switch_mode(u32 want)
	{
		using namespace vd1_halves;
		if (want == g_mode)
		{
			return;
		}

		vd1_ticket::g_shadow.valid = false; // S1's shadow (mode 0) starts again from a full copy

		if (want)
		{
			vd1_stream::g_ring.init();

			// B's file = the global: one ticket of the whole state with the clause, taken at once
			vd1_ticket::clear_marks();
			vd1_ticket::mark_full();
			sync_slow(event::full_copy, true);
			ensure(g_b_regs.vd1_views_bound_here()); // G2: B's views read B's own words

			if (g_a_ctx)
			{
				g_b_ctx.rsxthr = g_a_ctx->rsxthr;
			}

			g_back_regs = &g_b_regs;
			g_back_ctx = &g_b_ctx;
			set_mode(1);
			vd1_ticket::set_on(vd1_ticket::g_on | 4u);
			set_net(vd1::live(vd1::lf::SP66) != 0); // vanillad1: X548.3 s2b: on (mode 1)
			vd1_stream::g_ctr.t_last_us = get_system_time();
		}
		else
		{
			// The global is always complete (A writes it; A replays the draws' barriers into it): B's copy is let go
			drain();
			vd1_ticket::clear_marks();
			g_back_regs = &method_registers;
			g_back_ctx = g_a_ctx;
			set_mode(0);
			vd1_ticket::set_on(vd1_ticket::g_on & ~4u);
			set_net(vd1::live(vd1::lf::SP66) != 0); // vanillad1: X548.3 s2b: off unless SP66 is on
		}

		rsx_log.notice("vanillad1: X548.3 S2: the split's mode %u -> %u (SP80): %s", want ? 0u : 1u, want,
			want ? "copy on one thread (tickets through the stream into B's own file)" : "inline (B reads the global)");
	}

	// The flip (rsx::thread::flip, after the frame is presented): the mode switch when SP80 changed, and mode 1's flip work
	// (the check at the flip, the 10-s lines). in_draw: a flip inside a draw's begin / end never switches.
	inline void on_flip([[maybe_unused]] bool in_draw)
	{
#if VD1_NOSPLIT
		return; // s2b part c: compiled out (SP80 does nothing)
#endif
		const u32 want = vd1::live(vd1::lf::SP80) != 0 ? 1u : 0u;
		if (want != vd1_halves::g_mode && !in_draw) [[unlikely]]
		{
			switch_mode(want);
		}

		if (!vd1_halves::g_mode) [[likely]]
		{
			return;
		}

		// Anything the command side wrote since the last sync point goes now, so the check sees B complete
		sync_slow(event::flip, false);

		auto& c = vd1_ticket::g_ctr;
		c.ev_flip++;
		if (vd1_ticket::check_mode() == 1)
		{
			c.compares++;
			if (const u64 d = vd1_ticket::compare(vd1_halves::g_b_regs, rsx::method_registers))
			{
				c.diff_events++;
				c.diff_words += d;
				resync_b();
			}
		}

		vd1_ticket::tick_10s();

		const u64 now = get_system_time();
		auto& sc = vd1_stream::g_ctr;
		if (!sc.t_last_us)
		{
			sc.t_last_us = now;
		}
		else if (now - sc.t_last_us >= 10'000'000)
		{
			log_10s(now);
		}
	}
}
