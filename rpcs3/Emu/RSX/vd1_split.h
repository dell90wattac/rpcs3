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
//
// vanillad1: X548.3 T1 (re/notes/X548.3/s2t_brief.md, builder B; the kinds and payloads in vd1_events.h, builder A's):
//   2 = the executor on one thread. A command-side handler does not call the back half: it POSTS an event (post_raw below:
//       one ticket = the marks, the clause for carries_clause(kind), A's carry when due, the payload as the last section) and
//       B's executor takes it at once, still on the same thread: apply into B's file -> the check (SP66=2) -> apply_carry ->
//       the event's back half (vd1_ev::dispatch to the exec_* next to its handler; B's own kinds in exec_b). Every ticket of
//       mode 2 (B's own sync points too: the position syncs, the flip, a missed sync) carries A's carry when due.
//       The ticket is let go (popped, its carry and payload copied out) before B runs it: a ticket built while it runs (a
//       flip, a missed sync) goes after it in the ring and is taken by its own drain.
//   Into or out of mode 2: SP80 read at the flip as before, the switch made at the FIFO loop's next point (on_task's block,
//   loop_point: no handler on the stack; a flip can come inside one, e.g. the semaphore acquire's wait), never inside a draw.
//   0 -> 2 = the full copy as for mode 1, then vd1_ev::enter_t1 and bind_t1(true); 2 -> 0 = drain, a leftover carry applied,
//   leave_t1, bind_t1(false); 1 <-> 2 goes through 0.
//
// vanillad1: X548.3 T2, first piece: the ticket cut (s2t_brief.md "T2, first piece"; the record form and its contract in
// vd1_events.h, builder A's; re/notes/X548.3/t2b_builder.md). Mode 2 only; modes 0 and 1 as they were.
//   - A post (post_raw) is a TICKET only when the event needs register state (vd1_ev::wants_ticket: the clause, or marks
//     pending and a kind whose back half reads registers); else an EVENT RECORD (post_record: header, carry, payload; never
//     applied, never checked). A ticket takes all of A's carry, a record what take_carry gives it (GET; the texture marks
//     only with no marks pending).
//   - B's own syncs (cpu_wait, loop_point, the flip, a missed sync) build a ticket only with marks pending (or a clause): a
//     carry alone waits for A's next post (counted: "carry waits"). Where the RSX thread itself stops (cpu_wait, on_task's
//     external pause) GET due goes as a stop record (stop_get), as A's own stops do.
//   - Folding: a record B may run later (vd1_ev::may_fold) that has no guest-visible effect (b_folds: the draw flag, and
//     the 'A' / 'R' label-flush positions whose acquire / reference post follows at once) is left in the stream; every post
//     and every B sync drains the stream FIRST (drain_waiting), so it runs before anything after it, and B's own work at a
//     sync (the local task's submit) comes after it, as stock ordered them. At most one entry waits at a drain's start, so a
//     drain nested inside an event never takes an event posted before the one running (T1's nesting rule kept).
//   - B's draw flag (g_b.in_draw) follows the events in stream order, by construction (execute: begin sets it, end and
//     abort_draw clear it, draw_flag sets A's value; RSXThread.cpp's recover_fifo posts draw_flag for an open empty clause):
//     equal to A's in_begin_end at every FIFO loop point once the stream is drained (checked there, after the drain).

#include "Emu/RSX/vd1_halves.h"
#include "Emu/RSX/vd1_ticket.h"
#include "Emu/RSX/vd1_stream.h"
#include "Emu/RSX/vd1_events.h"
#include "Emu/vd1_live.h"
#include "util/logs.hpp"
#include "util/sysinfo.hpp"
#include "util/tsc.hpp"

#include <algorithm>
#include <cstring>
#include <iterator>
#include <string>
#include <vector>

namespace rsx::vd1_s2
{
	using vd1_ticket::event;
	static_assert(static_cast<u32>(event::count) <= sizeof(vd1_stream::counters_t::by_kind) / sizeof(u64));

	// ---- vanillad1: X548.3 T1: mode 2's state ----

	// The executor's depth (it nests: a ticket built while one runs is taken inside it); RSX thread only
	inline u32 g_exec_depth = 0;

	// B's own state in mode 2 (never read by A). in_draw: B's draw flag. vanillad1: X548.3 T2 cut: set from the events in
	// stream order (execute below: begin -> up, end / abort_draw -> down; draw_flag -> A's value, vd1_ev::exec_draw_flag), no
	// longer by the shells (T1: thread::begin / end, which left it up at A's empty END and down at A's invalid BEGIN: T1's
	// 36 k differences a 10 s). B's tests still read in_begin_end (exact on one thread); this one is checked against it at the
	// FIFO loop's point (STREAM: "B's draw flag"), where T2's B reads its own.
	struct b_state_t
	{
		bool in_draw = false;
	};
	inline b_state_t g_b{};

	// A switch into or out of mode 2 asked for at the flip, made at the FIFO loop's next point (loop_point)
	inline constexpr u32 no_switch = umax;
	inline u32 g_switch_want = no_switch;

	// A's part of on_frame_end (the flattener's evaluation) when on_frame_end runs inside the executor: B records it, A runs it
	// once the executor is done (run_a_tail, before the handler that posted goes on). The function is on_frame_end's own
	// lambda (it reaches the thread's protected flattener).
	struct a_tail_t
	{
		void (*fn)(void* thr, u32 draws, bool forced) = nullptr;
		void* thr = nullptr;
		u32 draws = 0;
		bool forced = false;
	};
	inline a_tail_t g_a_tail{};

	// A flip reached inside the executor: its flip work (the SP66=1 check, the 10-s lines) waits for the executor to finish
	// (t1_review.md finding 1; on_flip, run_flip_tail below)
	inline bool g_flip_due = false;
	inline void run_flip_tail();

	struct exec_scope_t
	{
		exec_scope_t() { g_exec_depth++; vd1_halves::g_in_b++; }
		~exec_scope_t() { vd1_halves::g_in_b--; g_exec_depth--; }
		exec_scope_t(const exec_scope_t&) = delete;
		exec_scope_t& operator=(const exec_scope_t&) = delete;
	};

	// B's own kinds the executor runs from a ticket (flag_b): abort_draw (recover_fifo: the nop draw and the end); RSXThread.cpp
	void exec_b(context* ctx, event kind);

	// The executor: one ticket's back half (mode 2). ctx = B's context (the thread and B's file).
	inline void execute(event kind, const vd1_ev::carry_t* carry, const u32* payload, u32 words, u32 flags)
	{
		auto& sc = vd1_stream::g_ctr;
		const bool outer = g_exec_depth == 0;
		const u64 t0 = outer ? utils::get_tsc() : 0;
		{
			exec_scope_t scope;
			context* const ctx = &vd1_halves::g_b_ctx;

			// A's carry first: GET published, the texture dirty marks decided with B's state (before the event, as stock had
			// them before the handler that follows)
			if (carry)
			{
				vd1_ev::apply_carry(ctx, *carry);
			}

			if (flags & vd1_ticket::flag_payload)
			{
				if (vd1_ev::dispatch(ctx, kind, payload, words)) [[likely]]
				{
					sc.execs++;
				}
				else
				{
					sc.exec_none++;
					static u32 s_logged = 0;
					if (s_logged++ < 8)
					{
						rsx_log.error("vanillad1: X548.3 T1: a posted event of kind %s (%u payload words) has no back half in dispatch(): not run",
							vd1_ticket::event_names[std::min<u32>(static_cast<u32>(kind), static_cast<u32>(event::count) - 1)], words);
					}
				}
			}
			else if (flags & vd1_ticket::flag_b)
			{
				exec_b(ctx, kind);
				sc.exec_b++;
			}

			// vanillad1: X548.3 T2 cut (the lead's (c)): B's draw flag from the event, in stream order, after its back half (A
			// sets in_begin_end after the begin post and clears it after the end post; abort_draw: recover_fifo cleared it before;
			// draw_flag: A's value, written by its back half above)
			if (kind == event::begin)
			{
				g_b.in_draw = true;
			}
			else if (kind == event::end || kind == event::abort_draw)
			{
				g_b.in_draw = false;
			}
		}
		if (outer)
		{
			sc.tsc_exec += utils::get_tsc() - t0;
		}
	}

	// B's file made the global again (the check found a difference: a write the marks missed; logged by the TICKET line)
	inline void resync_b()
	{
		vd1_halves::g_b_regs = rsx::method_registers; // rsx_state::operator=: registers, program, constants, vertex info
	}

	// The check (SP66=2): B's file against the live global
	inline void check_b()
	{
		auto& c = vd1_ticket::g_ctr;
		const u64 t0 = utils::get_tsc();
		c.compares++;
		if (const u64 d = vd1_ticket::compare(vd1_halves::g_b_regs, rsx::method_registers))
		{
			c.diff_events++;
			c.diff_words += d;
			resync_b();
		}
		vd1_stream::g_ctr.tsc_compare += utils::get_tsc() - t0;
	}

	// vanillad1: X548.3 T2 cut (t1_review.md finding 6; vd1_ev::max_payload_words): a payload too big for the caller's 64
	// words on the stack goes to a fixed buffer, one per executor depth (a nested take runs one depth deeper while the outer
	// event still reads its own), not the heap. Past the bound or the depths (never: NV308A's COLOR ensure()s its 0x700
	// words; nesting is a flip or a missed sync inside an event) the vector as in T1. RSX thread only.
	inline constexpr u32 payload_depths = 4;
	inline u32 g_payload_buf[payload_depths][vd1_ev::max_payload_words];

	inline const u32* copy_payload(const u32* src, u32 words, u32 (&small)[64], std::vector<u32>& large)
	{
		if (words <= std::size(small))
		{
			if (words)
			{
				std::memcpy(small, src, words * 4);
			}
			return small;
		}

		if (words <= vd1_ev::max_payload_words && g_exec_depth < payload_depths) [[likely]]
		{
			u32* const buf = g_payload_buf[g_exec_depth];
			std::memcpy(buf, src, words * 4);
			return buf;
		}

		large.assign(src, src + words);
		return large.data();
	}

	// vanillad1: X548.3 T1: B takes one ticket in mode 2: apply into B's file, the check, then the event (from_ring: popped
	// first, its carry and payload copied out, so a ticket built while this one runs cannot land on it)
	inline void take_t1(const u32* t, bool from_ring)
	{
		// vanillad1: X548.3 T2 step 0: applying alone (one take in 16 timed, scaled in the STREAM line)
		auto& sc = vd1_stream::g_ctr;
		sc.takes++;
		const bool timed = (sc.take_sample++ & 15) == 0;
		const u64 ta = timed ? utils::get_tsc() : 0;
		const vd1_ticket::parts_t pt = vd1_ticket::apply_ex(t, vd1_halves::g_b_regs);
		if (timed)
		{
			sc.take_timed++;
			sc.tsc_apply_regs += utils::get_tsc() - ta;
		}
		const event kind = static_cast<event>(t[1] & 0xffff);
		const u32 size = t[0];

		// The check here in mode 2 (mode 1: after the drain): after the apply, before the event, which may change B's file (a
		// draw's barriers replayed on B's copy; A replays them into the global only after post returns). Not inside a running
		// event (a nested ticket would compare mid-draw).
		if (g_exec_depth == 0 && vd1_ticket::check_mode() >= 2) [[unlikely]]
		{
			check_b();
		}

		vd1_ev::carry_t carry{};
		if (pt.carry)
		{
			std::memcpy(&carry, pt.carry, sizeof(carry));
		}

		u32 small[64];
		std::vector<u32> large;
		const u32* const pl = pt.payload ? copy_payload(pt.payload, pt.payload_words, small, large) : nullptr;

		if (from_ring)
		{
			vd1_stream::g_ring.pop(size);
		}

		execute(kind, pt.carry ? &carry : nullptr, pl, pt.payload_words, pt.flags);
	}

	// vanillad1: X548.3 T2 cut: B takes one event record (mode 2; vd1_events.h rec_*): nothing applied, no check (with marks
	// pending B's file lags A's by them, by design: the next ticket brings them); its carry and payload copied out, the
	// record popped, then the event run as take_t1 runs a ticket's
	inline void take_rec(const u32* t)
	{
		const u32 size = t[0];
		const u32 rf = t[1] >> 16;
		const event kind = static_cast<event>(t[1] & 0xffff);
		const u32* p = t + vd1_ev::rec_hdr_words;

		vd1_ev::carry_t carry{};
		if (rf & vd1_ev::rec_carry)
		{
			std::memcpy(&carry, p, sizeof(carry));
			p += vd1_ticket::carry_words;
		}

		const u32 words = (rf & vd1_ev::rec_payload) ? static_cast<u32>((t + size) - p) : 0;
		u32 small[64];
		std::vector<u32> large;
		const u32* const pl = (rf & vd1_ev::rec_payload) ? copy_payload(p, words, small, large) : nullptr;

		vd1_stream::g_ring.pop(size);

		// rec_carry / rec_payload are the ticket's flag_carry / flag_payload (vd1_ticket.h): execute reads them alike
		execute(kind, (rf & vd1_ev::rec_carry) ? &carry : nullptr, pl, words, rf);
	}

	// B: every ticket in the stream, in order, into B's file (mode 2: and its event run)
	inline void drain()
	{
		auto& ring = vd1_stream::g_ring;
		if (vd1_ev::t1()) [[unlikely]]
		{
			while (const u32* t = ring.peek())
			{
				if (vd1_ticket::is_record(t)) // vanillad1: X548.3 T2 cut: a record is never applied
				{
					take_rec(t);
				}
				else
				{
					take_t1(t, true);
				}
			}
			return;
		}

		while (const u32* t = ring.peek())
		{
			vd1_ticket::apply(t, vd1_halves::g_b_regs);
			ring.pop(t[0]);
		}
	}

	// vanillad1: X548.3 T1: A's part of on_frame_end, once no event runs (the outermost ticket is done)
	inline void run_a_tail()
	{
		if (g_a_tail.fn && g_exec_depth == 0) [[unlikely]]
		{
			const a_tail_t t = g_a_tail;
			g_a_tail = {};
			t.fn(t.thr, t.draws, t.forced);
		}
	}

	// vanillad1: X548.3 T1: on_frame_end inside the executor (mode 2) hands A's part over (RSXThread.cpp)
	inline bool defer_a_part()
	{
		return g_exec_depth != 0;
	}

	inline void set_a_tail(void (*fn)(void*, u32, bool), void* thr, u32 draws, bool forced)
	{
		if (g_a_tail.fn) [[unlikely]]
		{
			// Two frame ends inside one event (never seen): the older A part first
			const a_tail_t t = g_a_tail;
			g_a_tail = {};
			t.fn(t.thr, t.draws, t.forced);
		}
		g_a_tail = { fn, thr, draws, forced };
	}

	// vanillad1: X548.3 T2 cut (mode 2): what waits in the stream (a folded record) runs now, before the post or B's own work
	// that called this (every post and every B sync starts here, so at most one entry waits and it runs first). The time is
	// B's (applying), less the executor's.
	inline void drain_waiting()
	{
		if (!vd1_stream::g_ring.peek()) [[likely]]
		{
			return;
		}

		auto& sc = vd1_stream::g_ctr;
		const u64 t0 = utils::get_tsc();
		const u64 exec0 = sc.tsc_exec;
		drain();
		const u64 d = utils::get_tsc() - t0;
		sc.tsc_apply += d - std::min<u64>(sc.tsc_exec - exec0, d);
	}

	// A sync point, mode 1: the marks (and the clause when asked) as one ticket in the stream; B, the same thread, takes it
	// at once. A sync with nothing to carry builds nothing.
	// vanillad1: X548.3 T2 cut: mode 2: the stream drained first (drain_waiting); a ticket only with marks pending or a clause
	// (A's posts reach here only when vd1_ev::wants_ticket said so); a carry alone builds nothing (it waits for A's next post,
	// or a stop record: stop_get); a ticket takes all of the carry.
	// vanillad1: X548.3 T1: mode 2: the same ticket plus A's carry (when due; T2 cut: no longer a reason for a ticket on its
	// own) and xin's payload (post_raw) or B's own case (post_b); B runs the event in the drain. xin is ignored outside mode 2.
	inline void sync_slow(event kind, bool clause, const vd1_ticket::extra_t* xin = nullptr)
	{
		auto& sc = vd1_stream::g_ctr;

		const bool m2 = vd1_ev::t1();
		vd1_ticket::extra_t xt{};
		vd1_ev::carry_t carry{};
		const vd1_ticket::extra_t* x = nullptr;
		if (m2) [[unlikely]]
		{
			// vanillad1: X548.3 T2 step 0: one mode-2 sync in 16 stamped; booked only if it turns out a carry-only sync
			const bool cw_timed = (sc.cw_sample++ & 15) == 0;
			const u64 tw = cw_timed ? utils::get_tsc() : 0;

			// vanillad1: X548.3 T2 cut: a folded record first (B's own work after this sync, and this ticket, come after it)
			drain_waiting();

			const bool pending = vd1_halves::g_pending.load(std::memory_order_relaxed);
			if (!pending && !clause && !(xin && (xin->payload || xin->b_case)))
			{
				// No register state: no ticket. A's carry (if due) rides A's next post.
				sc.empty_syncs++;
				if (vd1_ev::carry_due()) [[unlikely]]
				{
					sc.carry_waits++;
					sc.cw_by_kind[static_cast<u32>(kind) & 31]++; // vanillad1: X548.3 T2 step 0 (booked before the tails: a flip's
					if (cw_timed)                                 // 10-s line may reset the counters there)
					{
						sc.cw_timed++;
						sc.tsc_carry_wait += utils::get_tsc() - tw;
					}
				}
				run_a_tail();
				run_flip_tail();
				return;
			}

			if (xin)
			{
				xt = *xin;
			}
			carry = vd1_ev::take_carry(true, pending); // a ticket: all of it (cleared from g_carry)
			if (carry.flags)
			{
				xt.carry = &carry;
			}
			if (xt.carry || xt.payload || xt.b_case)
			{
				x = &xt;
			}
		}

		if (!vd1_halves::g_pending.load(std::memory_order_relaxed) && !clause && !x)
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
		const vd1_ticket::shape_t s = vd1_ticket::build(reserve, live, clause, kind, timed ? st : nullptr, x);
		vd1_ticket::clear_marks();

		// vanillad1: X548.3 T1: the executor's time and mode 2's check inside the drain are not B's applying
		const u64 exec0 = sc.tsc_exec, cmp0 = sc.tsc_compare;

		if (!big.empty()) [[unlikely]]
		{
			t1 = utils::get_tsc();
			drain();
			if (m2)
			{
				take_t1(big.data(), false);
			}
			else
			{
				vd1_ticket::apply(big.data(), vd1_halves::g_b_regs);
			}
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
		const u64 not_apply = (sc.tsc_exec - exec0) + (m2 ? sc.tsc_compare - cmp0 : 0);
		sc.tsc_apply += (t2 - t1) - std::min<u64>(not_apply, t2 - t1);
		sc.tickets++;
		sc.words += s.total;
		sc.words_max = std::max<u64>(sc.words_max, s.total);
		sc.clauses += s.clause != 0 && !s.fresh;
		sc.fresh += s.fresh;
		sc.fulls += s.full;
		sc.by_kind[static_cast<u32>(kind)]++;
		if (x) [[unlikely]] // vanillad1: X548.3 T1
		{
			sc.payloads += x->payload != nullptr;
			sc.payload_words += s.payload;
			sc.carries += s.carry;
		}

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

		// The check (SP66=2): B's file against the live global after every ticket (mode 2: inside take_t1, before the event)
		if (!m2 && vd1_ticket::check_mode() >= 2) [[unlikely]]
		{
			check_b();
		}

		// vanillad1: X548.3 T1: A's part of a frame end the event handed over, before the handler goes on; then a flip's work
		// held back inside the executor (this ticket's counters are booked: the 10-s lines may reset them now)
		run_a_tail();
		run_flip_tail();
	}

	// vanillad1: X548.3 T1: the post (declared in vd1_events.h). Mode 2 only, on A: one ticket of `kind` with the payload's
	// bytes and tail words as its last section (and the clause for carries_clause(kind), A's carry when due); B runs it
	// before this returns.
	// vanillad1: X548.3 T2 cut: the records B leaves in the stream (of those vd1_ev::may_fold allows): no guest-visible effect
	// and nothing A waits for. The draw flag (B's own state), and the label-flush positions 'A' / 'R' (the acquire / reference
	// post follows at once and drains them first). Not 'J' / '1': a flush is a guest-visible act, and a jump may lead into a
	// self-jump spin or an idle FIFO with no post after it (A's idle marker needs GET or label_maybe, both taken by the 'J'
	// record), which would hold the labels back until the FIFO loop's next point; they run at their post as records.
	inline bool b_folds(event kind, const void* payload, u32 bytes)
	{
		if (!vd1_ev::may_fold(kind, payload, bytes))
		{
			return false;
		}

		if (kind == event::position)
		{
			vd1_ev::position_t p;
			std::memcpy(&p, payload, sizeof(p)); // may_fold checked the size
			return p.why == 'A' || p.why == 'R';
		}

		return kind == event::draw_flag;
	}

	// vanillad1: X548.3 T2 cut: an event record (mode 2, on A; vd1_events.h "the event record"): [0] total words, [1] kind |
	// (rec_flag | rec_carry | rec_payload) << 16, the carry take_carry gives a record, the payload struct, its tail. Never
	// applied; B runs it in the drain (take_rec) at once, or at the next post / B sync when b_folds (it is drained first there).
	inline void post_record(event kind, const vd1_ticket::extra_t& x, bool pending)
	{
		auto& sc = vd1_stream::g_ctr;
		auto& ring = vd1_stream::g_ring;
		const u64 t0 = utils::get_tsc();

		// t2cut_review.md finding 1: a held (folded) record takes no carry. GET stays in g_carry, so A's idle marker and stop_get
		// (get_due()) still see it, and it rides the next post or stop, which drains this record first (the same order)
		const bool fold = x.payload && b_folds(kind, x.payload, x.payload_words * 4);
		const vd1_ev::carry_t carry = fold ? vd1_ev::carry_t{} : vd1_ev::take_carry(false, pending);
		const bool with_carry = carry.flags != 0;
		const u32 pw = x.payload_words + x.tail_words;
		const u32 total = vd1_ev::rec_hdr_words + (with_carry ? vd1_ticket::carry_words : 0u) + (x.payload ? pw : 0u);

		u32* out = ring.begin_write(total);
		if (!out) [[unlikely]]
		{
			// Never with drain_waiting first (the ring is empty at a post); kept as sync_slow's back-pressure
			sc.stop_full++;
			drain();
			out = ensure(ring.begin_write(total));
		}

		out[0] = total;
		out[1] = static_cast<u32>(kind) | ((vd1_ev::rec_flag | (with_carry ? vd1_ev::rec_carry : 0u) | (x.payload ? vd1_ev::rec_payload : 0u)) << 16);
		u32* p = out + vd1_ev::rec_hdr_words;
		if (with_carry)
		{
			std::memcpy(p, &carry, vd1_ticket::carry_words * 4);
			p += vd1_ticket::carry_words;
		}
		if (x.payload)
		{
			if (x.payload_words)
			{
				std::memcpy(p, x.payload, x.payload_words * 4);
				p += x.payload_words;
			}
			if (x.tail_words)
			{
				std::memcpy(p, x.tail, x.tail_words * 4);
				p += x.tail_words;
			}
		}
		ensure(p == out + total);
		ring.commit();
		sc.high_water = std::max<u64>(sc.high_water, ring.used());

		sc.records++;
		sc.rec_words += total;
		sc.rec_by_kind[static_cast<u32>(kind)]++;
		sc.folded += fold;
		sc.payloads += x.payload != nullptr;
		sc.payload_words += x.payload ? pw : 0u;
		sc.carries += with_carry;

		const u64 t1 = utils::get_tsc();
		sc.tsc_build += t1 - t0;
		sc.tsc_rec_build += t1 - t0;
		if (fold)
		{
			return; // the next post or B sync drains it first
		}

		const u64 exec0 = sc.tsc_exec;
		drain();
		const u64 d = utils::get_tsc() - t1;
		sc.tsc_apply += d - std::min<u64>(sc.tsc_exec - exec0, d);

		// As sync_slow's end: A's part of a frame end the event handed over, then a flip's held-back work
		run_a_tail();
		run_flip_tail();
	}

	inline void post_raw(vd1_ticket::event kind, const void* payload, u32 bytes, const u32* tail, u32 tail_words)
	{
		ensure(vd1_ev::t1() && payload && bytes % 4 == 0 && (tail || !tail_words));
		vd1_ticket::extra_t x{};
		x.payload = payload;
		x.payload_words = bytes / 4;
		x.tail = tail;
		x.tail_words = tail_words;

		// vanillad1: X548.3 T2 cut: a folded record first (it may build a ticket of its own: the marks are read after), then
		// the form: a ticket when the event needs register state, else a record
		drain_waiting();
		const bool pending = vd1_halves::g_pending.load(std::memory_order_relaxed);
		if (vd1_ev::wants_ticket(kind, pending))
		{
			sync_slow(kind, vd1_ev::carries_clause(kind), &x);
			return;
		}

		post_record(kind, x, pending);
	}

	// vanillad1: X548.3 T2 cut: the RSX thread stops (cpu_wait; on_task's external pause, RSXThread.cpp): GET A recorded goes to
	// the guest now, as a stop record (A's own stops post theirs: 'E', 'W', 'F'). Nothing outside mode 2 or with no GET due.
	// why: 'C' cpu_wait, 'P' the external pause.
	inline void stop_get(char why)
	{
		if (vd1_ev::t1() && vd1_ev::get_due()) [[unlikely]]
		{
			post(event::position, vd1_ev::position_t{ vd1_ev::position_stop, static_cast<u32>(why) });
		}
	}

	// vanillad1: X548.3 T1: an event of B's own (no payload; exec_b runs it): abort_draw from recover_fifo (mode 2 only)
	inline void post_b(event kind)
	{
		ensure(vd1_ev::t1());
		vd1_ticket::extra_t x{};
		x.b_case = true;
		sync_slow(kind, vd1_ev::carries_clause(kind), &x);
	}

	// vanillad1: X548.3 s2b: a sync point with the net on: mode 1's ticket, or in mode 0 (SP66 on) only the net's flag (S1's
	// marks stay for its begin / end / flip events; B is the global, nothing to carry)
	// vanillad1: X548.3 T1: mode 2: the same ticket (with A's carry when due)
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
	// vanillad1: X548.3 T1: mode 2 too (g_mode != 0)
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

	// vanillad1: X548.3 s2b: each FIFO run (RSXFIFO.cpp run_FIFO): S1's g_on (SP66 | SP67 | the mode's bits 2-3) and the net's bool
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

		// vanillad1: X548.3 T1: mode 2's executor (s2t_brief.md "Builder B" 5)
		if (vd1_halves::g_mode == vd1_ev::mode_t1 || sc.payloads || sc.carries)
		{
			// vanillad1: X548.3 T2 cut: the cut's own line (s2t_brief.md "T2, first piece": tickets, event records, folded events,
			// A / B ms a second). Tickets = the first line's (posts that needed register state and B's syncs with marks); records
			// are not in it. A building = tickets + records; B = applying tickets + taking records, the executor apart.
			std::string rkinds;
			for (u32 k = 0; k < static_cast<u32>(event::count); ++k)
			{
				if (sc.rec_by_kind[k])
				{
					fmt::append(rkinds, " %s %llu", vd1_ticket::event_names[k], sc.rec_by_kind[k]);
				}
			}

			// vanillad1: X548.3 T2 step 0: B split into applying (apply_ex, sampled and scaled) and taking (the rest of B's time:
			// records, carries, the drain); the carry-only syncs' own ms a second (sampled, scaled) and their kinds
			const f64 applying = sc.take_timed ? ms(sc.tsc_apply_regs) * static_cast<f64>(sc.takes) / static_cast<f64>(sc.take_timed) : 0.;
			const f64 taking = std::max(0., ms(sc.tsc_apply) - applying);
			const f64 cw_ms = sc.cw_timed ? ms(sc.tsc_carry_wait) * static_cast<f64>(sc.carry_waits) / static_cast<f64>(sc.cw_timed) : 0.;
			std::string cwkinds;
			for (u32 k = 0; k < static_cast<u32>(event::count); ++k)
			{
				if (sc.cw_by_kind[k])
				{
					fmt::append(cwkinds, " %s %llu", vd1_ticket::event_names[k], sc.cw_by_kind[k]);
				}
			}

			rsx_log.notice("vanillad1: STREAM 10s: SP80 mode %u; the cut: tickets %.0f a second, event records %.0f a second (%.1f words each; folded %.0f a "
				"second), B's own syncs with only a carry waiting %.0f a second (%.2f ms a second; by kind:%s); ms a second: A building %.2f (of it the records "
				"%.2f), B %.2f = applying %.2f (%llu tickets, %llu timed) + taking %.2f, the executor %.2f; records by kind:%s",
				vd1_halves::g_mode, static_cast<f64>(sc.tickets) / secs, static_cast<f64>(sc.records) / secs,
				sc.records ? static_cast<f64>(sc.rec_words) / static_cast<f64>(sc.records) : 0., static_cast<f64>(sc.folded) / secs,
				static_cast<f64>(sc.carry_waits) / secs, cw_ms, cwkinds.empty() ? " none" : cwkinds.c_str(), ms(sc.tsc_build), ms(sc.tsc_rec_build),
				ms(sc.tsc_apply), applying, sc.takes, sc.take_timed, taking, ms(sc.tsc_exec), rkinds);

			rsx_log.notice("vanillad1: STREAM 10s: SP80 mode %u; the executor: events posted %.0f a second (payload %.1f KB a second, %.1f words an event), "
				"carries %.0f a second; events run %llu (from a payload %llu, B's own %llu, no back half %llu); the executor %.2f ms a second (the back "
				"half itself, outside A building and B applying); B's draw flag checked %llu, differs from A's %llu",
				vd1_halves::g_mode, static_cast<f64>(sc.payloads) / secs, static_cast<f64>(sc.payload_words) * 4. / 1024. / secs,
				sc.payloads ? static_cast<f64>(sc.payload_words) / static_cast<f64>(sc.payloads) : 0., static_cast<f64>(sc.carries) / secs,
				sc.execs + sc.exec_b + sc.exec_none, sc.execs, sc.exec_b, sc.exec_none, ms(sc.tsc_exec), sc.flag_checks, sc.flag_diffs);
		}

		sc = {};
		sc.t_last_us = now_us;
	}

	// The way between the modes (at the flip, never inside a draw; into or out of mode 2 at the FIFO loop's point)
	// vanillad1: X548.3 T1: published_get = the GET published at the switch (ctrl->get; enter_t1's A position, mode 2 only)
	inline void switch_mode(u32 want, u32 published_get)
	{
		using namespace vd1_halves;
		if (want == g_mode)
		{
			return;
		}

		if (want && g_mode) // vanillad1: X548.3 T1: 1 <-> 2 goes through 0
		{
			switch_mode(0, published_get);
		}

		const u32 from = g_mode;
		vd1_ticket::g_shadow.valid = false; // S1's shadow (mode 0) starts again from a full copy

		if (want)
		{
			vd1_stream::g_ring.init();

			// B's file = the global: one ticket of the whole state with the clause, taken at once (mode 0 still: no event run)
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
			set_mode(want);
			vd1_ticket::set_on((vd1_ticket::g_on & ~12u) | (want << 2));

			if (want == vd1_ev::mode_t1) // vanillad1: X548.3 T1: A's state starts; mode 2's handlers in the table
			{
				g_b = {}; // the switch is never inside a draw
				vd1_ev::enter_t1(published_get);
				vd1_ev::bind_t1(true);
			}

			set_net(vd1::live(vd1::lf::SP66) != 0); // vanillad1: X548.3 s2b: on (modes 1 and 2)
			vd1_stream::g_ctr.t_last_us = get_system_time();
		}
		else
		{
			// The global is always complete (A writes it; A replays the draws' barriers into it): B's copy is let go
			drain(); // vanillad1: X548.3 T1: mode 2: B runs what is left

			if (from == vd1_ev::mode_t1) // vanillad1: X548.3 T1: A's leftover carry, A's frame-end part, the stock table back
			{
				if (vd1_ev::carry_due())
				{
					const vd1_ev::carry_t c = vd1_ev::g_carry;
					vd1_ev::g_carry = {};
					exec_scope_t scope;
					vd1_ev::apply_carry(&g_b_ctx, c);
				}
				run_a_tail();
				run_flip_tail(); // vanillad1: X548.3 T1 (t1_review.md finding 1): a held-back flip's work, still in mode 2
				vd1_ev::leave_t1();
				vd1_ev::bind_t1(false);
			}

			vd1_ticket::clear_marks();
			g_back_regs = &method_registers;
			g_back_ctx = g_a_ctx;
			set_mode(0);
			vd1_ticket::set_on(vd1_ticket::g_on & ~12u);
			set_net(vd1::live(vd1::lf::SP66) != 0); // vanillad1: X548.3 s2b: off unless SP66 is on
		}

		static constexpr const char* names[] = { "inline (B reads the global)", "copy on one thread (tickets through the stream into B's own file)",
			"the executor on one thread (handlers post events, B runs their back halves from the tickets)" };
		rsx_log.notice("vanillad1: X548.3 S2: the split's mode %u -> %u (SP80): %s", from, want, names[std::min<u32>(want, 2)]);
	}

	// The flip's work in modes 1 and 2 (the check at the flip, the 10-s lines); vanillad1: X548.3 T1: out of on_flip so a flip
	// inside the executor can run it after (run_flip_tail). B's file is complete here: the flip's ticket was taken, and a flip
	// is never inside a draw.
	inline void flip_work()
	{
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

	// vanillad1: X548.3 T1: on_task's block wants loop_point: the net on (modes 1 and 2, SP66) or a switch pending (with the net off
	// in mode 0). One more load there with SP80=0 and SP66=0 (every 64th FIFO loop).
	inline bool loop_due()
	{
#if VD1_NOSPLIT
		return false;
#else
		return vd1_halves::g_net || g_switch_want != no_switch;
#endif
	}

	// vanillad1: X548.3 T1: on_task's block (A's FIFO loop between two commands: no handler on the stack), in place of its
	// position sync: a pending switch into / out of mode 2 (not inside a draw), B's draw flag checked against A's (mode 2),
	// then the position sync (the local task below is back-half work).
	inline void loop_point(bool a_in_draw, u32 published_get)
	{
		if (g_switch_want != no_switch && !a_in_draw) [[unlikely]]
		{
			const u32 want = g_switch_want;
			g_switch_want = no_switch;
			switch_mode(want, published_get);
		}

		// vanillad1: X548.3 T2 cut: the position sync first (mode 2: it drains the stream, then a ticket only with marks
		// pending), then the draw flag check: B has run every event A posted (a folded draw_flag record included), so B's
		// flag must equal A's here by construction (T1 checked before the sync; the order matters only for a folded record)
		if (vd1_halves::g_net)
		{
			sync_net(event::position, false);
		}

		if (vd1_ev::t1())
		{
			drain_waiting(); // g_net is on in mode 2 (set_net), so this finds the stream empty; kept so the check never reads a lag
			auto& sc = vd1_stream::g_ctr;
			sc.flag_checks++;
			sc.flag_diffs += g_b.in_draw != a_in_draw;
		}
	}

	// The flip (rsx::thread::flip, after the frame is presented): the mode switch when SP80 changed, and mode 1's flip work
	// (the check at the flip, the 10-s lines). in_draw: a flip inside a draw's begin / end never switches.
	// vanillad1: X548.3 T1: SP80=2 is mode 2 (any other nonzero value mode 1, as before); into or out of mode 2 the switch is
	// only asked for here and made at loop_point. Mode 2's flip work is mode 1's.
	inline void on_flip([[maybe_unused]] bool in_draw)
	{
#if VD1_NOSPLIT
		return; // s2b part c: compiled out (SP80 does nothing)
#endif
		const u32 sp = vd1::live(vd1::lf::SP80);
		const u32 want = sp == 0 ? 0u : sp == vd1_ev::mode_t1 ? vd1_ev::mode_t1 : 1u;
		if ((want != vd1_halves::g_mode || g_switch_want != no_switch)) [[unlikely]]
		{
			if (want == vd1_ev::mode_t1 || vd1_halves::g_mode == vd1_ev::mode_t1)
			{
				g_switch_want = want == vd1_halves::g_mode ? no_switch : want;
			}
			else
			{
				g_switch_want = no_switch;
				if (want != vd1_halves::g_mode && !in_draw)
				{
					switch_mode(want, 0);
				}
			}
		}

		if (!vd1_halves::g_mode) [[likely]]
		{
			return;
		}

		// Anything the command side wrote since the last sync point goes now, so the check sees B complete
		sync_slow(event::flip, false);

		// vanillad1: X548.3 T1 (t1_review.md finding 1): a flip inside the executor (mode 2: GCM_FLIP_HEAD / the driver queue /
		// flip_command -> sys_rsx -> handle_emu_flip) does its flip work once the executor is done (run_flip_tail, at the end
		// of the outermost sync_slow, after that ticket's counters are booked): the SP66=1 check runs and the 10-s lines do not
		// reset the counters in the middle of a ticket
		if (g_exec_depth) [[unlikely]]
		{
			g_flip_due = true;
			return;
		}

		flip_work();
	}

	// vanillad1: X548.3 T1: the flip work held back by on_flip inside the executor, once no event runs
	inline void run_flip_tail()
	{
		if (g_flip_due && g_exec_depth == 0) [[unlikely]]
		{
			g_flip_due = false;
			flip_work();
		}
	}
}
