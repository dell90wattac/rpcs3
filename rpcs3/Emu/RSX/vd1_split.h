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
#include "Emu/RSX/vd1_athread.h" // vanillad1: X548.3 T2: A's thread (builder A's: start, park, pause, fence, frame-end jobs)
#include "Emu/vd1_live.h"
#include "util/logs.hpp"
#include "util/sysinfo.hpp"
#include "util/tsc.hpp"
#include "util/asm.hpp" // vanillad1: X548.3 T2: utils::pause

#include <algorithm>
#include <array>
#include <atomic>
#include <cstring>
#include <iterator>
#include <memory>
#include <string>
#include <thread>
#include <utility>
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

	// ---- vanillad1: X548.3 T2 (SP80=3 / 4): B's side of the two threads (re/notes/X548.3/t2tb_builder.md "The interface") ----
	// B = the rsx::thread (its on_task loop runs vd1_b_run in modes 3-4: the stream, the executor, local tasks, flips, flush
	// requests, the pause ack); A = builder A's thread (vd1_athread.h: the FIFO reader and the handlers, posting; its run state,
	// its pause, its fences and its frame-end jobs are A's: vd1_at::start / ask_park / a_parked / a_quiet / shutdown / fence /
	// a_wait_step / post_a_job). The ring is SPSC (A writes, B takes). B never waits for A; A waits for B (room in the ring, a
	// fence, its own fault), never holding a lock B takes. What B adds here: A's fault box (a_fault), the drop while the RSX
	// thread stops, and the late-read check.
	struct thr_t
	{
		alignas(64) std::atomic<u64> retired{ 0 };   // B: the ring position after the last entry B has fully run (mode 4: "B behind")
		alignas(64) std::atomic<u32> fault_req{ 0 }; // A: 1 = A faulted at fault_addr (fault_write); B serves it once caught up
		u32 fault_addr = 0;
		bool fault_write = false;
		std::atomic<u32> fault_res{ 0 };             // B: on_access_violation's answer (1 handled)
		alignas(64) std::atomic<bool> discard{ false }; // B: the RSX thread stops: what A still posts is thrown away
		bool a_started = false;                      // the RSX thread: A's thread was started (vd1_at::start)
	};
	inline thr_t g_thr;

	// vanillad1: X548.3 T2 (mode 4): the late-read check's two sides, RSXThread.cpp (vd1_lateread.h: needs the thread)
	void lr_init();
	void lr_note_a(event kind, const void* payload, u32 words);
	void lr_check_b(event kind, const u32* payload, u32 words);
	void lr_log(f64 secs); // vanillad1: X548.3 T2 late-read: the LATEREAD 10s line (B, from log_10s)
	// vanillad1: X548.3 T2 early-read (vd1_earlyread.h; t2early_builder.md): B at stream position pos (before the entry that starts
	// there, or idle after the last): A's records of its reads at pos compared with guest memory now (stock's moment); B, mode 4
	void er_check_b(u64 pos);

	// vanillad1: X548.3 T2 (modes 3-4): B at A's fence (execute, before the fence's back half lets A go on): A waits there and
	// posts nothing, so the global is still; SP66 on: B's file against it (when A sent its marks: post_raw makes the fence a
	// ticket then), and B's draw flag against A's in_begin_end. RSXThread.cpp (needs the thread).
	void b_check_at_fence(context* ctx);

	// vanillad1: X548.3 T2 review (the lead): the threaded modes refuse under "Accurate RSX reservation access" (the lock proof,
	// t2_review.md "The lock rule", holds only with it off). on_flip, when SP80 asks for 3 / 4: the mode to go to instead (the
	// mode now, or 0 out of 3-4 if the setting was turned on there), one log line per refused request. RSXThread.cpp (g_cfg).
	u32 threaded_gate(u32 sp, u32 want);
	inline u32 g_refused_sp = 0; // the SP80 value refused last (0: none; a request for 0-2 clears it, so the next 3 / 4 logs again)

	// vanillad1: X548.3 T2: A's counters at the last 10-s line (B diffs A's never-reset g_ctr_a against it; log_10s)
	inline vd1_stream::counters_t g_ctr_a_last{};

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
		// vanillad1: X548.3 T2 (e) (STREAM): modes 3-4, one outermost event in 16 timed by part (the carry, the back half by
		// kind, the rest around them); scaled by ex_outer / ex_timed in the line
		bool ex_split = false;
		if (outer && vd1_halves::threaded()) [[unlikely]]
		{
			ex_split = (sc.ex_outer++ & 15) == 0;
		}
		u64 t_carry = 0, t_back = 0;
		const u64 acq0 = ex_split ? sc.tsc_b_acq : 0;
		{
			exec_scope_t scope;
			context* const ctx = &vd1_halves::g_b_ctx;

			// A's carry first: GET published, the texture dirty marks decided with B's state (before the event, as stock had
			// them before the handler that follows)
			if (carry)
			{
				vd1_ev::apply_carry(ctx, *carry);
			}
			if (ex_split) [[unlikely]]
			{
				t_carry = utils::get_tsc();
			}

			if (flags & vd1_ticket::flag_payload)
			{
				// vanillad1: X548.3 T2 (mode 4): B's moment of the late read, just before the back half reads guest memory
				if (vd1_halves::g_mode == vd1_halves::mode_lateread) [[unlikely]]
				{
					lr_check_b(kind, payload, words);
				}

				// vanillad1: X548.3 T2 (modes 3-4): B reached A's fence: the checks while A is still (b_check_at_fence)
				if (kind == event::fence && vd1_halves::threaded()) [[unlikely]]
				{
					b_check_at_fence(ctx);
				}

				const u64 t_d0 = ex_split ? utils::get_tsc() : 0; // vanillad1: X548.3 T2 (e)
				const bool ran = vd1_ev::dispatch(ctx, kind, payload, words);
				if (ex_split) [[unlikely]]
				{
					t_back = utils::get_tsc() - t_d0;
				}
				if (ran) [[likely]]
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
			const u64 t_end = utils::get_tsc();
			sc.tsc_exec += t_end - t0;

			// vanillad1: X548.3 T2 (e): the timed event's parts; a passed acquire's wait (Q-pass, fully timed in tsc_b_acq) is
			// taken out of both its back half and the whole, so the scaled parts hold no sampled share of it
			if (ex_split) [[unlikely]]
			{
				const u64 acq = sc.tsc_b_acq - acq0;
				sc.ex_timed++;
				sc.tsc_ex_timed += (t_end - t0) - std::min(acq, t_end - t0);
				sc.tsc_ex_carry += t_carry - t0;
				(kind == event::end ? sc.tsc_ex_draw : sc.tsc_ex_other) += t_back - std::min(acq, t_back);
			}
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
		// vanillad1: X548.3 T2: not in modes 3-4 (the global is A's, ahead of B: B checks at A's stops, b_serve)
		if (g_exec_depth == 0 && vd1_ticket::check_mode() >= 2 && !vd1_halves::threaded()) [[unlikely]]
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

		// vanillad1: X548.3 T2 (modes 3-4): an oversize ticket A built on the heap (vd1_ticket::rec_indirect): taken from there
		// as a ticket, then freed
		if (rf & vd1_ticket::rec_indirect) [[unlikely]]
		{
			u64 bits = 0;
			std::memcpy(&bits, t + 2, sizeof(bits));
			vd1_stream::g_ring.pop(size);
			std::unique_ptr<std::vector<u32>> heap(reinterpret_cast<std::vector<u32>*>(static_cast<uptr>(bits)));
			vd1_stream::g_ctr.b_indirect++;
			take_t1(heap->data(), false);
			return;
		}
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
		if (vd1_halves::posting()) [[unlikely]] // vanillad1: X548.3 T2: modes 2-4 (in 3-4 only B calls this)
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
		// vanillad1: X548.3 T2 (modes 3-4): A's parts B handed over (vd1_at::post_a_job) run at A's loop top (A's design:
		// vd1_at::run_a_jobs in run_FIFO), or at the switch out with A parked (switch_mode); nothing here
		if (vd1_halves::threaded()) [[unlikely]]
		{
			return;
		}

		if (g_a_tail.fn && g_exec_depth == 0) [[unlikely]]
		{
			const a_tail_t t = g_a_tail;
			g_a_tail = {};
			t.fn(t.thr, t.draws, t.forced);
		}
	}

	// vanillad1: X548.3 T1: on_frame_end inside the executor (mode 2) hands A's part over (RSXThread.cpp)
	// vanillad1: X548.3 T2: modes 3-4: always (on_frame_end runs on B, inside the executor or in B's local task; A's part is A's)
	inline bool defer_a_part()
	{
		return g_exec_depth != 0 || vd1_halves::threaded();
	}

	inline void set_a_tail(void (*fn)(void*, u32, bool), void* thr, u32 draws, bool forced)
	{
		if (vd1_halves::threaded()) [[unlikely]] // vanillad1: X548.3 T2: to A (vd1_athread.h: A runs it at its loop top)
		{
			vd1_at::post_a_job(fn, thr, draws, forced);
			return;
		}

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
		// vanillad1: X548.3 T2: modes 3-4: only B's loop takes from the ring (a post on A, or B's own sync, waits for nothing here)
		if (vd1_halves::threaded() || !vd1_stream::g_ring.peek()) [[likely]]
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

	// ---- vanillad1: X548.3 T2 (modes 3-4): A's waits for B (A's thread only; B never waits for A) ----

	// Back-pressure: room for n words (the ring holds a frame's worth: B is that far behind). A waits with its own wait step
	// (vd1_at::a_wait_step(wait_ring): a pause parks A there, nothing posted). If A must give up (the emulator stops: B no
	// longer takes), the entry goes to a scratch buffer and is never committed (a_commit): A's posts are dropped from then on.
	inline thread_local bool tl_dropping = false;
	inline u32* a_wait_room(u32 n)
	{
		auto& ring = vd1_stream::g_ring;
		if (u32* out = ring.begin_write(n)) [[likely]]
		{
			return out;
		}

		auto& sc = vd1_stream::g_ctr_a;
		sc.stop_full++;
		const u64 t0 = utils::get_tsc();
		u32* out = nullptr;
		while (!(out = ring.begin_write(n)))
		{
			if (!vd1_at::a_wait_step(vd1_at::wait_ring)) [[unlikely]]
			{
				static thread_local std::vector<u32> s_scratch;
				s_scratch.resize(std::max<usz>(s_scratch.size(), n));
				tl_dropping = true;
				out = s_scratch.data();
				break;
			}
		}
		sc.tsc_full_wait += utils::get_tsc() - t0;
		return out;
	}

	// The commit of what a_wait_room gave (nothing when it gave a scratch buffer)
	inline void a_commit()
	{
		if (tl_dropping) [[unlikely]]
		{
			tl_dropping = false;
			return;
		}
		vd1_stream::g_ring.commit();
	}

	// A's own fault (q3: "A is a foreign thread: its fault is a stream barrier"): A never enters the texture cache; B, once it
	// has run everything A posted (A is stopped in its fault, so that is A's place), runs the fault as its own (the RSX thread's
	// inline service: is_current_thread() is B) and answers. VKGSRender::on_access_violation sends A here. A never gives up
	// here: B answers in its loop, and at the RSX thread's stop before A's thread is joined (vd1_b_shutdown).
	inline bool a_fault(u32 address, bool is_writing)
	{
		auto& t = g_thr;
		auto& sc = vd1_stream::g_ctr_a;
		sc.a_faults++;
		const u64 t0 = utils::get_tsc();
		t.fault_addr = address;
		t.fault_write = is_writing;
		vd1_at::a_fault_quiet_begin(); // vanillad1: X548.3 T2 review I1: quiet for a pause B acks mid-event (a passed acquire's wait)
		t.fault_req.store(1, std::memory_order_release);

		for (u32 n = 0; t.fault_req.load(std::memory_order_acquire); ++n)
		{
			if (n < 64) utils::pause();
			else std::this_thread::yield();
		}
		vd1_at::a_fault_quiet_end();
		sc.tsc_a_fault += utils::get_tsc() - t0;
		return t.fault_res.load(std::memory_order_relaxed) != 0;
	}

	// ---- vanillad1: X548.3 T2 (modes 3-4): B's side of the stream (the RSX thread's loop, vd1_b_run in RSXThread.cpp) ----

	// B has run everything A posted (the ring is empty; B takes an entry off the ring before running it, so this is only
	// asked between entries, at B's loop)
	inline bool b_caught_up()
	{
		return !vd1_stream::g_ring.peek();
	}

	// B takes up to max entries; returns how many. Each: off the ring, run (take_t1 / take_rec as in mode 2), retired published,
	// then a flip's held-back work (run_flip_tail: what mode 2 ran at the end of the post). The time is B's: applying and
	// taking (tsc_apply), the executor apart (tsc_exec), as on one thread. With discard set (the RSX thread stops) entries are
	// thrown away (A may be waiting for room).
	inline u32 b_take_some(u32 max)
	{
		auto& ring = vd1_stream::g_ring;
		auto& sc = vd1_stream::g_ctr;
		u32 n = 0;
		const u64 t0 = utils::get_tsc();
		const u64 exec0 = sc.tsc_exec;
		const bool er = vd1_halves::g_mode == vd1_halves::mode_lateread; // vanillad1: X548.3 T2 early-read: one load a call
		while (n < max)
		{
			const u32* t = ring.peek();
			if (!t)
			{
				break;
			}

			if (g_thr.discard.load(std::memory_order_relaxed)) [[unlikely]]
			{
				if (vd1_ticket::is_record(t) && ((t[1] >> 16) & vd1_ticket::rec_indirect))
				{
					u64 bits = 0;
					std::memcpy(&bits, t + 2, sizeof(bits));
					delete reinterpret_cast<std::vector<u32>*>(static_cast<uptr>(bits));
				}
				ring.pop(t[0]);
				n++;
				continue;
			}

			// vanillad1: X548.3 T2 early-read (mode 4): B stands at this entry's start (everything before it has run: stock's moment for
			// A's reads at this position), before its carry publishes a later GET; A's records of those reads are in the queue (A closes
			// a record before each post, and this entry's commit came after)
			if (er) [[unlikely]]
			{
				er_check_b(g_thr.retired.load(std::memory_order_relaxed));
			}

			if (vd1_ticket::is_record(t))
			{
				take_rec(t);
			}
			else
			{
				take_t1(t, true);
			}
			g_thr.retired.store(ring.tail.load(std::memory_order_relaxed), std::memory_order_release);
			run_flip_tail();
			n++;
		}

		// vanillad1: X548.3 T2 early-read (mode 4): caught up or the batch done: A's records at B's position, read with nothing after
		// them posted yet
		if (er && !g_thr.discard.load(std::memory_order_relaxed)) [[unlikely]]
		{
			er_check_b(g_thr.retired.load(std::memory_order_relaxed));
		}

		if (n)
		{
			const u64 d = utils::get_tsc() - t0;
			sc.tsc_apply += d - std::min<u64>(sc.tsc_exec - exec0, d);
		}
		return n;
	}

	// The entry into modes 3-4 (switch_mode, on the RSX thread, last: the mode set, enter_t1 and bind_t1(true) done, as
	// vd1_athread.h asks): the ring is empty, the fault box clear, the late-read queue new; then A starts (vd1_at::start: the
	// thread is made the first time, A runs the FIFO from its own position)
	inline void thr_enter(rsx::thread* thr, u32 want)
	{
		auto& t = g_thr;
		t.retired.store(vd1_stream::g_ring.head.load(std::memory_order_relaxed), std::memory_order_relaxed);
		t.fault_req.store(0, std::memory_order_relaxed);
		t.discard.store(false, std::memory_order_relaxed);
		vd1_halves::tl_role = vd1_halves::role_b;
		if (want == vd1_halves::mode_lateread)
		{
			lr_init();
		}
		vd1_stream::g_ctr_a = {};
		g_ctr_a_last = {};
		t.a_started = true;
		vd1_at::start(thr, true); // vanillad1: X548.3 T2 review L3: a fresh run (A's pending list is reset at its take)
	}

	// A sync point, mode 1: the marks (and the clause when asked) as one ticket in the stream; B, the same thread, takes it
	// at once. A sync with nothing to carry builds nothing.
	// vanillad1: X548.3 T2 cut: mode 2: the stream drained first (drain_waiting); a ticket only with marks pending or a clause
	// (A's posts reach here only when vd1_ev::wants_ticket said so); a carry alone builds nothing (it waits for A's next post,
	// or a stop record: stop_get); a ticket takes all of the carry.
	// vanillad1: X548.3 T1: mode 2: the same ticket plus A's carry (when due; T2 cut: no longer a reason for a ticket on its
	// own) and xin's payload (post_raw) or B's own case (post_b); B runs the event in the drain. xin is ignored outside mode 2.
	// vanillad1: X548.3 T2 (modes 3-4): B never builds (the marks and the ring's writing end are A's): B's own syncs (cpu_wait,
	// the flip, a missed sync) are nothing there (B's file is current at B's place by construction). On A this is the producer
	// as in mode 2 but nothing is taken here (B's loop takes it), there is no check here (B checks at A's stops), the counters
	// are A's own (g_ctr_a), an oversize ticket goes to B from the heap (rec_indirect), and a full ring waits for B (a_wait_room).
	inline void sync_slow(event kind, bool clause, const vd1_ticket::extra_t* xin = nullptr)
	{
		const bool thr = vd1_halves::threaded();
		if (thr && vd1_halves::tl_role == vd1_halves::role_b) [[unlikely]]
		{
			run_flip_tail();
			return;
		}

		auto& sc = vd1_stream::ctr_build(thr);

		const bool m2 = vd1_halves::posting(); // vanillad1: X548.3 T2: modes 2-4 (was vd1_ev::t1())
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
				if (!thr)
				{
					run_flip_tail();
				}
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
		std::unique_ptr<std::vector<u32>> heap; // vanillad1: X548.3 T2 (modes 3-4): the oversize ticket for B
		const auto reserve = [&](u32 n) -> u32*
		{
			if (n > vd1_stream::ring_words / 2) [[unlikely]]
			{
				if (thr)
				{
					heap = std::make_unique<std::vector<u32>>(n);
					return heap->data();
				}
				big.resize(n);
				return big.data();
			}
			u32* out = ring.begin_write(n);
			if (!out) [[unlikely]]
			{
				if (thr)
				{
					return a_wait_room(n); // vanillad1: X548.3 T2: A waits for B (counted there)
				}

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

		if (heap) [[unlikely]]
		{
			// vanillad1: X548.3 T2 (modes 3-4): B takes it from the heap (take_rec) and frees it
			t1 = utils::get_tsc();
			u32* out = a_wait_room(vd1_ticket::indirect_words);
			out[0] = vd1_ticket::indirect_words;
			out[1] = static_cast<u32>(kind) | ((vd1_ev::rec_flag | vd1_ticket::rec_indirect) << 16);
			const u64 bits = static_cast<u64>(reinterpret_cast<uptr>(heap.release()));
			std::memcpy(out + 2, &bits, sizeof(bits));
			a_commit();
			sc.oversize++;
		}
		else if (!big.empty()) [[unlikely]]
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
			if (thr) a_commit(); else ring.commit(); // vanillad1: X548.3 T2: a_commit (nothing if A's room wait gave up)
			sc.high_water = std::max<u64>(sc.high_water, ring.used());
			t1 = utils::get_tsc();
			if (!thr) // vanillad1: X548.3 T2: modes 3-4: B's loop takes it
			{
				drain();
			}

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
		if (!thr) // vanillad1: X548.3 T2: modes 3-4: B's applying is booked by B (b_take_some)
		{
			const u64 not_apply = (sc.tsc_exec - exec0) + (m2 ? sc.tsc_compare - cmp0 : 0);
			sc.tsc_apply += (t2 - t1) - std::min<u64>(not_apply, t2 - t1);
		}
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
		// vanillad1: X548.3 T2: modes 3-4 (on A): A's parts B handed over so far; the flip's work is B's (b_take_some)
		run_a_tail();
		if (!thr)
		{
			run_flip_tail();
		}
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
	// vanillad1: X548.3 T2 (modes 3-4, on A): no folding (B takes every entry as it comes), A's counters, a full ring waits
	// for B, and nothing is taken here
	inline void post_record(event kind, const vd1_ticket::extra_t& x, bool pending)
	{
		const bool thr = vd1_halves::threaded();
		auto& sc = vd1_stream::ctr_build(thr);
		auto& ring = vd1_stream::g_ring;
		const u64 t0 = utils::get_tsc();

		// t2cut_review.md finding 1: a held (folded) record takes no carry. GET stays in g_carry, so A's idle marker and stop_get
		// (get_due()) still see it, and it rides the next post or stop, which drains this record first (the same order)
		const bool fold = !thr && x.payload && b_folds(kind, x.payload, x.payload_words * 4);
		const vd1_ev::carry_t carry = fold ? vd1_ev::carry_t{} : vd1_ev::take_carry(false, pending);
		const bool with_carry = carry.flags != 0;
		const u32 pw = x.payload_words + x.tail_words;
		const u32 total = vd1_ev::rec_hdr_words + (with_carry ? vd1_ticket::carry_words : 0u) + (x.payload ? pw : 0u);

		u32* out = ring.begin_write(total);
		if (!out && thr) [[unlikely]]
		{
			out = a_wait_room(total); // vanillad1: X548.3 T2: A waits for B
		}
		else if (!out) [[unlikely]]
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
		if (thr) a_commit(); else ring.commit(); // vanillad1: X548.3 T2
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

		if (thr) // vanillad1: X548.3 T2: B's loop takes it; A's parts of a frame end B handed over so far
		{
			run_a_tail();
			return;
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
		ensure(vd1_halves::posting() && payload && bytes % 4 == 0 && (tail || !tail_words)); // vanillad1: X548.3 T2: modes 2-4
		vd1_ticket::extra_t x{};
		x.payload = payload;
		x.payload_words = bytes / 4;
		x.tail = tail;
		x.tail_words = tail_words;

		// vanillad1: X548.3 T2 (modes 3-4): A is the only producer. Mode 4: A's moment of the late read (the stock moment of the
		// back half) before the post. Nothing is taken here (B's loop takes it); A's stops are A's own fences (vd1_athread.h).
		if (vd1_halves::threaded()) [[unlikely]]
		{
			if (vd1_halves::tl_role == vd1_halves::role_b) [[unlikely]]
			{
				// A contract break: B's executor posted (B never writes the ring in modes 3-4). Not run: logged.
				static u32 s_logged = 0;
				if (s_logged++ < 8)
				{
					rsx_log.error("vanillad1: X548.3 T2: B posted an event of kind %s in mode %u: not run",
						vd1_ticket::event_names[std::min<u32>(static_cast<u32>(kind), static_cast<u32>(event::count) - 1)], vd1_halves::g_mode);
				}
				return;
			}

			if (vd1_halves::g_mode == vd1_halves::mode_lateread) [[unlikely]]
			{
				lr_note_a(kind, payload, bytes / 4);
			}

			// SP66 on: A's fence carries A's pending marks (a ticket, not a record), so B's check there compares equal files
			const bool pending = vd1_halves::g_pending.load(std::memory_order_relaxed);
			if (vd1_ev::wants_ticket(kind, pending) || (kind == event::fence && pending && vd1_ticket::check_mode()))
			{
				sync_slow(kind, vd1_ev::carries_clause(kind), &x);
			}
			else
			{
				post_record(kind, x, pending);
			}
			return; // A's stops are A's (vd1_at::fence after the acquire, the transfers, the inline words, ...)
		}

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
	// vanillad1: X548.3 T2: mode 2 only (named, not t1(): in modes 3-4 the RSX thread is B, which never posts; A posts its stops)
	inline void stop_get(char why)
	{
		if (vd1_halves::g_mode == vd1_ev::mode_t1 && vd1_ev::get_due()) [[unlikely]]
		{
			post(event::position, vd1_ev::position_t{ vd1_ev::position_stop, static_cast<u32>(why) });
		}
	}

	// vanillad1: X548.3 T1: an event of B's own (no payload; exec_b runs it): abort_draw from recover_fifo (mode 2 only)
	inline void post_b(event kind)
	{
		ensure(vd1_halves::posting()); // vanillad1: X548.3 T2: modes 2-4 (on A in 3-4: recover_fifo)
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
	// vanillad1: X548.3 T2: modes 3-4: only with SP66 (the net there names reads of B's file off B's thread; nothing is missed
	// or repaired: B's file is current at B's place by construction), so the timed mode reads with the net off
	inline void set_net(bool sp66)
	{
		const bool on = (vd1_halves::g_mode != 0 && !vd1_halves::threaded()) || sp66;
		if (on != vd1_halves::g_net) [[unlikely]]
		{
			// vanillad1: X548.3 T2 review finding 8: modes 3-4: SP66 turned on live (on A, each run_FIFO) must not drop A's pending
			// flag: the marks listed are real (A's, waiting for the next ticket), not a stale net's. Mode 2 as before (the review
			// asked for posting(); threaded() keeps mode 2's switch-in clear exactly as it was)
			if (on && !vd1_halves::threaded())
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
		auto& sc = vd1_stream::ctr_build(vd1_halves::threaded()); // vanillad1: X548.3 T2 review finding 9: on A in modes 3-4: A's counters
		sc.replays++;
		sc.tsc_replay += utils::get_tsc() - t0;
	}

	inline void log_10s(u64 now_us)
	{
		// vanillad1: X548.3 T2 (modes 3-4, two threads): A's counters (g_ctr_a, never reset: A writes them on its thread) since
		// the last line are added to B's; maxima (the ring's high water, the largest ticket) are A's since the switch
		using vd1_stream::counters_t;
		counters_t merged = vd1_stream::g_ctr;
		const bool with_a = g_thr.a_started;
		if (with_a)
		{
			constexpr usz n = sizeof(counters_t) / sizeof(u64);
			u64 now[n], last[n], sum[n];
			std::memcpy(now, &vd1_stream::g_ctr_a, sizeof(now)); // A may be writing it: at worst one field a step behind
			std::memcpy(last, &g_ctr_a_last, sizeof(last));
			std::memcpy(sum, &merged, sizeof(sum));
			for (usz i = 0; i < n; ++i)
			{
				sum[i] += now[i] - last[i];
			}
			std::memcpy(&g_ctr_a_last, now, sizeof(now));
			std::memcpy(&merged, sum, sizeof(sum));
			merged.t_last_us = vd1_stream::g_ctr.t_last_us;
			merged.high_water = std::max(vd1_stream::g_ctr.high_water, g_ctr_a_last.high_water);
			merged.words_max = std::max(vd1_stream::g_ctr.words_max, g_ctr_a_last.words_max);
		}
		const counters_t& sc = merged;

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

		// vanillad1: X548.3 T1: mode 2's executor (s2t_brief.md "Builder B" 5); T2: modes 2-4
		if (vd1_halves::g_mode >= vd1_ev::mode_t1 || sc.payloads || sc.carries)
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

		// vanillad1: X548.3 T2 (modes 3-4): the two threads' waits and B's checks (s2t_brief.md "T2, the threads": SPLIT A / SPLIT B
		// as each thread's own time: A building above is A's thread, B applying and taking and the executor B's)
		if (with_a && (vd1_halves::threaded() || sc.b_idle))
		{
			rsx_log.notice("vanillad1: STREAM 10s: SP80 mode %u; the threads (A's stops: A's own line): A waited for room %llu times (%.2f ms a "
				"second), handed B %llu faults (%.2f ms a second); B idle %llu times (%.2f ms a second waiting for A), local tasks %llu (%.2f ms a "
				"second), A's faults served %llu, oversize tickets from the heap %llu; at A's fences: the check (SP66) %llu compares, %llu words "
				"different, B's draw flag checked %llu, differs from A's %llu",
				vd1_halves::g_mode, sc.stop_full, ms(sc.tsc_full_wait), sc.a_faults, ms(sc.tsc_a_fault), sc.b_idle, ms(sc.tsc_b_idle), sc.b_locals,
				ms(sc.tsc_b_local), sc.b_faults, sc.b_indirect, sc.b_bar_compares, sc.b_bar_diffs, sc.flag_checks, sc.flag_diffs);

			// vanillad1: X548.3 T2 (e) (s2t_brief.md "After the first timed read" 4; re/notes/X548.3/icut_builder.md): B waiting for A
			// (the idle loop + the local tasks B ran with the ring empty) a second and a frame, by what A was doing then (A's
			// cause, vd1_athread.h a_doing_t, sampled at each idle turn); the executor by part (one outermost event in 16, scaled);
			// the Q-pass's waits on B; the I-cut's check
			if (vd1_halves::threaded())
			{
				const u64 frames = sc.flips;
				const f64 wait_ms = ms(sc.tsc_b_idle + sc.tsc_b_local_idle);
				const f64 ex_scale = sc.ex_timed ? static_cast<f64>(sc.ex_outer) / static_cast<f64>(sc.ex_timed) : 0.;
				const f64 ex_all = ms(sc.tsc_ex_timed) * ex_scale, ex_carry = ms(sc.tsc_ex_carry) * ex_scale;
				const f64 ex_draw = ms(sc.tsc_ex_draw) * ex_scale, ex_other = ms(sc.tsc_ex_other) * ex_scale;
				static constexpr const char* s_doing[8] = { "reading the commands", "the empty list", "sdsm's self-jump", "another self-jump",
					"a semaphore", "argument words or the fetch", "a fence", "parked, a lock or a full ring" };
				std::string by;
				for (u32 i = 0; i < 8; i++)
				{
					fmt::append(by, "%s %s %.2f", i ? "," : "", s_doing[i], ms(sc.tsc_b_wait_by[i]));
				}
				std::string miss;
				for (u64 i = 0; i < std::min<u64>(sc.icut_miss, 3); i++)
				{
					fmt::append(miss, "%s0x%08llx: [0x%llx, 0x%llx)%s", i ? "; " : " (the first: ", sc.icut_miss_ea[i], sc.icut_miss_lo[i], sc.icut_miss_hi[i],
						sc.icut_miss_hi[i] ? "" : " the backend's rule says unknown now");
				}
				if (sc.icut_miss)
				{
					miss += ")";
				}

				rsx_log.notice("vanillad1: STREAM 10s: SP80 mode %u; B waiting for A: %.2f ms a second, %.3f ms a frame (%llu frames) = idle %.2f + local tasks "
					"with the ring empty %.2f; by what A was doing:%s; the executor %.2f ms a second (%llu of %llu events timed, scaled): the back halves: "
					"draws %.2f + other events %.2f, A's carries %.2f, around them %.2f, plus B waiting at passed acquires %.2f (the Q-pass: %llu passed, "
					"%llu with the value there at once, %llu waited, %llu timed out); the I-cut: %llu hooked words checked (their hooks' writes seen %llu), B's hooks "
					"outside A's ranges %llu (must be 0)%s",
					vd1_halves::g_mode, wait_ms, frames ? wait_ms * secs / static_cast<f64>(frames) : 0., frames, ms(sc.tsc_b_idle), ms(sc.tsc_b_local_idle),
					by, ms(sc.tsc_exec), sc.ex_timed, sc.ex_outer, ex_draw, ex_other, ex_carry, std::max(0., ex_all - ex_carry - ex_draw - ex_other),
					ms(sc.tsc_b_acq), sc.b_acq_known, sc.b_acq_at_once, sc.b_acq_waited, sc.b_acq_timeout, sc.icut_checked, sc.icut_writes, sc.icut_miss, miss);
			}

			// vanillad1: X548.3 T2 late-read: the line by kind, from the check's own counters (vd1_lateread.h; RSXThread.cpp lr_log:
			// nothing once mode 4 is left and both sides are quiet)
			lr_log(secs);
		}

		vd1_stream::g_ctr = {};
		vd1_stream::g_ctr.t_last_us = now_us;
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

		if (want && g_mode) // vanillad1: X548.3 T1: 1 <-> 2 goes through 0; T2: so does every way into or out of 3-4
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
			vd1_ticket::set_on((vd1_ticket::g_on & ~28u) | (want << 2)); // vanillad1: X548.3 T2: the mode's bits 2-4

			if (want >= vd1_ev::mode_t1) // vanillad1: X548.3 T1: A's state starts; mode 2's handlers in the table (T2: modes 2-4)
			{
				g_b = {}; // the switch is never inside a draw
				vd1_ev::enter_t1(published_get);
				vd1_ev::bind_t1(true);
			}

			set_net(vd1::live(vd1::lf::SP66) != 0); // vanillad1: X548.3 s2b: on (modes 1 and 2); T2: modes 3-4 with SP66 only
			vd1_stream::g_ctr.t_last_us = get_system_time();

			if (want >= mode_thr) // vanillad1: X548.3 T2: last: A may run from here (thr_enter starts it the first time)
			{
				thr_enter(g_b_ctx.rsxthr, want);
			}
		}
		else
		{
			// The global is always complete (A writes it; A replays the draws' barriers into it): B's copy is let go
			drain(); // vanillad1: X548.3 T1: mode 2: B runs what is left (T2: modes 3-4: B, A parked, the ring already run by b_run)

			// vanillad1: X548.3 T1: A's leftover carry, A's frame-end part, the stock table back (T2: modes 2-4; in 3-4 A is parked
			// at its stop, so its carry, its frame-end parts in the box and the table are this thread's to touch)
			if (from >= vd1_ev::mode_t1)
			{
				if (vd1_ev::carry_due())
				{
					const vd1_ev::carry_t c = vd1_ev::g_carry;
					vd1_ev::g_carry = {};
					exec_scope_t scope;
					vd1_ev::apply_carry(&g_b_ctx, c);
				}
				if (from >= mode_thr)
				{
					vd1_at::run_a_jobs(); // vanillad1: X548.3 T2: A's frame-end parts still waiting (A is parked: this thread may)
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
			vd1_ticket::set_on(vd1_ticket::g_on & ~28u);
			set_net(vd1::live(vd1::lf::SP66) != 0); // vanillad1: X548.3 s2b: off unless SP66 is on
		}

		static constexpr const char* names[] = { "inline (B reads the global)", "copy on one thread (tickets through the stream into B's own file)",
			"the executor on one thread (handlers post events, B runs their back halves from the tickets)",
			"two threads (A reads the FIFO and posts on its own thread, B runs the stream on the RSX thread)",
			"two threads with the late-read check" };
		rsx_log.notice("vanillad1: X548.3 S2: the split's mode %u -> %u (SP80): %s", from, want, names[std::min<u32>(want, 4)]);
	}

	// The flip's work in modes 1 and 2 (the check at the flip, the 10-s lines); vanillad1: X548.3 T1: out of on_flip so a flip
	// inside the executor can run it after (run_flip_tail). B's file is complete here: the flip's ticket was taken, and a flip
	// is never inside a draw.
	inline void flip_work()
	{
		auto& c = vd1_ticket::g_ctr;
		c.ev_flip++;
		vd1_stream::g_ctr.flips++; // vanillad1: X548.3 T2 (e): the STREAM line's "per frame" (counted before the line may print)
		if (vd1_ticket::check_mode() == 1 && !vd1_halves::threaded()) // vanillad1: X548.3 T2: modes 3-4 check at A's fences (b_check_at_fence)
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

		if (vd1_halves::threaded()) // vanillad1: X548.3 T2: switched into 3-4 just now: the caller runs B's loop (vd1_b_run)
		{
			return;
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
		u32 want = sp == 0 ? 0u : (sp >= vd1_ev::mode_t1 && sp <= vd1_halves::mode_lateread) ? sp : 1u; // vanillad1: X548.3 T2: 3, 4
		if (want >= vd1_halves::mode_thr) [[unlikely]]
		{
			want = threaded_gate(sp, want); // vanillad1: X548.3 T2 review: not under accurate reservation access
		}
		else if (g_refused_sp) [[unlikely]]
		{
			g_refused_sp = 0;
		}
		if ((want != vd1_halves::g_mode || g_switch_want != no_switch)) [[unlikely]]
		{
			// vanillad1: X548.3 T2: into or out of modes 2-4 the switch is asked for here and made at a loop point (modes 0-2:
			// loop_point on the FIFO loop; modes 3-4: B's loop once A parked, vd1_b_run)
			if (want >= vd1_ev::mode_t1 || vd1_halves::g_mode >= vd1_ev::mode_t1)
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
