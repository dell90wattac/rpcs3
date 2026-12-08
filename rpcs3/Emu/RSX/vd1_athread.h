#pragma once

// vanillad1: X548.3 T2 (re/notes/X548.3/s2t_brief.md "T2, the threads", builder A; re/notes/X548.3/t2ta_builder.md): the split's
// mode 3 (SP80=3; 4 = 3 with the late-read check): two threads.
//   B = the rsx::thread object (the cpu thread: is_current_thread, the flush service, Vulkan, vblank and flips, the pause
//       participant): its on_task loop takes the stream and runs the executor (builder B, RSXThread.cpp / vd1_split.h).
//   A = this file's thread ("RSX A", a named_thread, not a cpu_thread): the FIFO reader and the handlers (rsx::thread::run_FIFO
//       called from A's loop), posting into the stream (single producer A, single consumer B).
// The order rule holds as in mode 2 (every guest-visible act is an event B runs in stream order); what mode 3 adds on A:
//   - A's stops (s2_plan.md constraint 5): fence() = A posts a fence record and waits until B has run it, i.e. every event
//     before it (the semaphore acquire before A reads the word; a transfer or inline words B writes and A could read: NV0039,
//     NV3089, NV308A, each one, the conservative form; the 2-s self-jump break; the FIFO reset; the first push-buffer append
//     of a clause). A full stream: B's producer side waits with a_wait_step(wait_ring).
//   - A's waits ack a pause (a_wait_step): A parks (no post after it) and B acks the pause for both, once A is parked and
//     the stream is drained (constraint 1 level 2: "A acks only after B drained to A's stop").
//   - A's own position for GET everywhere (q2 trap 6: RSXFIFO.cpp's set_get, the jump / return code start, on_task's
//     rollback address); B publishes GET from the carries, in stream order.
// What B does with it (the interface; t2ta_builder.md "From B"): start() at the switch into mode 3 and ask_park() /
// a_parked() at the switch out, the pause ack on a_quiet(), the drain while waiting for A, shutdown() at on_exit, A's
// on_frame_end part through post_a_job().
//
// Light on purpose (Core/RSXIOMap.hpp includes it): no RSXThread.h here.

#include "util/types.hpp"

#include <atomic>

namespace rsx
{
	class thread;
}

namespace rsx::vd1_at
{
	// A's own thread (set on A only). A TLS read: hot callers test the mode first (vd1_ev::t2()).
	inline thread_local bool tl_is_a = false;
	inline bool is_a() { return tl_is_a; }

	// ---- A's run state (B commands, A reports) ----
	inline constexpr u32 cmd_park = 0, cmd_run = 1, cmd_exit = 2;
	inline constexpr u32 st_none = 0;    // no A thread
	inline constexpr u32 st_parked = 1;  // A waits for cmd_run between two commands, outside a draw (the switch's quiet point)
	inline constexpr u32 st_running = 2; // A runs the FIFO
	inline constexpr u32 st_exited = 3;  // A's loop has ended (the emulator stops)

	// vanillad1: X548.3 T2 review finding 1: the command and the state in ONE atomic word, so B always reads a consistent pair.
	// B writes only the command half, A only the state half, each by CAS (every change of the word is one RMW, totally ordered):
	// A takes the run by CAS parked|run -> running|run and parks by CAS running|park -> parked|park, so once B's ask_park has
	// made the word ?|park and B then reads parked, A can no longer start running (its CAS needs cmd_run). B trusts a_parked()
	// only from this word.
	inline constexpr u32 ctl(u32 cmd, u32 st) { return cmd | (st << 8); }
	inline constexpr u32 cmd_of(u32 w) { return w & 0xff; }
	inline constexpr u32 state_of(u32 w) { return w >> 8; }
	inline std::atomic<u32> g_ctl{ ctl(cmd_park, st_none) };
	inline u32 a_cmd() { return cmd_of(g_ctl.load(std::memory_order_acquire)); }
	inline u32 a_state() { return state_of(g_ctl.load(std::memory_order_acquire)); }

	inline std::atomic<bool> g_paused{ false }; // A is parked for a pause (external_interrupt_lock) or the emulator's pause; A writes it
	                                            // (and shutdown / a fresh start, with no A thread running)

	// B, at the switch into mode 3 (on_task's loop point, outside a draw, after the mode is set, vd1_ev::enter_t1 and
	// bind_t1(true)): A starts (the thread is made the first time) and runs the FIFO from A's own position
	// vanillad1: X548.3 T2 review L3: fresh = a new run (thr_enter: B drained and switched); false = a withdrawn park (B may still
	// be running what A posted before it parked): A resets its pending list only at the take that follows a fresh start
	void start(thread* rsx, bool fresh = false);

	// B, at the switch out of mode 3 (or before a savestate, a capture, the debugger): A parks at its next quiet point (between
	// two commands, outside a draw; a GET stop record first). B keeps draining (and serving flush requests) until a_parked(),
	// drains once more, then switches. A may be inside a fence: it needs B to drain, so B never waits without draining.
	void ask_park();
	inline bool a_parked() { return a_state() != st_running; }

	// B, when the RSX thread stops (vd1_b_shutdown): A's waits give up, A's loop ends (st_exited); shutdown() then joins it
	void ask_exit();

	// B's pause ack (thread::wait_pause in mode 3): load a_quiet() FIRST (acquire), then drain the stream to empty, then set
	// external_interrupt_ack; re-check a_quiet() before every ack (the do/while in wait_pause). A posts nothing once quiet.
	// vanillad1: X548.3 T2 review R4: seq_cst loads (a store-then-load on each side, Dekker: the pauser's lock++ then B's read
	// of this, against A's state CAS / g_paused store then A's read of the lock); free on x86, needed for a weaker-ordered build
	inline bool a_quiet()
	{
		return g_paused.load(std::memory_order_seq_cst) || state_of(g_ctl.load(std::memory_order_seq_cst)) != st_running;
	}

	// B, in on_exit (and before reading A's FIFO state for a savestate): A ends, joined
	void shutdown();

	// ---- A's waits ----
	enum wait_why : u32
	{
		wait_fence,   // fence(): B runs every event before A's fence record
		wait_ring,    // the stream is full (B's producer side, vd1_split.h): nothing may be posted from this wait
		wait_resv,    // the FIFO fetch's reservation lock (Core/RSXIOMap.hpp): an iomap may hold it while it pauses us
		wait_fetch,   // the FIFO fetch's 50-us retry (RSXFIFO.cpp fetch_u32)
		wait_arg,     // a packet's argument not yet put (RSXFIFO.cpp inc_get)
		wait_sema,    // the semaphore acquire's spin (nv406e.cpp)
		wait_loop,    // A's loop top, a pause due (RSXFIFO.cpp run_FIFO's mode-3 block)
		wait_count
	};

	// One step of a wait on A: a pause (or the emulator's pause) parks A here (a GET stop record first, except wait_ring);
	// else a yield. false = A must give up the wait (the emulator stops, or A is asked to exit).
	bool a_wait_step(wait_why why);

	// vanillad1: X548.3 T2 review I1 (t2_review.md "Review of the I-cut and Q-pass"): A's fault wait (vd1_split.h a_fault: A
	// stopped at its fault, posting nothing, until B serves it between entries) counts as quiet for a pause, so B can ack one
	// from inside an event (a passed acquire's wait). begin: g_paused set before the spin; end: after B served the fault, A
	// leaves quiet only with no pause due (a pause B may have acked meanwhile: A parks in a_pause first, posting nothing)
	void a_fault_quiet_begin();
	void a_fault_quiet_end();

	// A's stop: a fence record (with the label batch's flush when label and A may have one open), then A waits until B has
	// run it. false = given up (the emulator stops). why: a letter for the counters ('Q' acquire, 'T' NV3089, 'I' NV308A,
	// 'N' NV0039, 'U' push buffer, 'J' the self-jump break, 'Z' the FIFO reset, 'V' recovery (B's recover_fifo), 'K' a fault,
	// 'F' the frame end: frame_end_stop below)
	bool fence(char why, bool label);

	// The fence's B half (RSXFIFO.cpp vd1_ev::exec_fence): B ran every event before the fence numbered seq
	inline std::atomic<u64> g_fence_done{ 0 };

	// ---- A's part of on_frame_end (the flattener's evaluation), handed over by B (mode 3: on_frame_end runs on B) ----
	// B posts it; A runs it at its loop's top (RSXFIFO.cpp, before the next FIFO read), oldest first. No B wait: a short
	// spinlock guards the list and nobody waits while holding it.
	void post_a_job(void (*fn)(void*, u32, bool), void* thr, u32 draws, bool forced);
	void run_a_jobs();
	inline std::atomic<u32> g_jobs_waiting{ 0 }; // A's cheap test

	// vanillad1: X548.3 T2 review, Added (t2_hotspots.md, the lead's choice 2): A's frame-end part at the flip's / queue event's
	// place in the stream, as stock and mode 2 run it (the loop-top run above stays as a backstop). A, right after posting an
	// event whose back half runs on_frame_end (rsx_methods.cpp vd1_t1: the driver queue, HLE flip_command; not the flip head,
	// whose back half is the whole flip and hands A a part only when forced: the loop-top run takes that one):
	// a fence ('F': B has run the event, so its job is queued), then run_a_jobs(), then A reads on. Nothing with FIFO
	// reordering disabled (on_frame_end hands nothing over then) or off A.
	// vanillad1: X548.3 T2 review R1 (the lead): the fence only while the flattener is live. Settled (off, its hint final:
	// flattening_helper::vd1_settled, and SP40 not in a DMERGE mode 1 / 3 / 4 that forces it on) the evaluation changes nothing
	// that matters wherever it runs (at most unoptimizable -> load_low, with the flattener off), so A posts and reads on, and
	// the loop-top run takes the job. Tested at every frame end on A (the flattener is A's), so a flattener that comes alive
	// again (a loading frame's load_low, SP40 set live) gets the fence at its next frame end.
	// vanillad1: X548.3 T2 review R6: and only when no earlier skipped frame end's job is still outstanding (A more than a frame
	// ahead of B): then 'F' is taken ("behind"), so the settled test never reads a state an unrun evaluation would change.
	void frame_end_stop();

	// ---- A's own stops, counted (the A line, RSXFIFO.cpp vd1_a_posting_log in mode 3) ----
	struct stops_t
	{
		u64 fences[32]{};      // by why (the letter's low 5 bits)
		u64 tsc_fence[32]{};   // the waits' time
		u64 waits[wait_count]{};
		u64 pauses = 0;        // A parked for a pause
		u64 push_appends = 0;  // push-buffer appends (immediate mode, the draw processor is B's too: counted for the read)
		u64 again = 0;         // a handler given up at a stop (the acquire): the word re-decoded, as stock's cpu_flag::again
		u64 frame_taken = 0;   // vanillad1: X548.3 T2 review R1: frame_end_stop's fence 'F' taken (the flattener live)
		u64 frame_skipped = 0; // ... and skipped (the flattener settled: its evaluation is a no-op wherever it runs)
		u64 frame_behind = 0;  // vanillad1: X548.3 T2 review R6: taken because an earlier skipped frame end's job had not run yet
	};
	inline stops_t g_stops{}; // A only

	// vanillad1: X548.3 T2 review finding 12 (modes 3-4): a pause's wait from the request to B's ack (rsx::thread::pause, on the
	// pausing thread: iomap / iounmap / vm unmap under the vm writer lock, the FIFO set, ...), the whole drain of A's backlog
	// included. Written by any pausing thread (atomics), read and reset by A's stops line (RSXFIFO.cpp).
	struct pause_wait_t
	{
		std::atomic<u64> n{ 0 };
		std::atomic<u64> tsc{ 0 };
		std::atomic<u64> tsc_max{ 0 };
	};
	inline pause_wait_t g_pause_wait;

	inline void note_pause_wait(u64 d)
	{
		g_pause_wait.n.fetch_add(1, std::memory_order_relaxed);
		g_pause_wait.tsc.fetch_add(d, std::memory_order_relaxed);
		u64 m = g_pause_wait.tsc_max.load(std::memory_order_relaxed);
		while (d > m && !g_pause_wait.tsc_max.compare_exchange_weak(m, d, std::memory_order_relaxed))
		{
		}
	}

	// A's cpu_flag::again (mode 3: A is not the cpu thread): set by a handler that gave up at a stop; run_FIFO takes it
	inline bool g_again = false;
	inline bool take_again() { const bool a = g_again; g_again = false; return a; }

	// ---- vanillad1: X548.3 T2 lazy (s2t_brief.md "T2's next pieces" (b); re/notes/X548.3/t2lazy_builder.md): A's fences
	// made lazy (q2's form). A waits after a B write only when A is about to read guest memory that write can change. ----
	// The pending list (A only): each event whose back half writes guest memory at a range A knows is an entry, made when A
	// posts it and retired once B has run it (vd1_s2::g_thr.retired reaches the ring head after the post). A label stays
	// pending until the label-flush marker after it has run too (B's batch). Before every read of guest memory (the FIFO's
	// words, the look-ahead, the watched self-jump, the RET look, the acquire's word) A tests the read range against the live
	// entries and fences only on overlap. A post whose range overlaps the FIFO packet A is still reading (fast mode reads its
	// words from memory later) fences at once. NV308A's hooked words fence at once when the backend cannot name their writes (sdsm's label; X548.3 T2 (e)
	// the I-cut below makes the others lazy: entries 'G').
	// vanillad1: X548.3 T2: lazy by default in modes 3-4 (the gate passed, the lead 2026-12-08); VD1_LAZY=0: every fence as before (T,
	// I, N after each post, Q at each acquire), no entries. The early-read net (VD1_LAZYNET=0 off; on by default with lazy): A's
	// every word read in a packet, and every decision once taken, checked against the live entries; a read inside one without a
	// fence is counted (0 by construction; the real check is vd1_earlyread.h's, SP80=4).
	// The test's fast path: g_lz_live, one bit per 16-MB region of the address space that a live entry touches (none with
	// lazy off: every test is then two loads).
	inline u64 g_lz_live[4]{}; // A only
	inline bool g_lz_on = false;  // A only: lazy in this run of A (set at A's run take, modes 3-4)
	inline bool g_lz_net = false; // A only: the early-read net in this run

	inline bool lz_hit(u32 lo, u32 len)
	{
		const u32 r0 = lo >> 24;
		const u64 last = u64{lo} + (len ? len : 1) - 1;
		const u32 r1 = last >= (u64{1} << 32) ? 255u : static_cast<u32>(last >> 24);
		for (u32 r = r0; r <= r1; r++)
		{
			if ((g_lz_live[r >> 6] >> (r & 63)) & 1)
			{
				return true;
			}
		}
		return false;
	}

	// The decision before A reads [lo, lo + len): a fence when a live entry overlaps (false = given up: the emulator stops).
	// site: 'F' the FIFO's words, 'P' the look-ahead, 'W' the watched self-jump, 'X' the RET look, 'Q' the acquire
	bool lz_read_slow(u32 lo, u32 len, char site);
	inline bool lz_check(u32 lo, u32 len, char site)
	{
		return !lz_hit(lo, len) || lz_read_slow(lo, len, site);
	}

	// The net at a word A reads with no decision of its own (inside a packet the decision covered)
	void lz_net_slow(u32 lo, u32 len, char site);
	inline void lz_net(u32 lo, u32 len, char site)
	{
		if (g_lz_net && lz_hit(lo, len)) [[unlikely]]
		{
			lz_net_slow(lo, len, site);
		}
	}

	// Fast mode: the packet whose argument words A reads next, [lo, lo + len) (read() / FCHAIN, once the decision is taken);
	// a post overlapping it fences at once. Accurate mode reads A's cache (a snapshot the decision covered): none.
	void lz_packet(u32 lo, u32 len);

	// A, right after posting an event whose back half writes [lo, hi) (hi up to 2^32; lo >= hi: the whole address space).
	// cause: 'T' NV3089, 'N' NV0039 (made the hull with the previous NV0039's range: the G-buffer copy B may hold until the
	// next one), 'I' NV308A (its words), 'G' its hooks' writes (the I-cut), 'R' a report or notify, 'C' the RSX context
	// area (flips, the queue, a user command, the reference). Lazy off: nothing (the handlers keep their old fence). false = given up
	bool lz_add(char cause, u64 lo, u64 hi);
	// A label (4 bytes at addr), open until A posts the next label-flush marker (lz_flush_posted)
	// vanillad1: X548.3 T2 Q-pass: with known, value = what B's label writes there (the acquire's pass compares it)
	bool lz_add_label(u32 addr, u32 value = 0, bool known = false);
	// A posted a label-flush marker (a position or fence with position_label): the open labels retire with it
	void lz_flush_posted();
	// The acquire's stop: lazy, a fence only when a live entry overlaps [addr, addr + 4); off, the old fence 'Q'
	bool lz_acquire(u32 addr);
	// A stop the handler takes at once whatever the mode (NV308A's hooked words): fence(cause), counted "at the site"
	bool lz_fence_now(char cause);
	// The RSX context area's range [dma_address, dma_address + 0x300000) for 'C' (vd1_athread.cpp: thread is incomplete here)
	bool lz_add_context();
	// vanillad1: X548.3 T2 review L2: A, right after posting a flip (GCM_FLIP_HEAD's flip_in_list, HLE flip_command): the flip's
	// back half releases a held NV0039 copy (VKPresent.cpp vd1_release_held: "a held copy never outlives its frame") into the
	// previous NV0039's destination: that range as an entry 'H' retired with the flip (it also stays in the next NV0039's hull)
	bool lz_add_held();
	// A only, read only: the cause of a live entry overlapping [lo, lo + len), 0 if none (for the late-read check, mode 4: an
	// A hash taken inside a pending B write is expected to differ from B's; nothing here fences)
	char lz_pending(u32 lo, u32 len);

	// ---- vanillad1: X548.3 T2 (e) the I-cut and the Q-pass (s2t_brief.md "After the first timed read"; re/notes/X548.3/
	// icut_builder.md). Both on by default with lazy (VD1_ICUT=0 / VD1_QPASS=0: the fence as before), read at lz_reset. ----
	inline bool g_icut_on = false;  // A only: NV308A's hooked words whose writes the backend can name go lazy
	inline bool g_qpass_on = false; // A only: an acquire on a value A's own pending label writes passes, B waits at its event

	// The I-cut: A, before posting a hooked NV308A word (one 32-bit word: the lighting word, or any word with sdsm's GPU path
	// on): what its hooks write (rsx::thread::vd1_hook_writes: the backend's rule next to the hooks) and the held NV0039
	// copy's range (A's previous NV0039). false = keep the fence (sdsm's label, an unknown backend, the cut off).
	struct icut_t
	{
		u64 lo = 0, hi = 0;           // a hook's own range (lo >= hi: none)
		u64 held_lo = 0, held_hi = 0; // the held copy's (lo >= hi: none: A knows of no NV0039 since its run began)
		bool held = false;            // the hooks release the held copy
	};
	bool icut_plan(thread* rsx, u32 ea, u32 word, icut_t& out);
	// ... right after the post: the planned ranges as entries of their own cause 'G' (the word's own copy stays 'I')
	bool icut_post(const icut_t& plan);

	// The Q-pass: A, at an acquire, before posting it: true = the newest live write A posted over [addr, addr + 4) is a label
	// of exactly that word with the value arg (a label's value: lz_add_label's), so the word holds arg once B has run it: A
	// passes without a stop or a read; B waits for the value at the acquire's event (vd1_events.h acquire_known). Counted.
	bool lz_acquire_known(u32 addr, u32 arg);

	// A's own counters for the I-cut and the Q-pass (A only; the line: icut_log, from RSXFIFO.cpp's A line every 10 s)
	struct icut_ctr_t
	{
		u64 hooked = 0;      // hooked words posted with lazy on
		u64 cut = 0;         // ... posted without their fence (the ranges registered)
		u64 cut_light = 0;   // ... of them the lighting word
		u64 cut_ctr = 0;     // ... with a counter range registered (the lighting swap's tile counter)
		u64 cut_held = 0;    // ... with a held-copy range registered
		u64 kept = 0;        // ... fenced at once (vd1_hook_writes said unknown: sdsm's label; or the cut off)
		u64 q_tested = 0;    // acquires with a live write over the word (VD1_QPASS on)
		u64 q_pass = 0;      // ... passed: the newest is a label of the value waited for
		u64 q_other = 0;     // ... a label of another value (the guest must write it: the stop as before)
		u64 q_not_label = 0; // ... another kind of write (a context-area flip, a report, a transfer): the stop as before
	};
	inline icut_ctr_t g_icut{}; // A only
	void icut_log(f64 secs);    // A's line ("A's I-cut and Q-pass"), then the counters reset

	// ---- vanillad1: X548.3 T2 (e) "B waiting for A" by A's cause (the STREAM line): what A is doing, written by A (relaxed,
	// only when it changes) at its loop top, its waits and its empty list / self-jump; read by B while B waits for A ----
	enum a_doing_t : u8
	{
		ad_reading = 0,  // A reads and decodes commands (the default: A at its loop top)
		ad_empty,        // the empty list: A waits for the game's PUT (RSXFIFO.cpp's FIFO_EMPTY)
		ad_sdsm_jump,    // A spins on sdsm's self-jump (the SPUs' job, or B's retire, zeroes the block)
		ad_jump,         // A spins on another jump-to-self (the game links the next segment)
		ad_sema,         // A spins on an acquire's semaphore (the game's or the card's value)
		ad_arg,          // A waits for a packet's argument words or the fetch (the game's PUT)
		ad_fence,        // A at a fence (B runs everything before it)
		ad_other,        // A parked (a pause, a switch), the reservation lock, a full ring
		ad_count
	};
	// On a cache line of its own (B reads it at every idle turn; nothing A writes often may share the line)
	struct alignas(64) a_doing_box_t
	{
		std::atomic<u8> v{ ad_reading };
		u8 load(std::memory_order o) const { return v.load(o); }
	};
	inline a_doing_box_t g_a_doing{};
	inline void a_doing(a_doing_t d)
	{
		if (g_a_doing.v.load(std::memory_order_relaxed) != d)
		{
			g_a_doing.v.store(d, std::memory_order_relaxed);
		}
	}

	struct lazy_t
	{
		u64 sites[32]{};       // by cause letter (& 31): entries made (T N I R C L), acquires tested (Q)
		u64 at_site[32]{};     // fenced at the post: a hooked NV308A word, a post over the open packet; Q: the acquire fenced
		u64 later[32]{};       // fenced at a later read, by the overlapping entry's cause (A: a batch from the mode before)
		u64 q_by[32]{};        // the acquire's fences by the overlapping entry's cause
		u64 by_site[32]{};     // later fences by the read's site (F P W X Q)
		u64 slow = 0;          // decisions that scanned the list (a live entry in the read's 16-MB region)
		u64 overflow = 0;      // fences because the list was full ('O')
		u64 high_water = 0;    // live entries, most at once
		u64 net_checks = 0;    // net scans
		u64 net_early = 0;     // reads inside a live entry without a fence: must be 0
		u32 early_addr[3]{};   // the first three of them (this window)
		u32 early_len[3]{};
		char early_site[3]{};
		char early_cause[3]{};
	};
	inline lazy_t g_lazy{}; // A only

	// A, at the run's take after a fresh start (vd1_athread.cpp a_main; review L3): the list emptied, VD1_LAZY / VD1_LAZYNET read
	void lz_reset(thread* rsx);
}
