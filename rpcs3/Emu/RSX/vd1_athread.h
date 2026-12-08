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
	void start(thread* rsx);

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
}
