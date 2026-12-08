#include "stdafx.h"
#include "vd1_athread.h"

// vanillad1: X548.3 T2 (re/notes/X548.3/s2t_brief.md "T2, the threads", builder A; t2ta_builder.md): mode 3's A thread. The
// contract is in vd1_athread.h; A's loop-top work that needs the thread's private state (the pause, the FIFO reset, the
// rollback address, on_task's cycle count) is at the top of rsx::thread::run_FIFO (RSXFIFO.cpp), which A calls.

#include "Emu/RSX/RSXThread.h"
#include "Emu/RSX/vd1_split.h"
#include "Emu/system_config.h"
#include "Utilities/Thread.h"
#include "util/asm.hpp"
#include "util/tsc.hpp"

#include <algorithm>
#include <cstdlib>
#include <functional>
#include <memory>
#include <thread>
#include <vector>

extern thread_local std::string(*g_tls_log_prefix)();

namespace rsx
{
	// run_FIFO is protected in rsx::thread (RSXThread.h is builder B's): reached through a member pointer named in a derived
	// class (never built), as RSXFIFO.cpp's vd1_label_access
	struct vd1_a_access : thread
	{
		static void run(thread* t)
		{
			(t->*(&vd1_a_access::run_FIFO))();
		}

		// vanillad1: X548.3 T2 review R1: m_flattener is protected (A's object: A reads it on A)
		static bool flattener_settled(const thread* t)
		{
			return (t->*(&vd1_a_access::m_flattener)).vd1_settled();
		}
	};
}

namespace rsx::vd1_at
{
	using vd1_ticket::event;

	static std::unique_ptr<named_thread<std::function<void()>>> s_thread;
	static thread* s_rsx = nullptr;
	static u64 s_fence_seq = 0; // A only
	// vanillad1: X548.3 T2 review L3: the run's generation: B steps it in start() for a fresh run (before the word's release), A
	// reads it after the CAS that takes the run (acquire) and resets its pending list only when it moved
	static u64 s_run_gen = 0;
	// vanillad1: X548.3 T2 review E5: the held NV0039 copy's range as B had it at the fresh start (B writes it in start(), on B's
	// own thread, before the word's release; A reads it in lz_reset after its take), so A never reads B's struct, which B's
	// local work (an async flip's release) may change while A runs
	static u64 s_held_lo = 0, s_held_hi = 0;

	// vanillad1: X548.3 T2 review R6: a frame end whose 'F' A skipped (settled) and whose job has not run yet: A set it at the
	// skip, run_a_jobs clears it once it has run a non-forced job (the frame end's own; forced ones come from GCM_FLIP_HEAD's
	// forced path). On A, or on B at the switch out / shutdown with A parked or joined.
	static bool s_frame_owed = false;

	// A stops or idles: GET A recorded (and the label batch, with_label) to B now, as RSXFIFO.cpp's idle marker
	static void a_stop_marker(char why, bool with_label)
	{
		const bool label = with_label && vd1_ev::g_a.label_maybe;
		if (label || vd1_ev::get_due())
		{
			vd1_s2::post(event::position, vd1_ev::position_t{ (label ? vd1_ev::position_label : 0u) | vd1_ev::position_stop, static_cast<u32>(why) });
			if (label)
			{
				vd1_ev::g_a.label_maybe = false;
				lz_flush_posted(); // vanillad1: X548.3 T2 lazy: a label-flush marker
			}
		}
	}

	static bool a_gives_up(thread* rsx)
	{
		return rsx->is_stopped() || cmd_of(g_ctl.load(std::memory_order_relaxed)) == cmd_exit || thread_ctrl::state() == thread_state::aborting;
	}

	// vanillad1: X548.3 T2 review finding 1: the word's two halves, each changed by CAS keeping the other (vd1_athread.h g_ctl).
	// B's command half; keep_exit: a park never undoes an exit
	static void set_cmd(u32 cmd, bool keep_exit)
	{
		u32 w = g_ctl.load(std::memory_order_relaxed);
		do
		{
			if (keep_exit && cmd_of(w) == cmd_exit)
			{
				return;
			}
		}
		while (!g_ctl.compare_exchange_weak(w, ctl(cmd, state_of(w))));
	}

	// A's state half
	static void set_state(u32 st)
	{
		u32 w = g_ctl.load(std::memory_order_relaxed);
		while (!g_ctl.compare_exchange_weak(w, ctl(cmd_of(w), st)))
		{
		}
	}

	static bool a_pause_due(thread* rsx)
	{
		return rsx->external_interrupt_lock || (rsx->state & (cpu_flag::dbg_global_pause + cpu_flag::dbg_pause));
	}

	// A parks for a pause (external_interrupt_lock: B acks it for both once A is here and the stream is drained) or for the
	// emulator's / the debugger's pause (B keeps serving flips and flush requests). can_post: GET recorded goes to B first (the
	// pausing thread may read ctrl->get; not from a full stream's wait, where nothing may be posted)
	static void a_pause(thread* rsx, bool can_post)
	{
		if (can_post)
		{
			a_stop_marker('P', false);
		}

		g_stops.pauses++;
		g_paused.store(true, std::memory_order_seq_cst);

		for (;;)
		{
			while (!a_gives_up(rsx))
			{
				if (rsx->external_interrupt_lock)
				{
					utils::pause(); // stock's wait_pause spins
					continue;
				}

				if (rsx->state & (cpu_flag::dbg_global_pause + cpu_flag::dbg_pause))
				{
					thread_ctrl::wait_for(1000);
					continue;
				}

				break;
			}

			// vanillad1: X548.3 T2 review R4 (with it, a gap found there): a new pause asked between A's last look at the lock and
			// this store may already be acked by B on the g_paused it still saw true (A descheduled right here, two pauses in a
			// row: iomap after iomap). So: the store, then the lock read again (seq_cst both, against B's seq_cst a_quiet); a
			// pause found stays parked, A having done nothing in between
			g_paused.store(false, std::memory_order_seq_cst);
			if (a_gives_up(rsx) || !a_pause_due(rsx))
			{
				break;
			}

			g_paused.store(true, std::memory_order_seq_cst);
		}
	}

	bool a_wait_step(wait_why why)
	{
		thread* const rsx = s_rsx;
		g_stops.waits[why]++;

		// vanillad1: X548.3 T2 (e): what A waits on, for B's "waiting for A" by cause (vd1_athread.h a_doing_t)
		static constexpr a_doing_t s_doing[wait_count] = { ad_fence, ad_other, ad_other, ad_arg, ad_arg, ad_sema, ad_other };
		a_doing(s_doing[why]);

		if (!rsx || a_gives_up(rsx)) [[unlikely]]
		{
			std::this_thread::yield();
			return false;
		}

		if (a_pause_due(rsx)) [[unlikely]]
		{
			a_pause(rsx, why != wait_ring);
			return true;
		}

		std::this_thread::yield();
		return true;
	}

	// vanillad1: X548.3 T2 review I1 (vd1_athread.h): A quiet while it waits for B to serve its fault
	void a_fault_quiet_begin()
	{
		a_doing(ad_other);
		g_paused.store(true, std::memory_order_seq_cst);
	}

	void a_fault_quiet_end()
	{
		thread* const rsx = s_rsx;
		if (rsx && !a_gives_up(rsx) && a_pause_due(rsx))
		{
			a_pause(rsx, false); // leaves with g_paused false and no pause due (its own R4 recheck)
			return;
		}

		// R4's order: the store, then the lock read again (seq_cst both, against B's a_quiet); a pause asked in between may be
		// acked already on the true B saw: park for it, having done nothing since
		g_paused.store(false, std::memory_order_seq_cst);
		if (rsx && !a_gives_up(rsx) && a_pause_due(rsx))
		{
			a_pause(rsx, false);
		}
	}

	bool fence(char why, bool label)
	{
		const u64 seq = ++s_fence_seq;
		const bool lab = label && vd1_ev::g_a.label_maybe;
		vd1_s2::post(event::fence, vd1_ev::fence_t{ static_cast<u32>(seq), static_cast<u32>(seq >> 32), lab ? vd1_ev::position_label : 0u, static_cast<u32>(why) });
		if (lab)
		{
			vd1_ev::g_a.label_maybe = false;
			lz_flush_posted(); // vanillad1: X548.3 T2 lazy: a label-flush marker
		}

		const u64 t0 = utils::get_tsc();
		bool ok = true;
		a_doing(ad_fence); // vanillad1: X548.3 T2 (e)
		while (g_fence_done.load(std::memory_order_acquire) < seq)
		{
			if (!a_wait_step(wait_fence))
			{
				ok = false;
				break;
			}
		}
		a_doing(ad_reading); // vanillad1: X548.3 T2 (e): B has run everything; A reads on

		const u32 k = static_cast<u32>(why) & 31;
		g_stops.fences[k]++;
		g_stops.tsc_fence[k] += utils::get_tsc() - t0;
		return ok;
	}

	// A's loop: one FIFO run at a time (run_FIFO's top does A's loop-top work in mode 3, RSXFIFO.cpp). A parks only between
	// two runs and outside a draw (the switch's quiet point), after a GET stop record and with its graphics-state bits moved
	// into the carry (B's switch out applies a leftover carry).
	static void a_main(thread* rsx)
	{
		tl_is_a = true;

		g_tls_log_prefix = []
		{
			const auto r = get_current_renderer();
			return fmt::format("RSX A [0x%07x]", r && r->fifo_ctrl ? r->fifo_ctrl->get_pos() : 0u);
		};

		// As the RSX thread's own (on_task): above other threads, on the RSX cores (S2.5 picks A's and B's cores later)
		thread_ctrl::scoped_priority high_prio(+1);

		if (g_cfg.core.thread_scheduler != thread_scheduler_mode::os)
		{
			thread_ctrl::set_thread_affinity_mask(thread_ctrl::get_affinity_mask(thread_class::rsx));
		}

		bool running = false;
		u64 seen_gen = 0; // vanillad1: X548.3 T2 review L3
		while (!a_gives_up(rsx))
		{
			if (!running)
			{
				// vanillad1: X548.3 T2 review finding 1: A takes the run only from parked|run, in one CAS (B's ask_park in between
				// makes it fail: A stays parked, and B's a_parked() was true)
				// vanillad1: X548.3 T2 review R5: a plain load first: a parked A (modes 0-2 for good) wakes every 500 us and takes
				// the line exclusive only when the run is there to take
				u32 w = ctl(cmd_run, st_parked);
				if (g_ctl.load(std::memory_order_relaxed) != w || !g_ctl.compare_exchange_strong(w, ctl(cmd_run, st_running)))
				{
					thread_ctrl::wait_for(500);
					continue;
				}

				running = true;
				// vanillad1: X548.3 T2 lazy: a new run (B drained and switched): an empty list, the switches read. X548.3 T2 review L3:
				// only after a fresh start (thr_enter); a take after a withdrawn park keeps the list (B may still be running the
				// transfers and labels A posted before it parked) and does not read B's m_vd1_nv0039_held (B may be in an NV0039)
				if (s_run_gen != seen_gen)
				{
					seen_gen = s_run_gen;
					lz_reset(rsx);
				}
			}

			a_doing(ad_reading); // vanillad1: X548.3 T2 (e): a store only when a wait or the empty list set another cause
			vd1_a_access::run(rsx);

			if (cmd_of(g_ctl.load(std::memory_order_acquire)) == cmd_park && !rsx->in_begin_end)
			{
				a_stop_marker('S', false);
				vd1_ev::a_gs_to_carry();

				// vanillad1: X548.3 T2 review finding 1: parked only from running|park, in one CAS. A failure: B took the park back
				// (cmd_run: A runs on; the stop record and the carry ride as any) or asks A to exit (the loop's test)
				u32 w = ctl(cmd_park, st_running);
				if (g_ctl.compare_exchange_strong(w, ctl(cmd_park, st_parked)))
				{
					running = false;
				}
			}
		}

		vd1_ev::a_gs_to_carry();
		set_state(st_exited);
	}

	void start(thread* rsx, bool fresh)
	{
		if (s_thread && a_state() == st_exited)
		{
			s_thread.reset(); // an A from an earlier session whose loop ended: joined
		}

		s_rsx = rsx;

		// vanillad1: X548.3 T2 review L3: a fresh run (or a new A thread) gets a new generation; a withdrawn park does not
		if (fresh || !s_thread)
		{
			s_run_gen++;

			// vanillad1: X548.3 T2 review E5: B's held copy, read here on B (nv0039.cpp: held only with a positive pitch, its address
			// kept). Released after this (an async flip): the entry it makes is an over-cover only; a new one needs A's NV0039
			s_held_lo = s_held_hi = 0;
			if (const auto& h = rsx->m_vd1_nv0039_held; h.state == vd1_nv0039_args::held && h.out_pitch > 0 && h.line_count)
			{
				s_held_lo = h.dst;
				s_held_hi = u64{h.dst} + u64(h.out_pitch) * (h.line_count - 1) + u64{h.line_length} * h.out_format;
			}
		}

		if (!s_thread)
		{
			// No A thread: nothing else writes the word or g_paused now. vanillad1: X548.3 T2 review finding 2: g_paused is reset
			// only here and in shutdown (a running A clears it itself on the way out of a_pause; a withdrawn switch during a
			// pause must not clear it under A's feet)
			g_paused.store(false, std::memory_order_relaxed);
			g_ctl.store(ctl(cmd_run, st_parked), std::memory_order_release); // parked until A's loop takes the run
			s_thread = std::make_unique<named_thread<std::function<void()>>>("RSX A", [rsx]() { a_main(rsx); });
			return;
		}

		set_cmd(cmd_run, false);
	}

	void ask_park()
	{
		set_cmd(cmd_park, true);
	}

	void ask_exit()
	{
		set_cmd(cmd_exit, false);
	}

	void shutdown()
	{
		set_cmd(cmd_exit, false);
		s_thread.reset(); // joins (A's waits give up on cmd_exit)
		s_frame_owed = false; // vanillad1: X548.3 T2 review R6: a job left unrun goes with the discarded stream
		g_paused.store(false, std::memory_order_relaxed);
		g_ctl.store(ctl(cmd_park, st_none), std::memory_order_release);
		s_rsx = nullptr;
	}

	// ---- A's part of on_frame_end ----
	struct a_job_t
	{
		void (*fn)(void*, u32, bool);
		void* thr;
		u32 draws;
		bool forced;
	};

	static std::atomic_flag s_jobs_lock = ATOMIC_FLAG_INIT;
	static std::vector<a_job_t> s_jobs;

	void post_a_job(void (*fn)(void*, u32, bool), void* thr, u32 draws, bool forced)
	{
		while (s_jobs_lock.test_and_set(std::memory_order_acquire))
		{
			utils::pause();
		}
		s_jobs.push_back({ fn, thr, draws, forced });
		g_jobs_waiting.fetch_add(1, std::memory_order_release); // vanillad1: X548.3 T2 review finding 14: inside the lock (no wrap below 0)
		s_jobs_lock.clear(std::memory_order_release);
	}

	void frame_end_stop()
	{
		if (!is_a() || !s_rsx || g_cfg.video.disable_FIFO_reordering)
		{
			return;
		}

		// vanillad1: X548.3 T2 review R6: an earlier skipped frame end's job still outstanding (B had not reached that queue
		// event when A got here): "settled" read now could be stale (that job may move the hint, e.g. a load frame's
		// unoptimizable -> load_low, and this frame's evaluation could then turn the flattener on at a loop top). So 'F': it
		// comes after this frame's event, so run_a_jobs below runs the earlier job AND this one, each at or before its place, and
		// clears the flag; nothing is left to test for this frame
		if (s_frame_owed) [[unlikely]]
		{
			g_stops.frame_behind++;
			if (fence('F', false))
			{
				run_a_jobs();
			}
			return;
		}

		// vanillad1: X548.3 T2 review R1: no fence with the flattener settled (vd1_athread.h); read every frame end
		const u32 dmerge = FIFO::vd1m_mode();
		if (vd1_a_access::flattener_settled(s_rsx) && dmerge != 1 && dmerge != 3 && dmerge != 4) [[likely]]
		{
			g_stops.frame_skipped++;
			s_frame_owed = true; // R6: this frame end's job is owed until run_a_jobs runs it
			return;
		}

		g_stops.frame_taken++;
		if (fence('F', false)) // given up only when the emulator stops (the loop-top run or the switch out takes the job then)
		{
			run_a_jobs();
		}
	}

	void run_a_jobs()
	{
		if (!g_jobs_waiting.load(std::memory_order_acquire)) [[likely]]
		{
			return;
		}

		std::vector<a_job_t> jobs;
		while (s_jobs_lock.test_and_set(std::memory_order_acquire))
		{
			utils::pause();
		}
		jobs.swap(s_jobs);
		g_jobs_waiting.fetch_sub(static_cast<u32>(jobs.size()), std::memory_order_release); // finding 14: inside the lock
		s_jobs_lock.clear(std::memory_order_release);

		for (const a_job_t& j : jobs) // oldest first
		{
			j.fn(j.thr, j.draws, j.forced);

			if (!j.forced)
			{
				s_frame_owed = false; // vanillad1: X548.3 T2 review R6: the skipped frame end's job has run
			}
		}
	}

	// ---- vanillad1: X548.3 T2 lazy (vd1_athread.h; re/notes/X548.3/t2lazy_builder.md): the pending list, A only ----
	namespace
	{
		struct lz_entry
		{
			u64 lo = 0, hi = 0; // [lo, hi), hi <= 2^32
			u64 retire = 0;     // live while B's retired < retire (the ring head after the event's post, or a later flush's)
			u8 r0 = 0, r1 = 0;  // the 16-MB regions it is counted in (g_lz_live)
			char cause = 0;
			bool open = false;  // a label whose flush marker A has not posted yet: its retire moves to that marker's (lz_flush_posted)
			bool dead = false;  // retired and uncounted (popped once it reaches the front)
			bool has_value = false; // vanillad1: X548.3 T2 Q-pass: a label whose written value A knows (value)
			u32 value = 0;
		};

		constexpr u32 lz_cap = 4096;
		lz_entry s_lz[lz_cap];
		u32 s_lz_first = 0;               // the oldest entry's slot
		u32 s_lz_n = 0;                   // entries in the ring (dead ones until popped)
		u32 s_lz_open = 0;                // open entries
		u16 s_lz_cnt[256]{};              // entries counted in each 16-MB region
		u64 s_pkt_lo = 0, s_pkt_hi = 0;   // fast mode: the open packet's argument words (lz_packet)
		u64 s_prev_n_lo = 0, s_prev_n_hi = 0; // the previous NV0039's range (the copy B may hold until the next one)

		// The clear windows: the gap between live entries a scan found around a read (the decision's, the net's own). The live
		// set only shrinks between two scans (B retires) unless A adds an entry or a flush moves open labels' retire: both
		// empty the windows (lz_win_reset). A read inside its window needs no scan.
		u64 s_win_lo = 1, s_win_hi = 0;
		u64 s_nwin_lo = 1, s_nwin_hi = 0;

		void lz_win_reset()
		{
			s_win_lo = s_nwin_lo = 1;
			s_win_hi = s_nwin_hi = 0;
		}

		constexpr u64 lz_space = u64{1} << 32;

		u64 lz_head()
		{
			return vd1_stream::g_ring.head.load(std::memory_order_relaxed); // A is the ring's only writer
		}

		u64 lz_retired()
		{
			return vd1_s2::g_thr.retired.load(std::memory_order_acquire); // B stores it (release) after running an entry
		}

		lz_entry& lz_at(u32 i)
		{
			return s_lz[(s_lz_first + i) % lz_cap];
		}

		void lz_count(const lz_entry& e, bool add)
		{
			for (u32 r = e.r0; r <= e.r1; r++)
			{
				const u64 bit = u64{1} << (r & 63);
				if (add)
				{
					if (s_lz_cnt[r]++ == 0)
					{
						g_lz_live[r >> 6] |= bit;
					}
				}
				else if (--s_lz_cnt[r] == 0)
				{
					g_lz_live[r >> 6] &= ~bit;
				}
			}
		}

		void lz_kill(lz_entry& e)
		{
			lz_count(e, false);
			e.dead = true;
		}

		void lz_pop()
		{
			while (s_lz_n && lz_at(0).dead)
			{
				s_lz_first = (s_lz_first + 1) % lz_cap;
				s_lz_n--;
			}
		}

		// The decision's scan: retired entries leave the count (an open one stays: its flush may still move its retire);
		// returns the cause of the oldest live entry overlapping [lo, hi), 0 if none, and the gap of no live entry around it
		char lz_scan(u64 lo, u64 hi, u64& gap_lo, u64& gap_hi)
		{
			const u64 ret = lz_retired();
			char cause = 0;
			gap_lo = 0;
			gap_hi = lz_space;
			for (u32 i = 0; i < s_lz_n; i++)
			{
				lz_entry& e = lz_at(i);
				if (e.dead)
				{
					continue;
				}

				if (e.retire <= ret)
				{
					if (!e.open)
					{
						lz_kill(e);
					}
					continue;
				}

				if (e.lo < hi && lo < e.hi)
				{
					if (!cause)
					{
						cause = e.cause;
					}
				}
				else if (e.hi <= lo)
				{
					gap_lo = std::max(gap_lo, e.hi);
				}
				else
				{
					gap_hi = std::min(gap_hi, e.lo);
				}
			}
			lz_pop();
			return cause;
		}

		char lz_scan(u64 lo, u64 hi)
		{
			u64 a, b;
			return lz_scan(lo, hi, a, b);
		}

		// The net's scan: read only (no entry changes), the first live overlap's cause; else the gap around [lo, hi)
		char lz_net_scan(u64 lo, u64 hi, u64& gap_lo, u64& gap_hi)
		{
			const u64 ret = lz_retired();
			gap_lo = 0;
			gap_hi = lz_space;
			for (u32 i = 0; i < s_lz_n; i++)
			{
				const lz_entry& e = lz_at(i);
				if (e.dead || e.retire <= ret)
				{
					continue;
				}

				if (e.lo < hi && lo < e.hi)
				{
					return e.cause;
				}

				if (e.hi <= lo)
				{
					gap_lo = std::max(gap_lo, e.hi);
				}
				else
				{
					gap_hi = std::min(gap_hi, e.lo);
				}
			}
			return 0;
		}

		char lz_net_scan(u64 lo, u64 hi)
		{
			u64 a, b;
			return lz_net_scan(lo, hi, a, b);
		}

		void lz_note_early(u64 lo, u64 hi, char site, char cause)
		{
			auto& z = g_lazy;
			if (z.net_early < 3)
			{
				z.early_addr[z.net_early] = static_cast<u32>(lo);
				z.early_len[z.net_early] = static_cast<u32>(hi - lo);
				z.early_site[z.net_early] = site;
				z.early_cause[z.net_early] = cause;
			}
			z.net_early++;
		}

		// After a fence (B has run everything A posted before it): the dead go; open labels stay (not live until their flush)
		bool lz_fenced(bool ok, u64 lo, u64 hi, char site)
		{
			lz_scan(0, 0);
			if (ok && g_lz_net)
			{
				g_lazy.net_checks++;
				if (const char c = lz_net_scan(lo, hi))
				{
					lz_note_early(lo, hi, site, c);
				}
			}
			return ok;
		}

		// Room for one entry: the retired go, then a fence (everything A posted runs), then the open labels as one hull
		bool lz_room()
		{
			if (s_lz_n < lz_cap) [[likely]]
			{
				return true;
			}

			// The ring kept in order without its dead entries
			auto compact = []()
			{
				lz_scan(0, 0);
				u32 w = 0;
				for (u32 i = 0; i < s_lz_n; i++)
				{
					const lz_entry e = lz_at(i);
					if (!e.dead)
					{
						lz_at(w++) = e;
					}
				}
				s_lz_n = w;
			};

			compact();
			if (s_lz_n < lz_cap)
			{
				return true;
			}

			g_lazy.overflow++;
			const bool ok = fence('O', false);
			compact();
			if (s_lz_n < lz_cap)
			{
				return ok;
			}

			// Only open labels are left (no flush marker for 4096 of them): one hull entry, open, live while any of them was
			lz_entry h{};
			h.lo = lz_space;
			h.cause = 'L';
			h.open = true;
			for (u32 i = 0; i < s_lz_n; i++)
			{
				lz_entry& e = lz_at(i);
				h.lo = std::min(h.lo, e.lo);
				h.hi = std::max(h.hi, e.hi);
				h.retire = std::max(h.retire, e.retire);
				lz_kill(e);
			}
			s_lz_n = 0;
			s_lz_first = 0;
			h.r0 = static_cast<u8>(h.lo >> 24);
			h.r1 = static_cast<u8>((h.hi - 1) >> 24);
			lz_count(h, true);
			s_lz[0] = h;
			s_lz_n = 1;
			s_lz_open = 1;
			return ok;
		}

		bool lz_push(char cause, u64 lo, u64 hi, u64 retire, bool open)
		{
			hi = std::min(hi, lz_space);
			if (lo >= hi)
			{
				lo = 0;
				hi = lz_space;
			}

			const bool ok = lz_room();
			lz_win_reset(); // a new live entry: the windows no longer hold
			lz_entry& e = lz_at(s_lz_n);
			e = {};
			e.lo = lo;
			e.hi = hi;
			e.retire = retire;
			e.r0 = static_cast<u8>(lo >> 24);
			e.r1 = static_cast<u8>((hi - 1) >> 24);
			e.cause = cause;
			e.open = open;
			lz_count(e, true);
			s_lz_n++;
			s_lz_open += open;
			g_lazy.high_water = std::max<u64>(g_lazy.high_water, s_lz_n);
			return ok;
		}

		// A post over the packet A is still reading (fast mode reads its words from memory later): fence at once
		bool lz_in_flight(char cause, u64 lo, u64 hi, bool& ok)
		{
			if (s_pkt_lo < s_pkt_hi && lo < s_pkt_hi && s_pkt_lo < hi) [[unlikely]]
			{
				g_lazy.at_site[cause & 31]++;
				ok = lz_fenced(fence(cause, false), s_pkt_lo, s_pkt_hi, 'F');
				return true;
			}
			return false;
		}
	}

	void lz_reset(thread* /*rsx*/) // vanillad1: X548.3 T2 review E5: B's struct no longer read here (the snapshot)
	{
		// vanillad1: X548.3 T2: lazy by default in modes 3-4 since the gate passed (the lead, 2026-12-08); VD1_LAZY=0: every fence as before;
		// the net on by default with lazy
		const auto env = [](const char* name, bool dflt) { const char* e = std::getenv(name); return !e || !*e ? dflt : std::atoi(e) != 0; };
		const bool on = env("VD1_LAZY", true);
		const bool net = on && env("VD1_LAZYNET", true);

		for (u32 i = 0; i < s_lz_n; i++)
		{
			lz_at(i).dead = true;
		}
		s_lz_first = s_lz_n = s_lz_open = 0;
		std::fill(std::begin(s_lz_cnt), std::end(s_lz_cnt), u16{0});
		std::fill(std::begin(g_lz_live), std::end(g_lz_live), u64{0});
		s_pkt_lo = s_pkt_hi = 0;
		s_prev_n_lo = s_prev_n_hi = 0;
		lz_win_reset();

		if (on != g_lz_on || net != g_lz_net)
		{
			rsx_log.notice("vanillad1: X548.3 T2 lazy: A's fences %s (VD1_LAZY), the early-read net %s (VD1_LAZYNET)", on ? "lazy" : "at every transfer and acquire (as before)", net ? "on" : "off");
		}
		g_lz_on = on;
		g_lz_net = net;

		// vanillad1: X548.3 T2 (e) (icut_builder.md): the I-cut and the Q-pass, on by default with lazy
		const bool icut = on && env("VD1_ICUT", true);
		const bool qpass = on && env("VD1_QPASS", true);
		if (icut != g_icut_on || qpass != g_qpass_on)
		{
			rsx_log.notice("vanillad1: X548.3 T2 (e): NV308A's hooked words %s (VD1_ICUT); an acquire on a value A's own pending label writes %s (VD1_QPASS)",
				icut ? "lazy where the backend names the hooks' writes (sdsm's label keeps its stop)" : "stop at once (as before)",
				qpass ? "passes, B waiting for the value at the acquire's event" : "stops (as before)");
		}
		g_icut_on = icut;
		g_qpass_on = qpass;

		if (!on)
		{
			return;
		}

		// A label batch B may hold from the mode before (vd1_ev::enter_t1): its labels are not in the list. Reads before A's
		// next flush marker see what mode 0 would (not flushed there either); after it, until B has run it, nothing is known:
		// an open entry over the whole space, retired already (its retire moves to the marker's at lz_flush_posted)
		if (vd1_ev::g_a.label_maybe)
		{
			g_lazy.sites['A' & 31]++;
			lz_push('A', 0, lz_space, 0, true);
		}

		// The G-buffer copy B holds from the mode before: written at the next NV0039, the lighting word or a flip, so the next
		// NV0039's entry and the flips' 'H' cover it. vanillad1: X548.3 T2 review E5: from B's snapshot at the fresh start
		// (start(); B's struct itself can change under an async flip on B while A runs)
		if (s_held_lo < s_held_hi)
		{
			s_prev_n_lo = s_held_lo;
			s_prev_n_hi = s_held_hi;
		}
	}

	bool lz_read_slow(u32 lo, u32 len, char site)
	{
		const u64 rlo = lo, rhi = u64{lo} + (len ? len : 1);
		if (rlo >= s_win_lo && rhi <= s_win_hi) [[likely]]
		{
			return true; // inside the gap the last scan found (no entry added since)
		}

		g_lazy.slow++;
		u64 gap_lo, gap_hi;
		const char cause = lz_scan(rlo, rhi, gap_lo, gap_hi);
		if (!cause)
		{
			s_win_lo = gap_lo;
			s_win_hi = gap_hi;
			return true;
		}

		g_lazy.later[cause & 31]++;
		g_lazy.by_site[site & 31]++;
		return lz_fenced(fence(cause, false), rlo, rhi, site);
	}

	void lz_net_slow(u32 lo, u32 len, char site)
	{
		const u64 rlo = lo, rhi = u64{lo} + (len ? len : 1);
		if (rlo >= s_nwin_lo && rhi <= s_nwin_hi) [[likely]]
		{
			return;
		}

		g_lazy.net_checks++;
		u64 gap_lo, gap_hi;
		if (const char c = lz_net_scan(rlo, rhi, gap_lo, gap_hi)) [[unlikely]]
		{
			lz_note_early(rlo, rhi, site, c);
			return;
		}
		s_nwin_lo = gap_lo;
		s_nwin_hi = gap_hi;
	}

	void lz_packet(u32 lo, u32 len)
	{
		s_pkt_lo = lo;
		s_pkt_hi = u64{lo} + len;
	}

	bool lz_add(char cause, u64 lo, u64 hi)
	{
		if (!g_lz_on)
		{
			return true;
		}

		if (lo >= hi || lo >= lz_space)
		{
			lo = 0;
			hi = lz_space; // unknown: the whole space
		}
		hi = std::min(hi, lz_space);

		if (cause == 'N')
		{
			// The copy the previous NV0039 may have left held lands in this one's back half (nv0039.cpp vd1_release_held)
			const u64 own_lo = lo, own_hi = hi;
			if (s_prev_n_lo < s_prev_n_hi)
			{
				lo = std::min(lo, s_prev_n_lo);
				hi = std::max(hi, s_prev_n_hi);
			}
			s_prev_n_lo = own_lo;
			s_prev_n_hi = own_hi;
		}

		g_lazy.sites[cause & 31]++;
		bool ok = true;
		if (lz_in_flight(cause, lo, hi, ok))
		{
			return ok; // B has run it
		}

		return lz_push(cause, lo, hi, lz_head(), false);
	}

	bool lz_add_label(u32 addr, u32 value, bool known)
	{
		if (!g_lz_on)
		{
			return true;
		}

		g_lazy.sites['L' & 31]++;
		bool ok = true;
		if (lz_in_flight('L', addr, u64{addr} + 4, ok))
		{
			return ok;
		}

		ok = lz_push('L', addr, u64{addr} + 4, lz_head(), true);

		// vanillad1: X548.3 T2 Q-pass: the value the label writes (lz_push put the entry last; the hull of lz_room's overflow
		// path is made before it, so this is the label's own)
		lz_entry& e = lz_at(s_lz_n - 1);
		e.has_value = known;
		e.value = value;
		return ok;
	}

	char lz_pending(u32 lo, u32 len)
	{
		return lz_hit(lo, len) ? lz_net_scan(lo, u64{lo} + (len ? len : 1)) : 0;
	}

	bool lz_add_context()
	{
		const u64 base = s_rsx ? s_rsx->dma_address : 0;
		return base ? lz_add('C', base, base + 0x300000) : lz_add('C', 0, 0);
	}

	// vanillad1: X548.3 T2 review L2: the copy the previous NV0039 may have left held is released by this flip's back half
	// (VKPresent.cpp vd1_release_held: B's flip() runs it before any early return; handle_emu_flip on B is synchronous for both
	// GCM_FLIP_HEAD and HLE flip_command), so its range is an entry retired with the flip. The range also stays in the next
	// NV0039's hull (a flip handle_emu_flip skips, e.g. its recursion guard, would not release it). A's own range (s_prev_n):
	// nothing of B's is read here
	bool lz_add_held()
	{
		if (!g_lz_on || s_prev_n_lo >= s_prev_n_hi)
		{
			return true;
		}

		const u64 lo = s_prev_n_lo, hi = s_prev_n_hi;
		g_lazy.sites['H' & 31]++;
		bool ok = true;
		if (lz_in_flight('H', lo, hi, ok))
		{
			return ok; // B has run it
		}

		return lz_push('H', lo, hi, lz_head(), false);
	}

	void lz_flush_posted()
	{
		if (!s_lz_open)
		{
			return;
		}

		// The marker is the last thing posted: each open label is now live until B has run it (an open entry is never dead:
		// lz_scan keeps it counted)
		const u64 h = lz_head();
		for (u32 i = 0; i < s_lz_n; i++)
		{
			lz_entry& e = lz_at(i);
			if (e.open && !e.dead)
			{
				e.open = false;
				e.retire = std::max(e.retire, h);
			}
		}
		s_lz_open = 0;
		lz_win_reset(); // labels B had run may be live again
	}

	bool lz_acquire(u32 addr)
	{
		if (!g_lz_on)
		{
			return fence('Q', false); // as before: every acquire waits for B
		}

		auto& z = g_lazy;
		z.sites['Q' & 31]++;
		if (!lz_hit(addr, 4))
		{
			return true;
		}

		z.slow++;
		const u64 lo = addr, hi = u64{addr} + 4;
		const char cause = lz_scan(lo, hi);
		if (!cause)
		{
			return true;
		}

		z.at_site['Q' & 31]++;
		z.q_by[cause & 31]++;
		return lz_fenced(fence('Q', false), lo, hi, 'Q');
	}

	bool lz_fence_now(char cause)
	{
		if (!g_lz_on)
		{
			return fence(cause, false);
		}

		g_lazy.sites[cause & 31]++;
		g_lazy.at_site[cause & 31]++;
		return lz_fenced(fence(cause, false), 0, 0, 'S');
	}

	// ---- vanillad1: X548.3 T2 (e) the I-cut and the Q-pass (vd1_athread.h; re/notes/X548.3/icut_builder.md) ----

	bool icut_plan(thread* rsx, u32 ea, u32 word, icut_t& out)
	{
		out = {};
		auto& c = g_icut;
		c.hooked++;

		thread::vd1_hook_writes_t w{};
		if (!g_icut_on || !rsx->vd1_hook_writes(ea, word, w))
		{
			c.kept++;
			return false;
		}

		if (w.lo < w.hi)
		{
			out.lo = w.lo;
			out.hi = std::min(w.hi, lz_space);
		}

		// The held copy the hooks release: only the previous NV0039 A posted can have left one (nv0039.cpp holds it at its own
		// back half); its range as the flips' 'H' and the next NV0039's hull take it (none since the run began: none held)
		out.held = w.held;
		if (w.held && s_prev_n_lo < s_prev_n_hi)
		{
			out.held_lo = s_prev_n_lo;
			out.held_hi = s_prev_n_hi;
		}

		c.cut++;
		c.cut_light += w.held ? 1 : 0;
		c.cut_ctr += out.lo < out.hi ? 1 : 0;
		c.cut_held += out.held_lo < out.held_hi ? 1 : 0;
		return true;
	}

	bool icut_post(const icut_t& plan)
	{
		bool ok = true;
		if (plan.lo < plan.hi)
		{
			ok = lz_add('G', plan.lo, plan.hi) && ok;
		}
		if (plan.held_lo < plan.held_hi)
		{
			ok = lz_add('G', plan.held_lo, plan.held_hi) && ok;
		}
		return ok;
	}

	bool lz_acquire_known(u32 addr, u32 arg)
	{
		if (!g_lz_on || !g_qpass_on || !lz_hit(addr, 4))
		{
			return false;
		}

		// The newest live write A posted over the word decides (stream order: B runs them in it; a later one overwrites an
		// earlier). An open label (its flush marker not posted) never passes: B's wait could then outlast a batch nobody
		// flushes (none is open at an acquire: the dispatch posts the 'A' marker before it whenever a label may be open)
		const u64 lo = addr, hi = u64{addr} + 4;
		const u64 ret = lz_retired();
		auto& c = g_icut;
		for (u32 i = s_lz_n; i-- > 0;)
		{
			const lz_entry& e = lz_at(i);
			if (e.dead || (!e.open && e.retire <= ret) || e.hi <= lo || hi <= e.lo)
			{
				continue;
			}

			c.q_tested++;
			if (e.cause == 'L' && e.has_value && !e.open && e.lo == lo && e.hi == hi)
			{
				if (e.value == arg)
				{
					c.q_pass++;
					g_lazy.sites['Q' & 31]++; // the lazy line's "acquires" stays every acquire (lz_acquire is not called for this one)
					return true;
				}

				c.q_other++;
				return false;
			}

			c.q_not_label++;
			return false;
		}

		return false;
	}

	void icut_log(f64 secs)
	{
		auto& c = g_icut;
		const auto per_s = [&](u64 v) { return static_cast<f64>(v) / secs; };
		rsx_log.notice("vanillad1: STREAM 10s: SP80 mode %u; A's I-cut %s, Q-pass %s: NV308A's hooked words %llu (%.1f a second): posted without a stop "
			"%llu (the lighting word %llu; with the hook's counter range %llu, with the held copy's range %llu), stopped at once %llu (sdsm's label: its "
			"writes are B's to decide; or the cut off); acquires over a write A posted %llu: passed on the value the newest one (a label) writes %llu, a "
			"label of another value %llu (stopped: the game writes it), another kind of write %llu (stopped)",
			vd1_halves::g_mode, g_icut_on ? "on" : "off", g_qpass_on ? "on" : "off", c.hooked, per_s(c.hooked), c.cut, c.cut_light, c.cut_ctr, c.cut_held,
			c.kept, c.q_tested, c.q_pass, c.q_other, c.q_not_label);
		c = {};
	}
}
