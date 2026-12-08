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

	bool fence(char why, bool label)
	{
		const u64 seq = ++s_fence_seq;
		const bool lab = label && vd1_ev::g_a.label_maybe;
		vd1_s2::post(event::fence, vd1_ev::fence_t{ static_cast<u32>(seq), static_cast<u32>(seq >> 32), lab ? vd1_ev::position_label : 0u, static_cast<u32>(why) });
		if (lab)
		{
			vd1_ev::g_a.label_maybe = false;
		}

		const u64 t0 = utils::get_tsc();
		bool ok = true;
		while (g_fence_done.load(std::memory_order_acquire) < seq)
		{
			if (!a_wait_step(wait_fence))
			{
				ok = false;
				break;
			}
		}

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
			}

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

	void start(thread* rsx)
	{
		if (s_thread && a_state() == st_exited)
		{
			s_thread.reset(); // an A from an earlier session whose loop ended: joined
		}

		s_rsx = rsx;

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
}
