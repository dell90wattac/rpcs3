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
	};
}

namespace rsx::vd1_at
{
	using vd1_ticket::event;

	static std::unique_ptr<named_thread<std::function<void()>>> s_thread;
	static thread* s_rsx = nullptr;
	static u64 s_fence_seq = 0; // A only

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
		return rsx->is_stopped() || g_cmd.load(std::memory_order_relaxed) == cmd_exit || thread_ctrl::state() == thread_state::aborting;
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
		g_paused.store(true, std::memory_order_release);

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

		g_paused.store(false, std::memory_order_release);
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
				if (g_cmd.load(std::memory_order_acquire) != cmd_run)
				{
					g_state.store(st_parked, std::memory_order_release);
					thread_ctrl::wait_for(500);
					continue;
				}

				running = true;
				g_state.store(st_running, std::memory_order_release);
			}

			vd1_a_access::run(rsx);

			if (g_cmd.load(std::memory_order_acquire) != cmd_run && !rsx->in_begin_end)
			{
				a_stop_marker('S', false);
				vd1_ev::a_gs_to_carry();
				running = false;
				g_state.store(st_parked, std::memory_order_release);
			}
		}

		vd1_ev::a_gs_to_carry();
		g_state.store(st_exited, std::memory_order_release);
	}

	void start(thread* rsx)
	{
		if (s_thread && g_state.load(std::memory_order_acquire) == st_exited)
		{
			s_thread.reset(); // an A from an earlier session whose loop ended: joined
		}

		s_rsx = rsx;
		g_paused.store(false, std::memory_order_relaxed);
		g_cmd.store(cmd_run, std::memory_order_release);

		if (!s_thread)
		{
			g_state.store(st_parked, std::memory_order_release); // until A's loop says otherwise
			s_thread = std::make_unique<named_thread<std::function<void()>>>("RSX A", [rsx]() { a_main(rsx); });
		}
	}

	void ask_park()
	{
		g_cmd.store(cmd_park, std::memory_order_release);
	}

	void shutdown()
	{
		g_cmd.store(cmd_exit, std::memory_order_release);
		s_thread.reset(); // joins (A's waits give up on cmd_exit)
		g_state.store(st_none, std::memory_order_release);
		g_paused.store(false, std::memory_order_relaxed);
		g_cmd.store(cmd_park, std::memory_order_release);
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
		s_jobs_lock.clear(std::memory_order_release);
		g_jobs_waiting.fetch_add(1, std::memory_order_release);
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
		s_jobs_lock.clear(std::memory_order_release);
		g_jobs_waiting.fetch_sub(static_cast<u32>(jobs.size()), std::memory_order_release);

		for (const a_job_t& j : jobs) // oldest first
		{
			j.fn(j.thr, j.draws, j.forced);
		}
	}
}
