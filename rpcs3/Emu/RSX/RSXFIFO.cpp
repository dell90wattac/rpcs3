#include "stdafx.h"
#include "Emu/vd1_live.h"

#include "Emu/System.h"
#include "RSXFIFO.h"
#include "RSXThread.h"
#include "Capture/rsx_capture.h"
#include "Core/RSXReservationLock.hpp"
#include "Emu/Memory/vm_reservation.h"
#include "Emu/Cell/lv2/sys_rsx.h"
#include "NV47/HW/context.h"
#include "NV47/HW/nv4097.h" // vanillad1: X527.16g SP42 (the pure setters' addresses)
#include "gcm_printing.h" // vanillad1: X527.17d MCOUNT (method names)
#include "vd1_rsx_split.h" // vanillad1: X527.18 SPLIT (SP41)
#include "vd1_rsxwait.h" // vanillad1: X548.1 instruments: FRAME 5s, RSXWAIT 10s (SP62)

#include "util/asm.hpp"

#include <thread>
#include <algorithm>
#include <cstring>
#include <vector>
#include "vd1_ticket.h" // vanillad1: X548.3 S1
#include "vd1_split.h" // vanillad1: X548.3 S2.1 / S2.2: the split's mode (SP80) and its sync points
#include "vd1_earlyread.h" // vanillad1: X548.3 T2 early-read: A's reads copied for B (SP80=4)

using spu_rdata_t = std::byte[128];

namespace rsx
{
	// vanillad1: X548.3 T1 (SP80=2, vd1_events.h): A idles or waits: a position marker when B has something to do for it: GET
	// to publish (a game waits for GET == PUT), or (with_label: an empty list or a self-jump, where stock flushes it, 'E') a
	// label batch B may hold open (B decides whether one is open)
	// vanillad1: X548.3 T2 cut: a stop (position_stop: B runs it now, a record: it reads no register), posted for GET only
	// (get_due: the texture marks alone wait for the next ticket, they matter only at a draw); why: 'E' the empty list or a
	// self-jump, 'W' the wait for a packet's argument (no label flush there, as stock)
	static void vd1_t1_idle_marker(bool with_label, char why)
	{
		const bool label = with_label && vd1_ev::g_a.label_maybe;
		if (label || vd1_ev::get_due())
		{
			vd1_s2::post(vd1_ticket::event::position, vd1_ev::position_t{ (label ? vd1_ev::position_label : 0u) | vd1_ev::position_stop, static_cast<u32>(why) });
			if (label)
			{
				vd1_ev::g_a.label_maybe = false;
				if (vd1_ev::t2()) [[unlikely]]
				{
					vd1_at::lz_flush_posted(); // vanillad1: X548.3 T2 lazy: a label-flush marker
				}
			}
		}
	}

	// vanillad1: X548.3 T2 early-read (vd1_earlyread.h; mode 4, else nothing): a header A read at io position io. A jump-to-self is
	// the word the game rewrites at GET to let the RSX go on (a pointer: the game may change it after A's read); every other
	// header is a packet's word
	static void vd1_er_header(u32 ea, u32 cmd, u32 io)
	{
		if (!vd1_er::on())
		{
			return;
		}

		const bool self = ((cmd & RSX_METHOD_OLD_JUMP_CMD_MASK) == RSX_METHOD_OLD_JUMP_CMD && (cmd & RSX_METHOD_OLD_JUMP_OFFSET_MASK) == io) ||
			((cmd & RSX_METHOD_NEW_JUMP_CMD_MASK) == RSX_METHOD_NEW_JUMP_CMD && (cmd & RSX_METHOD_NEW_JUMP_OFFSET_MASK) == io);
		vd1_er::a_word(ea, cmd, self ? vd1_er::s_selfjump : vd1_er::s_words);
	}

	// vanillad1: X548.3 T2 (modes 3-4, Fast mode): the word run_FIFO just dispatched (its value as A read it) at io position io: the
	// lazy fences' early-read net ('w', moved here from read_unsafe so that no mode is tested per word there: run_FIFO tests its
	// own local) and the early-read check's copy (er: mode 4). The address as read_unsafe's m_args_ptr: the packet's first
	// argument plus the words since (vd1_er::a_packet, set by read() and the chains)
	static void vd1_t2_word(u32 io, u32 value, bool er)
	{
		const u32 ea = vd1_er::a_arg_ea(io);
		vd1_at::lz_net(ea, 4, 'w');
		if (er)
		{
			vd1_er::a_word(ea, value, vd1_er::s_words);
		}
	}

	// vanillad1: X548.3 T2 cut (t1_review.md finding 6): A at a watched self-jump in mode 2. T1 posted the hook's event (a full
	// ticket) at every spin; the hook (VKGSRender::vd1_sdsm_selfjump) acts only at a spin's first call (the timing's start;
	// the retire with sdsm on) and at the call that finds the word changed (the release): the calls between only stamp a time
	// nothing reads (m_vd1_sd_spin_last), and no label (the only writer of sdsm's state besides the hook) runs while A spins.
	// So A posts at the watch's first spin and when the compared word changes: the hook sees every call that does anything.
	// Only with sdsm's GPU path on (m_vd1_sdsm_on: set once in the backend's constructor, before any FIFO run; stock calls the
	// hook only then). spinning = A's own read of the word, the value the event's B reads at once on one thread.
	static void vd1_t1_selfjump(u32 ea, u32 cmp)
	{
		auto& a = vd1_ev::g_a;
		const bool spinning = vm::read32(ea) == cmp;
		if (a.sj_ea != ea || a.sj_cmp != cmp || a.sj_spinning != spinning)
		{
			a.sj_ea = ea;
			a.sj_cmp = cmp;
			a.sj_spinning = spinning;
			vd1_s2::post(vd1_ticket::event::selfjump, vd1_ev::selfjump_t{ ea, cmp });
		}
	}

	// vanillad1: X548.3 T2 step 0 (s2t_brief.md "T2, the threads", builder A's timers; vd1_events.h g_at): A's posting split,
	// ms a second each: the payload build (the posting handlers' own part), the carry (take_carry), the post's own work (on one
	// thread B's part inside the post taken out). A's own window (B's STREAM lines are cut at the flip): checked every 256th
	// FIFO run in mode 2, printed every 10 s.
	static void vd1_a_posting_log()
	{
		auto& at = vd1_ev::g_at;
		if ((++at.runs & 255) != 0) [[likely]]
		{
			return;
		}

		const u64 now = get_system_time();
		if (!at.t_last_us)
		{
			at.t_last_us = now;
			return;
		}

		if (now - at.t_last_us < 10'000'000)
		{
			return;
		}

		const f64 secs = static_cast<f64>(now - at.t_last_us) / 1e6;
		const f64 ms_tick = 1000. / static_cast<f64>(utils::get_tsc_freq());
		const auto scaled = [&](u64 tsc, u64 all, u64 timed) { return timed ? static_cast<f64>(tsc) * ms_tick / secs * static_cast<f64>(all) / static_cast<f64>(timed) : 0.; };
		const f64 payload = scaled(at.tsc_payload, at.calls_posting, at.calls_timed_posting);
		const f64 carry = scaled(at.tsc_carry, at.posts, at.post_timed);
		const f64 own = scaled(at.tsc_post_own, at.posts, at.post_timed);

		rsx_log.notice("vanillad1: STREAM 10s: SP80 mode %u; A's posting (A's own window, %.1f s): posts %.0f a second (%llu timed), handler calls %.0f a "
			"second (with a post %.0f a second, %llu of them timed), GET recorded %.0f a second; ms a second: the payload build %.2f + the carry %.2f + "
			"the post's own work %.2f = %.2f",
			vd1_halves::g_mode, secs, static_cast<f64>(at.posts) / secs, at.post_timed, static_cast<f64>(at.calls) / secs,
			static_cast<f64>(at.calls_posting) / secs, at.calls_timed_posting, static_cast<f64>(at.publishes) / secs, payload, carry, own,
			payload + carry + own);

		// vanillad1: X548.3 T2 (mode 3): A's own stops (vd1_athread.h): the fences by cause with their wait, the wait steps by kind,
		// the pauses, the push-buffer appends (immediate mode), the handlers given up at a stop
		if (vd1_ev::t2())
		{
			auto& st = vd1_at::g_stops;
			std::string fences;
			for (u32 k = 0; k < 32; k++)
			{
				if (st.fences[k])
				{
					fmt::append(fences, " %c %llu (%.2f ms a second)", static_cast<char>(k | 0x40), st.fences[k], static_cast<f64>(st.tsc_fence[k]) * ms_tick / secs);
				}
			}

			// vanillad1: X548.3 T2 review finding 12: the pausing threads' wait from the request to B's ack (vd1_athread.h g_pause_wait)
			auto& pw = vd1_at::g_pause_wait;
			const u64 pw_n = pw.n.exchange(0, std::memory_order_relaxed);
			const u64 pw_tsc = pw.tsc.exchange(0, std::memory_order_relaxed);
			const u64 pw_max = pw.tsc_max.exchange(0, std::memory_order_relaxed);

			rsx_log.notice("vanillad1: STREAM 10s: SP80 mode %u; A's stops: fences by cause:%s; wait steps: fence %llu, ring full %llu, reservation %llu, "
				"fetch %llu, argument %llu, semaphore %llu, loop top %llu; pauses %llu; push-buffer appends %llu; handlers given up %llu; "
				"pauses asked %llu, the request to B's ack %.2f ms a second (worst %.3f ms); frame fence: taken %llu (flattener live), taken %llu (behind), skipped %llu (settled)",
				vd1_halves::g_mode, fences.empty() ? " none" : fences.c_str(), st.waits[vd1_at::wait_fence], st.waits[vd1_at::wait_ring],
				st.waits[vd1_at::wait_resv], st.waits[vd1_at::wait_fetch], st.waits[vd1_at::wait_arg], st.waits[vd1_at::wait_sema],
				st.waits[vd1_at::wait_loop], st.pauses,
				st.push_appends, st.again,
				pw_n, static_cast<f64>(pw_tsc) * ms_tick / secs, static_cast<f64>(pw_max) * ms_tick, st.frame_taken, st.frame_behind, st.frame_skipped);
			st = {};

			// vanillad1: X548.3 T2 lazy (vd1_athread.h; t2lazy_builder.md): the pending list's line. Per cause: entries made (or,
			// lazy off, nothing: the old fences are in the stops line above), fenced at the post (a hooked NV308A word, a post
			// over the packet being read), fenced later at a read that overlapped one, and never fenced for; the acquires by the
			// entry their fence was for; the later fences by the read; the net's early reads (must be 0)
			auto& lz = vd1_at::g_lazy;
			std::string by_cause, q_by, by_site, early;
			for (u32 k = 0; k < 32; k++)
			{
				const char c = static_cast<char>(k | 0x40);
				if (c != 'Q' && (lz.sites[k] || lz.at_site[k] || lz.later[k]))
				{
					const u64 fenced = lz.at_site[k] + lz.later[k];
					fmt::append(by_cause, " %c %llu (at once %llu, later %llu, never %llu)", c, lz.sites[k], lz.at_site[k], lz.later[k],
						lz.sites[k] - std::min(lz.sites[k], fenced));
				}
				if (lz.q_by[k])
				{
					fmt::append(q_by, " %c %llu", c, lz.q_by[k]);
				}
				if (lz.by_site[k])
				{
					fmt::append(by_site, " %c %llu", c, lz.by_site[k]);
				}
			}
			for (u64 i = 0; i < std::min<u64>(lz.net_early, 3); i++)
			{
				fmt::append(early, "%s0x%08x+%u read at '%c' inside a '%c' write", i ? "; " : " (", lz.early_addr[i], lz.early_len[i], lz.early_site[i], lz.early_cause[i]);
			}
			if (lz.net_early)
			{
				early += ")";
			}

			rsx_log.notice("vanillad1: STREAM 10s: SP80 mode %u; A's lazy fences: %s, the net %s; entries by cause (fenced at once, later at a read, "
				"never):%s; acquires %llu, fenced %llu (for:%s); later fences by the read:%s; scans %llu; list high water %llu; overflow fences %llu; "
				"early reads (must be 0) %llu in %llu net scans%s",
				vd1_halves::g_mode, vd1_at::g_lz_on ? "lazy" : "off (every fence)", vd1_at::g_lz_net ? "on" : "off", by_cause.empty() ? " none" : by_cause.c_str(),
				lz.sites['Q' & 31], lz.at_site['Q' & 31], q_by.empty() ? " none" : q_by.c_str(), by_site.empty() ? " none" : by_site.c_str(), lz.slow,
				lz.high_water, lz.overflow, lz.net_early, lz.net_checks, early.c_str());
			lz = {};
			vd1_at::icut_log(secs); // vanillad1: X548.3 T2 (e): A's I-cut and Q-pass line (vd1_athread.cpp)
		}

		at = {};
		at.t_last_us = now;
	}

	// vanillad1: X548.3 T1: exec_position is not a member of rsx::thread and the label batch's members are protected there
	// (RSXThread.h is neither T1 builder's file): reached through member pointers named in a derived class (never built)
	struct vd1_label_access : thread
	{
		static void flush(thread* t, char why)
		{
			if (t->*(&vd1_label_access::m_vd1_label_open))
			{
				t->*(&vd1_label_access::m_vd1_flush_why) = why;
				(t->*(&vd1_label_access::vd1_label_flush))();
			}
		}
	};

	// B's halves (ctx = B's context)
	void vd1_ev::exec_selfjump(context* ctx, const selfjump_t& p)
	{
		thread* const rthr = ctx->rsxthr;

		// vanillad1: sdsm on the GPU (X301.2): the backend times sdsm's self-jump and may finish the job here (it zeroes the
		// block); stock's test (only while sdsm's GPU path is on: B's flag) and the word compared at the hook's moment
		if (rthr->m_vd1_sdsm_on)
		{
			rthr->vd1_sdsm_selfjump(p.ea, vm::read32(p.ea) == p.cmp);
		}
	}

	void vd1_ev::exec_position(context* ctx, const position_t& p)
	{
		// GET came with the carry (apply_carry, before this); the label batch: flushed if B has one open (stock's test)
		if (p.flags & position_label)
		{
			vd1_label_access::flush(ctx->rsxthr, static_cast<char>(p.why));
		}
	}

	// vanillad1: X548.3 T2 (mode 3; vd1_athread.h fence): B reached A's fence: every event before it has run (B runs them one
	// after another), GET came with the carry; the label batch flushed if A asked; then A may go on
	void vd1_ev::exec_fence(context* ctx, const fence_t& p)
	{
		if (p.flags & position_label)
		{
			vd1_label_access::flush(ctx->rsxthr, static_cast<char>(p.why));
		}

		vd1_at::g_fence_done.store(u64{p.seq_lo} | (u64{p.seq_hi} << 32), std::memory_order_release);
	}
}

extern void mov_rdata(spu_rdata_t& _dst, const spu_rdata_t& _src);
extern bool cmp_rdata(const spu_rdata_t& _lhs, const spu_rdata_t& _rhs);

namespace rsx
{
	namespace FIFO
	{
		FIFO_control::FIFO_control(::rsx::thread* pctrl)
		{
			m_thread = pctrl;
			m_ctrl = pctrl->ctrl;
			m_iotable = &pctrl->iomap_table;
		}

		u32 FIFO_control::translate_address(u32 address) const
		{
			return m_iotable->get_addr(address);
		}

		void FIFO_control::sync_get() const
		{
			if (vd1_ev::t1()) [[unlikely]]
			{
				vd1_ev::a_publish(m_internal_get); // vanillad1: X548.3 T1: B publishes it at the next ticket (the carry)
				return;
			}

			m_ctrl->get.release(m_internal_get);
		}

		void FIFO_control::restore_state(u32 cmd, u32 count)
		{
			m_cmd = cmd;
			m_command_inc = ((m_cmd & RSX_METHOD_NON_INCREMENT_CMD_MASK) == RSX_METHOD_NON_INCREMENT_CMD) ? 0 : 4;
			m_remaining_commands = count;
			m_internal_get = m_ctrl->get - 4;
			m_args_ptr = m_iotable->get_addr(m_internal_get);
			m_command_reg = (m_cmd & 0xffff) + m_command_inc * (((m_cmd >> 18) - count) & 0x7ff) - m_command_inc;
		}

		void FIFO_control::inc_get(bool wait)
		{
			m_internal_get += 4;

			if (wait && read_put<false>() == m_internal_get)
			{
				// NOTE: Only supposed to be invoked to wait for a single arg on command[0] (4 bytes)
				// Wait for put to allow us to procceed execution
				sync_get();
				invalidate_cache();

				if (vd1_ev::t1()) [[unlikely]]
				{
					vd1_t1_idle_marker(false, 'W'); // vanillad1: X548.3 T1: A waits for the game's argument: GET to B first (stock: no label flush here); T2 cut: a stop
				}

				// vanillad1: X548.1 instruments: waiting for a packet's argument to be put is an empty command list
				rsx::vd1_wait::scope vd1_ws(rsx::vd1_wait::k_empty, 0, rsx::vd1_wait::m_spin);

				while (read_put() == m_internal_get && !Emu.IsStopped())
				{
					if (vd1_ev::t2()) [[unlikely]]
					{
						// vanillad1: X548.3 T2 (mode 3): A is not the cpu thread: its own wait (a pause parks A here; B acks it)
						if (!vd1_at::a_wait_step(vd1_at::wait_arg))
						{
							break;
						}
						continue;
					}

					m_thread->cpu_wait({});
				}
			}
		}

		template <bool Full>
		inline u32 FIFO_control::read_put() const
		{
			if constexpr (!Full)
			{
				return m_ctrl->put & ~3;
			}
			else
			{
				if (u32 put = m_ctrl->put; (put & 3) == 0) [[likely]]
				{
					return put;
				}

				return m_ctrl->put.and_fetch(~3);
			}
		}

		std::pair<bool, u32> FIFO_control::fetch_u32(u32 addr)
		{
			if (addr - m_cache_addr >= m_cache_size)
			{
				const u32 put = read_put();

				if (put == addr)
				{
					return {false, FIFO_EMPTY};
				}

				m_cache_addr = addr & -128;

				const u32 addr1 = m_iotable->get_addr(m_cache_addr);

				if (addr1 == umax)
				{
					m_cache_size = 0;
					return {false, FIFO_ERROR};
				}

				m_cache_size = std::min<u32>((put | 0x7f) - m_cache_addr, u32{sizeof(m_cache)} - 1) + 1;

				if (0x100000 - (m_cache_addr & 0xfffff) < m_cache_size)
				{
					// Check if memory layout changes in the next 1MB page boundary
					if ((addr1 >> 20) + 1 != (m_iotable->get_addr(m_cache_addr + 0x100000) >> 20))
					{
						// Trim cache as needed if memory layout changes
						m_cache_size = 0x100000 - (m_cache_addr & 0xfffff);
					}
				}

				// Make mask of cache lines to fetch
				u8 to_fetch = static_cast<u8>((1u << (m_cache_size / 128)) - 1);

				if (addr < put && put < m_cache_addr + m_cache_size)
				{
					// Adjust to knownly-prepared FIFO buffer bounds
					m_cache_size = put - m_cache_addr;
				}

				// vanillad1: X548.3 T2 lazy (vd1_athread.h): the refill is A's read (the cache is then A's snapshot, as stock's); the
				// range stays watched as the open packet all the same (DMERGE's copy, nv4097.cpp, reads memory at the position)
				if (vd1_ev::t2()) [[unlikely]]
				{
					vd1_at::lz_check(addr1, m_cache_size, 'F');
					vd1_at::lz_packet(addr1, m_cache_size);
				}

				// Atomic FIFO debug options
				const bool force_cache_fill = g_cfg.core.rsx_fifo_accuracy == rsx_fifo_mode::atomic_ordered;
				const bool strict_fetch_ordering = g_cfg.core.rsx_fifo_accuracy >= rsx_fifo_mode::atomic_ordered;

				rsx::reservation_lock<true, 1> rsx_lock(addr1, m_cache_size, true);
				const auto src = vm::_ptr<spu_rdata_t>(addr1);

				u64 start_time = 0;
				u32 bytes_read = 0;

				// Find the next set bit after every iteration
				for (int i = 0;; i = (std::countr_zero<u32>(std::rotl<u8>(to_fetch, 0 - i - 1)) + i + 1) % 8)
				{
					// If a reservation is being updated, try to load another
					const auto& res = vm::reservation_acquire(addr1 + i * 128);
					const u64 time0 = res;

					if (!(time0 & 127))
					{
						mov_rdata(m_cache[i], src[i]);

						if (time0 == res && cmp_rdata(m_cache[i], src[i]))
						{
							// The fetch of the cache line content has been successful, unset its bit
							to_fetch &= ~(1u << i);

							if (!to_fetch)
							{
								break;
							}

							bytes_read += 128;
							continue;
						}
					}

					if (!start_time)
					{
						if (bytes_read >= 256 && !force_cache_fill)
						{
							// Cut our losses if we have something to work with.
							// This is the first time falling out of the reservation loop above, so we have clean data with no holes.
							m_cache_size = bytes_read;
							break;
						}

						start_time = get_system_time();
					}

					auto now = get_system_time();
					if (now - start_time >= 50u)
					{
						if (m_thread->is_stopped())
						{
							return {};
						}

						if (vd1_ev::t2()) [[unlikely]]
						{
							// vanillad1: X548.3 T2 (mode 3): A's own wait (as the stock thread's cpu_wait here: a pause parks A, the lock held)
							if (!vd1_at::a_wait_step(vd1_at::wait_fetch))
							{
								return {};
							}
						}
						else
						{
							m_thread->cpu_wait({});
						}

						const auto then = std::exchange(now, get_system_time());
						start_time = now;
						m_thread->performance_counters.idle_time += now - then;
					}
					else
					{
						busy_wait(200);
					}

					if (strict_fetch_ordering)
					{
						i = (i - 1) % 8;
					}
				}

				// vanillad1: X548.3 T2 early-read (vd1_earlyread.h; mode 4): the refill is A's read of these words (served from the cache
				// later): A's snapshot copied, at the position of the refill. Only from the word asked for up to put (the line's words
				// before it are consumed, GET may have passed them; past put the game has not written yet); put behind it (the ring
				// wrapped): that word only
				if (vd1_ev::t2() && vd1_er::on()) [[unlikely]]
				{
					const u32 from = addr - m_cache_addr;
					const u32 to = put > addr ? std::min<u32>(put - m_cache_addr, m_cache_size) : from + 4;
					if (to > from && to <= m_cache_size)
					{
						vd1_er::a_bytes(addr1 + from, reinterpret_cast<const u8*>(&m_cache[0][0]) + from, to - from, vd1_er::s_cache);
					}
				}
			}

			const auto ret = read_from_ptr_unsafe<be_t<u32>>(+m_cache[0], addr - m_cache_addr);
			return {true, ret};
		}

		void FIFO_control::set_get(u32 get, u32 spin_cmd)
		{
			invalidate_cache();

			// vanillad1: X548.3 T1 (mode 2): the self-jump test on A's own GET (q2's trap at this line: the published GET lags A
			// by up to a ticket), and B publishes the new one at the next ticket (the carry)
			if (vd1_ev::t1()) [[unlikely]]
			{
				if (spin_cmd && vd1_ev::g_a.get == get)
				{
					m_memwatch_addr = get;
					m_memwatch_cmp = spin_cmd;
					return;
				}

				vd1_ev::a_publish(m_internal_get = get);
				m_remaining_commands = 0;
				return;
			}

			if (spin_cmd && m_ctrl->get == get)
			{
				m_memwatch_addr = get;
				m_memwatch_cmp = spin_cmd;
				return;
			}

			// Update ctrl registers
			m_ctrl->get.release(m_internal_get = get);
			m_remaining_commands = 0;
		}

		std::span<const u32> FIFO_control::get_current_arg_ptr(u32 length_in_words) const
		{
			if (!length_in_words)
			{
				// This means the caller is doing something stupid
				rsx_log.error("Invalid access to FIFO args data, requested length = 0");
				return {};
			}

			if (g_cfg.core.rsx_fifo_accuracy)
			{
				// Return a pointer to the cache storage with confined access
				const u32 cache_offset_in_words = (m_internal_get - m_cache_addr) / 4;
				const u32 cache_size_in_words = m_cache_size / 4;
				return {reinterpret_cast<const u32*>(&m_cache) + cache_offset_in_words, cache_size_in_words - cache_offset_in_words};
			}

			// Return a raw pointer to contiguous memory
			constexpr u32 _1M = 0x100000;
			const u32 size = length_in_words * sizeof(u32);
			const u32 from = m_iotable->get_addr(m_internal_get);

			if (vd1_ev::t2()) [[unlikely]]
			{
				vd1_at::lz_net(from, size, 'a'); // vanillad1: X548.3 T2 lazy: the early-read net (a handler's span of the packet)
				if (vd1_er::on())
				{
					vd1_er::a_span(from, size, vd1_er::s_span); // vanillad1: X548.3 T2 early-read: the handler reads it right after
				}
			}

			for (u32 remaining = size, addr = m_internal_get, ptr = from; remaining > 0;)
			{
				const u32 next_block = utils::align(addr + 1, _1M);
				const u32 available = (next_block - addr);
				if (remaining <= available)
				{
					return { static_cast<const u32*>(vm::base(from)), length_in_words };
				}

				remaining -= available;
				const u32 next_ptr = m_iotable->get_addr(next_block);
				if (next_ptr != (ptr + available))
				{
					return { static_cast<const u32*>(vm::base(from)), (size - remaining) / sizeof(u32)};
				}

				ptr = next_ptr;
				addr = next_block;
			}

			fmt::throw_exception("Unreachable");
		}

		bool FIFO_control::read_unsafe(register_pair& data)
		{
			// Fast read with no processing, only safe inside a PACKET_BEGIN+count block
			if (m_remaining_commands)
			{
				bool ok{};
				u32 arg = 0;

				if (g_cfg.core.rsx_fifo_accuracy) [[ unlikely ]]
				{
					std::tie(ok, arg) = fetch_u32(m_internal_get + 4);

					if (!ok)
					{
						if (arg == FIFO_ERROR)
						{
							m_thread->recover_fifo();
						}

						return false;
					}
				}
				else
				{
					if (m_internal_get + 4 == read_put<false>())
					{
						return false;
					}

					m_args_ptr += 4;
					// vanillad1: X548.3 T2 review (s2t_brief.md (d)): the lazy net's word check that stood here (a mode load every word)
					// is run_FIFO's now, on its run's local (vd1_t2_word)
					arg = vm::read32(m_args_ptr);
				}

				m_internal_get += 4;

				m_command_reg += m_command_inc;

				--m_remaining_commands;

				data.set(m_command_reg, arg);
				return true;
			}

			m_internal_get += 4;
			return false;
		}

		// Optimization for methods which can be batched together
		// Beware, can be easily misused
		bool FIFO_control::skip_methods(u32 count)
		{
			if (m_remaining_commands > count)
			{
				m_command_reg += m_command_inc * count;
				m_remaining_commands -= count;
				m_internal_get += 4 * count;
				m_args_ptr += 4 * count;
				return true;
			}

			m_internal_get += 4 * m_remaining_commands;
			m_remaining_commands = 0;
			return false;
		}

		void FIFO_control::abort()
		{
			m_remaining_commands = 0;
		}

		void FIFO_control::read(register_pair& data)
		{
			if (m_remaining_commands)
			{
				// Previous block aborted to wait for PUT pointer
				if (!read_unsafe(data))
				{
					// failed reads leave data unchanged
					data.reg = FIFO_EMPTY;
				}

				return;
			}

			// vanillad1 selfjump (L20.2.2): how long RSX has spun on the jump-to-self at s_spin_get
			static u32 s_spin_get = umax;
			static u64 s_spin_since = 0;

			if (m_memwatch_addr)
			{
				if (m_internal_get == m_memwatch_addr)
				{
					if (const u32 addr = m_iotable->get_addr(m_memwatch_addr); addr + 1)
					{
						// vanillad1: X548.3 T2 lazy (vd1_athread.h): the watched word and the one after it (both read below)
						if (vd1_ev::t2()) [[unlikely]]
						{
							vd1_at::lz_check(addr, 8, 'W');
						}

						// vanillad1: sdsm on the GPU (X301.2): the backend times sdsm's self-jump and may finish the job here (it zeroes the block)
						if (vd1_ev::t1()) [[unlikely]]
						{
							// vanillad1: X548.3 T1 (mode 2): B runs the hook (vd1_ev::exec_selfjump); T2 cut: only with sdsm's GPU path
							// on (a constant since the backend's constructor), at the watch's first spin and when the word changes
							if (m_thread->m_vd1_sdsm_on)
							{
								vd1_t1_selfjump(addr, m_memwatch_cmp);
							}
						}
						else if (m_thread->m_vd1_sdsm_on)
						{
							vd1_s2::sync(vd1_ticket::event::selfjump); // vanillad1: X548.3 S2.1: the hook is back-half work (mode 1 only)
							m_thread->vd1_sdsm_selfjump(addr, vm::read32(addr) == m_memwatch_cmp);
						}

						if (vm::read32(addr) == m_memwatch_cmp)
						{
							// vanillad1 selfjump: a self-jump the game never re-pointed while commands are queued
							// past it (put far away, a NOP after it) deadlocks Destiny (BLUS31181): its job thread
							// waits for a fence the GPU writes behind the jump. After 2 s, go on at get + 4, which is
							// what the missing edit does. The normal idle has put right behind the jump.
							const u64 now = get_system_time();

							if (s_spin_get != m_memwatch_addr)
							{
								s_spin_get = m_memwatch_addr;
								s_spin_since = now;
							}

							const u32 put = read_put();

							if (now - s_spin_since < 2'000'000 || put == m_memwatch_addr || put - m_memwatch_addr - 1 < 0x200u || vm::read32(addr + 4) != 0)
							{
								// Still spinning in place
								m_vd1_spin_ea = addr; // vanillad1: X548.1 instruments: run_FIFO books the spin to this self-jump
								data.reg = FIFO_EMPTY;
								return;
							}

							// vanillad1: X548.3 T2 (mode 3): the break is A's only after B drained (q2: "A after B drained"): B may still
							// hold work the game waits for (a label behind the jump's marker); a fence, then the word read again: changed
							// = the game moved on (no break; the next read follows it), else the break as stock
							if (vd1_ev::t2()) [[unlikely]]
							{
								if (!vd1_at::fence('J', true) || vm::read32(addr) != m_memwatch_cmp)
								{
									data.reg = FIFO_EMPTY;
									return;
								}
							}

							rsx_log.error("vanillad1 selfjump: RSX spun %.1fs on a jump-to-self at io 0x%x (ea 0x%x, cmd 0x%x) with put 0x%x; continuing at io 0x%x",
								(now - s_spin_since) / 1'000'000., m_memwatch_addr, addr, m_memwatch_cmp, put, m_memwatch_addr + 4);

							m_thread->vd1_label_stall_dump(m_memwatch_addr, put); // vanillad1: label safety (X421)

							invalidate_cache();
							if (vd1_ev::t1()) [[unlikely]]
							{
								vd1_ev::a_publish(m_internal_get = m_memwatch_addr + 4); // vanillad1: X548.3 T1: B publishes it (the carry)
							}
							else
							{
								m_ctrl->get.release(m_internal_get = m_memwatch_addr + 4);
							}
							m_remaining_commands = 0;
						}
					}
				}

				s_spin_get = umax;
				m_memwatch_addr = 0;
				m_memwatch_cmp = 0;
				vd1_ev::g_a.sj_ea = 0; // vanillad1: X548.3 T2 cut: the watch is over (mode 2's next watch posts its first spin; one store a watch's end in every mode)
			}

			if (!g_cfg.core.rsx_fifo_accuracy) [[ likely ]]
			{
				const u32 put = read_put();

				if (put == m_internal_get)
				{
					// Nothing to do
					data.reg = FIFO_EMPTY;
					return;
				}

				if (const u32 addr = m_iotable->get_addr(m_internal_get); addr + 1)
				{
					if (vd1_ev::t2()) [[unlikely]]
					{
						vd1_at::lz_check(addr, 4, 'F'); // vanillad1: X548.3 T2 lazy: a pending B write over the header waits for B
						m_cmd = vm::read32(addr);
						vd1_er_header(addr, m_cmd, m_internal_get); // vanillad1: X548.3 T2 early-read (mode 4)
					}
					else
					{
						m_cmd = vm::read32(addr);
					}
				}
				else
				{
					data.reg = FIFO_ERROR;
					return;
				}
			}
			else
			{
				if (auto [ok, arg] = fetch_u32(m_internal_get); ok)
				{
					m_cmd = arg;
				}
				else
				{
					data.reg = arg;
					return;
				}
			}

			if (m_cmd & RSX_METHOD_NON_METHOD_CMD_MASK) [[unlikely]]
			{
				if ((m_cmd & RSX_METHOD_OLD_JUMP_CMD_MASK) == RSX_METHOD_OLD_JUMP_CMD ||
					(m_cmd & RSX_METHOD_NEW_JUMP_CMD_MASK) == RSX_METHOD_NEW_JUMP_CMD ||
					(m_cmd & RSX_METHOD_CALL_CMD_MASK) == RSX_METHOD_CALL_CMD ||
					(m_cmd & RSX_METHOD_RETURN_MASK) == RSX_METHOD_RETURN_CMD)
				{
					// Flow control, stop reading
					data.reg = m_cmd;
					return;
				}

				// Malformed command, optional recovery
				data.reg = FIFO_ERROR;
				return;
			}

			ensure(!m_remaining_commands);
			const u32 count = (m_cmd >> 18) & 0x7ff;

			if (!count)
			{
				if (vd1_ev::t1()) [[unlikely]]
				{
					vd1_ev::a_publish(m_internal_get += 4); // vanillad1: X548.3 T1: B publishes it at the next ticket (the carry)
				}
				else
				{
					m_ctrl->get.release(m_internal_get += 4);
				}
				data.reg = FIFO_NOP;
				return;
			}

			if (count > 1)
			{
				// Set up readback parameters
				m_command_reg = m_cmd & 0xfffc;
				m_command_inc = ((m_cmd & RSX_METHOD_NON_INCREMENT_CMD_MASK) == RSX_METHOD_NON_INCREMENT_CMD) ? 0 : 4;
				m_remaining_commands = count - 1;
			}

			if (g_cfg.core.rsx_fifo_accuracy)
			{
				m_internal_get += 4;

				auto [ok, arg] = fetch_u32(m_internal_get);

				if (!ok)
				{
					// Optional recovery
					if (arg == FIFO_ERROR)
					{
						data.reg = FIFO_ERROR;
					}
					else
					{
						data.reg = FIFO_EMPTY;
						m_command_reg = m_cmd & 0xfffc;
						m_remaining_commands++;
					}

					return;
				}

				data.set(m_cmd & 0xfffc, arg);
				return;
			}

			inc_get(true); // Wait for data block to become available

			// Validate the args ptr if the command attempts to read from it
			m_args_ptr = m_iotable->get_addr(m_internal_get);
			if (m_args_ptr == umax) [[unlikely]]
			{
				// Optional recovery
				data.reg = FIFO_ERROR;
				return;
			}

			// vanillad1: X548.3 T2 lazy (vd1_athread.h): the packet's argument words (read_unsafe reads them linearly from here):
			// one decision for all of them, then a post over them before they are read fences at once (lz_packet)
			if (vd1_ev::t2()) [[unlikely]]
			{
				vd1_at::lz_check(m_args_ptr, 4 * count, 'F');
				vd1_at::lz_packet(m_args_ptr, 4 * count);
				vd1_er::a_packet(m_args_ptr, m_internal_get); // vanillad1: X548.3 T2: the words' addresses for run_FIFO's word check
			}

			data.set(m_cmd & 0xfffc, vm::read32(m_args_ptr));
		}

		// vanillad1: X527.17 FCHAIN (live SP18): read()'s path for a plain method packet in Fast mode (the caller checks the mode),
		// step for step: the same put read (read_put<true>, which also clears put's low bits as read() does), the same
		// translations and loads. Called only with no packet open (m_remaining_commands == 0, get at the next header). Every
		// case read() treats otherwise is declined, and so is a packet whose words reach put (read() would wait in inc_get
		// or stop inside the packet): put - get > 4 * count is exactly "no word of it is at put" (put is 4-aligned).
		u32 FIFO_control::vd1_chain(register_pair& data, bool commit, u32& count)
		{
			if (m_memwatch_addr)
			{
				return vd1_chain_memwatch;
			}

			const u32 put = read_put();

			if (put == m_internal_get)
			{
				return vd1_chain_empty;
			}

			const u32 addr = m_iotable->get_addr(m_internal_get);

			if (addr == umax)
			{
				return vd1_chain_unmapped;
			}

			if (vd1_ev::t2()) [[unlikely]]
			{
				vd1_at::lz_check(addr, 4, 'F'); // vanillad1: X548.3 T2 lazy (vd1_athread.h): as read()'s header
			}

			const u32 cmd = vm::read32(addr);

			if (cmd & RSX_METHOD_NON_METHOD_CMD_MASK)
			{
				return vd1_chain_flow;
			}

			count = (cmd >> 18) & 0x7ff;

			if (!count)
			{
				return vd1_chain_nop;
			}

			if (put - m_internal_get <= 4 * count)
			{
				return vd1_chain_bounds;
			}

			const u32 args = m_iotable->get_addr(m_internal_get + 4);

			if (args == umax)
			{
				return vd1_chain_unmapped;
			}

			// vanillad1: X548.3 T2 lazy (vd1_athread.h): as read()'s argument words; taken, the packet A reads next
			if (vd1_ev::t2()) [[unlikely]]
			{
				vd1_at::lz_check(args, 4 * count, 'F');
				if (commit)
				{
					vd1_at::lz_packet(args, 4 * count);
					// vanillad1: X548.3 T2 early-read (mode 4): the header A read above, taken now (nothing posted in between); the words'
					// addresses for run_FIFO's word check
					vd1_er_header(addr, cmd, m_internal_get);
					vd1_er::a_packet(args, m_internal_get + 4);
				}
			}

			if (!commit)
			{
				data.set(cmd & 0xfffc, vm::read32(args));
				return vd1_chain_ok;
			}

			// What read() leaves: m_cmd, the readback parameters when count > 1, get past the header, the args pointer
			m_cmd = cmd;

			if (count > 1)
			{
				m_command_reg = m_cmd & 0xfffc;
				m_command_inc = ((m_cmd & RSX_METHOD_NON_INCREMENT_CMD_MASK) == RSX_METHOD_NON_INCREMENT_CMD) ? 0 : 4;
				m_remaining_commands = count - 1;
			}

			m_internal_get += 4;
			m_args_ptr = args;
			data.set(m_cmd & 0xfffc, vm::read32(m_args_ptr));
			return vd1_chain_ok;
		}

		// vanillad1: X527.17e TIGHT (live SP30): vd1_chain's steps with the put the caller read last. A packet that lies before
		// that put is valid to read (the producer wrote it before it published that put, and cannot have overwritten it:
		// it waits for get, which has not passed it); only when a packet would reach the kept put is put read again (the
		// same read_put<true> read() uses), and the stock rule applied to the fresh value. So the same packets are taken
		// and declined as by vd1_chain, with one load of the shared control line a run instead of one a packet.
		u32 FIFO_control::vd1_chain_cached(register_pair& data, bool commit, u32& count, u32& put, u64& rereads)
		{
			if (m_memwatch_addr)
			{
				return vd1_chain_memwatch;
			}

			if (put == m_internal_get)
			{
				put = read_put();
				rereads++;
				if (put == m_internal_get)
				{
					return vd1_chain_empty;
				}
			}

			const u32 addr = m_iotable->get_addr(m_internal_get);

			if (addr == umax)
			{
				return vd1_chain_unmapped;
			}

			if (vd1_ev::t2()) [[unlikely]]
			{
				vd1_at::lz_check(addr, 4, 'F'); // vanillad1: X548.3 T2 lazy (vd1_athread.h): as read()'s header
			}

			const u32 cmd = vm::read32(addr);

			if (cmd & RSX_METHOD_NON_METHOD_CMD_MASK)
			{
				return vd1_chain_flow;
			}

			count = (cmd >> 18) & 0x7ff;

			if (!count)
			{
				return vd1_chain_nop;
			}

			if (put - m_internal_get <= 4 * count)
			{
				put = read_put();
				rereads++;
				if (put - m_internal_get <= 4 * count)
				{
					return vd1_chain_bounds;
				}
			}

			const u32 args = m_iotable->get_addr(m_internal_get + 4);

			if (args == umax)
			{
				return vd1_chain_unmapped;
			}

			// vanillad1: X548.3 T2 lazy (vd1_athread.h): as read()'s argument words; taken, the packet A reads next
			if (vd1_ev::t2()) [[unlikely]]
			{
				vd1_at::lz_check(args, 4 * count, 'F');
				if (commit)
				{
					vd1_at::lz_packet(args, 4 * count);
					// vanillad1: X548.3 T2 early-read (mode 4): the header A read above, taken now (nothing posted in between); the words'
					// addresses for run_FIFO's word check
					vd1_er_header(addr, cmd, m_internal_get);
					vd1_er::a_packet(args, m_internal_get + 4);
				}
			}

			if (!commit)
			{
				data.set(cmd & 0xfffc, vm::read32(args));
				return vd1_chain_ok;
			}

			m_cmd = cmd;

			if (count > 1)
			{
				m_command_reg = m_cmd & 0xfffc;
				m_command_inc = ((m_cmd & RSX_METHOD_NON_INCREMENT_CMD_MASK) == RSX_METHOD_NON_INCREMENT_CMD) ? 0 : 4;
				m_remaining_commands = count - 1;
			}

			m_internal_get += 4;
			m_args_ptr = args;
			data.set(m_cmd & 0xfffc, vm::read32(m_args_ptr));
			return vd1_chain_ok;
		}

		// vanillad1: flatten repeat draws (P8): VANILLAD1_FLATTEN=1 keeps the flattener open across the game's constant
		// uploads between two draws of one mesh (the game instances by hand)
		bool vd1_flatten_enabled()
		{
			static const bool s_on = []()
			{
				const char* env = std::getenv("VANILLAD1_FLATTEN");
				const bool on = env && (*env == '1' || *env == '2');
				if (on) rsx_log.notice("vanillad1: FIFO flattener keeps repeat draws open (VANILLAD1_FLATTEN=%s)", env);
				return on;
			}();
			return s_on;
		}

		bool vd1_flatten_log()
		{
			static const bool s_log = []() { const char* env = std::getenv("VANILLAD1_FLATTEN"); return env && *env == '2'; }();
			return s_log;
		}

		u32 vd1_flatten_max()
		{
			static const u32 s_max = []()
			{
				const char* env = std::getenv("VANILLAD1_FLATTEN_MAX");
				const u32 n = env ? static_cast<u32>(std::strtoul(env, nullptr, 10)) : 0u;
				if (n) rsx_log.notice("vanillad1: FIFO flattener runs limited to %u draws (VANILLAD1_FLATTEN_MAX)", n);
				return n;
			}();
			return s_max;
		}

		bool vd1_flatten_off(char what)
		{
			static const std::string s_off = []()
			{
				const char* env = std::getenv("VANILLAD1_FLATTEN_OFF");
				if (env && *env) rsx_log.notice("vanillad1: FIFO flattener pieces off: %s (VANILLAD1_FLATTEN_OFF)", env);
				return env ? std::string(env) : std::string();
			}();
			return s_off.find(what) != std::string::npos;
		}

		// vanillad1: X527.17h DMERGE (live SP40). The game draws ~70 % of a frame as runs of draws that differ from the draw before
		// only in transform constants, the draw range, the index address or vertex offsets (re/notes/X527.17/draw_merge.md). RPCS3
		// can draw such a run as ONE clause: the flattener keeps the clause open across the END (FIFO_DRAW_BARRIER), the RSX stays
		// "in begin/end", so the handlers of constant data (set_transform_constant), the constant load and the vertex data
		// offsets / bases turn the writes into execution barriers (push_draw_parameter_change), each draw becomes its own pass,
		// and the backend draws the passes one after another with the barriers applied in order between them (emit_geometry,
		// execute_pipeline_dependencies): the same draws, in the same order, with the same values; what is saved is the per-draw
		// walk of rsx::thread::end / VKGSRender::end. The rules that keep it exact:
		// - a run goes on only if an execution barrier came since the END: every chained draw then starts its own pass (no draw
		//   is merged into, reordered within or dropped as a duplicate of the previous draw's ranges);
		// - between the END and the next BEGIN only: transform constant data; the constant load (a changed value is a barrier,
		//   replayed into the right register: stage 1); vertex data array offsets and the vertex data base offset / index
		//   (barriers); the index array address / DMA and any register without a handler only when rewritten with the value it
		//   holds (no effect: dropped); INVALIDATE_* (stock ignores them). Anything else ends the run first (the clause is drawn
		//   before that command is decoded), counted by kind;
		// - the same primitive as the run's; at most vd1m_run_cap draws; the run's FIFO span at most vd1m_span_cap bytes;
		// - stage 1's fixes: the constant-load replay register and patch_transform_constants' window (P8's device loss).
		// SP40=3 keeps only constant data (a changed load or vertex offset ends the run): the safer first stage to try.
		// SP40=4 (X527.17k) = 1 + a changed index array address or DMA / type as a barrier (nv4097 vd1_set_index_array defers it
		// in an SP40 clause; the replay sets the registers before the subdraw; get_raw_index_array and the visitor read them
		// per subdraw, so each subdraw uploads and binds its own indices, as a separate draw does; no instancing).
		// X527.17j, agent 20's review (re/notes/X527.20/review_sp40.md):
		// - 2: an SP40 clause copies its constant words (draw_call.cpp vd1_insert_constants_copy), never read from the FIFO again;
		// - 3: once a load / vertex change is deferred in the open clause, those 19 registers hold old values (the handler rolls
		//   them back): a write of one is then never dropped, and constant data end the run unless the packet fits under both
		//   the old and the pending load (set_transform_constant clamps with the old one);
		// - 4: one clause, one draw kind: a chained draw with the other DRAW_* draws the clause first (EMIT_BARRIER);
		// - 5: a BEGIN chains only if the open clause really ends in a barrier's empty range (a write the handler dropped, out
		//   of range, inserted none: the draw would join the pass before, or be dropped as a duplicate).
		constexpr u32 vd1m_run_cap = 64;
		constexpr u32 vd1m_span_cap = 256 * 1024;
		constexpr u32 vd1m_load_fits = 460; // (load + id) * 4 + count + sub <= load * 4 + 32 <= 468 * 4 (set_transform_constant::impl)

		static bool vd1m_is_param(u32 reg)
		{
			return reg == NV4097_SET_TRANSFORM_CONSTANT_LOAD ||
				(reg >= NV4097_SET_VERTEX_DATA_ARRAY_OFFSET && reg < NV4097_SET_VERTEX_DATA_ARRAY_OFFSET + 16) ||
				reg == NV4097_SET_VERTEX_DATA_BASE_OFFSET || reg == NV4097_SET_VERTEX_DATA_BASE_INDEX;
		}

		enum vd1m_kind : u32
		{
			vd1m_k_drop,        // no effect: removed from the FIFO
			vd1m_k_constants,   // constant data: a barrier
			vd1m_k_load,        // a changed constant load: a barrier (SP40=1)
			vd1m_k_vertex,      // a changed vertex data offset / base: a barrier (SP40=1)
			vd1m_k_index,       // breakers from here on
			vd1m_k_format,
			vd1m_k_program,
			vd1m_k_texture,
			vd1m_k_state,
			vd1m_k_count
		};

		enum vd1m_reason : u32
		{
			vd1m_r_primitive = vd1m_k_count, vd1m_r_no_barrier, vd1m_r_run_cap, vd1m_r_span_cap, vd1m_r_draw_kind, vd1m_r_count
		};

		struct vd1m_stats_t
		{
			u64 blocks = 0, absorbed = 0, absorbed_constants_only = 0, runs = 0, longest = 0;
			u64 why[vd1m_r_count] = {};
			u64 last_us = 0;
			// SP40=2's own tracking of the stream (the flattener's for 1 / 3)
			bool between = false, barrier = false, needs_full = false;
			u32 breaker = 0, prim = 0, run = 0, run_pos = 0;
			bool held = false, load_held = false; // X527.17j review 3 / 4, as the flattener's
			u32 load_value = 0, load_old = 0, draw_reg = 0;
			// X527.17k: BEGINs 1 refuses for an index array change alone that 4 would chain (1's runs and caps); breaker4 = the
			// gap's first breaker other than the index array
			u64 with_index = 0;
			u32 breaker4 = 0;
		};

		vd1m_stats_t g_vd1m;

		u32 vd1m_mode()
		{
			return vd1::live(vd1::lf::SP40);
		}

		static u32 vd1m_classify(u32 reg, u32 value, const u32* regs)
		{
			if (reg >= NV4097_SET_TRANSFORM_CONSTANT && reg < NV4097_SET_TRANSFORM_CONSTANT + 32)
			{
				return vd1m_k_constants;
			}

			const bool same = regs[reg] == value;

			if (reg == NV4097_SET_TRANSFORM_CONSTANT_LOAD)
			{
				return same ? vd1m_k_drop : vd1m_k_load;
			}

			if ((reg >= NV4097_SET_VERTEX_DATA_ARRAY_OFFSET && reg < NV4097_SET_VERTEX_DATA_ARRAY_OFFSET + 16) ||
				reg == NV4097_SET_VERTEX_DATA_BASE_OFFSET || reg == NV4097_SET_VERTEX_DATA_BASE_INDEX)
			{
				return same ? vd1m_k_drop : vd1m_k_vertex;
			}

			if (reg == NV4097_SET_INDEX_ARRAY_ADDRESS || reg == NV4097_SET_INDEX_ARRAY_DMA)
			{
				return same ? vd1m_k_drop : vd1m_k_index;
			}

			if (same && !rsx::methods[reg])
			{
				return vd1m_k_drop; // a plain register rewritten with its own value: decode stores the same, no signal
			}

			if (reg >= NV4097_SET_VERTEX_DATA_ARRAY_FORMAT && reg < NV4097_SET_VERTEX_DATA_ARRAY_FORMAT + 16)
			{
				return vd1m_k_format;
			}

			if (reg == NV4097_SET_SHADER_PROGRAM || reg == NV4097_SET_SHADER_CONTROL || reg == NV4097_SET_TRANSFORM_PROGRAM_LOAD ||
				reg == NV4097_SET_TRANSFORM_PROGRAM_START || (reg >= NV4097_SET_TRANSFORM_PROGRAM && reg < NV4097_SET_TRANSFORM_PROGRAM + 32))
			{
				return vd1m_k_program;
			}

			if ((reg >= NV4097_SET_TEXTURE_OFFSET && reg < NV4097_SET_TEXTURE_OFFSET + 16 * 8) ||
				(reg >= NV4097_SET_TEXTURE_CONTROL3 && reg < NV4097_SET_TEXTURE_CONTROL3 + 16) ||
				(reg >= NV4097_SET_TEXTURE_CONTROL2 && reg < NV4097_SET_TEXTURE_CONTROL2 + 16) ||
				(reg >= NV4097_SET_VERTEX_TEXTURE_OFFSET && reg < NV4097_SET_VERTEX_TEXTURE_OFFSET + 4 * 8))
			{
				return vd1m_k_texture;
			}

			return vd1m_k_state;
		}

		// A BEGIN that would chain or not: counted (both the flattener's runs under SP40=1 / 3 and SP40=2's observation)
		static void vd1m_note_begin(bool chained, u32 reason, bool constants_only, u32 run)
		{
			auto& s = g_vd1m;
			if ((++s.blocks & 4095) == 0)
			{
				vd1m_log();
			}
			if (chained)
			{
				s.absorbed++;
				s.absorbed_constants_only += constants_only;
				s.runs += run == 2;
				s.longest = std::max<u64>(s.longest, run);
			}
			else if (reason < vd1m_r_count)
			{
				s.why[reason]++;
			}
		}

		void vd1m_observe(u32 reg, u32 value, const u32* regs, u32 pos)
		{
			auto& s = g_vd1m;
			if (reg == NV4097_SET_BEGIN_END)
			{
				if (!value)
				{
					s.between = true;
					s.barrier = s.needs_full = false;
					s.breaker = s.breaker4 = 0;
					return;
				}

				bool chained = false;
				u32 reason = vd1m_r_count;
				if (s.between)
				{
					if (s.breaker) reason = s.breaker;
					else if (s.prim != value) reason = vd1m_r_primitive;
					else if (!s.barrier) reason = vd1m_r_no_barrier;
					else if (s.run >= vd1m_run_cap) reason = vd1m_r_run_cap;
					else if (pos - s.run_pos > vd1m_span_cap) reason = vd1m_r_span_cap;
					else chained = true;

					// X527.17k: SP40=4 would chain it (the index change is its barrier)
					s.with_index += reason == vd1m_k_index && !s.breaker4 && s.prim == value && s.run < vd1m_run_cap &&
						pos - s.run_pos <= vd1m_span_cap;
				}

				if (chained)
				{
					s.run++;
				}
				else
				{
					s.run = 1;
					s.run_pos = pos;
					s.held = s.load_held = false;
					s.draw_reg = 0;
					s.load_old = regs[NV4097_SET_TRANSFORM_CONSTANT_LOAD]; // what a held clause's register would keep
				}
				vd1m_note_begin(chained, reason, !s.needs_full, s.run);
				s.prim = value;
				s.between = false;
				return;
			}

			if (reg == NV4097_DRAW_ARRAYS || reg == NV4097_DRAW_INDEX_ARRAY)
			{
				// X527.17j review 4: a chained draw of the other kind draws the clause first
				if (!s.between && s.draw_reg && reg != s.draw_reg && s.run > 1)
				{
					s.absorbed -= s.absorbed > 0;
					s.why[vd1m_r_draw_kind]++;
					s.run = 1;
					s.run_pos = pos;
					s.held = s.load_held = false;
					s.load_old = regs[NV4097_SET_TRANSFORM_CONSTANT_LOAD];
					s.draw_reg = reg;
				}
				else if (!s.between && !s.draw_reg)
				{
					s.draw_reg = reg;
				}
				return;
			}

			if (!s.between || s.breaker4) // X527.17k: an index array breaker alone: go on looking (for with_index)
			{
				return;
			}

			if (reg == NV4097_INVALIDATE_VERTEX_FILE || reg == NV4097_INVALIDATE_VERTEX_FILE + 1 || reg == NV4097_INVALIDATE_VERTEX_FILE + 2 ||
				reg == NV4097_INVALIDATE_VERTEX_CACHE_FILE || reg == NV4097_INVALIDATE_L2 || reg == NV4097_INVALIDATE_ZCULL)
			{
				return; // the flattener's always_ignore set
			}

			u32 k = vd1m_classify(reg, value, regs);
			if (k == vd1m_k_drop && s.held && vd1m_is_param(reg))
			{
				k = reg == NV4097_SET_TRANSFORM_CONSTANT_LOAD ? vd1m_k_load : vd1m_k_vertex; // review 3: never "same, drop"
			}
			switch (k)
			{
			case vd1m_k_drop: break;
			case vd1m_k_constants:
				if (s.load_held && std::max(s.load_old, s.load_value) > vd1m_load_fits)
				{
					s.breaker = s.breaker ? s.breaker : vd1m_k_load; // review 3: the packet may not fit under the old or the pending load
					s.breaker4 = vd1m_k_load;
					break;
				}
				s.barrier = true;
				break;
			case vd1m_k_load:
				s.load_held = true;
				s.load_value = value;
				[[fallthrough]];
			case vd1m_k_vertex: s.barrier = true; s.needs_full = true; s.held = true; break;
			case vd1m_k_index: s.breaker = s.breaker ? s.breaker : k; break; // SP40=1's breaker, SP40=4's barrier
			default: s.breaker = s.breaker ? s.breaker : k; s.breaker4 = k; break;
			}
		}

		void vd1m_log()
		{
			auto& s = g_vd1m;
			const u64 now = get_system_time();
			if (!s.last_us)
			{
				s.last_us = now;
				return;
			}
			if (now - s.last_us < 10'000'000)
			{
				return;
			}
			rsx_log.notice("vanillad1: DMERGE 10s: SP40=%u draws %llu, absorbed into the draw before %llu (of them with constants only %llu), "
				"runs of 2+ %llu, longest %llu; not chained by: primitive %llu, no barrier %llu, constant load %llu, vertex offset %llu, "
				"index array %llu, vertex format %llu, program %llu, texture %llu, other state %llu, run cap %llu, FIFO span cap %llu, "
				"draw kind %llu; would chain with index array (SP40=4, under SP40=2) %llu",
				vd1m_mode(), s.blocks, s.absorbed, s.absorbed_constants_only, s.runs, s.longest, s.why[vd1m_r_primitive], s.why[vd1m_r_no_barrier],
				s.why[vd1m_k_load], s.why[vd1m_k_vertex], s.why[vd1m_k_index], s.why[vd1m_k_format], s.why[vd1m_k_program],
				s.why[vd1m_k_texture], s.why[vd1m_k_state], s.why[vd1m_r_run_cap], s.why[vd1m_r_span_cap], s.why[vd1m_r_draw_kind],
				s.with_index);
			const vd1m_stats_t keep = s;
			s = {};
			s.last_us = now;
			s.between = keep.between; s.barrier = keep.barrier; s.needs_full = keep.needs_full;
			s.breaker = keep.breaker; s.prim = keep.prim; s.run = keep.run; s.run_pos = keep.run_pos;
			s.held = keep.held; s.load_held = keep.load_held; s.load_value = keep.load_value; s.load_old = keep.load_old;
			s.draw_reg = keep.draw_reg; s.breaker4 = keep.breaker4;
		}

		void flattening_helper::reset(bool _enabled)
		{
			enabled = _enabled;
			num_collapsed = 0;
			in_begin_end = false;
		}

		void flattening_helper::force_disable()
		{
			if (enabled)
			{
				rsx_log.warning("FIFO optimizations have been disabled as the application is not compatible with per-frame analysis");

				reset(false);
				fifo_hint = optimization_hint::application_not_compatible;
			}
		}

		void flattening_helper::evaluate_performance(u32 total_draw_count)
		{
			// vanillad1: flatten repeat draws (P8): one line a frame with VANILLAD1_FLATTEN=2
			if (enabled && vd1_flatten_log())
			{
				rsx_log.notice("vanillad1 flatten: chained=%u noconst=%u norange=%u otherrange=%u primchg=%u breaker=%u other=%u collapsed=%u",
					vd1_stat[0], vd1_stat[1], vd1_stat[2], vd1_stat[3], vd1_stat[4], vd1_stat[5], vd1_stat[6], num_collapsed);
				rsx_log.notice("vanillad1 peek: args=%u beyondput=%u translate=%u nonmethod=%u othermethod=%u mixed=%u incr=%u wordsput=%u wordtr=%u gap=%u nodraw=%u many=%u",
					vd1_pstat[1], vd1_pstat[2], vd1_pstat[3], vd1_pstat[4], vd1_pstat[5], vd1_pstat[6], vd1_pstat[7], vd1_pstat[8], vd1_pstat[9], vd1_pstat[10], vd1_pstat[11], vd1_pstat[12]);
			}
			for (u32& s : vd1_stat) s = 0;
			for (u32& s : vd1_pstat) s = 0;

			// vanillad1: X527.17h DMERGE: with SP40=1 / 3 the flattener is on whatever the draw count and stays on (stock turns it
			// off when it collapsed under 500 draws a frame, and on only above 2,000: neither fits a live A/B)
			if (const u32 vd1m = vd1m_mode(); (vd1m == 1 || vd1m == 3 || vd1m == 4) && fifo_hint != optimization_hint::application_not_compatible)
			{
				if (!enabled)
				{
					rsx_log.notice("vanillad1: DMERGE: FIFO flattener on (SP40=%u)", vd1m);
				}
				reset(true);
				return;
			}

			if (!enabled)
			{
				if (fifo_hint == optimization_hint::application_not_compatible)
				{
					// Not compatible, do nothing
					return;
				}

				if (total_draw_count <= 2000)
				{
					// Low draw call pressure
					fifo_hint = optimization_hint::load_low;
					return;
				}

				if (fifo_hint == optimization_hint::load_unoptimizable)
				{
					// Nope, wait for stats to change
					return;
				}
			}

			if (enabled)
			{
				// Currently activated. Check if there is any benefit
				// vanillad1: flatten repeat draws (P8): never off for lack of benefit with VANILLAD1_FLATTEN (the first frame, a loading frame, said 43 of 3889)
				if (num_collapsed < (vd1_flatten_enabled() ? 0u : 500u))
				{
					// Not worth it, disable
					if (vd1_flatten_enabled()) rsx_log.notice("vanillad1: FIFO flattener off (collapsed %u of %u draws)", num_collapsed, total_draw_count + num_collapsed);
					enabled = false;
					fifo_hint = load_unoptimizable;
				}

				u32 real_total = total_draw_count + num_collapsed;
				if (real_total <= 2000)
				{
					// Low total number of draws submitted, no need to keep trying for now
					enabled = false;
					fifo_hint = load_low;
				}

				reset(enabled);
			}
			else
			{
				// Not enabled, check if we should try enabling
				ensure(total_draw_count > 2000);
				if (fifo_hint != load_unoptimizable)
				{
					// If its set to unoptimizable, we already tried and it did not work
					// If it resets to load low (usually after some kind of loading screen) we can try again
					ensure(in_begin_end == false); // "Incorrect initial state"
					ensure(num_collapsed == 0);
					enabled = true;
					if (vd1_flatten_enabled()) rsx_log.notice("vanillad1: FIFO flattener on (%u draws a frame)", total_draw_count); // vanillad1: flatten repeat draws (P8)
				}
			}
		}

		// vanillad1: flatten repeat draws (P8): a look-ahead gave no range (VANILLAD1_FLATTEN=2: counted by reason, the first 60 logged with the words)
		void flattening_helper::vd1_peek_fail(u32 why, u32 a, u32 b, u32 c)
		{
			if (!vd1_flatten_log())
			{
				return;
			}

			vd1_pstat[why & 15]++;
			if (vd1_pfail_logged < 60)
			{
				vd1_pfail_logged++;
				rsx_log.notice("vanillad1 peek fail %u: %08x %08x %08x", why, a, b, c);
			}
		}

		flatten_op flattening_helper::test(register_pair& command, const u32* regs, u64 vd1_range)
		{
			u32 flush_cmd = ~0u;
			const u32 vd1m_now = vd1m_mode();                       // vanillad1: X527.17h DMERGE (SP40)
			const bool vd1m_on = vd1m_now == 1 || vd1m_now == 3 || vd1m_now == 4; // X527.17k: 4 = 1 + index array changes
			const bool vd1m_full = vd1m_now == 1 || vd1m_now == 4;
			switch (const u32 reg = (command.reg >> 2))
			{
			case NV4097_SET_BEGIN_END:
			{
				in_begin_end = !!command.value;

				if (command.value)
				{
					// This is a BEGIN call
					if (!deferred_primitive) [[likely]]
					{
						// New primitive block
						deferred_primitive = command.value;
						vd1_last_range = (command.value == 5u) ? vd1_range : 0; // vanillad1: flatten repeat draws (P8)
						if (vd1m_on) // X527.17h DMERGE: a run starts (the reason the last one ended was counted at its breaker)
						{
							vd1m_run = 1;
							vd1m_run_pos = vd1m_pos;
							vd1m_note_begin(false, vd1m_r_count, false, 1);
						}
						vd1m_barrier = vd1m_needs_full = false;
						vd1m_clear_clause(); // X527.17j: a new clause
					}
					// vanillad1: X527.17h DMERGE (SP40=1 / 3): chain this draw into the open clause only by the rules above
					// (a barrier since the END, the same primitive, the caps); else draw the clause first, as stock does
					// when the primitive changes
					else if (vd1m_on)
					{
						u32 reason = vd1m_r_count;
						if (deferred_primitive != command.value) reason = vd1m_r_primitive;
						else if (!vd1m_barrier || !vd1m_open_barrier) reason = vd1m_r_no_barrier; // X527.17j review 5: one inserted
						else if (vd1m_run >= vd1m_run_cap) reason = vd1m_r_run_cap;
						else if (vd1m_pos - vd1m_run_pos > vd1m_span_cap) reason = vd1m_r_span_cap;

						if (reason == vd1m_r_count)
						{
							vd1m_run++;
							vd1m_touched = true;
							vd1m_note_begin(true, 0, !vd1m_needs_full, vd1m_run);
							command.reg = FIFO_DISABLED_COMMAND;
						}
						else
						{
							vd1m_note_begin(false, reason, false, 1);
							flush_cmd = command.value;
							vd1m_run = 1;
							vd1m_run_pos = vd1m_pos;
							vd1_last_range = (command.value == 5u) ? vd1_range : 0;
						}
						vd1m_barrier = vd1m_needs_full = false;
					}
					// vanillad1: flatten repeat draws (P8): with the env a repeat chains only if constants came since the END, the primitive is a
					// triangle list (no restart barriers) and the next block's draw words are one range equal to the last
					// block's (the run is then one instanced draw; any other merged run would lose its constants)
					else if (deferred_primitive == command.value && (!regs || !vd1_flatten_enabled() ||
						(vd1_constants_seen && !vd1_flatten_off('c') && vd1_range && vd1_range == vd1_last_range && (!vd1_flatten_max() || draw_count < vd1_flatten_max()))))
					{
						// Same primitive can be chanined; do nothing
						vd1_constants_seen = false;
						vd1_stat[0]++;
						command.reg = FIFO_DISABLED_COMMAND;
					}
					else
					{
						// Primitive command has changed!
						// Flush
						flush_cmd = command.value;
						// vanillad1: flatten repeat draws (P8): why the run closed (VANILLAD1_FLATTEN=2)
						if (vd1_flatten_log())
						{
							vd1_stat[deferred_primitive != command.value ? 4 : !vd1_constants_seen ? 1 : !vd1_range ? 2 : vd1_range != vd1_last_range ? 3 : 6]++;
						}
						vd1_last_range = (command.value == 5u) ? vd1_range : 0; // vanillad1: flatten repeat draws (P8)
					}
				}
				else if (deferred_primitive)
				{
					command.reg = FIFO_DRAW_BARRIER;
					draw_count++;
					vd1_constants_seen = false; // vanillad1: flatten repeat draws (P8)
					vd1m_barrier = vd1m_needs_full = false; // vanillad1: X527.17h DMERGE: what comes until the next BEGIN decides
					vd1m_touched = vd1m_touched || vd1m_on;  // the open clause is SP40's (its later constants become barriers)
				}
				else
				{
					rsx_log.error("Fifo flattener misalignment, disable FIFO reordering and report to developers");
					in_begin_end = false;
					flush_cmd = 0u;
				}

				break;
			}
			case NV4097_DRAW_ARRAYS:
			case NV4097_DRAW_INDEX_ARRAY:
			{
				// TODO: Check type
				// vanillad1: X527.17j DMERGE review 4: the handlers set the command for the whole clause: a chained draw of the
				// other kind draws the clause first (END, BEGIN, then this word into the new clause; the gap's barriers dangle
				// and are replayed in order)
				if (vd1m_on && in_begin_end && deferred_primitive)
				{
					if (vd1m_draw_reg && reg != vd1m_draw_reg && vd1m_run > 1)
					{
						g_vd1m.absorbed -= g_vd1m.absorbed > 0;
						g_vd1m.why[vd1m_r_draw_kind]++;
						vd1m_run = 1;
						vd1m_run_pos = vd1m_pos;
						flush_cmd = deferred_primitive; // vd1m_draw_reg is set to this word after the flush below
					}
					else if (!vd1m_draw_reg)
					{
						vd1m_draw_reg = reg;
					}
				}
				break;
			}
			default:
			{
				if (draw_count) [[unlikely]]
				{
					if (m_register_properties[reg] & register_props::always_ignore) [[unlikely]]
					{
						// Always ignore
						command.reg = FIFO_DISABLED_COMMAND;
					}
					// vanillad1: X527.17h DMERGE (SP40=1 / 3): between an END and the next BEGIN, by vd1m_classify: dropped (no
					// effect), passed on as a barrier (the RSX is still in begin/end: the handler defers it), or the run ends here
					// (the clause is drawn before this command is decoded: EMIT_END)
					else if (regs && !in_begin_end && vd1m_on)
					{
						u32 k = vd1m_classify(reg, command.value, regs);
						bool vd1m_cut = false; // constant data that must end the run (review 3)
						if (k == vd1m_k_drop && vd1m_held && vd1m_is_param(reg))
						{
							// X527.17j review 3: the register holds its old value while a change sits in a barrier: an A -> B -> A
							// return to A must be passed on, never dropped
							k = reg == NV4097_SET_TRANSFORM_CONSTANT_LOAD ? vd1m_k_load : vd1m_k_vertex;
						}
						if (k == vd1m_k_drop && vd1m_index_held && (reg == NV4097_SET_INDEX_ARRAY_ADDRESS || reg == NV4097_SET_INDEX_ARRAY_DMA))
						{
							k = vd1m_k_index; // X527.17k SP40=4: the same rule for the index array registers
						}
						if (k == vd1m_k_constants && vd1m_load_held &&
							std::max(regs[NV4097_SET_TRANSFORM_CONSTANT_LOAD], vd1m_load_value) > vd1m_load_fits)
						{
							// X527.17j review 3: set_transform_constant clamps with the old load: end the run unless the packet
							// fits under both
							k = vd1m_k_load;
							vd1m_cut = true;
						}
						switch (k)
						{
						case vd1m_k_drop:
							command.reg = FIFO_DISABLED_COMMAND;
							break;
						case vd1m_k_constants:
							vd1m_barrier = true;
							break;
						case vd1m_k_load:
						case vd1m_k_vertex:
							if (vd1m_full && !vd1m_cut)
							{
								vd1m_barrier = true;
								vd1m_needs_full = true;
								vd1m_held = true;
								if (reg == NV4097_SET_TRANSFORM_CONSTANT_LOAD)
								{
									vd1m_load_held = true;
									vd1m_load_value = command.value;
								}
								break;
							}
							g_vd1m.why[k]++;
							flush_cmd = 0u;
							break;
						case vd1m_k_index:
							// X527.17k SP40=4: a changed index array address or DMA / type is a barrier too (vd1_set_index_array
							// defers it in this SP40 clause; each subdraw uploads its own indices, as separate draws do)
							if (vd1m_now == 4)
							{
								vd1m_barrier = true;
								vd1m_needs_full = true;
								vd1m_index_held = true;
								break;
							}
							[[fallthrough]];
						default:
							g_vd1m.why[k]++;
							flush_cmd = 0u;
							break;
						}
					}
					// vanillad1: flatten repeat draws (P8): between an END and the next BEGIN the game sends constant data and
					// re-sends the constant load and the index array with their old values: neither
					// ends the run (the RSX is still inside the draw, so the data become barriers)
					else if (regs && !in_begin_end && vd1_flatten_enabled() && !vd1_flatten_off('t') &&
						(reg >= NV4097_SET_TRANSFORM_CONSTANT && reg < NV4097_SET_TRANSFORM_CONSTANT + 32))
					{
						vd1_constants_seen = true;
					}
					else if (regs && !in_begin_end && vd1_flatten_enabled() && !vd1_flatten_off('d') && regs[reg] == command.value &&
						(reg == NV4097_SET_TRANSFORM_CONSTANT_LOAD || reg == NV4097_SET_INDEX_ARRAY_ADDRESS || reg == NV4097_SET_INDEX_ARRAY_DMA))
					{
						command.reg = FIFO_DISABLED_COMMAND;
					}
					else
					{
						// Flush
						flush_cmd = (in_begin_end) ? deferred_primitive : 0u;
						if (vd1_flatten_log() && !in_begin_end) vd1_stat[5]++; // vanillad1: flatten repeat draws (P8)
					}
				}
				else
				{
					// Nothing to do
					return NOTHING;
				}

				break;
			}
			}

			if (flush_cmd != ~0u)
			{
				num_collapsed += draw_count? (draw_count - 1) : 0;
				draw_count = 0;
				deferred_primitive = flush_cmd;

				// vanillad1: X527.17j DMERGE: the clause is drawn here: what was held in it is applied (review 3 / 4); a draw
				// word that caused this flush is the new clause's kind
				vd1m_clear_clause();
				if (const u32 vd1_reg = command.reg >> 2; vd1_reg == NV4097_DRAW_ARRAYS || vd1_reg == NV4097_DRAW_INDEX_ARRAY)
				{
					vd1m_draw_reg = vd1_reg;
				}

				return in_begin_end ? EMIT_BARRIER : EMIT_END;
			}

			return NOTHING;
		}
	}

	// vanillad1: X527.17 FCHAIN (live SP18). Between two plain method packets stock returns from run_FIFO to on_task's loop and
	// comes back through run_FIFO's preamble and FIFO_control::read() (together ~6 % of the RSX thread at the plaza and the gate,
	// spread over ~60 instructions each: X527.17 rsx_mining.md / fifo note). SP18=1: at a packet's end, when on_task's next
	// iteration would do nothing but call run_FIFO again (no stop or pause flag, no sync point request, not the 64th cycle's
	// local task, no engine interrupt, the profiler off, the puller running, Fast mode, B7 unchanged), get is released as stock
	// releases it, the cycle counter steps as on_task steps it, and the next header is read by vd1_chain (read()'s steps for a
	// plain packet, declined for anything else); the same loop body then runs the same handlers in the same order with the
	// same arguments. SP18=2 = check: stock runs, and at each packet end the shadow decode's prediction is compared with what
	// read() reads next. 0 = stock (one live-flag load a packet end).
	// vanillad1 (X527.16g): SP42 (live, read once a run_FIFO call): a register write whose value the register already holds
	// skips the decode and the handler when the handler is a pure state setter or there is none. MCOUNT (SP20) at the
	// Cosmodrome's slow heading: 14.8 M of 33.9 M words per 10 s already held (7.8 M of them with a handler). Pure = the
	// handler returns at once when the value equals the latch and does nothing else: set_surface_dirty_bit,
	// set_surface_format (it compares the low 16 bits: equal when all 32 are), set_surface_options_dirty_bit,
	// set_color_mask, set_stencil_op, set_aa_control, set_face_property, set_blend_equation, set_blend_factor,
	// set_shading_mode. No handler: decode stores the same value (the latch is read only by the same word's handler, and
	// the no-handler path raises state signals only when the latch differs). Not pure, never skipped: set_begin_end, the
	// draws, the transform constants / program / constant load, the vertex data, set_vertex_array_offset and the base
	// offsets (push_draw_parameter_change: a change may sit in a pending barrier, so it cannot test the latch),
	// check_index_array_dma, the texture dirty bits (a volatile texture unit is dirtied even when equal), the shader
	// program, labels, semaphores, notify, reports, clears, zcull, NV308A / NV3089 / NV0039, flips, user commands.
	// The capture, the flattener, the label batching and MCOUNT run before the skip as before.
	// 1 = skip; 2 = count only (what 1 would skip); 0 = stock. Line every 10 s: "vanillad1: HELD 10s".
	namespace
	{
		struct vd1_held_stats
		{
			u64 words = 0, pure = 0, none = 0, last_us = 0;
		};

		vd1_held_stats s_vd1_held; // the RSX thread only

		// 1 = a pure state setter, 2 = no handler, 0 = anything else
		const std::array<u8, 0x10000 / 4>& vd1_held_table()
		{
			static const std::array<u8, 0x10000 / 4> table = []()
			{
				std::array<u8, 0x10000 / 4> t{};
				const auto& methods = vd1_ev::stock_methods(); // vanillad1: X548.3 T1: the stock table even while mode 2's is bound
				const rsx_method_t pure[] =
				{
					&nv4097::set_surface_dirty_bit, &nv4097::set_surface_format, &nv4097::set_surface_options_dirty_bit,
					&nv4097::set_color_mask, &nv4097::set_stencil_op, &nv4097::set_aa_control, &nv4097::set_face_property,
					&nv4097::set_blend_equation, &nv4097::set_blend_factor, &nv4097::set_shading_mode,
				};

				for (usz i = 0; i < t.size(); i++)
				{
					if (!methods[i])
					{
						t[i] = 2;
						continue;
					}

					for (const rsx_method_t p : pure)
					{
						if (methods[i] == p)
						{
							t[i] = 1;
							break;
						}
					}
				}

				return t;
			}();

			return table;
		}

		void vd1_held_log(u32 mode)
		{
			auto& h = s_vd1_held;
			const u64 now = get_system_time();

			if (!h.last_us)
			{
				h.last_us = now;
				return;
			}

			if (now - h.last_us < 10'000'000)
			{
				return;
			}

			const double secs = (now - h.last_us) / 1e6;
			rsx_log.warning("vanillad1: HELD 10s: SP42=%u: words %llu, held and %s %llu (%.1f %%: pure setters %llu, no handler %llu) (%.1f s)",
				mode, h.words, mode == 1 ? "skipped" : "skippable", h.pure + h.none, h.words ? 100. * (h.pure + h.none) / h.words : 0., h.pure, h.none, secs);
			h = {};
			h.last_us = now;
		}
	}

	namespace
	{
		struct vd1_fchain_stats
		{
			u64 points = 0;   // packet ends seen with the switch on
			u64 taken = 0;
			u64 mid = 0;      // read_unsafe stopped inside a packet (put reached)
			u64 thread = 0;   // on_task would do more than call run_FIFO (flags, sync point, 64th cycle, interrupt, profiler, mode)
			u64 why[FIFO::FIFO_control::vd1_chain_reasons] = {};
			u64 compared = 0; // SP18=2
			u64 differ = 0;
			u64 last_us = 0;
			u64 tight_taken = 0;   // X527.17e TIGHT (SP30)
			u64 tight_rereads = 0; // its put reads (one a run, plus one where a packet reached the kept put)

			bool shadow_valid = false;
			FIFO::register_pair shadow{};
			u32 shadow_count = 0;
			u32 shadow_get = 0;
		};

		vd1_fchain_stats s_vd1_fc;

		// vanillad1: X527.17d MCOUNT (live SP20=1): what the FIFO's packets are. Per method register: packets that start
		// on it, words written to it, words that wrote the value it already held (decode's latch would equal the value);
		// packets by word count; how often the producer's put had moved since the last packet read it. A 10-s line, the
		// top 20 methods by words. Counting only (nothing changes); off = one live-flag load a packet.
		struct vd1_mc_entry
		{
			u32 packets, words, same;
		};

		struct vd1_mcount_stats
		{
			vd1_mc_entry by_reg[0x10000 / 4];
			u64 packets, words, same, same_handled, handled, single, two_to_four, five_plus, put_moved, put_reads;
			u64 last_us;
		};

		vd1_mcount_stats* s_vd1_mcount = nullptr;      // made at the first use (~200 KB)

		vd1_mcount_stats& vd1_mc()
		{
			if (!s_vd1_mcount)
			{
				s_vd1_mcount = new vd1_mcount_stats{};
			}
			return *s_vd1_mcount;
		}

		void vd1_mc_packet(u32 reg, u32 count, u32 put)
		{
			auto& m = vd1_mc();
			static u32 s_last_put = 0;
			m.put_reads++;
			m.put_moved += put != s_last_put;
			s_last_put = put;
			m.packets++;
			m.by_reg[reg & 0x3fff].packets++;
			(count <= 1 ? m.single : count <= 4 ? m.two_to_four : m.five_plus)++;
		}

		void vd1_mc_log()
		{
			auto& m = vd1_mc();
			const u64 now = get_system_time();
			if (!m.last_us)
			{
				m.last_us = now;
				return;
			}
			if (now - m.last_us < 10'000'000)
			{
				return;
			}
			std::vector<u32> regs;
			for (u32 r = 0; r < 0x4000; ++r)
			{
				if (m.by_reg[r].words || m.by_reg[r].packets)
				{
					regs.push_back(r);
				}
			}
			std::sort(regs.begin(), regs.end(), [&](u32 a, u32 b) { return m.by_reg[a].words > m.by_reg[b].words; });
			std::string top, name;
			for (usz i = 0; i < regs.size() && i < 20; ++i)
			{
				const u32 r = regs[i];
				const auto got = rsx::get_method_name(r, name);
				fmt::append(top, " %s:%u/%u/%u", std::string(got.second.empty() ? std::string_view(name) : got.second),
					m.by_reg[r].packets, m.by_reg[r].words, m.by_reg[r].same);
			}
			rsx_log.notice("vanillad1: MCOUNT 10s: packets %llu (1 word %llu, 2-4 %llu, 5+ %llu), words %llu, already held %llu "
				"(of the words with a handler %llu: %llu); put had moved at %llu of %llu packet reads; %u methods; top (packets/words/held):%s",
				m.packets, m.single, m.two_to_four, m.five_plus, m.words, m.same, m.handled, m.same_handled, m.put_moved, m.put_reads,
				::size32(regs), top);
			std::memset(static_cast<void*>(&m), 0, sizeof(m));
			m.last_us = now;
		}

		void vd1_fchain_log(u32 mode)
		{
			auto& s = s_vd1_fc;
			const u64 now = get_system_time();
			if (!s.last_us)
			{
				s.last_us = now;
				return;
			}
			if (now - s.last_us < 10'000'000)
			{
				return;
			}
			using F = FIFO::FIFO_control;
			rsx_log.notice("vanillad1: FCHAIN 10s: SP18=%u packet ends %llu, chained %llu; declined: inside a packet %llu, loop work %llu, memwatch %llu, "
				"empty %llu, unmapped %llu, flow %llu, nop %llu, reaches put %llu; check: compared %llu, differ %llu; SP30=%u (TIGHT) chained %llu, "
				"put reads %llu",
				mode, s.points, s.taken, s.mid, s.thread, s.why[F::vd1_chain_memwatch], s.why[F::vd1_chain_empty], s.why[F::vd1_chain_unmapped],
				s.why[F::vd1_chain_flow], s.why[F::vd1_chain_nop], s.why[F::vd1_chain_bounds], s.compared, s.differ,
				vd1::live(vd1::lf::SP30), s.tight_taken, s.tight_rereads);
			const bool keep_shadow = s.shadow_valid;
			const auto shadow = s.shadow;
			const u32 shadow_count = s.shadow_count, shadow_get = s.shadow_get;
			s = {};
			s.last_us = now;
			s.shadow_valid = keep_shadow;
			s.shadow = shadow;
			s.shadow_count = shadow_count;
			s.shadow_get = shadow_get;
		}
	}

	// vanillad1: X527.18 SPLIT (live SP41, vd1_rsx_split.h): one method word before its dispatch: what kind of stop it would be for a
	// decode thread, and (SP41=2) its trip through the queue
	static void vd1_split_word(u32 reg, u32 value, u32 mode)
	{
		auto& c = vd1_split::ctr();
		c.words++;
		switch (reg)
		{
		case NV406E_SEMAPHORE_ACQUIRE: c.acquires++; break;
		case NV406E_SEMAPHORE_RELEASE:
		case NV4097_BACK_END_WRITE_SEMAPHORE_RELEASE:
		case NV4097_TEXTURE_READ_SEMAPHORE_RELEASE: c.releases++; break;
		case NV406E_SET_REFERENCE: c.references++; break;
		case NV4097_GET_REPORT: c.reports++; break;
		case NV0039_BUFFER_NOTIFY:
		case NV3089_IMAGE_IN: c.transfers++; break;
		case GCM_FLIP_COMMAND: c.flips++; break;
		default: break;
		}

		if (mode == 2)
		{
			auto& q = vd1_split::word_queue();
			vd1_split::method_word w{};
			if (q.push({ reg, value }) && q.pop(w))
			{
				c.queue_words++;
				c.queue_differ += (w.reg != reg || w.value != value) ? 1u : 0u;
			}
		}
	}

	// vanillad1: X535 METHODTIME (live SP59=1, with SP41): the handler times SPLIT samples (one word in 8, the draw's begin /
	// end apart) added up by method; with SPLIT's line every 10 s, the 24 largest. Counting only.
	struct vd1_mtime_t
	{
		u64 tsc[0x4000];
		u32 words[0x4000];
	};

	static vd1_mtime_t& vd1_mtime()
	{
		static vd1_mtime_t s{}; // RSX thread only
		return s;
	}

	static void vd1_mtime_log(f64 secs, f64 ms_per_tick)
	{
		auto& m = vd1_mtime();
		std::vector<u32> regs;
		for (u32 r = 0; r < 0x4000; ++r)
		{
			if (m.words[r]) regs.push_back(r);
		}
		if (regs.empty())
		{
			return;
		}
		std::sort(regs.begin(), regs.end(), [&](u32 a, u32 b) { return m.tsc[a] > m.tsc[b]; });
		std::string top, name;
		for (usz i = 0; i < regs.size() && i < 24; ++i)
		{
			const u32 r = regs[i];
			const auto got = rsx::get_method_name(r, name);
			// x8: one handled word in 8 is timed
			fmt::append(top, " | %s %.2f ms/s (%u timed)", std::string(got.second.empty() ? std::string_view(name) : got.second),
				static_cast<f64>(m.tsc[r]) * ms_per_tick / secs * 8., m.words[r]);
		}
		rsx_log.notice("vanillad1: METHODTIME 10s: SP59=%u, other handlers by method, ms a second (sampled x8), %u methods:%s",
			vd1::live(vd1::lf::SP59), ::size32(regs), top);
		std::memset(static_cast<void*>(&m), 0, sizeof(m));
	}

	// vanillad1: X527.18 SPLIT: a run_FIFO call that dispatched methods ends; the line every 10 s
	static void vd1_split_run_done(u64 t0)
	{
		auto& c = vd1_split::ctr();
		c.fifo_tsc += utils::get_tsc() - t0;

		const u64 now = get_system_time();
		if (!c.last_log_us)
		{
			c.last_log_us = now;
			return;
		}
		if (now - c.last_log_us < 10'000'000)
		{
			return;
		}

		const f64 secs = static_cast<f64>(now - c.last_log_us) / 1e6;
		const f64 ms_per_tick = 1000. / static_cast<f64>(utils::get_tsc_freq());
		const auto ms = [&](u64 t) { return static_cast<f64>(t) * ms_per_tick / secs; }; // ms of the thread a second
		const u64 flush_tsc = c.flush_tsc_rsx.exchange(0);
		const u64 flush_calls = c.flush_calls_rsx.exchange(0);
		const f64 others = ms(c.other_tsc_sampled) * 8.; // the tick steps once per other handled word: one in 8 timed
		rsx_log.notice("vanillad1: SPLIT 10s: SP41=%u, ms a second on the RSX thread: run_FIFO busy %.1f = draw begin/end %.1f + other handlers ~%.1f + "
			"fetch and parse ~%.1f; index scans %.1f, vertex copies %.1f, descriptor flush %.1f (%.0f submits/s); per second: words %.0f, "
			"acquires %.0f, releases %.0f, references %.0f, reports %.0f, transfers %.0f, flips %.0f; queue words %llu, differ %llu",
			vd1::live(vd1::lf::SP41), ms(c.fifo_tsc), ms(c.end_tsc), others, ms(c.fifo_tsc) - ms(c.end_tsc) - others,
			ms(c.index_tsc), ms(c.vertex_tsc), ms(flush_tsc), static_cast<f64>(flush_calls) / secs, static_cast<f64>(c.words) / secs,
			static_cast<f64>(c.acquires) / secs, static_cast<f64>(c.releases) / secs, static_cast<f64>(c.references) / secs,
			static_cast<f64>(c.reports) / secs, static_cast<f64>(c.transfers) / secs, static_cast<f64>(c.flips) / secs, c.queue_words, c.queue_differ);

		// vanillad1: X548.3 SPLIT AB: the same window as the two halves of the split would carve it (inline today)
		{
			const f64 b_others = ms(c.b_other_tsc_sampled) * 8.;
			const f64 fetch = ms(c.fifo_tsc) - ms(c.end_tsc) - others;
			rsx_log.notice("vanillad1: SPLIT AB 10s: SP41=%u, ms a second: A (fetch and parse + the front half's handlers) %.1f = %.1f + %.1f; "
				"B (the draw's begin / end + the back half's handlers: clears, transfers, inline images, labels, reports, flips) %.1f = %.1f + %.1f",
				vd1::live(vd1::lf::SP41), fetch + (others - b_others), fetch, others - b_others, ms(c.end_tsc) + b_others, ms(c.end_tsc), b_others);
			c.b_other_tsc_sampled = 0;
		}

		vd1_mtime_log(secs, ms_per_tick); // vanillad1: X535 METHODTIME (SP59): empty unless SP59 was on in the window

		c.fifo_tsc = c.end_tsc = c.other_tsc_sampled = c.words = c.sampled_words = c.index_tsc = c.vertex_tsc = 0;
		c.acquires = c.releases = c.references = c.reports = c.transfers = c.flips = c.queue_words = c.queue_differ = 0;
		c.last_log_us = now;
	}

	// vanillad1: X548.3 SPLIT AB (with SP41): a handler the split's back half runs, by split.md's order rule and its ownership:
	// clears, transfers (NV3089, NV0039), the inline image words (NV308A), labels and reports, references, flips. In inline
	// mode (today) A = fetch and parse + every other handler, B = the draw's begin / end + these.
	static bool vd1_split_b_method(u32 reg)
	{
		switch (reg)
		{
		case NV4097_CLEAR_SURFACE: case NV4097_BACK_END_WRITE_SEMAPHORE_RELEASE: case NV4097_TEXTURE_READ_SEMAPHORE_RELEASE:
		case NV406E_SEMAPHORE_RELEASE: case NV406E_SET_REFERENCE: case NV4097_GET_REPORT: case NV4097_CLEAR_REPORT_VALUE:
		case NV3089_IMAGE_IN: case NV0039_BUFFER_NOTIFY: case GCM_FLIP_COMMAND:
		// vanillad1: X548.3 S2.2: what q2 found missing (q2_waits.md section 4)
		case NV4097_NOTIFY: case NV4097_WAIT_FOR_IDLE: case NV4097_SET_RENDER_ENABLE: case NV4097_SET_ZCULL_EN:
		case NV4097_SET_ZCULL_STATS_ENABLE: case NV4097_SET_ZPASS_PIXEL_COUNT_ENABLE: case GCM_SET_USER_COMMAND:
		case GCM_FLIP_HEAD: case GCM_FLIP_HEAD + 1:
			return true;
		default:
			return (reg >= NV308A_COLOR && reg < NV308A_COLOR + 0x700) || (reg >= GCM_DRIVER_QUEUE && reg < GCM_DRIVER_QUEUE + 8);
		}
	}

	void thread::run_FIFO()
	{
		// vanillad1: X548.3 T2 (mode 3, on A: vd1_athread.cpp's loop calls run_FIFO; B's on_task no longer does): on_task's loop-top
		// work that is A's, in on_task's order, before anything is read: the cycle step (FCHAIN / TIGHT break at every 64th), the
		// pause (A parks; B acks for both once A is parked and the stream drained), the rollback address (A's own position), the
		// 64th cycle's local work that is A's (the FIFO reset; B's do_local_task leaves it in mode 3), A's frame-end part.
		if (vd1_ev::t2()) [[unlikely]]
		{
			m_cycles_counter++;

			if (external_interrupt_lock || (state & (cpu_flag::dbg_global_pause + cpu_flag::dbg_pause)))
			{
				vd1_at::a_wait_step(vd1_at::wait_loop); // parks A until the pause ends (a GET stop record first)
				return;
			}

			if (sync_point_request && !in_begin_end)
			{
				restore_point = fifo_ctrl->get_pos();
				saved_fifo_ret = fifo_ret_addr;
				sync_point_request.release(false);
			}

			if ((m_eng_interrupt_mask & rsx::dma_control_interrupt) && !is_stopped())
			{
				// The FIFO reset (sys_rsx's set_rsx_dmactl, asked under the pause): do_local_task's block, A's (q2: PUT and GET at
				// a FIFO reset are A's, only after B drained): a fence first; the new GET to B after (a stop record)
				if (!vd1_at::fence('Z', false))
				{
					return;
				}

				if (const u64 get_put = new_get_put.exchange(u64{umax}); get_put != umax)
				{
					vm::_ptr<atomic_be_t<u64>>(dma_address + ::offset32(&RsxDmaControl::put))->release(get_put);
					fifo_ctrl->set_get(static_cast<u32>(get_put));
					fifo_ctrl->abort();
					fifo_ret_addr = RSX_CALL_STACK_EMPTY;
					last_known_code_start = static_cast<u32>(get_put);
					sync_point_request.release(true);
				}

				m_eng_interrupt_mask.clear(rsx::dma_control_interrupt);
				vd1_t1_idle_marker(false, 'Z');
			}

			vd1_at::run_a_jobs();
		}

		// vanillad1: X527.18 SPLIT (live SP41): this call's start; recorded only when it reaches the end of a dispatch (idle returns are not)
		const u32 vd1_split = vd1::live(vd1::lf::SP41);
		const u64 vd1_split_t0 = vd1_split ? utils::get_tsc() : 0;
		const bool vd1_mtime_on = vd1::live(vd1::lf::SP59) != 0; // vanillad1: X535 METHODTIME (with SP41)
		const bool vd1_tcdrop = vd1::live(vd1::lf::SP58) != 0;    // vanillad1: X535 the constant uploads dropped
		// vanillad1: X548.3 S1 the draw ticket; S2.1: the split's mode 1 (bit 2) needs the marks too; s2b: and the net's bool
		vd1_s2::on_fifo_run();
		// vanillad1: X548.3 T1: mode 2, read once a run (the mode only changes at the flip, a quiet point outside any FIFO run):
		// the per-command label-flush test below tests this local first
		const bool vd1_t1_run = vd1_ev::t1();
		// vanillad1: X548.3 T2: mode 3, this run is on A (the RSX thread's instruments, X548.1's idle waits, are B's then)
		const bool vd1_t2_run = vd1_t1_run && vd1_ev::t2();
		// vanillad1: X548.3 T2 early-read (vd1_earlyread.h): mode 4, this run on A (mode 0: the short-circuit above, no load)
		const bool vd1_er_run = vd1_t2_run && vd1_er::on();

		// vanillad1: live switch B7 (X302): 0 = the config's accuracy, 1 = Fast, 2 = Atomic. Only with no packet open (the fast
		// read needs the args pointer read() set); the fetch cache is dropped, and each SPU lock decides on its own.
		static u32 s_vd1_fifo_live = 0;
		static rsx_fifo_mode s_vd1_fifo_boot = rsx_fifo_mode::atomic;
		if (const u32 want = vd1::live(vd1::lf::B7); want != s_vd1_fifo_live && !fifo_ctrl->get_remaining_args_count())
		{
			if (!s_vd1_fifo_live) s_vd1_fifo_boot = g_cfg.core.rsx_fifo_accuracy.get();
			g_cfg.core.rsx_fifo_accuracy.set(want == 1 ? rsx_fifo_mode::fast : want == 2 ? rsx_fifo_mode::atomic : s_vd1_fifo_boot);
			fifo_ctrl->invalidate_cache();
			s_vd1_fifo_live = want;
		}

		// vanillad1: X548.3 T2 (modes 3-4, Fast mode, after B7 above): run_FIFO's own word check (vd1_t2_word: the lazy net, the
		// early-read copy), decided once a run: the net is set only at A's run take, the mode only at a switch
		const bool vd1_word_hook = vd1_t2_run && !g_cfg.core.rsx_fifo_accuracy && (vd1_at::g_lz_net || vd1_er_run);

		FIFO::register_pair command;
		fifo_ctrl->read(command);
		const auto cmd = command.reg;

		// vanillad1: X527.17 FCHAIN check mode (SP18=2): the packet the shadow decode predicted at the last packet's end must be the
		// one read() just read (method, first argument, word count, position)
		if (s_vd1_fc.shadow_valid) [[unlikely]]
		{
			s_vd1_fc.shadow_valid = false;
			s_vd1_fc.compared++;
			const u32 count = (cmd & (0xffff0000 | RSX_METHOD_NON_METHOD_CMD_MASK)) ? 0u : fifo_ctrl->get_remaining_args_count() + 1;
			if (cmd != s_vd1_fc.shadow.reg || command.value != s_vd1_fc.shadow.value || count != s_vd1_fc.shadow_count ||
				fifo_ctrl->get_pos() != s_vd1_fc.shadow_get + 4)
			{
				if (s_vd1_fc.differ++ < 8)
				{
					rsx_log.error("vanillad1: FCHAIN check: at io 0x%x read() gave reg 0x%x value 0x%x count %u, the shadow reg 0x%x value 0x%x count %u",
						s_vd1_fc.shadow_get, cmd, command.value, count, s_vd1_fc.shadow.reg, s_vd1_fc.shadow.value, s_vd1_fc.shadow_count);
				}
			}
		}

		// vanillad1: flatten repeat draws (P8): the draw words after the BEGIN just read, merged the way draw_clause::append does: one range
		// (first << 32 | count), or 0 if there is anything else, a gap, more than 256 packets, or FIFO data not yet put
		auto vd1_peek_range = [&]() -> u64
		{
			// VANILLAD1_FLATTEN=2: why a look-ahead gave nothing (counted per frame, the first 60 with the raw words)
			auto fail = [&](u32 why, u32 a = 0, u32 b = 0, u32 c = 0) -> u64 { m_flattener.vd1_peek_fail(why, a, b, c); return 0; };

			if (fifo_ctrl->get_remaining_args_count())
			{
				return fail(1, fifo_ctrl->get_remaining_args_count());
			}

			const u32 put = ctrl->put & ~3;
			u32 addr = fifo_ctrl->get_pos() + 4;
			// put behind get = the producer has wrapped the ring: everything up to the ring's end jump is written (measured:
			// put 0x0448cedc, get 0x0450xxxx in the steady plaza, so every look-ahead said 'beyond put')
			const bool bounded = put > fifo_ctrl->get_pos();
			u32 first = 0, next = 0, method = 0;
			bool have = false;

			for (u32 packets = 0; packets < 256; ++packets)
			{
				const u32 head_addr = fifo_ctrl->translate_address(addr);
				if (head_addr == umax)
				{
					return fail(3, addr);
				}

				if (bounded && addr >= put)
				{
					return fail(2, addr, put, packets);
				}

				if (vd1_t2_run) [[unlikely]]
				{
					vd1_at::lz_check(head_addr, 4, 'P'); // vanillad1: X548.3 T2 lazy (vd1_athread.h): the look-ahead's reads
				}

				const u32 head = vm::read32(head_addr);
				if (vd1_er_run) [[unlikely]]
				{
					vd1_er::a_word(head_addr, head, vd1_er::s_peek); // vanillad1: X548.3 T2 early-read: the look-ahead's reads
				}
				if (head & RSX_METHOD_NON_METHOD_CMD_MASK)
				{
					return fail(4, head, addr, packets); // a jump, call, return or nop: not a plain draw block
				}

				const u32 reg = (head & RSX_METHOD_METHOD_MASK) >> 2;
				const u32 count = (head & RSX_METHOD_COUNT_MASK) >> RSX_METHOD_COUNT_SHIFT;
				if (reg == NV4097_SET_BEGIN_END)
				{
					break; // the END
				}

				if (reg != NV4097_DRAW_INDEX_ARRAY && reg != NV4097_DRAW_ARRAYS)
				{
					return fail(5, head, addr, packets); // another method before the END
				}

				if (method && method != reg)
				{
					return fail(6, head);
				}

				if (count > 1 && (head & RSX_METHOD_NON_INCREMENT_CMD_MASK) != RSX_METHOD_NON_INCREMENT_CMD)
				{
					return fail(7, head);
				}

				if (bounded && addr + 4 * (count + 1) > put)
				{
					return fail(8, addr + 4 * (count + 1), put, count);
				}

				method = reg;
				for (u32 i = 1; i <= count; ++i)
				{
					const u32 word_addr = fifo_ctrl->translate_address(addr + 4 * i);
					if (word_addr == umax)
					{
						return fail(9, addr + 4 * i);
					}

					if (vd1_t2_run) [[unlikely]]
					{
						vd1_at::lz_check(word_addr, 4, 'P'); // vanillad1: X548.3 T2 lazy
					}

					const u32 word = vm::read32(word_addr);
					if (vd1_er_run) [[unlikely]]
					{
						vd1_er::a_word(word_addr, word, vd1_er::s_peek); // vanillad1: X548.3 T2 early-read
					}
					const u32 start = word & 0xffffff;
					const u32 length = (word >> 24) + 1;
					if (!have)
					{
						first = start;
						next = start + length;
						have = true;
					}
					else if (start == next)
					{
						next += length;
					}
					else
					{
						return fail(10, start, next, length); // not one contiguous range
					}
				}

				addr += 4 * (count + 1);
				if (packets == 255)
				{
					return fail(12);
				}
			}

			if (!have)
			{
				return fail(11, addr);
			}

			return (static_cast<u64>(first) << 32) | (next - first);
		};

		if (cmd & (0xffff0000 | RSX_METHOD_NON_METHOD_CMD_MASK)) [[unlikely]]
		{
			// vanillad1: label batching (P9): the FIFO ran dry (FIFO_EMPTY, also the jump-to-self spin; not the game's NOP padding, FIFO_NOP): the guest may be waiting for a label
			if (m_vd1_label_open && cmd == FIFO::FIFO_EMPTY && !vd1_ev::t1()) { vd1_s2::sync(vd1_ticket::event::position); m_vd1_flush_why = 'E'; vd1_label_flush(); } // vanillad1: label safety (X421): why; X548.3 S2.1: a position marker; T1: mode 2's marker is in the FIFO_EMPTY case
			// Check for special FIFO commands
			switch (cmd)
			{
			case FIFO::FIFO_NOP:
			{
				// vanillad1: live switch E27 (X302): on = no timestamp for the game's padding NOPs, which were never idle time
				if (vd1::live(vd1::lf::E27))
				{
					return;
				}

				if (performance_counters.state == FIFO::state::running)
				{
					performance_counters.FIFO_idle_timestamp = get_system_time();
					performance_counters.state = FIFO::state::nop;
				}

				return;
			}
			case FIFO::FIFO_EMPTY:
			{
				if (vd1_ev::t1()) [[unlikely]]
				{
					vd1_t1_idle_marker(true, 'E'); // vanillad1: X548.3 T1 (mode 2): GET and the label batch's flush to B (the stock flush above is skipped); T2 cut: a stop
				}

				// vanillad1: X548.1 instruments: the idle wait is open (sdsm's self-jump, another self-jump, or an empty list) until
				// the next method is dispatched (the state block below). X548.3 T2: not on A (mode 3: the instruments' state is B's)
				if (vd1_t2_run) [[unlikely]]
				{
					// vanillad1: X548.3 T2 (e): A's cause for B's "waiting for A" (vd1_athread.h a_doing_t; sdsm's block address is B's,
					// set at its label: read here for the booking only)
					const u32 vd1_ea = fifo_ctrl->vd1_spin_ea();
					vd1_at::a_doing(!vd1_ea ? vd1_at::ad_empty : vd1_ea == m_vd1_sdsm_wait_ea ? vd1_at::ad_sdsm_jump : vd1_at::ad_jump);
				}
				else if (const u32 vd1_ea = fifo_ctrl->vd1_spin_ea())
				{
					rsx::vd1_wait::idle(vd1_ea == m_vd1_sdsm_wait_ea ? rsx::vd1_wait::k_sdsm : rsx::vd1_wait::k_selfjump, vd1_ea);
				}
				else
				{
					rsx::vd1_wait::idle(rsx::vd1_wait::k_empty, 0);
				}

				if (performance_counters.state == FIFO::state::running)
				{
					performance_counters.FIFO_idle_timestamp = get_system_time();
					performance_counters.state = FIFO::state::empty;
				}
				else
				{
					std::this_thread::yield();
				}

				return;
			}
			case FIFO::FIFO_BUSY:
			{
				// Do something else
				return;
			}
			case FIFO::FIFO_ERROR:
			{
				rsx_log.error("FIFO error: possible desync event (last cmd = 0x%x)", get_fifo_cmd());
				recover_fifo();
				return;
			}
			}

			// vanillad1: label safety (X421): bit 32 writes an open batch at a jump, call or return; the trace notes them
			if (m_vd1_label_open && (m_vd1_label_safe & 32) && !vd1_ev::t1()) [[unlikely]]
			{
				vd1_s2::sync(vd1_ticket::event::position); // vanillad1: X548.3 S2.1: the batch is B's (mode 1 only)
				m_vd1_flush_why = 'J';
				vd1_label_flush();
			}
			if (vd1_ev::g_a.label_maybe && (m_vd1_label_safe & 32)) [[unlikely]]
			{
				// vanillad1: X548.3 T1 (mode 2; the flag is set only there): B flushes if it has a batch open (its own flag)
				vd1_s2::post(vd1_ticket::event::position, vd1_ev::position_t{ vd1_ev::position_label, 'J' });
				vd1_ev::g_a.label_maybe = false;
				if (vd1_t2_run) [[unlikely]]
				{
					vd1_at::lz_flush_posted(); // vanillad1: X548.3 T2 lazy: a label-flush marker
				}
			}
			if (m_vd1_ltrace) [[unlikely]]
			{
				vd1_label_note('J', fifo_ctrl->get_pos(), cmd);
			}

			// Check for flow control
			if (bit_set<2> jump_type; jump_type
				.set_unsafe(0, (cmd & RSX_METHOD_OLD_JUMP_CMD_MASK) == RSX_METHOD_OLD_JUMP_CMD)
				.set_unsafe(1, (cmd & RSX_METHOD_NEW_JUMP_CMD_MASK) == RSX_METHOD_NEW_JUMP_CMD)
				.any())
			{
				const u32 offs = cmd & (jump_type.test_unsafe(0) ? RSX_METHOD_OLD_JUMP_OFFSET_MASK : RSX_METHOD_NEW_JUMP_OFFSET_MASK);
				if (offs == fifo_ctrl->get_pos())
				{
					//Jump to self. Often preceded by NOP
					if (performance_counters.state == FIFO::state::running)
					{
						performance_counters.FIFO_idle_timestamp = get_system_time();
						sync_point_request.release(true);
					}

					performance_counters.state = FIFO::state::spinning;
				}
				else
				{
					last_known_code_start = offs;
				}

				//rsx_log.warning("rsx jump(0x%x) #addr=0x%x, cmd=0x%x, get=0x%x, put=0x%x", offs, m_ioAddress + get, cmd, get, put);
				fifo_ctrl->set_get(offs, cmd);
				return;
			}
			if ((cmd & RSX_METHOD_CALL_CMD_MASK) == RSX_METHOD_CALL_CMD)
			{
				if (fifo_ret_addr != RSX_CALL_STACK_EMPTY)
				{
					// Only one layer is allowed in the call stack.
					rsx_log.error("FIFO: CALL found inside a subroutine (last cmd = 0x%x)", get_fifo_cmd());
					recover_fifo();
					return;
				}

				const u32 offs = cmd & RSX_METHOD_CALL_OFFSET_MASK;
				fifo_ret_addr = fifo_ctrl->get_pos() + 4;
				fifo_ctrl->set_get(offs);
				last_known_code_start = offs;
				return;
			}
			if ((cmd & RSX_METHOD_RETURN_MASK) == RSX_METHOD_RETURN_CMD)
			{
				if (fifo_ret_addr == RSX_CALL_STACK_EMPTY)
				{
					rsx_log.error("FIFO: RET found without corresponding CALL (last cmd = 0x%x)", get_fifo_cmd());
					recover_fifo();
					return;
				}

				// Optimize returning to another CALL
				if ((ctrl->put & ~3) != fifo_ret_addr)
				{
					if (u32 addr = iomap_table.get_addr(fifo_ret_addr); addr != umax)
					{
						if (vd1_t2_run) [[unlikely]]
						{
							vd1_at::lz_check(addr, 4, 'X'); // vanillad1: X548.3 T2 lazy (vd1_athread.h): the RET's look at the return word
						}

						const u32 cmd0 = vm::read32(addr);
						if (vd1_er_run) [[unlikely]]
						{
							vd1_er::a_word(addr, cmd0, vd1_er::s_ret); // vanillad1: X548.3 T2 early-read: the RET's look
						}

						// Check for missing step flags, in case the user is single-stepping in the debugger
						if ((cmd0 & RSX_METHOD_CALL_CMD_MASK) == RSX_METHOD_CALL_CMD && cpu_flag::dbg_step - state)
						{
							fifo_ctrl->set_get(cmd0 & RSX_METHOD_CALL_OFFSET_MASK);
							last_known_code_start = fifo_ctrl->get_pos(); // vanillad1: X548.3 T1: A's own (stock read ctrl->get: the same value set_get just wrote)
							fifo_ret_addr += 4;
							return;
						}
					}
				}

				fifo_ctrl->set_get(std::exchange(fifo_ret_addr, RSX_CALL_STACK_EMPTY));
				last_known_code_start = fifo_ctrl->get_pos(); // vanillad1: X548.3 T1: A's own (stock read ctrl->get: the same value set_get just wrote)
				return;
			}

			// If we reached here, this is likely an error
			fmt::throw_exception("Unexpected command 0x%x (last cmd: 0x%x)", cmd, fifo_ctrl->last_cmd());
		}

		if (const auto state = performance_counters.state;
			state != FIFO::state::running)
		{
			if (!vd1_t2_run) rsx::vd1_wait::idle_end(); // vanillad1: X548.1 instruments: the idle wait ends before this method's dispatch (X548.3 T2: not on A)

			performance_counters.state = FIFO::state::running;

			// Hack: Delay FIFO wake-up according to setting
			// NOTE: The typical spin setup is a NOP followed by a jump-to-self
			// NOTE: There is a small delay when the jump address is dynamically edited by cell
			if (state != FIFO::state::nop)
			{
				fifo_wake_delay();
			}

			// Update performance counters with time spent in idle mode
			performance_counters.idle_time += (get_system_time() - performance_counters.FIFO_idle_timestamp);
		}

		// vanillad1: X527.17d MCOUNT (SP20=1): this plain packet, and every word below
		const bool vd1_mcount = vd1::live(vd1::lf::SP20) == 1;
		const bool vd1_dmerge_count = FIFO::vd1m_mode() == 2; // vanillad1: X527.17h DMERGE count mode
		if (vd1_mcount) [[unlikely]]
		{
			vd1_mc_packet((command.reg & 0xffff) >> 2, fifo_ctrl->get_remaining_args_count() + 1, ctrl->put & ~3);
		}

		// vanillad1: X527.17 FCHAIN (live SP18): at a packet's end (read_unsafe gave nothing), the next plain packet without leaving
		// run_FIFO; see vd1_fchain_stats above for what makes it the same as stock's way round
		// vanillad1: X527.17e TIGHT (live SP30), read once a run_FIFO call: 1 = the next plain packet read in place with the
		// run's constant tests done once (profiler, Fast mode, B7) and put kept while it bounds the packets
		// (vd1_chain_cached); on_task's per-iteration tests (cpu flags, pause lock, sync point, the 64th cycle, engine
		// interrupt) and the puller state still checked a packet, the cycle counter stepped a packet, get released a packet.
		// 2 = the same, get released once at the run's end (run_FIFO's own sync_get) instead of after each packet: what reads
		// get is the guest (libgcm's wait for command space, its own polls) and, in RPCS3, is_fifo_idle (false while
		// a run has packets left anyway), the sync point (a run never chains past a request), the FIFO restore and the
		// debugger; a run is at most 63 packets (the 64th cycle ends it), so get trails by at most that, a few us. 3 = check:
		// stock runs, the tight decode's prediction compared at the next read() (the FCHAIN check's counters).
		const u32 vd1_tight = vd1::live(vd1::lf::SP30);
		// vanillad1 (X527.16g): SP42, read once a run (see vd1_held_table)
		const u32 vd1_held_mode = vd1::live(vd1::lf::SP42);
		const std::array<u8, 0x10000 / 4>* vd1_held = vd1_held_mode ? &vd1_held_table() : nullptr;
		const bool vd1_tight_run_ok = vd1_tight && !m_profiler.enabled && !g_cfg.core.rsx_fifo_accuracy && vd1::live(vd1::lf::B7) == s_vd1_fifo_live;
		u32 vd1_put = fifo_ctrl->get_pos();     // forces the first read of put
		auto vd1_tight_next = [&](FIFO::register_pair& next) -> bool
		{
			auto& s = s_vd1_fc;
			if ((++s.points & 4095) == 0)
			{
				vd1_fchain_log(vd1::live(vd1::lf::SP18));
			}
			if (fifo_ctrl->get_remaining_args_count())
			{
				s.mid++;
				return false;
			}
			if (!vd1_tight_run_ok || state || external_interrupt_lock || sync_point_request || (m_cycles_counter & 63) == 0 ||
				m_eng_interrupt_mask || performance_counters.state != FIFO::state::running)
			{
				s.thread++;
				return false;
			}
			u32 count = 0;
			if (vd1_tight == 3)
			{
				FIFO::register_pair shadow{};
				u32 put_copy = vd1_put;
				if (const u32 why = fifo_ctrl->vd1_chain_cached(shadow, false, count, put_copy, s.tight_rereads))
				{
					s.why[why]++;
					return false;
				}
				vd1_put = put_copy;
				s.shadow_valid = true;
				s.shadow = shadow;
				s.shadow_count = count;
				s.shadow_get = fifo_ctrl->get_pos();
				return false;
			}
			if (vd1_tight == 1)
			{
				fifo_ctrl->sync_get();
			}
			if (const u32 why = fifo_ctrl->vd1_chain_cached(next, true, count, vd1_put, s.tight_rereads))
			{
				s.why[why]++;
				return false;
			}
			m_cycles_counter++;
			s.taken++;
			s.tight_taken++;
			if (vd1_mcount) [[unlikely]]
			{
				vd1_mc_packet((next.reg & 0xffff) >> 2, count, ctrl->put & ~3);
			}
			return true;
		};

		auto vd1_fchain_next = [&](FIFO::register_pair& next) -> bool
		{
			if (vd1_tight) [[unlikely]]
			{
				return vd1_tight_next(next);
			}

			const u32 mode = vd1::live(vd1::lf::SP18);
			if (!mode)
			{
				return false;
			}

			auto& s = s_vd1_fc;
			if ((++s.points & 4095) == 0)
			{
				vd1_fchain_log(mode);
			}

			if (fifo_ctrl->get_remaining_args_count())
			{
				s.mid++;
				return false;
			}

			// on_task's next iteration must be nothing but the call (test_stopped, the pause lock, the sync point, the local task
			// on every 64th cycle or an engine interrupt, the profiler's timer); run_FIFO's preamble nothing (B7, Fast mode); the
			// puller running (else run_FIFO would book idle time first)
			if (state || external_interrupt_lock || sync_point_request || (m_cycles_counter & 63) == 0 || m_eng_interrupt_mask ||
				m_profiler.enabled || performance_counters.state != FIFO::state::running || g_cfg.core.rsx_fifo_accuracy ||
				vd1::live(vd1::lf::B7) != s_vd1_fifo_live)
			{
				s.thread++;
				return false;
			}

			u32 count = 0;

			if (mode == 2)
			{
				FIFO::register_pair shadow{};
				if (const u32 why = fifo_ctrl->vd1_chain(shadow, false, count))
				{
					s.why[why]++;
					return false;
				}
				s.shadow_valid = true;
				s.shadow = shadow;
				s.shadow_count = count;
				s.shadow_get = fifo_ctrl->get_pos();
				return false; // stock goes round as always
			}

			// Stock's order: get released after the packet, on_task's cycle step, then read()
			fifo_ctrl->sync_get();
			if (const u32 why = fifo_ctrl->vd1_chain(next, true, count))
			{
				s.why[why]++;
				return false; // nothing changed; the release is stock's own (run_FIFO's end repeats it)
			}

			m_cycles_counter++;
			s.taken++;
			if (vd1_mcount) [[unlikely]]          // X527.17d MCOUNT: a chained packet is a packet too
			{
				vd1_mc_packet((next.reg & 0xffff) >> 2, count, ctrl->put & ~3);
			}
			return true;
		};

		do
		{
			// vanillad1: X548.3 T2 (modes 3-4, Fast mode): the word just dispatched (read(), read_unsafe or a chain): the lazy net and the
			// early-read copy, on this run's local (no mode load per word)
			if (vd1_word_hook) [[unlikely]]
			{
				vd1_t2_word(fifo_ctrl->get_pos(), command.value, vd1_er_run);
			}

			if (capture_current_frame) [[unlikely]]
			{
				const u32 reg = (command.reg & 0xfffc) >> 2;
				const u32 value = command.value;

				frame_debug.command_queue.emplace_back(reg, value);

				if (!(reg == NV406E_SET_REFERENCE || reg == NV406E_SEMAPHORE_RELEASE || reg == NV406E_SEMAPHORE_ACQUIRE))
				{
					// todo: handle nv406e methods better?, do we care about call/jumps?
					rsx::frame_capture_data::replay_command replay_cmd;
					replay_cmd.rsx_command = std::make_pair((reg << 2) | (1u << 18), value);

					auto& commands = frame_capture.replay_commands;
					commands.push_back(replay_cmd);

					switch (reg)
					{
					case NV3089_IMAGE_IN:
						capture::capture_image_in(this, commands.back());
						break;
					case NV0039_BUFFER_NOTIFY:
						capture::capture_buffer_notify(this, commands.back());
						break;
					default:
					{
						static constexpr std::array<std::pair<u32, u32>, 3> ranges
						{{
							{NV308A_COLOR, 0x700},
							{NV4097_SET_TRANSFORM_PROGRAM, 32},
							{NV4097_SET_TRANSFORM_CONSTANT, 32}
						}};

						// Use legacy logic - enqueue leading command with count
						// Then enqueue each command arg alone with a no-op command
						for (const auto& range : ranges)
						{
							if (reg >= range.first && reg < range.first + range.second)
							{
								const u32 remaining = std::min<u32>(fifo_ctrl->get_remaining_args_count() + 1,
									(fifo_ctrl->last_cmd() & RSX_METHOD_NON_INCREMENT_CMD_MASK) ? -1 : (range.first + range.second) - reg);

								commands.back().rsx_command.first = (fifo_ctrl->last_cmd() & RSX_METHOD_NON_INCREMENT_CMD_MASK) | (reg << 2) | (remaining << 18);

								for (u32 i = 1; i < remaining && fifo_ctrl->get_pos() + i * 4 != (ctrl->put & ~3); i++)
								{
									replay_cmd.rsx_command = std::make_pair(0, vm::read32(iomap_table.get_addr(fifo_ctrl->get_pos()) + (i * 4)));

									commands.push_back(replay_cmd);
								}

								break;
							}
						}

						break;
					}
					}
				}
			}

			if (m_flattener.is_enabled()) [[unlikely]]
			{
				// vanillad1: flatten repeat draws (P8): at a BEGIN, look ahead at the block's draw words (one contiguous range or none)
				const bool vd1_begin = FIFO::vd1_flatten_enabled() && (command.reg >> 2) == NV4097_SET_BEGIN_END && command.value;
				m_flattener.vd1m_pos = fifo_ctrl->get_pos(); // vanillad1: X527.17h DMERGE: the run's FIFO span
				if ((command.reg >> 2) == NV4097_SET_BEGIN_END && command.value && in_begin_end) [[unlikely]]
				{
					// X527.17j review 5: a BEGIN the flattener may chain: did the gap's writes insert a barrier into the open clause
					m_flattener.vd1m_open_barrier = method_registers.current_draw_clause.vd1_ends_with_barrier();
				}
				const auto vd1_op = m_flattener.test(command, m_ctx->register_state->registers.data(), vd1_begin ? vd1_peek_range() : 0);
				if (m_flattener.vd1m_take_touched()) [[unlikely]]
				{
					// X527.17h DMERGE: the open clause is SP40's (stage 1's replay rules apply to it); before an EMIT_END draws it
					method_registers.current_draw_clause.vd1_dmerge = true;
				}
				switch (vd1_op)
				{
				case FIFO::NOTHING:
				{
					break;
				}
				case FIFO::EMIT_END:
				{
					// Emit end command to close existing scope
					AUDIT(in_begin_end);
					methods[NV4097_SET_BEGIN_END](m_ctx, NV4097_SET_BEGIN_END, 0);
					break;
				}
				case FIFO::EMIT_BARRIER:
				{
					AUDIT(in_begin_end);
					methods[NV4097_SET_BEGIN_END](m_ctx, NV4097_SET_BEGIN_END, 0);
					methods[NV4097_SET_BEGIN_END](m_ctx, NV4097_SET_BEGIN_END, m_flattener.get_primitive());
					break;
				}
				default:
				{
					fmt::throw_exception("Unreachable");
				}
				}

				if (command.reg == FIFO::FIFO_DISABLED_COMMAND)
				{
					// Optimized away
					continue;
				}
			}

			const u32 reg = (command.reg & 0xffff) >> 2;
			const u32 value = command.value;
			// vanillad1: label batching (P9): burst mode (n = 1) flushes at the first command that is not a label method; any n before a wait
			// vanillad1: label safety (X421): bit 2 also before NV406E_SET_REFERENCE; the trace notes references and acquires
			if (m_vd1_label_open && (reg == NV406E_SEMAPHORE_ACQUIRE || (m_vd1_label_n == 1 &&
				reg != NV4097_SET_SEMAPHORE_OFFSET && reg != NV4097_BACK_END_WRITE_SEMAPHORE_RELEASE && reg != NV4097_TEXTURE_READ_SEMAPHORE_RELEASE) ||
				((m_vd1_label_safe & 2) && reg == NV406E_SET_REFERENCE)) && !vd1_ev::t1()) [[unlikely]] // vanillad1: X548.3 T1: mode 2's test follows
			{
				vd1_s2::sync(vd1_ticket::event::position); // vanillad1: X548.3 S2.1: the batch is B's (mode 1 only)
				m_vd1_flush_why = reg == NV406E_SEMAPHORE_ACQUIRE ? 'A' : (reg == NV406E_SET_REFERENCE ? 'R' : '1');
				vd1_label_flush();
			}
			// vanillad1: X548.3 T1 (mode 2; the flag is set only there): the same flush at stock's place (before SP42 / SP58 and the
			// decode), decided by A's maybe flag and the batch's settings, B testing its own open flag. Before the word's decode:
			// the marker's ticket carries the earlier words only and the global holds no more (B's file equals it after)
			if (vd1_t1_run && vd1_ev::g_a.label_maybe && (reg == NV406E_SEMAPHORE_ACQUIRE || (m_vd1_label_n == 1 &&
				reg != NV4097_SET_SEMAPHORE_OFFSET && reg != NV4097_BACK_END_WRITE_SEMAPHORE_RELEASE && reg != NV4097_TEXTURE_READ_SEMAPHORE_RELEASE) ||
				((m_vd1_label_safe & 2) && reg == NV406E_SET_REFERENCE))) [[unlikely]]
			{
				const u32 why = reg == NV406E_SEMAPHORE_ACQUIRE ? 'A' : (reg == NV406E_SET_REFERENCE ? 'R' : '1');
				vd1_s2::post(vd1_ticket::event::position, vd1_ev::position_t{ vd1_ev::position_label, why });
				vd1_ev::g_a.label_maybe = false;
				if (vd1_t2_run) [[unlikely]]
				{
					vd1_at::lz_flush_posted(); // vanillad1: X548.3 T2 lazy: a label-flush marker
				}
			}
			if (m_vd1_ltrace && (reg == NV406E_SET_REFERENCE || reg == NV406E_SEMAPHORE_ACQUIRE)) [[unlikely]]
			{
				vd1_label_note(reg == NV406E_SET_REFERENCE ? 'R' : 'A', fifo_ctrl->get_pos(), value);
			}

			if (vd1_mcount) [[unlikely]]          // X527.17d MCOUNT: the word, and whether the register held it already
			{
				auto& m = vd1_mc();
				auto& e = m.by_reg[reg & 0x3fff];
				const bool held = m_ctx->register_state->registers[reg] == value;
				const bool handled = methods[reg] != nullptr;
				e.words++;
				e.same += held;
				m.words++;
				m.same += held;
				m.handled += handled;
				m.same_handled += held && handled;
				if ((m.words & 0xffff) == 0)
				{
					vd1_mc_log();
				}
			}

			if (vd1_dmerge_count) [[unlikely]]    // X527.17h DMERGE SP40=2: what SP40=1 would chain, from the plain stream
			{
				FIFO::vd1m_observe(reg, value, m_ctx->register_state->registers.data(), fifo_ctrl->get_pos());
			}

			if (vd1_split) [[unlikely]]
			{
				vd1_split_word(reg, value, vd1_split); // vanillad1: X527.18 SPLIT (SP41)
			}

			// vanillad1 (X527.16g): SP42: an already held value to a pure setter or a register without a handler
			if (vd1_held) [[unlikely]]
			{
				auto& h = s_vd1_held;

				if ((++h.words & 0xffff) == 0)
				{
					vd1_held_log(vd1_held_mode);
				}

				if (const u8 kind = (*vd1_held)[reg]; kind && m_ctx->register_state->registers[reg] == value)
				{
					(kind == 1 ? h.pure : h.none)++;

					if (vd1_held_mode == 1)
					{
						continue;
					}
				}
			}

			// vanillad1: X535 (live SP58=1, a test build's switch that breaks the picture on purpose): a transform-constant word is
			// stepped over before its decode and its handler (whose batch copy and constant patching then never run), so
			// SPLIT's other handlers read the real cost of the per-object constant uploads. The GPU reads stale constants.
			if (vd1_tcdrop && reg >= NV4097_SET_TRANSFORM_CONSTANT && reg < NV4097_SET_TRANSFORM_CONSTANT + 32) [[unlikely]]
			{
				continue;
			}

			m_ctx->register_state->decode(reg, value);

			if (vd1_ticket::g_on) [[unlikely]] // vanillad1: X548.3 S1: the word is part of the next back-half event's ticket
			{
				vd1_ticket::mark_word(reg);
				if (this->in_begin_end && reg != NV4097_SET_BEGIN_END && reg != NV4097_DRAW_ARRAYS && reg != NV4097_DRAW_INDEX_ARRAY &&
					reg != NV4097_INLINE_ARRAY && reg != NV4097_ARRAY_ELEMENT16 && reg != NV4097_ARRAY_ELEMENT32)
				{
					vd1_ticket::g_ctr.inside_words++;
				}
			}

			if (auto method = methods[reg])
			{
				if (m_profiler.enabled && reg != NV406E_SEMAPHORE_ACQUIRE) [[unlikely]] // vanillad1: RSX timers (P3)
				{
					const u64 vd1_t0 = get_system_time();
					method(m_ctx, reg, value);
					m_frame_stats.vd1_methods += static_cast<s64>(get_system_time() - vd1_t0);
				}
				else if (vd1_split) [[unlikely]]
				{
					// vanillad1: X527.18 SPLIT (SP41): the draw's begin / end always timed, every other handler one word in 8
					auto& c = vd1_split::ctr();
					const bool draw = reg == NV4097_SET_BEGIN_END;
					const bool timed = draw || (++c.sample_tick & 7u) == 0;
					const u64 t0 = timed ? utils::get_tsc() : 0;
					method(m_ctx, reg, value);
					if (timed)
					{
						const u64 d = utils::get_tsc() - t0;
						if (draw) c.end_tsc += d;
						else
						{
							c.other_tsc_sampled += d;
							c.sampled_words++;
							if (vd1_split_b_method(reg)) c.b_other_tsc_sampled += d; // vanillad1: X548.3 SPLIT AB
							if (vd1_mtime_on) [[unlikely]] // vanillad1: X535 METHODTIME (SP59)
							{
								auto& mt = vd1_mtime();
								mt.tsc[reg & 0x3fff] += d;
								mt.words[reg & 0x3fff]++;
							}
						}
					}
				}
				else if (vd1_t1_run) [[unlikely]]
				{
					// vanillad1: X548.3 T2 step 0 (vd1_events.h g_at): A's posting split: one handler call in 16 timed, the posts
					// inside it taken out (the payload build); every call counted, and whether it posted
					auto& at = vd1_ev::g_at;
					at.calls++;
					const u64 p0 = at.posts;
					if ((at.call_sample++ & 15) == 0)
					{
						at.tsc_in_posts = 0;
						at.time_posts = true;
						const u64 t0 = utils::get_tsc();
						method(m_ctx, reg, value);
						const u64 d = utils::get_tsc() - t0;
						at.time_posts = false;
						if (at.posts != p0)
						{
							at.calls_posting++;
							at.calls_timed_posting++;
							at.tsc_payload += d - std::min(d, at.tsc_in_posts);
						}
					}
					else
					{
						method(m_ctx, reg, value);
						at.calls_posting += at.posts != p0;
					}
				}
				else
				{
					method(m_ctx, reg, value);
				}

				// vanillad1: X548.3 T2: mode 3, A's own again (A is not the cpu thread: a handler that gave up at a stop sets it; B's
				// flags are B's)
				if (vd1_t2_run ? vd1_at::take_again() : !!(state & cpu_flag::again))
				{
					m_ctx->register_state->decode(reg, m_ctx->register_state->latch);
					// vanillad1: X548.3 S2.1: a sync point inside the handler may have carried the word's first mark already
					if (vd1_ticket::g_on) [[unlikely]] vd1_ticket::mark_word(reg);
					break;
				}
			}
			else if (m_ctx->register_state->latch != value)
			{
				// Something changed, set signal flags if any specified
				VD1_GS(m_ctx) |= state_signals[reg]; // vanillad1: X548.3 T2: A's own flags in mode 3 (carried to B), else the thread's
			}
		}
		while (fifo_ctrl->read_unsafe(command) || vd1_fchain_next(command)); // vanillad1: X527.17 FCHAIN (SP18)

		fifo_ctrl->sync_get();

		if (vd1_split) [[unlikely]]
		{
			vd1_split_run_done(vd1_split_t0); // vanillad1: X527.18 SPLIT (SP41)
		}

		if (vd1_t1_run) [[unlikely]]
		{
			vd1_a_posting_log(); // vanillad1: X548.3 T2 step 0: A's posting split (its own 10-s window)
		}
	}
}
