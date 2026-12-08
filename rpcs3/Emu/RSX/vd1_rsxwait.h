#pragma once

// vanillad1: X548.1 instruments (docs/plans/windows_frame/measure.md "Step 3"): where the RSX thread's time goes outside
// its work, and the frames it flips. Header only. RSX thread only: tl_rsx (set in thread::on_task) keeps every other thread
// out, so the stack, the counters and the tables are plain fields.
//
// One stack of timed waits. A wait pushes an entry (one TSC read) and pops it (one TSC read); at the pop its EXCLUSIVE time
// (its whole time minus the waits nested inside it) is booked to its kind, and its whole time is added to the inner time of
// the entry under it. So no time is booked twice. The idle waits (an empty command list, a self-jump) are opened at
// run_FIFO's FIFO_EMPTY and closed in run_FIFO's "state != running" block before the next method is dispatched; the
// local tasks on_task runs while idle (do_local_task, zcull and DMA updates) are pushed as k_local, which is work, not a wait.
// At a window's end the open entries are cut: the part so far is booked to that window (a wait open across a window's end is
// split there, also for its max).
//
// Live switch SP62 (vd1_live.h):
//   0 = FRAME 5s only (always on; its own cost is in its line): the frames from the flip and the waits it times around a real
//       wait (card, empty list, self-jumps, semaphore, pause, submit worker); nothing per lock (X548.3 s2c: the texture cache
//       lock's pre-wait, the lock holder's note and the per-wait RSXWAIT booking run only with SP62=1, read through g_w_on).
//   1 = FRAME 5s + RSXWAIT 10s: the same waits by place (card call site, the address read back, the semaphore's address, the
//       self-jump's address, the lock), and by how the thread waits (spin / inside a driver call / OS sleep); the texture
//       cache's lock is timed as well (a try-lock first at each of its RSX-thread sites, so only with this switch).
//   2 = nothing (FRAME off too: to read FRAME's own cost, e.g. by SP41's busy against SP62=0).
//
// Lines: "vanillad1: FRAME 5s: ..." (every 5 s of flips), "vanillad1: RSXWAIT 10s: ..." and "vanillad1: RSXWAIT 10s places:
// ..." (every 10 s while SP62=1). All times are host TSC on this thread, as ms a second of the window.

#include "util/types.hpp"
#include "util/tsc.hpp"
#include "util/sysinfo.hpp"
#include "util/logs.hpp"
#include "Utilities/StrFmt.h"
#include "Utilities/Thread.h" // vanillad1: X548.3 build W: the lock holder's name
#include "Emu/vd1_live.h"
#include "Emu/RSX/vd1_build.h" // vanillad1: X548.3 s2b part c: VD1_NOSPLIT compiles FRAME 5s / RSXWAIT out
#include "Emu/Memory/vm.h" // vanillad1: X548.3 FRAME marks: the pacer's period, read from the game's time control

#include <algorithm>
#include <atomic>
#include <cstring>
#include <string>

// vanillad1: X548.3 (f) 2: the texture cache asked by the late-read check (RSXThread.cpp lr_check_b, on B = the RSX thread) about a
// slot's range at B's moment. Here because VKPresent.cpp and RSXThread.cpp both include this header. VKGSRender::flip (VKPresent.cpp)
// sets the probe and its owner (the renderer) when the owner is not itself: one relaxed load a flip in every mode. The check calls
// it only for an unexplained difference in mode 4, and only when the owner is the current renderer. The answer: r_ran, the
// contexts (rsx::texture_upload_context bits) of the sections in the range that are not dirty, r_locked / r_flushable when one is,
// r_inside when the whole range lies in one section's range.
namespace rsx
{
	class thread;
}

namespace rsx::vd1_tcq
{
	using probe_t = u32 (*)(thread* renderer, u32 ea, u32 len);
	inline std::atomic<probe_t> g_probe{ nullptr };
	inline std::atomic<thread*> g_owner{ nullptr }; // as an rsx::thread* (VKGSRender's other base moves the address)
	enum : u32 { r_ctx_mask = 0xffu, r_locked = 1u << 8, r_flushable = 1u << 9, r_inside = 1u << 10, r_ran = 1u << 31 };
}

namespace rsx::vd1_wait
{
	// What the thread waits for (the kinds a FRAME line splits the window into)
	enum kind : u8
	{
		k_card,      // the card: a fence, an event, a query, a present or acquire, a readback, polled until the card is done
		k_empty,     // an empty command list: put == get, or a packet's argument not yet put (the game has not written more)
		k_sdsm,      // the self-jump at sdsm's wait block (the SPUs' shadow job not done yet; known with VANILLAD1_GPU_SDSM set)
		k_selfjump,  // any other jump-to-self the FIFO spins on (the game's own idle jump)
		k_semaphore, // NV406E_SEMAPHORE_ACQUIRE waiting for its value
		k_lock,      // another thread holds the RSX thread (pause), the submit worker, the texture cache's lock (SP62=1), the emulator paused
		k_local,     // NOT a wait: on_task's local tasks while idle, on_semaphore_acquire_wait's inside a wait: taken out of the
		             // wait around them (FRAME counts it as work)
		k_count
	};

	// Where the thread waits for the card (k_card). A site tag set by a caller names the wait inside it; the outermost tag wins.
	enum card_site : u8
	{
		cs_fence,          // vk::wait_for_fence with no tag around it
		cs_event,          // vk::wait_for_event with no tag around it
		cs_frame_cleanup,  // VKPresent.cpp frame_context_cleanup: a queued frame's command buffer (the frames in flight)
		cs_cb_reuse,       // command_buffer_chunk::reset: the next primary command buffer of the ring is still on the card
		cs_hard_sync,      // flush_command_queue(true): the hard sync's waits
		cs_drain,          // flush_command_queue(true): the queued frames polled (the polls that found nothing done: one wait a sync)
		cs_readback,       // texture cache flush_set on this thread: its copy waited for (address: the fault address)
		cs_flush_service,  // VK do_local_task: another thread's readback (its card wait and copy), waited for here (address: the
		                   // fault address the last requesting thread posted)
		cs_sdsm_retire,    // sdsm on the GPU (VANILLAD1_GPU_SDSM=1): its readback event at the self-jump
		cs_query,          // a zcull query's result polled (query_pool_manager::get_query_result)
		cs_acquire,        // vkAcquireNextImageKHR (the flip)
		cs_present,        // vkQueuePresentKHR (the flip)
		cs_count
	};

	// Who holds the thread (k_lock)
	enum lock_site : u8
	{
		ls_pause,      // external_interrupt_lock: another thread paused the RSX thread (wait_pause)
		ls_emu_pause,  // the emulator paused (cpu_wait's 16-ms wait)
		ls_submit,     // a fence not yet submitted by the submit worker (fence::wait_flush)
		ls_texcache,   // the texture cache's lock held by another thread (SP62=1 only)
		ls_count
	};

	// How the thread waits
	enum mech : u8
	{
		m_spin,   // a loop on this thread (pause, yield, umwait): the core stays the thread's
		m_driver, // inside a Vulkan call (vkWaitForFences, acquire, present): the driver decides whether it spins or sleeps
		m_sleep,  // an OS wait (a shared_mutex, thread_ctrl::wait_on)
		m_count
	};

	inline const char* card_site_name(u32 s)
	{
		static const char* const names[cs_count] = { "fence (untagged)", "event (untagged)", "frame cleanup", "command buffer reuse",
			"hard sync", "hard sync drain polls", "readback here", "readback for another thread", "sdsm retire", "zcull query",
			"acquire", "present" };
		return s < cs_count ? names[s] : "?";
	}

	inline const char* lock_site_name(u32 s)
	{
		static const char* const names[ls_count] = { "paused by another thread", "emulator paused", "submit worker", "texture cache lock" };
		return s < ls_count ? names[s] : "?";
	}

	// Set in thread::on_task on the RSX thread
	inline thread_local bool tl_rsx = false;

	// The caller's tag for the next card wait (outermost wins)
	inline thread_local u8 tl_site = 0xff;
	inline thread_local u32 tl_addr = 0;

	// The fault address the last thread that posted a flush request faulted on (VKGSRender::on_access_violation)
	inline std::atomic<u32> g_flush_addr{0};

	// vanillad1: X548.3 build W (the lead): who HOLDS the texture cache's lock while the RSX thread waits for it (RSXWAIT,
	// SP62=1). The lock notes its exclusive holder when taken (texture_cache.h vd1_census_mutex): the thread's name and a coarse
	// site tag (site_tag: the fault path, map, unmap). Shared holders (reader_lock) are not noted: "shared or untracked".
	inline thread_local const char* tl_lock_site = nullptr;
	struct site_tag
	{
		const char* prev;
#if VD1_NOSPLIT // vanillad1: X548.3 s2b part c: the census compiled out with RSXWAIT
		explicit site_tag(const char*) : prev(nullptr) {}
#else
		explicit site_tag(const char* s) : prev(tl_lock_site) { tl_lock_site = s; }
		~site_tag() { tl_lock_site = prev; }
#endif
		site_tag(const site_tag&) = delete;
		site_tag& operator=(const site_tag&) = delete;
	};
	struct holder_t { std::atomic<u32> seq{0}; char name[40]{}; const char* site = nullptr; };
	inline holder_t g_cache_holder;
	struct holder_snap { char name[40]{}; const char* site = nullptr; bool known = false; };
	struct holder_row { char name[40]; const char* site; u32 n; u64 tsc; };
	inline holder_row g_holder_rows[8]{};
	inline u32 g_holder_rows_n = 0, g_holder_other_n = 0, g_holder_shared_n = 0;
	inline u64 g_holder_other_tsc = 0, g_holder_shared_tsc = 0;

	inline void note_holder()
	{
		auto& h = g_cache_holder;
		const std::string n = thread_ctrl::get_name();
		h.seq.fetch_add(1, std::memory_order_acq_rel);
		const usz len = std::min<usz>(n.size(), sizeof(h.name) - 1);
		std::memcpy(h.name, n.data(), len);
		h.name[len] = 0;
		h.site = tl_lock_site;
		h.seq.fetch_add(1, std::memory_order_release);
	}

	// vanillad1: X548.3 s2b: the lock's unlock test (a holder was noted: SP62=1); false with VD1_NOSPLIT
	inline bool holder_noted()
	{
#if VD1_NOSPLIT
		return false;
#else
		return g_cache_holder.name[0] != 0;
#endif
	}

	inline void clear_holder()
	{
		auto& h = g_cache_holder;
		h.seq.fetch_add(1, std::memory_order_acq_rel);
		h.name[0] = 0;
		h.site = nullptr;
		h.seq.fetch_add(1, std::memory_order_release);
	}

	// The RSX thread, its try-lock refused: the holder as noted now (a census: racy by design, a torn read retried)
	inline holder_snap snap_holder()
	{
		holder_snap r{};
		auto& h = g_cache_holder;
		for (int i = 0; i < 3; i++)
		{
			const u32 a = h.seq.load(std::memory_order_acquire);
			if (a & 1) continue;
			std::memcpy(r.name, h.name, sizeof(r.name));
			r.name[sizeof(r.name) - 1] = 0;
			r.site = h.site;
			if (h.seq.load(std::memory_order_acquire) == a)
			{
				r.known = r.name[0] != 0;
				return r;
			}
		}
		return holder_snap{};
	}

	inline void count_holder(const holder_snap& r, u64 tsc)
	{
		if (!r.known)
		{
			g_holder_shared_tsc += tsc;
			g_holder_shared_n++;
			return;
		}
		for (u32 i = 0; i < g_holder_rows_n; i++)
		{
			auto& w = g_holder_rows[i];
			if (w.site == r.site && std::strncmp(w.name, r.name, sizeof(w.name)) == 0)
			{
				w.n++;
				w.tsc += tsc;
				return;
			}
		}
		if (g_holder_rows_n < 8)
		{
			auto& w = g_holder_rows[g_holder_rows_n++];
			std::memcpy(w.name, r.name, sizeof(w.name));
			w.site = r.site;
			w.n = 1;
			w.tsc = tsc;
			return;
		}
		g_holder_other_tsc += tsc;
		g_holder_other_n++;
	}

	// Up to 64 addresses with their time; the rest summed
	struct addr_table
	{
		static constexpr u32 size = 64;
		u32 addr[size]{};
		u64 tsc[size]{};
		u32 n[size]{};
		u64 other_tsc = 0;
		u32 other_n = 0;

		void add(u32 a, u64 t, bool count)
		{
			u32 i = (a * 0x9e3779b1u) >> 26;
			for (u32 probe = 0; probe < size; probe++, i = (i + 1) & (size - 1))
			{
				if (!n[i] && !tsc[i])
				{
					addr[i] = a;
				}
				if (addr[i] == a)
				{
					tsc[i] += t;
					n[i] += count ? 1u : 0u;
					return;
				}
			}
			other_tsc += t;
			other_n += count ? 1u : 0u;
		}

		// The k largest by time: " 0x%08x %.2f ms/s (%u)", then the rest
		void print(std::string& out, u32 k, f64 ms_per_tick, f64 secs) const
		{
			u32 order[size];
			u32 used = 0;
			for (u32 i = 0; i < size; i++)
			{
				if (n[i] || tsc[i]) order[used++] = i;
			}
			std::sort(order, order + used, [&](u32 a, u32 b) { return tsc[a] > tsc[b]; });
			u64 rest_tsc = other_tsc;
			u32 rest_n = other_n;
			for (u32 j = 0; j < used; j++)
			{
				const u32 i = order[j];
				if (j < k)
				{
					fmt::append(out, " 0x%08x %.2f ms/s (%u)", addr[i], static_cast<f64>(tsc[i]) * ms_per_tick / secs, n[i]);
				}
				else
				{
					rest_tsc += tsc[i];
					rest_n += n[i];
				}
			}
			if (rest_n || rest_tsc)
			{
				fmt::append(out, " others %.2f ms/s (%u)", static_cast<f64>(rest_tsc) * ms_per_tick / secs, rest_n);
			}
			if (!used && !rest_n)
			{
				out += " none";
			}
		}
	};

	struct entry
	{
		u64 t0;
		u64 inner;  // whole time of the entries that were nested in this one (popped)
		u32 addr;
		u8 kind, site, mech;
	};

	struct sums
	{
		u64 tsc[k_count]{};
		u32 n[k_count]{};
		u64 max[k_count]{};
	};

	// vanillad1: X548.3 FRAME marks (the X548 / X549 leads, 2026-12-07): the frame marks come from the cap, 1.08x and 1.5x the
	// pacer's period (18 / 25 ms at 60, 36 / 50 at 30): the game's time control settings (pointer 0x018daa74, X300.6 tc.py
	// CONFIG_P), +0x28 = the pacer's frame period in us (16683 at the 60 cap, 8341 with the cap lifted). Read once a 5-s window
	// on the RSX thread; anything unreadable or out of range reads as the 60 cap.
	// vanillad1: X548.3 (f) 1: the field the pacer actually loads, not +0x28 always (the Deck printed 16.68 ms at the disc's 30).
	// Mode 1 (config +0x00 != 2): its deadline is the last start + the field loaded by the instruction at 0x0029ec2c, `ld r3,d(r5)`:
	// the disc's word 0xe8650008 (+0x08, 33366 at 30), 'X300.6 above 30' (patches/opt/above_30.yml) 0xe8650028 (+0x28). The word is
	// read from guest memory, so it is the patched one. Mode 2: slots k x +0x28 after the vblank (re/notes/X548.1/pacer.py). A word
	// that is not `ld r3,d(r5)` (another patch there) reads +0x28 and says so (how = 'u'). how: 'l' the load word, 'm' mode 2,
	// 'u' the word not known, 'f' the fallback (unreadable or out of range).
	struct pacer_period_t
	{
		u32 us = 16683;
		u8 off = 0x28;
		char how = 'f';
	};

	inline pacer_period_t pacer_period()
	{
		constexpr u32 config_p = 0x018daa74, load_ea = 0x0029ec2c;
		pacer_period_t r{};
		if (!vm::check_addr(config_p, vm::page_readable, 4))
		{
			return r;
		}
		const u32 c = vm::read32(config_p);
		if (!c || !vm::check_addr(c, vm::page_readable, 0x30))
		{
			return r;
		}
		u8 off = 0x28;
		char how = 'u';
		if (vm::read32(c) == 2u)
		{
			how = 'm';
		}
		else if (vm::check_addr(load_ea, vm::page_readable, 4))
		{
			const u32 w = vm::read32(load_ea);
			if ((w & 0xffff0003u) == 0xe8650000u && (w & 0xfffcu) <= 0x28u && !(w & 7u)) // ld r3,d(r5), d a field 0..0x28
			{
				off = static_cast<u8>(w & 0xfffcu);
				how = 'l';
			}
		}
		const s64 v = static_cast<s64>(static_cast<u64>(vm::read64(c + off)));
		if (v >= 4000 && v <= 200000)
		{
			r.us = static_cast<u32>(v);
			r.off = off;
			r.how = how;
		}
		return r;
	}

	struct state_t
	{
		static constexpr u32 depth_max = 8;
		entry stack[depth_max]{};
		u32 depth = 0;
		bool idle_open = false;   // stack[idle_level] is an idle episode
		u32 idle_level = 0;

		// FRAME (5 s)
		u64 f_t0 = 0;             // the window's start (TSC); 0 = no window yet (the first flip starts it)
		u64 f_last_flip = 0;
		u32 f_flips = 0, f_over18 = 0, f_over25 = 0;
		u32 f_period_us = 16683; // vanillad1: X548.3 FRAME marks: the pacer's frame period this window (the marks are 1.08x and 1.5x it)
		pacer_period_t f_pp{}; // vanillad1: X548.3 (f) 1: which field it came from (the line says)
		u64 f_worst = 0;
		sums f;
		u64 f_reads = 0;          // this header's own TSC reads in the window
		u32 f_overflow = 0;       // pushes refused (the stack full): not booked
		u64 f_readback = 0, f_texlock = 0; // vanillad1: X548.3 build W: of the card the read-back here; of the lock the texture cache's
		u32 f_w_flips = 0;        // vanillad1: X548.3 s2c: the window's flips with RSXWAIT on (SP62=1: the texture cache lock timed)

		// RSXWAIT (10 s, SP62=1); a window starts again when SP62 becomes 1 and is dropped when it leaves 1, so a line covers
		// 10 s with the switch on throughout
		u64 w_t0 = 0;
		bool w_on = false;        // SP62 was 1 at the last flip
		sums w;
		u64 w_mech[m_count]{};
		u64 w_card_tsc[cs_count]{}, w_card_max[cs_count]{}, w_card_spin[cs_count]{};
		u32 w_card_n[cs_count]{};
		u64 w_lock_tsc[ls_count]{}, w_lock_max[ls_count]{};
		u32 w_lock_n[ls_count]{};
		addr_table w_readback, w_sema, w_jump;
	};

	inline state_t g_state;

	inline u32 mode()
	{
#if VD1_NOSPLIT
		return 2; // vanillad1: X548.3 s2b part c: "nothing" as a constant: FRAME 5s and RSXWAIT compiled out (SP62 does nothing)
#else
		return vd1::live(vd1::lf::SP62);
#endif
	}

	// vanillad1: X548.3 s2c: RSXWAIT on (SP62=1), as of the last flip (refresh_xc). Every per-lock or per-wait cost beyond
	// FRAME's own clock reads tests this one global (the texture cache lock's pre-wait and holder note, book()'s RSXWAIT part),
	// so with SP62=0 a cache lock costs one plain load. Atomic only for the other threads' reads (relaxed = a plain load).
	// It is also the census split's gate (texture_cache.h vd1_xc::part_scope; VKGSRender.cpp's fault): s2b's g_xc_on was
	// SP62=1 or EXPWB on; with EXPWB removed (s2c; it stays on p41-x548-expwb) the two were the same bool, so g_xc_on is gone.
	inline std::atomic<bool> g_w_on{ false };

	inline bool rsxwait_on()
	{
#if VD1_NOSPLIT
		return false; // vanillad1: X548.3 s2c: RSXWAIT compiled out (a constant, the tests fold away)
#else
		return g_w_on.load(std::memory_order_relaxed);
#endif
	}

	inline void refresh_xc()
	{
		g_w_on.store(mode() == 1, std::memory_order_relaxed); // vanillad1: X548.3 s2c: SP62 read once a flip, here (EXPWB's read gone)
	}

	inline u64 clk()
	{
		g_state.f_reads++;
		return utils::get_tsc();
	}

	// Books an entry's exclusive time (count = false for a window's cut: the wait is still open)
	inline void book(const entry& e, u64 excl, bool count)
	{
		auto& s = g_state;
		const u32 k = e.kind;
		s.f.tsc[k] += excl;
		s.f.n[k] += count ? 1u : 0u;
		s.f.max[k] = std::max(s.f.max[k], excl);
		if (k == k_card && e.site == cs_readback) s.f_readback += excl; // vanillad1: X548.3 build W
		if (k == k_lock && e.site == ls_texcache) s.f_texlock += excl;

		if (!rsxwait_on()) // vanillad1: X548.3 s2c: the global set at the flip (was a live read a wait)
		{
			return;
		}

		s.w.tsc[k] += excl;
		s.w.n[k] += count ? 1u : 0u;
		s.w.max[k] = std::max(s.w.max[k], excl);
		if (k != k_local && e.mech < m_count)
		{
			s.w_mech[e.mech] += excl;
		}

		switch (k)
		{
		case k_card:
			if (e.site < cs_count)
			{
				s.w_card_tsc[e.site] += excl;
				s.w_card_n[e.site] += count ? 1u : 0u;
				s.w_card_max[e.site] = std::max(s.w_card_max[e.site], excl);
				if (e.mech == m_spin) s.w_card_spin[e.site] += excl;
			}
			if (e.addr) s.w_readback.add(e.addr, excl, count);
			break;
		case k_lock:
			if (e.site < ls_count)
			{
				s.w_lock_tsc[e.site] += excl;
				s.w_lock_n[e.site] += count ? 1u : 0u;
				s.w_lock_max[e.site] = std::max(s.w_lock_max[e.site], excl);
			}
			break;
		case k_semaphore:
			s.w_sema.add(e.addr, excl, count);
			break;
		case k_sdsm:
		case k_selfjump:
			s.w_jump.add(e.addr, excl, count);
			break;
		default:
			break;
		}
	}

	inline bool push(u8 k, u8 site, u8 how, u32 addr)
	{
#if VD1_NOSPLIT
		return false; // vanillad1: X548.3 s2b part c
#endif
		if (!tl_rsx || mode() == 2)
		{
			return false;
		}
		auto& s = g_state;
		if (s.depth == state_t::depth_max)
		{
			s.f_overflow++;
			return false;
		}
		s.stack[s.depth++] = entry{ clk(), 0, addr, k, site, how };
		return true;
	}

	inline void pop()
	{
		auto& s = g_state;
		if (!s.depth)
		{
			return;
		}
		const u64 now = clk();
		const entry& e = s.stack[--s.depth];
		const u64 dt = now - e.t0;
		book(e, dt - std::min(dt, e.inner), true);
		if (s.depth)
		{
			s.stack[s.depth - 1].inner += dt;
		}
		if (s.idle_open && s.depth <= s.idle_level)
		{
			s.idle_open = false;
		}
	}

	// A wait: pushed if this is the RSX thread and SP62 != 2
	struct scope
	{
		bool on;
		scope(u8 k, u8 site, u8 how, u32 addr = 0) : on(push(k, site, how, addr)) {}
		~scope() { if (on) pop(); }
		void end() { if (on) { pop(); on = false; } }
		scope(const scope&) = delete;
		scope& operator=(const scope&) = delete;
	};

	// A card wait at a primitive: the caller's tag names it, else dflt
	struct card_scope
	{
		bool on;
#if VD1_NOSPLIT
		card_scope(u8, u8) : on(false) {} // vanillad1: X548.3 s2b part c
#else
		card_scope(u8 dflt, u8 how)
			: on(tl_rsx && push(k_card, tl_site != 0xff ? tl_site : dflt, how, tl_site != 0xff ? tl_addr : 0u)) {}
#endif
		~card_scope() { if (on) pop(); }
		void end() { if (on) { pop(); on = false; } } // before work that follows the wait in the same function
		card_scope(const card_scope&) = delete;
		card_scope& operator=(const card_scope&) = delete;
	};

	// A caller's tag for the card waits inside it (no clock; the outermost tag wins)
	struct tag
	{
		bool set;
#if VD1_NOSPLIT
		tag(u8, u32 = 0) : set(false) {} // vanillad1: X548.3 s2b part c
#else
		tag(u8 site, u32 addr = 0) : set(tl_rsx && tl_site == 0xff)
		{
			if (set) { tl_site = site; tl_addr = addr; }
		}
#endif
		~tag() { if (set) { tl_site = 0xff; tl_addr = 0; } }
		tag(const tag&) = delete;
		tag& operator=(const tag&) = delete;
	};

	// A card wait timed by its caller (the drain polls, summed): dt in TSC, already exclusive (nothing nested in it)
	inline void add_card(u8 site, u8 how, u64 dt)
	{
		auto& s = g_state;
		const entry e{ 0, 0, 0, k_card, site, how };
		book(e, dt, true);
		if (s.depth)
		{
			s.stack[s.depth - 1].inner += dt;
		}
	}

	// run_FIFO's FIFO_EMPTY: the idle wait of this kind at this address is open (switched if another was)
	inline void idle([[maybe_unused]] u8 k, [[maybe_unused]] u32 addr)
	{
#if VD1_NOSPLIT
		return; // vanillad1: X548.3 s2b part c
#endif
		auto& s = g_state;
		if (s.idle_open)
		{
			const entry& e = s.stack[s.idle_level];
			if (e.kind == k && e.addr == addr && s.depth == s.idle_level + 1)
			{
				return;
			}
			while (s.depth > s.idle_level)
			{
				pop();
			}
			s.idle_open = false;
		}
		if (push(k, 0, m_spin, addr))
		{
			s.idle_open = true;
			s.idle_level = s.depth - 1;
		}
	}

	// run_FIFO, before a method is dispatched after an idle stretch
	inline void idle_end()
	{
#if VD1_NOSPLIT
		return; // vanillad1: X548.3 s2b part c
#endif
		auto& s = g_state;
		if (!s.idle_open)
		{
			return;
		}
		while (s.depth > s.idle_level)
		{
			pop();
		}
		s.idle_open = false;
	}

	// on_task's local tasks: timed only while an idle wait is open (they are work, not idle)
	struct local_scope
	{
		bool on;
		local_scope() : on(!VD1_NOSPLIT && g_state.idle_open && push(k_local, 0, m_spin, 0)) {} // vanillad1: s2b part c: off
		~local_scope() { if (on) pop(); }
		local_scope(const local_scope&) = delete;
		local_scope& operator=(const local_scope&) = delete;
	};

	// A window's end: the open entries' parts so far are booked, their clocks restart at now
	inline void cut(u64 now)
	{
		auto& s = g_state;
		u64 above_t0 = now; // the open entry above this one: its start before its cut (none above the top: 0 time)
		for (u32 i = s.depth; i-- > 0;)
		{
			entry& e = s.stack[i];
			const u64 dt = now - e.t0;
			const u64 used = std::min(dt, e.inner + (now - above_t0));
			book(e, dt - used, false);
			above_t0 = e.t0;
			e.t0 = now;
			e.inner = 0;
		}
	}

	inline void rsxwait_log(u64 now, f64 ms_per_tick)
	{
		auto& s = g_state;
		const f64 secs = static_cast<f64>(now - s.w_t0) * ms_per_tick / 1000.;
		if (secs <= 0.)
		{
			return;
		}
		const auto ms = [&](u64 t) { return static_cast<f64>(t) * ms_per_tick / secs; };
		const auto mx = [&](u64 t) { return static_cast<f64>(t) * ms_per_tick; };
		const sums& w = s.w;

		rsx_log.notice("vanillad1: RSXWAIT 10s: SP62=%u, %.2f s, ms a second of the RSX thread, each wait without the waits inside it: "
			"card %.1f (%u, max %.2f ms), empty list %.1f (%u, max %.2f ms), sdsm self-jump %.1f (%u, max %.2f ms), other self-jumps %.1f "
			"(%u, max %.2f ms), semaphore %.1f (%u, max %.2f ms), lock %.1f (%u, max %.2f ms); local tasks inside waits %.1f (%u; work, "
			"taken out of the waits); all waits by how: spin %.1f, inside a driver call %.1f, OS sleep %.1f",
			mode(), secs, ms(w.tsc[k_card]), w.n[k_card], mx(w.max[k_card]), ms(w.tsc[k_empty]), w.n[k_empty], mx(w.max[k_empty]),
			ms(w.tsc[k_sdsm]), w.n[k_sdsm], mx(w.max[k_sdsm]), ms(w.tsc[k_selfjump]), w.n[k_selfjump], mx(w.max[k_selfjump]),
			ms(w.tsc[k_semaphore]), w.n[k_semaphore], mx(w.max[k_semaphore]), ms(w.tsc[k_lock]), w.n[k_lock], mx(w.max[k_lock]),
			ms(w.tsc[k_local]), w.n[k_local], ms(s.w_mech[m_spin]), ms(s.w_mech[m_driver]), ms(s.w_mech[m_sleep]));

		std::string places = "card by site:";
		bool any = false;
		for (u32 i = 0; i < cs_count; i++)
		{
			if (!s.w_card_n[i] && !s.w_card_tsc[i]) continue;
			any = true;
			fmt::append(places, " %s %.2f ms/s (%u, max %.2f ms, spin %.2f ms/s)", card_site_name(i), ms(s.w_card_tsc[i]), s.w_card_n[i],
				mx(s.w_card_max[i]), ms(s.w_card_spin[i]));
		}
		if (!any) places += " none";
		places += " | card by address read back:";
		s.w_readback.print(places, 8, ms_per_tick, secs);
		places += " | semaphores by address:";
		s.w_sema.print(places, 6, ms_per_tick, secs);
		places += " | self-jumps by address:";
		s.w_jump.print(places, 4, ms_per_tick, secs);
		places += " | locks:";
		any = false;
		for (u32 i = 0; i < ls_count; i++)
		{
			if (!s.w_lock_n[i] && !s.w_lock_tsc[i]) continue;
			any = true;
			fmt::append(places, " %s %.2f ms/s (%u, max %.2f ms)", lock_site_name(i), ms(s.w_lock_tsc[i]), s.w_lock_n[i], mx(s.w_lock_max[i]));
		}
		if (!any) places += " none";
		places += " | the texture cache lock's holder while waited for (exclusive, as noted):"; // vanillad1: X548.3 build W
		for (u32 i = 0; i < g_holder_rows_n; i++)
		{
			const auto& r = g_holder_rows[i];
			fmt::append(places, " %s / %s %.2f ms/s (%u)", r.name, r.site ? r.site : "-", ms(r.tsc), r.n);
		}
		fmt::append(places, "; other holders %.2f ms/s (%u); shared or untracked %.2f ms/s (%u)", ms(g_holder_other_tsc), g_holder_other_n,
			ms(g_holder_shared_tsc), g_holder_shared_n);
		rsx_log.notice("vanillad1: RSXWAIT 10s places: %s", places);
	}

	inline void reset_rsxwait(u64 now)
	{
		auto& s = g_state;
		s.w = {};
		for (auto& v : s.w_mech) v = 0;
		for (u32 i = 0; i < cs_count; i++) s.w_card_tsc[i] = s.w_card_max[i] = s.w_card_spin[i] = 0, s.w_card_n[i] = 0;
		for (u32 i = 0; i < ls_count; i++) s.w_lock_tsc[i] = s.w_lock_max[i] = 0, s.w_lock_n[i] = 0;
		s.w_readback = {};
		s.w_sema = {};
		s.w_jump = {};
		g_holder_rows_n = g_holder_other_n = g_holder_shared_n = 0; // vanillad1: X548.3 build W
		g_holder_other_tsc = g_holder_shared_tsc = 0;
		s.w_t0 = now;
	}

	// thread::flip for a guest flip (info.emu_flip), on the RSX thread: the flip-to-flip time, the 5-s and 10-s lines
	inline void on_flip()
	{
#if VD1_NOSPLIT
		return; // vanillad1: X548.3 s2b part c: FRAME 5s compiled out
#endif
		auto& s = g_state;
		if (!tl_rsx)
		{
			return;
		}

		static const u64 s_freq = utils::get_tsc_freq();
		if (!s_freq || mode() == 2)
		{
			// No TSC frequency (no line can be in ms), or switched off: the windows start again when it is back on
			s.f_t0 = s.w_t0 = s.f_last_flip = 0;
			return;
		}

		const u64 now = clk();
		const u64 t18 = s_freq * s.f_period_us * 108 / 100'000'000, t25 = s_freq * s.f_period_us * 150 / 100'000'000; // X548.3 FRAME marks
		if (!s.f_t0)
		{
			cut(now); // the waits open now count from here
			s.w_on = rsxwait_on(); // vanillad1: X548.3 s2c: as book() sees it (set at this flip by refresh_xc)
			s.f_t0 = now;
			s.f_last_flip = now;
			s.f = {};
			s.f_readback = s.f_texlock = 0; // vanillad1: X548.3 build W
			s.f_flips = s.f_over18 = s.f_over25 = 0;
			s.f_pp = pacer_period(); // vanillad1: X548.3 FRAME marks: this window's (X548.3 (f) 1: the field the pacer loads)
			s.f_period_us = s.f_pp.us;
			s.f_w_flips = 0; // vanillad1: X548.3 s2c
			s.f_worst = 0;
			s.f_reads = s.f_overflow = 0;
			reset_rsxwait(now);
			return;
		}

		const u64 gap = now - s.f_last_flip;
		s.f_last_flip = now;
		s.f_flips++;
		s.f_over18 += gap > t18 ? 1u : 0u;
		s.f_over25 += gap > t25 ? 1u : 0u;
		s.f_worst = std::max(s.f_worst, gap);

		const bool w_on = rsxwait_on(); // vanillad1: X548.3 s2c: as book() sees it
		if (w_on != s.w_on)
		{
			s.w_on = w_on;
			cut(now);
			reset_rsxwait(now); // switched on: the window starts here; switched off: what it held is dropped
		}
		s.f_w_flips += w_on ? 1u : 0u; // vanillad1: X548.3 s2c: FRAME's line says which parts it timed

		const bool f_due = now - s.f_t0 >= s_freq * 5;
		const bool w_due = w_on && now - s.w_t0 >= s_freq * 10;
		if (!f_due && !w_due)
		{
			return;
		}

		cut(now);
		const f64 ms_per_tick = 1000. / static_cast<f64>(s_freq);

		if (w_due)
		{
			rsxwait_log(now, ms_per_tick);
			reset_rsxwait(now);
		}

		if (!f_due)
		{
			return;
		}

		// This header's own clock reads in the window, each priced here: c0, 64 reads, c1 = 65 read-to-read steps
		const u64 c0 = utils::get_tsc();
		u64 sink = 0;
		for (u32 i = 0; i < 64; i++) sink += utils::get_tsc();
		const u64 c1 = utils::get_tsc();
		static volatile u64 s_sink = 0;
		s_sink = sink;
		const f64 ns_per_read = static_cast<f64>(c1 - c0) * ms_per_tick * 1e6 / 65.;

		const f64 secs = static_cast<f64>(now - s.f_t0) * ms_per_tick / 1000.;
		const auto ms = [&](u64 t) { return static_cast<f64>(t) * ms_per_tick / secs; };
		const sums& f = s.f;
		u64 waits = 0;
		for (u32 k = 0; k < k_count; k++)
		{
			if (k != k_local) waits += f.tsc[k];
		}
		const u64 window = now - s.f_t0;

		// vanillad1: X548.3 s2c: which parts this window timed. SP62=0: the frames from the flip and the waits timed around a real
		// wait only; the texture cache lock is not timed (no try-lock a lock), so its waits are in work and "of it" reads 0.
		const std::string parts = s.f_w_flips == s.f_flips ? std::string("all (SP62=1: the texture cache lock timed too)")
			: !s.f_w_flips ? std::string("SP62=0: the frames and the waits around a real wait; the texture cache lock not timed, its waits in work")
			: fmt::format("mixed: SP62=1 (the texture cache lock timed) in %u of %u flips", s.f_w_flips, s.f_flips);

		rsx_log.notice("vanillad1: FRAME 5s: %.2f s, flips %u (%.2f a second), flip to flip over 18 ms %u, over 25 ms %u (the marks %.1f / %.1f ms: 1.08x / 1.5x the pacer's %.2f ms, config +0x%02x %s), worst %.2f ms; "
			"parts %s; ms a second of the RSX thread: work %.1f (the rest: not in the waits below), card %.1f (of it the read-back here %.1f), "
			"empty list %.1f, sdsm self-jump %.1f, other self-jumps %.1f, semaphore %.1f, lock %.1f (of it the texture cache lock %.1f); own clock reads %.3f ms a second (%llu, %.1f ns each, timed here)%s",
			secs, s.f_flips, s.f_flips / secs, s.f_over18, s.f_over25, s.f_period_us * 1.08 / 1000., s.f_period_us * 1.5 / 1000., s.f_period_us / 1000.,
			u32{s.f_pp.off}, s.f_pp.how == 'l' ? "by its load word" : s.f_pp.how == 'm' ? "(mode 2)" : s.f_pp.how == 'u' ? "(its load word not known)" : "(unread: the 60 cap)",
			static_cast<f64>(s.f_worst) * ms_per_tick, parts,
			ms(window - std::min(window, waits)), ms(f.tsc[k_card]), ms(s.f_readback), ms(f.tsc[k_empty]), ms(f.tsc[k_sdsm]),
			ms(f.tsc[k_selfjump]), ms(f.tsc[k_semaphore]), ms(f.tsc[k_lock]), ms(s.f_texlock), static_cast<f64>(s.f_reads) * ns_per_read / 1e6 / secs, s.f_reads, ns_per_read,
			s.f_overflow ? fmt::format("; %u waits not timed (the stack full)", s.f_overflow) : std::string());

		s.f_t0 = now;
		s.f = {};
		s.f_readback = s.f_texlock = 0; // vanillad1: X548.3 build W
		s.f_pp = pacer_period(); // vanillad1: X548.3 FRAME marks: the next window's (X548.3 (f) 1: the field the pacer loads)
		s.f_period_us = s.f_pp.us;
		s.f_flips = s.f_over18 = s.f_over25 = 0;
		s.f_w_flips = 0; // vanillad1: X548.3 s2c
		s.f_worst = 0;
		s.f_reads = 0;
		s.f_overflow = 0;
	}
}
