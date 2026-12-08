#include "stdafx.h"
#include "nv406e.h"
#include "nv47_sync.hpp"

#include "Emu/RSX/RSXThread.h"
#include "Emu/RSX/vd1_rsxwait.h" // vanillad1: X548.1 instruments: the semaphore wait (FRAME / RSXWAIT)
#include "Emu/RSX/vd1_split.h" // vanillad1: X548.3 S2.1: the sync points (vd1_s2::sync: one branch with SP80=0)
#include "Emu/RSX/vd1_earlyread.h" // vanillad1: X548.3 T2 early-read: the word the acquire passed on (SP80=4)
#include "Emu/system_config.h"

#include "context_accessors.define.h"

namespace rsx
{
	namespace nv406e
	{
		void set_reference(context* ctx, u32 /*reg*/, u32 arg)
		{
			vd1_s2::sync(vd1_ticket::event::reference); // vanillad1: X548.3 S2.1: a sync point
			RSX(ctx)->sync();

			// Write ref+get (get will be written again with the same value at command end)
			auto& dma = *vm::_ptr<RsxDmaControl>(RSX(ctx)->dma_address);
			dma.get.release(RSX(ctx)->fifo_ctrl->get_pos());
			dma.ref.store(arg);
		}

		void semaphore_acquire(context* ctx, u32 /*reg*/, u32 arg)
		{
			vd1_s2::sync(vd1_ticket::event::acquire); // vanillad1: X548.3 S2.1: a sync point (S2.3: A waits here until B ran every ticket before it)
			RSX(ctx)->sync_point_request.release(true);
			const u32 addr = get_address(REGS(ctx)->semaphore_offset_406e(), REGS(ctx)->semaphore_context_dma_406e());

			// Syncronization point, may be associated with memory changes without actually changing addresses
			RSX(ctx)->m_graphics_state |= rsx::pipeline_state::fragment_program_needs_rehash;

			const auto& sema = vm::_ref<RsxSemaphore>(addr);
			const auto& atomic_sema = vm::_ref<atomic_t<RsxSemaphore>>(addr);

			if (sema == arg)
			{
				// Flip semaphore doesnt need wake-up delay
				if (addr != RSX(ctx)->label_addr + 0x10)
				{
					RSX(ctx)->flush_fifo();
					RSX(ctx)->fifo_wake_delay(2);
				}

				return;
			}
			else
			{
				RSX(ctx)->flush_fifo();
			}

			u64 start = get_system_time();
			u64 last_check_val = start;

			// vanillad1: X548.1 instruments: the wait for the semaphore's value, by its address
			rsx::vd1_wait::scope vd1_ws(rsx::vd1_wait::k_semaphore, 0, rsx::vd1_wait::m_spin, addr);

			while (sema != arg)
			{
				if (RSX(ctx)->test_stopped())
				{
					RSX(ctx)->state += cpu_flag::again;
					return;
				}

				if (const auto tdr = static_cast<u64>(g_cfg.video.driver_recovery_timeout))
				{
					const u64 current = get_system_time();

					if (current - last_check_val > 20'000)
					{
						// Suspicious amnount of time has passed
						// External pause such as debuggers' pause or operating system sleep may have taken place
						// Ignore it
						start += current - last_check_val;
					}

					last_check_val = current;

					if ((current - start) > tdr)
					{
						// If longer than driver timeout force exit
						rsx_log.error("nv406e::semaphore_acquire has timed out. semaphore_address=0x%X", addr);
						break;
					}
				}

				if (RSX(ctx)->external_interrupt_lock ||
					(RSX(ctx)->state & (cpu_flag::dbg_global_pause + cpu_flag::exit)) == cpu_flag::dbg_global_pause)
				{
					RSX(ctx)->cpu_wait({});
					continue;
				}

				RSX(ctx)->on_semaphore_acquire_wait();

				// Wait until the value changes or until 100us pass.
				utils::spin_on_cacheline_once(atomic_sema, sema, 100);
			}

			RSX(ctx)->fifo_wake_delay();
			RSX(ctx)->performance_counters.idle_time += (get_system_time() - start);
		}

		void semaphore_release(context* ctx, u32 reg, u32 arg)
		{
			vd1_s2::sync(vd1_ticket::event::label_406e); // vanillad1: X548.3 S2.1: a sync point
			const u32 offset = REGS(ctx)->semaphore_offset_406e();

			if (offset % 4)
			{
				rsx_log.warning("NV406E semaphore release is using unaligned semaphore, ignoring. (offset=0x%x)", offset);
				return;
			}

			const u32 ctxt = REGS(ctx)->semaphore_context_dma_406e();

			// By avoiding doing this on flip's semaphore release
			// We allow last gcm's registers reset to occur in case of a crash
			if (const bool is_flip_sema = (offset == 0x10 && ctxt == CELL_GCM_CONTEXT_DMA_SEMAPHORE_R);
				!is_flip_sema)
			{
				RSX(ctx)->sync_point_request.release(true);
			}

			const u32 addr = get_address(offset, ctxt);

			// TODO: Check if possible to write on reservations
			if (RSX(ctx)->label_addr >> 28 != addr >> 28)
			{
				rsx_log.error("NV406E semaphore unexpected address. Please report to the developers. (offset=0x%x, addr=0x%x)", offset, addr);
				RSX(ctx)->recover_fifo();
				return;
			}

			if (addr == RSX(ctx)->device_addr + 0x30 && !arg)
			{
				// HW flip synchronization related, 1 is not written without display queue command (TODO: make it behave as real hw)
				arg = 1;
			}

			util::write_gcm_label<false, true>(ctx, reg, addr, arg);
		}

		// vanillad1: X548.3 T1 (SP80=2, vd1_events.h): mode 2's handlers, bound by vd1_ev::bind_t1 in place of the three above
		// (which stay as they are: modes 0 and 1). A's part, then the event; B's part is vd1_ev::exec_* below.
		namespace vd1_t1
		{
			// A's flush_fifo (RSXThread.cpp: sync_get, then the fetch cache dropped): A's position goes to B as GET in a position
			// marker (B publishes it in stream order), the cache is A's own
			static void vd1_flush_fifo(context* ctx)
			{
				vd1_ev::a_publish(RSX(ctx)->fifo_ctrl->get_pos());
				vd1_s2::post(vd1_ticket::event::position, vd1_ev::position_t{ vd1_ev::position_stop, 'F' }); // vanillad1: X548.3 T2 cut: a stop (stock's flush_fifo publishes GET here, before A waits or delays): a record, run now
				RSX(ctx)->fifo_ctrl->invalidate_cache();
			}

			void set_reference(context* ctx, u32 /*reg*/, u32 arg)
			{
				// B: sync, then GET (A's position at this method) and REF; A's own GET is the one B writes
				const u32 get = RSX(ctx)->fifo_ctrl->get_pos();
				vd1_ev::g_a.get = get;
				vd1_s2::post(vd1_ticket::event::reference, vd1_ev::reference_t{ arg, get });
				if (vd1_ev::t2()) [[unlikely]]
				{
					// vanillad1: X548.3 T2 lazy (vd1_athread.h): B writes GET and REF in the DMA control (A reads only PUT there)
					const u64 w = u64{RSX(ctx)->dma_address} + ::offset32(&RsxDmaControl::get);
					vd1_at::lz_add('C', w, w + 8);
				}
			}

			void semaphore_acquire(context* ctx, u32 /*reg*/, u32 arg)
			{
				const u32 addr = get_address(REGS(ctx)->semaphore_offset_406e(), REGS(ctx)->semaphore_context_dma_406e());

				// vanillad1: X548.3 T2 Q-pass (mode 3; vd1_athread.h lz_acquire_known; re/notes/X548.3/icut_builder.md "'Q'"): the
				// newest write A posted over the word is a label of this very value: A passes on it (no stop, no read) and B waits
				// for the value at this event, as stock's handler waits here. Decided before the post (the event carries it)
				const bool vd1_t2 = vd1_ev::t2();
				const bool vd1_known = vd1_t2 && vd1_at::lz_acquire_known(addr, arg);

				// B: the sync request and the rehash mark, stock's two acts before the word is read (A's stop in T2: B has run
				// every ticket before this one when A reads the word)
				vd1_s2::post(vd1_ticket::event::acquire, vd1_known ?
					vd1_ev::acquire_t{ addr, arg, RSX(ctx)->fifo_ctrl->get_pos(), vd1_ev::acquire_known } : vd1_ev::acquire_t{ addr });

				// vanillad1: X548.3 T2 (mode 3): the sync request is A's own here (A notes the rollback address at its loop top;
				// B's exec_acquire leaves it in mode 3), then A's stop: a fence, so B has run every event before this one (the
				// acquire's own two acts, the label flush before it, GET) when A reads the word (q2 s2)
				if (vd1_t2) [[unlikely]]
				{
					RSX(ctx)->sync_point_request.release(true);

					// vanillad1: X548.3 T2 Q-pass: stock's "sema == arg" path on A (GET to B in a stop, the short wake delay; not for
					// the flip semaphore), the value's wait being B's at the event just posted. EARLYREAD records nothing: A read nothing
					if (vd1_known)
					{
						if (addr != RSX(ctx)->label_addr + 0x10)
						{
							vd1_flush_fifo(ctx);
							RSX(ctx)->fifo_wake_delay(2);
						}
						return;
					}

					// vanillad1: X548.3 T2 lazy (vd1_athread.h; t2lazy_builder.md step 2): with VD1_LAZY on (the default) the fence only
					// when a write A posted and B has not run yet (a label: until its flush marker has run) can land on the word;
					// VD1_LAZY=0: the fence at each, as above
					if (!vd1_at::lz_acquire(addr))
					{
						vd1_at::g_again = true; // the emulator stops: the word again after a restore, as stock's cpu_flag::again
						vd1_at::g_stops.again++;
						return;
					}
				}

				const auto& sema = vm::_ref<RsxSemaphore>(addr);
				const auto& atomic_sema = vm::_ref<atomic_t<RsxSemaphore>>(addr);

				if (sema == arg)
				{
					// vanillad1: X548.3 T2 early-read (vd1_earlyread.h; mode 4): A passes on this read: the value it waited for, at this
					// stream position (after the acquire's own event and A's stop, if any), for B to read again there
					if (vd1_t2 && vd1_er::on()) [[unlikely]]
					{
						vd1_er::a_word(addr, arg, vd1_er::s_acquire);
					}

					// Flip semaphore doesnt need wake-up delay
					if (addr != RSX(ctx)->label_addr + 0x10)
					{
						vd1_flush_fifo(ctx);
						RSX(ctx)->fifo_wake_delay(2);
					}

					return;
				}
				else
				{
					vd1_flush_fifo(ctx);
				}

				u64 start = get_system_time();
				u64 last_check_val = start;
				bool vd1_timed_out = false;

				// vanillad1: X548.1 instruments: the wait for the semaphore's value, by its address
				rsx::vd1_wait::scope vd1_ws(rsx::vd1_wait::k_semaphore, 0, rsx::vd1_wait::m_spin, addr);

				while (sema != arg)
				{
					if (vd1_t2) [[unlikely]]
					{
						// vanillad1: X548.3 T2 (mode 3): A's own wait step (A is not the cpu thread): a pause or the emulator's pause
						// parks A here (B acks for both); the emulator stopping gives the word up, again after a restore
						if (!vd1_at::a_wait_step(vd1_at::wait_sema))
						{
							vd1_at::g_again = true;
							vd1_at::g_stops.again++;
							return;
						}
					}
					else if (RSX(ctx)->test_stopped())
					{
						RSX(ctx)->state += cpu_flag::again;
						return;
					}

					if (const auto tdr = static_cast<u64>(g_cfg.video.driver_recovery_timeout))
					{
						const u64 current = get_system_time();

						if (current - last_check_val > 20'000)
						{
							// Suspicious amnount of time has passed
							// External pause such as debuggers' pause or operating system sleep may have taken place
							// Ignore it
							start += current - last_check_val;
						}

						last_check_val = current;

						if ((current - start) > tdr)
						{
							// If longer than driver timeout force exit
							rsx_log.error("nv406e::semaphore_acquire has timed out. semaphore_address=0x%X", addr);
							vd1_timed_out = true; // vanillad1: X548.3 T2 early-read: not passed on a value
							break;
						}
					}

					if (!vd1_t2 && (RSX(ctx)->external_interrupt_lock ||
						(RSX(ctx)->state & (cpu_flag::dbg_global_pause + cpu_flag::exit)) == cpu_flag::dbg_global_pause))
					{
						RSX(ctx)->cpu_wait({});
						continue;
					}

					// T1: B's local tasks (flush requests, async flips) still run here, on the one thread (T2: B serves them itself;
					// mode 3 skips this)
					if (!vd1_t2)
					{
						RSX(ctx)->on_semaphore_acquire_wait();
					}

					// Wait until the value changes or until 100us pass.
					utils::spin_on_cacheline_once(atomic_sema, sema, 100);
				}

				// vanillad1: X548.3 T2 early-read (mode 4): the spin's last read passed on the value (the loop left on sema == arg)
				if (vd1_t2 && !vd1_timed_out && vd1_er::on()) [[unlikely]]
				{
					vd1_er::a_word(addr, arg, vd1_er::s_acquire);
				}

				RSX(ctx)->fifo_wake_delay();
				RSX(ctx)->performance_counters.idle_time += (get_system_time() - start);
			}

			void semaphore_release(context* ctx, u32 reg, u32 arg)
			{
				const u32 offset = REGS(ctx)->semaphore_offset_406e();

				if (offset % 4)
				{
					rsx_log.warning("NV406E semaphore release is using unaligned semaphore, ignoring. (offset=0x%x)", offset);
					return;
				}

				const u32 ctxt = REGS(ctx)->semaphore_context_dma_406e();

				// By avoiding doing this on flip's semaphore release
				// We allow last gcm's registers reset to occur in case of a crash
				const bool is_flip_sema = (offset == 0x10 && ctxt == CELL_GCM_CONTEXT_DMA_SEMAPHORE_R);
				const u32 request = is_flip_sema ? 0u : vd1_ev::label_request_sync; // B: sync_point_request.release(true)
				if (request && vd1_ev::t2()) [[unlikely]]
				{
					RSX(ctx)->sync_point_request.release(true); // vanillad1: X548.3 T2 (mode 3): A's own, at stock's place (B's exec leaves it)
				}

				const u32 addr = get_address(offset, ctxt);

				// TODO: Check if possible to write on reservations
				if (RSX(ctx)->label_addr >> 28 != addr >> 28)
				{
					rsx_log.error("NV406E semaphore unexpected address. Please report to the developers. (offset=0x%x, addr=0x%x)", offset, addr);
					if (request)
					{
						vd1_s2::post(vd1_ticket::event::label_406e, vd1_ev::label_t{ reg, addr, arg, request }); // stock's request came first
					}
					RSX(ctx)->recover_fifo();
					return;
				}

				if (addr == RSX(ctx)->device_addr + 0x30 && !arg)
				{
					// HW flip synchronization related, 1 is not written without display queue command (TODO: make it behave as real hw)
					arg = 1;
				}

				vd1_s2::post(vd1_ticket::event::label_406e, vd1_ev::label_t{ reg, addr, arg, vd1_ev::label_write | request }); // B: write_gcm_label<false, true>
				if (vd1_ev::t2()) [[unlikely]]
				{
					vd1_at::lz_add_label(addr, arg, true); // vanillad1: X548.3 T2 lazy (vd1_athread.h): pending until B has run it and its flush (Q-pass: its value)
				}
				vd1_ev::g_a.label_maybe = true; // B may batch it (RSXFIFO.cpp's label-flush markers)
			}
		}
	}

	// vanillad1: X548.3 T1 (vd1_events.h): B's halves (ctx = B's context). The three label kinds: the request (406e), then the
	// label as the stock handler writes it (nv47_sync.hpp; FlushDMA / FlushPipe by kind)
	void vd1_ev::exec_label(context* ctx, event kind, const label_t& p)
	{
		if ((p.flags & label_request_sync) && !t2()) // vanillad1: X548.3 T2: mode 3's request is A's own (the handler)
		{
			RSX(ctx)->sync_point_request.release(true);
		}

		if (!(p.flags & label_write))
		{
			return;
		}

		switch (kind)
		{
		case event::label_406e:
			util::write_gcm_label<false, true>(ctx, p.reg, p.addr, p.value);
			break;
		case event::label_backend:
			util::write_gcm_label<true, true>(ctx, p.reg, p.addr, p.value);
			break;
		default: // label_texread
			if (p.flags & label_strict)
			{
				util::write_gcm_label<true, true>(ctx, p.reg, p.addr, p.value);
			}
			else
			{
				util::write_gcm_label<true, false>(ctx, p.reg, p.addr, p.value);
			}
			break;
		}
	}

	void vd1_ev::exec_reference(context* ctx, const reference_t& p)
	{
		RSX(ctx)->sync();

		// Write ref+get (get will be written again with the same value at command end)
		auto& dma = *vm::_ptr<RsxDmaControl>(RSX(ctx)->dma_address);
		dma.get.release(p.get);
		dma.ref.store(p.arg);
	}

	// vanillad1: X548.3 T2 Q-pass (B, mode 3; icut_builder.md "'Q'"): A passed this acquire on the value its own pending label
	// writes; B waits for it here, at the acquire's place in the stream, as stock's handler (vd1_t1::semaphore_acquire's mode-0
	// twin above): the first read; not yet: GET published (stock's flush_fifo before its spin), then stock's spin with its
	// local tasks, the pause (cpu_wait: B acks mid-event with A quiet, review finding 3) and the driver timeout. Every event
	// after the acquire runs after the word holds the value, as in stock. Counted for the STREAM line (B's counters).
	static void vd1_b_acquire_wait(context* ctx, const vd1_ev::acquire_t& p)
	{
		thread* const rthr = RSX(ctx);
		auto& sc = vd1_stream::g_ctr;
		sc.b_acq_known++;

		const auto& sema = vm::_ref<RsxSemaphore>(p.addr);
		const auto& atomic_sema = vm::_ref<atomic_t<RsxSemaphore>>(p.addr);
		if (sema == p.arg)
		{
			sc.b_acq_at_once++;
			return;
		}

		const u64 t0 = utils::get_tsc();
		rthr->ctrl->get.release(p.get);

		u64 start = get_system_time();
		u64 last_check_val = start;
		while (sema != p.arg)
		{
			if (rthr->test_stopped())
			{
				break; // the emulator stops: B throws the stream away (vd1_b_run's vd1_leave)
			}

			if (const auto tdr = static_cast<u64>(g_cfg.video.driver_recovery_timeout))
			{
				const u64 current = get_system_time();
				if (current - last_check_val > 20'000)
				{
					start += current - last_check_val; // an external pause (debugger, OS sleep), as stock
				}
				last_check_val = current;

				if ((current - start) > tdr)
				{
					rsx_log.error("nv406e::semaphore_acquire has timed out. semaphore_address=0x%X (vanillad1: X548.3 T2: B's wait at a passed acquire)", p.addr);
					sc.b_acq_timeout++;
					break;
				}
			}

			if (rthr->external_interrupt_lock || (rthr->state & (cpu_flag::dbg_global_pause + cpu_flag::exit)) == cpu_flag::dbg_global_pause)
			{
				rthr->cpu_wait({});
				continue;
			}

			rthr->on_semaphore_acquire_wait();
			utils::spin_on_cacheline_once(atomic_sema, sema, 100);
		}

		sc.b_acq_waited++;
		sc.tsc_b_acq += utils::get_tsc() - t0;
	}

	void vd1_ev::exec_acquire(context* ctx, const acquire_t& p)
	{
		if (!t2()) // vanillad1: X548.3 T2: mode 3's request is A's own (the handler)
		{
			RSX(ctx)->sync_point_request.release(true);
		}

		// Syncronization point, may be associated with memory changes without actually changing addresses
		RSX(ctx)->m_graphics_state |= rsx::pipeline_state::fragment_program_needs_rehash;

		if (p.flags & acquire_known) [[unlikely]] // vanillad1: X548.3 T2 Q-pass: never set in modes 0-2
		{
			vd1_b_acquire_wait(ctx, p);
		}
	}
}
