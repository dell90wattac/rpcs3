#pragma once

#include "util/types.hpp"
#include "Emu/vd1_live.h"

class cpu_thread;
class ppu_thread;

namespace vd1
{
	// vanillad1 (X537, SP64=1, live, off by default): the audio link counters. A Wwise frame on the Deck is a chain of
	// "kick an SPU job, block in sys_event_queue_receive until the SPU's sys_spu_thread_send_event" links on the PPU thread
	// AK::EventManager. These counters split each receive of every PPU thread into its stages, per (thread, queue):
	//   build  the thread's own time between its previous receive's return and this receive's entry (on CPU: its CPU clock)
	//   spu    entry -> the event's send (only when it slept; with the sending SPU thread's CPU time inside it, Linux)
	//   slot   send -> lv2 gave the thread a run slot (lv2_obj::schedule_all; PPU Threads)
	//   wake   the later of send / slot -> the receive's return (futex wake + the host's run queue)
	// and every contended lwmutex take (_sys_lwmutex_lock that sleeps), per (thread, lwmutex): the wait, unlock -> return,
	// the holder's id (from the guest lwmutex at the block, and the thread that unlocked it), and whether lv2 held the
	// holder (asleep or without a run slot) at the block. Defined in lv2.cpp. 10-s lines "vanillad1: links 10s" and
	// "vanillad1: lwm 10s" (warning level). 0 = nothing counted, no cost but one load per site.
	inline bool links_on()
	{
		return live(lf::SP64) != 0;
	}

	void links_recv_enter(ppu_thread& ppu, u32 queue_id);
	void links_recv_leave(ppu_thread& ppu, u32 queue_id, bool slept);
	void links_sent(ppu_thread& waiter, cpu_thread* sender);
	void links_signalled(const cpu_thread& target);
	void lwm_block(ppu_thread& ppu, u32 lwmutex_id, u32 owner);
	void lwm_unlocked(ppu_thread& waiter, u32 unlocker_id);
	void lwm_leave(ppu_thread& ppu, u32 lwmutex_id);
}
