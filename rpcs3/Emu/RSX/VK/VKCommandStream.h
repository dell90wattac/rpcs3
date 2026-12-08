#pragma once

#include "VulkanAPI.h"
#include "Utilities/Thread.h"

namespace vk
{
	struct fence;

	enum rctrl_command : u32 // callback commands
	{
		rctrl_queue_submit = 0x80000000,
	};

	struct submit_packet
	{
		// Core components
		VkQueue      queue;
		fence*       pfence;
		VkSubmitInfo submit_info;

		// Pointer redirection storage
		VkSemaphore  wait_semaphore;
		VkSemaphore  signal_semaphore;
		VkFlags      wait_flags;

		submit_packet(VkQueue _q, fence* _f, const VkSubmitInfo* info) :
			queue(_q), pfence(_f), submit_info(*info),
			wait_semaphore(0), signal_semaphore(0), wait_flags(0)
		{
			if (info->waitSemaphoreCount)
			{
				wait_semaphore = *info->pWaitSemaphores;
				submit_info.pWaitSemaphores = &wait_semaphore;
			}

			if (info->signalSemaphoreCount)
			{
				signal_semaphore = *info->pSignalSemaphores;
				submit_info.pSignalSemaphores = &signal_semaphore;
			}

			if (info->pWaitDstStageMask)
			{
				wait_flags = *info->pWaitDstStageMask;
				submit_info.pWaitDstStageMask = &wait_flags;
			}
		}
	};

	struct driver_manager_t
	{
		static constexpr std::string_view thread_name = "Vulkan Driver Manager"sv;
		void operator()();

		void notify_completed(u64 eid);
		void drain();

	private:
		atomic_t<u64> m_eid_ctr = 0ull;
		atomic_t<u64> m_last_completed_eid = 0ull;

		atomic_t<u32> m_wake_event = 0u;
		atomic_t<u32> m_completed_signal = 0u;     //<- Works around atomic_engine's lack of 64-bit observables support
	};

	using driver_manager_thread = named_thread<driver_manager_t>;

	// vanillad1: X527 C1 stage 1 (CSUB): the RSX thread's deferred queue submits run on a worker thread. VANILLAD1_CS=1 at boot
	// starts the worker (unset: no thread, the stock path); the live flag CSUB sends deferred submits to it. Every submit, queued
	// or inline, reaches the VkQueue in call order: packets run only under one executor token, in FIFO order, and an inline
	// submit (flush, another thread, CSUB off) first runs whatever is queued. Any thread about to wait for GPU work (a fence's
	// flush, an event or label poll, a device wait) runs the queue itself first ("help-drain"), so nothing waits on the worker.
	struct vd1_cs_worker_t
	{
		static constexpr std::string_view thread_name = "VD1 Submit Worker"sv;
		void operator()();
	};

	using vd1_cs_thread = named_thread<vd1_cs_worker_t>;

	bool vd1_cs_boot_on();      // VANILLAD1_CS=1, read once
	void vd1_cs_help_drain();   // runs every queued submit on the calling thread (no-op when none is queued or running)
	void vd1_cs_wake();         // wakes the submit worker (X527 CSREC=3: a chunk was published)
	void vd1_cs_help_drain_try(); // X527 CSTRY: a poller's help-drain that never waits (live CSTRY; 0 = vd1_cs_help_drain)

	// vanillad1: X548.3 (c) the flip hold (live SP81 = L us, 0 = off): a frame's present handed to the submit worker with a host
	// target time; the worker presents at the target (VKCommandStream.cpp), the RSX thread goes on. One slot: the RSX thread
	// empties it (vd1_hold_flush) before its next acquire or any swapchain change. The pairing of a picture with its own frame
	// start and the clock map are in VKPresent.cpp (re/notes/X548.3/t2hold_builder.md).
	using vd1_present_fn = VkResult (*)(void* swapchain, VkSemaphore wait, u32 image);

	struct vd1_hold_outcome
	{
		bool any = false;      // a held present was in the slot
		bool cut = false;      // its target had not come: presented by vd1_hold_flush, at once
		VkResult result = VK_SUCCESS;
		u64 done_us = 0;       // get_system_time() at its vkQueuePresentKHR
		u64 call_us = 0;       // how long the vkQueuePresentKHR call itself took
		bool by_worker = false; // made by the worker (else by vd1_hold_flush on the RSX thread)
	};

	// false: no worker, nothing posted. shares_submit_queue: the present queue is a queue vkQueueSubmit uses (graphics or transfer)
	bool vd1_hold_post(vd1_present_fn fn, void* swapchain, VkSemaphore wait, u32 image, u64 target_us, bool shares_submit_queue);
	vd1_hold_outcome vd1_hold_flush();     // RSX thread: present a held one now if its target has not come; empties the slot
	void vd1_hold_sample_on_submit();      // VKPresent.cpp: the pairing's sampler, from queue_submit on the RSX thread (SP81 != 0)
}
