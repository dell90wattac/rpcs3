#pragma once

#include <util/types.hpp>
#include "Utilities/mutex.h"
#include "Emu/CPU/CPUThread.h"
#include "Emu/RSX/vd1_athread.h" // vanillad1: X548.3 T2: mode 3's A thread acks a pause while it waits here

namespace rsx
{
	namespace iomap_helper
	{
		template <bool Shared>
		struct io_lock
		{
			shared_mutex& ref;

			io_lock(shared_mutex& obj)
				: ref(obj)
			{}

			bool try_lock()
			{
				if constexpr (Shared)
				{
					return ref.try_lock_shared();
				}

				return ref.try_lock();
			}

			void lock()
			{
				if constexpr (Shared)
				{
					ref.lock_shared();
					return;
				}

				ref.lock();
			}
		};
	}

	struct rsx_iomap_table
	{
		static constexpr u32 c_lock_stride = 8192;

		std::array<atomic_t<u32>, 4096> ea;
		std::array<atomic_t<u32>, 4096> io;
		std::array<shared_mutex, 0x1'0000'0000 / c_lock_stride> rs;

		rsx_iomap_table() noexcept;

		// Try to get the real address given a mapped address
		// Returns -1 on failure
		u32 get_addr(u32 offs) const noexcept
		{
			return this->ea[offs >> 20] | (offs & 0xFFFFF);
		}

		template <bool IsFullLock, uint Stride>
		bool lock(u32 addr, u32 len, cpu_thread* self = nullptr) noexcept
		{
			if (len <= 1) return false;
			const u32 end = addr + len - 1;

			bool added_wait = false;

			for (u32 block = addr / c_lock_stride; block <= (end / c_lock_stride); block += Stride)
			{
				auto mutex_ = iomap_helper::io_lock<!IsFullLock>(rs[block]);

				if (!mutex_.try_lock()) [[ unlikely ]]
				{
					// vanillad1: X548.3 T2 (mode 3): A (the FIFO reader, not a cpu thread: self is null) waits as the RSX thread
					// does here: acking a pause (sys_rsx's iomap holds this lock while it waits for the pause, q2's identity trap)
					if (!self && vd1_at::is_a())
					{
						while (!mutex_.try_lock())
						{
							if (!vd1_at::a_wait_step(vd1_at::wait_resv))
							{
								// vanillad1: X548.3 T2 review finding 10: A gives up (the emulator stops, or A is told to exit):
								// the stripes taken so far are let go and false returned (the caller then reads without the lock,
								// as stock without accurate access; reservation_lock's length 0 = nothing to unlock)
								for (u32 taken = addr / c_lock_stride; taken < block; taken += Stride)
								{
									if constexpr (IsFullLock)
									{
										rs[taken].unlock();
									}
									else
									{
										rs[taken].unlock_shared();
									}
								}

								return false;
							}
						}

						continue;
					}

					if (self)
					{
						added_wait |= !self->state.test_and_set(cpu_flag::wait);
					}

					if (!self || self->get_class() != thread_class::rsx)
					{
						mutex_.lock();
						continue;
					}

					while (!mutex_.try_lock())
					{
						self->cpu_wait({});
					}
				}
			}

			if (added_wait)
			{
				self->check_state();
			}

			return true;
		}

		template <bool IsFullLock, uint Stride>
		void unlock(u32 addr, u32 len) noexcept
		{
			ensure(len >= 1);
			const u32 end = addr + len - 1;

			for (u32 block = (addr / 8192); block <= (end / 8192); block += Stride)
			{
				if constexpr (IsFullLock)
				{
					rs[block].unlock();
				}
				else
				{
					rs[block].unlock_shared();
				}
			}
		}
	};
}
