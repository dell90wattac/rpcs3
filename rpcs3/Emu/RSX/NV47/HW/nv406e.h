// NV47 Sync Objects
#pragma once

#include "context.h"

namespace rsx
{
	namespace nv406e
	{
		void set_reference(context* ctx, u32 reg, u32 arg);

		void semaphore_acquire(context* ctx, u32 reg, u32 arg);

		void semaphore_release(context* ctx, u32 reg, u32 arg);

		// vanillad1: X548.3 T1 (SP80=2): mode 2's handlers (vd1_ev::bind_t1)
		namespace vd1_t1
		{
			void set_reference(context* ctx, u32 reg, u32 arg);
			void semaphore_acquire(context* ctx, u32 reg, u32 arg);
			void semaphore_release(context* ctx, u32 reg, u32 arg);
		}
	}
}
