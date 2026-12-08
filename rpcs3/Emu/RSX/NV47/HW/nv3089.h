// NV47 2D Blit Engine
#pragma once

#include "context.h"

namespace rsx
{
	namespace nv3089
	{
		void image_in(context* ctx, u32 reg, u32 arg);

		// vanillad1: X548.3 T1 (SP80=2): mode 2's handler (vd1_ev::bind_t1)
		namespace vd1_t1
		{
			void image_in(context* ctx, u32 reg, u32 arg);
		}
	}
}
