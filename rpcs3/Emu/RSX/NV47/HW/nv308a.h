// NV47 Format Conversion
#pragma once

#include "context.h"

namespace rsx
{
	namespace nv308a
	{
		struct color
		{
			static void impl(context* ctx, u32 reg, u32 arg);
		};

		// vanillad1: X548.3 T1 (SP80=2): mode 2's handler (vd1_ev::bind_t1)
		namespace vd1_t1
		{
			void color(context* ctx, u32 reg, u32 arg);
		}
	}
}
