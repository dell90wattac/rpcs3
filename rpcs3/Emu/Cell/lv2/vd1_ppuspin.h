#pragma once

#include "util/types.hpp"

class ppu_thread;

namespace vd1
{
	// vanillad1 (X527.16): PPUSPIN (live), plan C4: the spin a game thread does in an lv2 wait before its host sleep.
	// 0 = stock (stock_iters x busy_wait(500), ~10 us at 50); n = spin until signalled or n us (capped at 2000).
	// Defined in lv2.cpp; the 10-s line "vanillad1: ppuspin 10s".
	void ppu_spin_before_sleep(ppu_thread& ppu, u32 stock_iters);
}
