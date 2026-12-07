#pragma once

// vanillad1: X548.3 s2b (re/notes/X548.3/s2b_brief.md part c): one source, two exes. VD1_NOSPLIT 1 compiles the split out:
// back_regs() is the global rsx::method_registers and back_ctx() the thread's context (one load, as S0); the marks, the sync
// points, the ticket, the stream, the split's mode code and X548.1's FRAME 5s / RSXWAIT instrument compile to nothing (SP62,
// SP66, SP67 and SP80 then do nothing), so the exe reads as the plain control with everything else of this branch kept.
// The build tool has no define option: the branch p41-x548-s2b-nosplit changes only the default below to 1.
#ifndef VD1_NOSPLIT
#define VD1_NOSPLIT 1
#endif
