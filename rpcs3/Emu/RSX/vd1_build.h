#pragma once

// vanillad1: X548.3 s2b (re/notes/X548.3/s2b_brief.md part c): one source, two exes. VD1_NOSPLIT 1 compiles the split out:
// back_regs() is the global rsx::method_registers and back_ctx() the thread's context (one load, as S0); the marks, the sync
// points, the ticket, the stream, the split's mode code and X548.1's FRAME 5s / RSXWAIT instrument compile to nothing (SP62,
// SP66, SP67 and SP80 then do nothing), so the exe reads as the plain control with everything else of this branch kept.
// The build tool has no define option: the branch p41-x548-s2b-nosplit changes only the default below to 1.
#ifndef VD1_NOSPLIT
#define VD1_NOSPLIT 1
#endif

// vanillad1: X548.3 V1 (re/notes/X548.3/s2c_v1_briefs.md "Brief 2"): VD1_NOINSTR 1 compiles out every X548 instrument still
// compiled in: FRAME 5s / RSXWAIT (with or without VD1_NOSPLIT), the census (texture_cache.h's lock back to the plain
// shared_mutex, vd1_xc's part scopes, the "RSXWAIT 10s holders" table, the fault's holder note), TEXTIME (SP65), NV308A 10s,
// SPLIT AB 10s. SP62 and SP65 then do nothing, SP59 / SP41 keep only their pre-X548 lines (METHODTIME, SPLIT). The switches,
// EXPWB and the split are untouched. Default 0 = today's exe.
#ifndef VD1_NOINSTR
#define VD1_NOINSTR 1
#endif
