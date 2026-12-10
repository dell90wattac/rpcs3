#pragma once

#include "util/types.hpp"

// vanillad1: live switches (X302): one shared-memory block of u32 flags, flipped by tools/live.py while the game runs, so a
// 1 % gain can be measured on one boot (boot-to-boot spread is ~7 %). VANILLAD1_LIVE=<name> maps Local\vanillad1_live_<name>;
// without it the flags live in static storage. VANILLAD1_LIVE_SET=E24=1,E25=1 sets boot values (launch.ps1 keeps the
// defaults there). A read is one load and no branch, so the sites can sit on hot paths. Unset = 0 = stock behaviour.
namespace vd1
{
#define VD1_LIVE_FLAGS(X) \
	X(E1) X(E24) X(E25) X(E27) X(E13) X(E3A) X(E3B) X(E14) X(E18) X(E22) \
	X(E7) X(E6) X(E9) X(E10) X(E20) X(E21) X(E16) X(E23) X(E26) X(E12) \
	X(B1) X(A1) X(B3) X(LABEL) X(B7) X(UPLOADS) X(FPSCAN) \
	X(FFTRY) X(FFLOCK) X(FFWAIT) X(LBAR) X(DRDEC) X(EIDX) X(VXC) X(IXC) X(PUTU) X(FFWB) X(VXCW) X(VXCK) X(FFEAGER) X(FFNOREARM) \
	X(CSUB) X(FFSUB) X(FFRECHECK) X(SDSMSPU) X(EVBACK) X(CSREC) X(CSTRY) X(SDPRE) X(SUBN) X(PMEMO) X(FPMRU) X(VPHINT) X(CFDROP) \
	X(ASRL) X(ASRS) \
	X(TCWAIT) X(TINYTEX) X(HO2) X(RB32) X(PACKMAP) X(TEXREUSE) X(CLKC) X(LBLD) X(SPUPARK) X(PPUSPIN) \
	X(GL1) X(GL2) X(GL3) X(DLYRSX) X(DLYSPU) X(DLYGPU) \
	X(SP1) X(SP2) X(SP3) X(SP4) X(SP5) X(SP6) X(SP7) X(SP8) X(SP9) X(SP10) X(SP11) X(SP12) X(SP13) X(SP14) X(SP15) X(SP16) \
	X(SP17) X(SP18) X(SP19) X(SP20) X(SP21) X(SP22) X(SP23) X(SP24) X(SP25) X(SP26) X(SP27) X(SP28) X(SP29) X(SP30) X(SP31) X(SP32) \
	X(SP33) X(SP34) X(SP35) X(SP36) X(SP37) X(SP38) X(SP39) X(SP40) X(SP41) X(SP42) X(SP43) X(SP44) \
	X(SP45) X(SP46) X(SP47) X(SP48) X(SP49) X(SP50) X(SP51) X(SP52) X(SP53) X(SP54) X(SP55) X(SP56) \
	X(SP57) X(SP58) X(SP59) \
	X(SP60) \
	X(SP61) \
	X(SP63) \
	X(SP64) \
	X(SP62) X(SP65) X(SP66) X(SP67) \
	X(SP80) X(EXPWB) \
	X(SP70) X(SP74) \
	X(SP81) \
	X(SP85) X(SP86) \
	X(SP87) X(SP88) X(SP89) X(SP90) X(SP91) X(SP92) \
	X(DLYPPU) X(DLYPPUT) X(SP94) X(SP95)
	// vanillad1: X536: SP60 = PREC, the program record (VKGSRender::load_program; 1 use, 2 check)
	// vanillad1: X536 build 2 texture: SP61 = RMEMO not emptied by a blit (VKDraw.cpp load_texture_env; 1 use, 2 check)
	// vanillad1: X536 build 2 geometry: SP63 = VXREC, the draw record (VK/vd1_vxenv.h: 1 use, 2 check, 3 write, 4 measure)
	// vanillad1: X537: SP64 = the audio link counters (lv2/vd1_links.h: 1 count; the lines "links 10s" and "lwm 10s")
	// (SP62 is not used: build 2's texture part 2 was not built; 134 of the 160 flags used)
	// vanillad1: X548.3 S1 / X548.1 instruments (appended, the others keep their places): SP62 = RSXWAIT, SP65 = TEXTIME,
	// SP66 = the draw ticket's check (RSX/vd1_ticket.h: 1 a frame, 2 every event), SP67 = the ticket's counters
	// vanillad1: X548.3 S2 (appended; X549's p42-x549 takes SP70-SP79, X548 SP80 and up): SP80 = the split's mode (0 inline, the
	// default: B reads the global, no ticket; 1 copy on one thread: tickets built, carried through the stream, applied to B's own
	// copy, B reads its copy), EXPWB = the exposure pages' write-back out of the exclusive cache lock (1 use, 2 check)
	// vanillad1: X548.3 s2c: EXPWB removed in s2c (it gained nothing; the code stays on the branch p41-x548-expwb): a reserved
	// slot, read by nothing, kept so the flags after it and tools/live.py keep their places
	// vanillad1: X549 join (appended after X548's, the others keep their places; X549 has SP70-SP79, X548 SP80 and up):
	// SP70 = SPUOUT, the SPU threads' time by place and host state (SPUThread.cpp vd1_jq, the line "SPUOUT 10s"; 1 count);
	// SP74 = JQOUT, the job queue kernel's run by how each stretch ends, the dispatch per job taken (needs SP49=1), its end
	// pcs, the kept-out SPUs' OS wakes and the run after them (the line "JQOUT 10s"; 1 count, only with SP70=1).
	// SP71, SP72 and SP73 are unused names (p42-x549's SPU sleep with no job and RSXIDLE, not joined).
	// 143 of the 160 flags used: SP70 and SP74 are 141 and 142 (0-based places in the block)
	// vanillad1: X548.3 (c) the flip hold (appended): SP81 = L in microseconds (0 = off, the default): each picture presented at
	// its own frame start + L on the game's clock (VK/VKPresent.cpp vd1_fh, the line "PRESENT 10s"); 144 of the 160 used,
	// SP81 is 143
	// vanillad1: X549 build 2 (appended after X548's SP81; X548 may take SP82-SP84, X549 takes SP85 and up; Deck-only test
	// switches, all default 0): SP85 = JQSW, what the job queue kernel's workload change and the kept-out SPU's way back are
	// made of (SPUThread.cpp vd1_jq sw_*, the line "JQSW 10s"; 1 count, 2 also the thread's CPU time on Linux; only with SP70=1
	// and SP74=1); SP86 = the kept-out SPU's tell with nothing to take (SPUThread.cpp vd1_jq::kt_filter, "KOTELL 10s"; 1 hold it up
	// to the wait's bound, 2 test only). 146 of the 160 flags used: SP85 and SP86 are 144 and 145 (0-based places in the block)
	// vanillad1: X550 (appended; the Deck's rewrites, all default 0 = the code as before): SP87 = NSDSM, the shadow job (sdsm) in
	// native code on the host (VK/vd1_sdsm_native.h: 1 use, 2 check against the SPUs), SP88 = its helper threads (0 = the
	// graphics thread alone); boot-only words for the SPU recompiler (SPULLVMRecompiler.cpp vd1_x550), read once when the first program is
	// compiled (the SPU objects are rebuilt at every boot): SP89 = SPUENT (the entry check remembered per thread: 1 use, 2 check), SP90 = SPUMASK (constant masks for stack-relative inserts),
	// SP91 = SPUGEN (bits: 1 = SPU programs compiled without vzeroupper, 2 = variable inserts by compare and select), SP92 = SPURET (returns kept off the dispatcher).
	// vanillad1: X550 (appended): DLYPPU = the game's own (PPU) threads run n % slower (lv2.cpp vd1_dlyppu: a busy-wait of n % of each
	// stretch between two syscalls), DLYPPUT = only the thread 0x1000000 + k (0 = every one; set with DLYPPU=0 it only measures).
	// 154 of the 160 flags used: SP87 to SP92 are 146 to 151, DLYPPU and DLYPPUT 152 and 153
	// vanillad1: X550 R2 (appended): SP94 = DMANT, a staged DMA load of 256 KiB or more copied with streaming stores
	// (VK/VKDMA.cpp dma_block::load: 1 use, 2 check: compared with the source after the copy; the line "dma load 10s", SP62=1).
	// 155 of the 160 flags used: SP94 is 154 (after DLYPPUT; the k-branches have no SP93)
	// vanillad1: X550 R2 (appended): SP95 = PTLOAD, a texture upload's large load from a staged DMA block (the two hand-off
	// buffers under VANILLAD1_PT_DENY) read by the card through a passthrough buffer made for loads only; read-backs stay
	// staged (VK/VKDMA.cpp map_dma_for_load: 1 = check only, the load staged as before and compared; 2 = passthrough loads;
	// 3 = passthrough + the comparison; the line "dma load 10s", SP62=1). 156 of the 160 used: SP95 is 155

	enum class lf : u32
	{
#define X(name) name,
		VD1_LIVE_FLAGS(X)
#undef X
		count
	};

	// vanillad1 (X527.19): 128 since p32 (64 before). The block grows from 2,048 to 3,072 bytes, inside the same 4 KiB page,
	// so tools/live.py maps either build; flags end at +64 + 128 * 4 = 576, under the names at +1024.
	// vanillad1 (X535): 160 since p34 (the 128 were all used): flags end at +64 + 160 * 4 = 704, under the names at +1024; the
	// block is 1024 + 160 * 16 = 3,584 bytes, still inside its 4 KiB page (tools/live.py maps the whole section)
	inline constexpr u32 live_max_flags = 160;
	static_assert(static_cast<u32>(lf::count) <= live_max_flags);

	// Never null: points at static storage until the block is mapped (before main)
	extern volatile u32* g_live;

	inline u32 live(lf flag)
	{
		return g_live[static_cast<u32>(flag)];
	}

	// vanillad1 (X466.2): the SPU return shortcut's lookups, counted by the LLVM code under VANILLAD1_SPU_MIRROR_STATS=1
	extern u64 g_spu_mirror_stats[8]; // hits, misses; the rest fills its cache line

	// vanillad1 (X550 R1): the SPU recompiler's check counters, added to by the LLVM code (unlocked: diagnostics), printed and
	// emptied by the RSX thread every 10 s ("x550 spu 10s"): [0] insertion masks made on $sp under SP90=2, [1] those where
	// $sp was not a multiple of 16; under SP89=2: [2] entries of programs that keep a memo, [3] those where the memo said
	// "unchanged", [4] those where it said so and the real check failed (must be 0); [5] to [7] are free
	extern u64 g_spu_x550_stats[8];

	// vanillad1 (X550 R1a): SP89 was not 0 at the first SPU program compiled: spu_thread::vd1_ls_written counts (else it returns)
	extern bool g_x550_ent;

	// vanillad1 (X549 build 2): JQSW's sites (SP85; SPUThread.cpp vd1_swi and vd1_jq's sw_*). g_sw_on is this thread's flag, set at SPUOUT's marks
	// only while SP85=1 (with SP70=1 and SP74=1), so a site costs one thread-local load and a predictable branch otherwise.
	// "Outer" kinds are timed when they are the outermost site open on the thread (a site inside another only counts); the
	// time between two marks not spent in an outer site is the guest's code. "Inner" kinds are timed steps inside an outer site.
	enum sw_kind : u32
	{
		sw_get, sw_put, sw_list, sw_getllar, sw_putllc_ok, sw_putllc_fail, sw_putlluc, sw_mfc_other,
		sw_rdch, sw_wrch, sw_stop, sw_disp, sw_branch, sw_memcpy,
		sw_outer_count,
		sw_analyse = sw_outer_count, sw_compile, sw_vfail, sw_capwait, sw_cap300, sw_capto,
		sw_count
	};

	extern constinit thread_local u32 g_sw_on; // constinit: other files read it directly, no TLS wrapper call
	u64 sw_tick();
	bool sw_open(u32 kind, const void* self);      // true: no site was open (or only a dead one), this one is timed (outer)
	void sw_retag(u32 kind);                       // the open outer site's kind is known now
	void sw_close(u32 kind, bool outer, u64 arg);  // arg: bytes (MFC, memcpy) or the stop code (sw_stop)
	void sw_inner(u32 kind, u64 t0);               // an inner step from t0 (0: count only)

	struct sw_scope
	{
		u32 kind;
		bool on, outer;
		u64 arg;

		sw_scope(u32 k)
			: kind(k), on(g_sw_on != 0), outer(false), arg(0)
		{
			if (on) [[unlikely]]
			{
				outer = sw_open(k, this);
			}
		}

		// Only call when on
		void retag(u32 k)
		{
			kind = k;

			if (outer)
			{
				sw_retag(k);
			}
		}

		~sw_scope()
		{
			close();
		}

		// Before leaving without the destructor (spu_runtime::g_escape, g_tail_escape)
		void close()
		{
			if (on) [[unlikely]]
			{
				on = false;
				sw_close(kind, outer, arg);
			}
		}

		sw_scope(const sw_scope&) = delete;
		sw_scope& operator=(const sw_scope&) = delete;
	};
}
