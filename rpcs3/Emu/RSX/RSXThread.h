#pragma once

#include <queue>
#include <deque>
#include <atomic> // vanillad1: X536 build 2 texture (SP61=3 shadow)

#include "RSXFIFO.h"
#include "RSXOffload.h"
#include "RSXZCULL.h"
#include "Common/bitfield.hpp"
#include "Common/profiling_timer.hpp"
#include "Common/texture_cache_types.h"
#include "Common/TextureUtils.h"
#include "Program/RSXVertexProgram.h"
#include "Program/RSXFragmentProgram.h"
#include "Utils/rsx_utils.h"

#include "Utilities/Thread.h"
#include "Utilities/geometry.h"
#include "Capture/rsx_trace.h"
#include "Capture/rsx_replay.h"

#include "Emu/Cell/lv2/sys_rsx.h"
#include "Emu/IdManager.h"

#include "Core/RSXDisplay.h"
#include "Core/RSXDrawCommands.h"
#include "Core/RSXDriverState.h"
#include "Core/RSXFrameBuffer.h"
#include "Core/RSXContext.h"
#include "Core/RSXVertexTypes.h"

#include "NV47/FW/GRAPH_backend.h"

extern atomic_t<bool> g_user_asked_for_frame_capture;
extern atomic_t<bool> g_disable_frame_limit;
extern rsx::frame_trace_data frame_debug;
extern rsx::frame_capture_data frame_capture;

namespace rsx
{
	class RSXDMAWriter;

	struct context;

	// vanillad1: X536 build 2 texture (SP61=3 shadow): successful sys_rsx IO map / unmap calls (lv2/sys_rsx.cpp), relaxed,
	// read and zeroed by the RMEMO shadow 10-s line (VKDraw.cpp): does this game change the IO map at runtime?
	inline std::atomic<u32> g_vd1_io_maps{0};
	inline std::atomic<u32> g_vd1_io_unmaps{0};

	namespace overlays
	{
		class display_manager;
	}

	enum framebuffer_creation_context : u8
	{
		context_draw = 0,
		context_clear_color = 1,
		context_clear_depth = 2,
		context_clear_all = context_clear_color | context_clear_depth
	};

	enum eng_interrupt_reason : u32
	{
		backend_interrupt       = 0x0001,        // Backend-related interrupt
		memory_config_interrupt = 0x0002,        // Memory configuration changed
		display_interrupt       = 0x0004,        // Display handling
		pipe_flush_interrupt    = 0x0008,        // Flush pipelines
		dma_control_interrupt   = 0x0010,        // DMA interrupt

		all_interrupt_bits = memory_config_interrupt | backend_interrupt | display_interrupt | pipe_flush_interrupt
	};

	enum result_flags: u8
	{
		result_none = 0,
		result_error = 1,
		result_zcull_intr = 2
	};

	u32 get_vertex_type_size_on_host(vertex_base_type type, u32 size);

	u32 get_address(u32 offset, u32 location, u32 size_to_check = 0, std::source_location src_loc = std::source_location::current());

	struct backend_configuration
	{
		bool supports_multidraw;               // Draw call batching
		bool supports_hw_a2c;                  // Alpha to coverage
		bool supports_hw_a2c_1spp;             // Alpha to coverage at 1 sample per pixel
		bool supports_hw_renormalization;      // Should be true on NV hardware which matches PS3 texture renormalization behaviour
		bool supports_hw_msaa;                 // MSAA support
		bool supports_hw_a2one;                // Alpha to one
		bool supports_hw_conditional_render;   // Conditional render
		bool supports_hw_instanced_rendering;  // Instanced draws
		bool supports_passthrough_dma;         // DMA passthrough
		bool supports_asynchronous_compute;    // Async compute
		bool supports_host_gpu_labels;         // Advanced host synchronization
		bool supports_normalized_barycentrics; // Basically all GPUs except NVIDIA have properly normalized barycentrics
		bool supports_last_provoking_vertex;   // Flat shading using RSX's last-vertex convention
		bool supports_programmable_blending;   // Can handle programmable blending requests
	};

	struct desync_fifo_cmd_info
	{
		u32 cmd;
		u64 timestamp;
	};

	// vanillad1: G-buffer byte on the GPU (X300.7): an NV0039 copy's registers (nv0039.cpp), held back for the GPU lighting pass
	struct vd1_nv0039_args
	{
		enum state_t : u8 { none, held, check };
		state_t state = none;
		u8 in_format = 0, out_format = 0;
		s32 in_pitch = 0, out_pitch = 0;
		u32 line_length = 0, line_count = 0;
		u32 src_offset = 0, src_dma = 0, dst_offset = 0, dst_dma = 0;
		u32 src = 0, dst = 0;   // the addresses (set when held)
	};

	// TODO: This class is a mess, this needs to be broken into smaller chunks, like I did for RSXFIFO and RSXZCULL (kd)
	class thread : public cpu_thread, public GCM_context, public GRAPH_backend
	{
		u64 timestamp_ctrl = 0;
		u64 timestamp_subvalue = 0;
		u64 m_cycles_counter = 0;

		display_flip_info_t m_queued_flip{};

		void cpu_task() override;
	protected:

		s32 m_skip_frame_ctr = 0;
		bool skip_current_frame = false;

		primitive_class m_current_draw_mode = primitive_class::polygon;

		backend_configuration backend_config{};

		// FIFO
	public:
		std::unique_ptr<FIFO::FIFO_control> fifo_ctrl;
		atomic_t<bool> rsx_thread_running{ false };
		std::vector<std::pair<u32, u32>> dump_callstack_list() const override;
		void dump_misc(std::string& ret, std::any& custom_data) const override;
		// vanillad1: label safety (X421): called by the self-jump rescue (VANILLAD1_LABEL_TRACE dumps the label history there)
		virtual void vd1_label_stall_dump(u32 /*get*/, u32 /*put*/) {}

	protected:
		FIFO::flattening_helper m_flattener;
		// vanillad1: label batching (P9): an open batch of host labels (set by the backend), its size limit, the flush
		bool m_vd1_label_open = false;
		u32 m_vd1_label_n = 0;
		virtual void vd1_label_flush() {}
		// vanillad1: label safety (X421): VANILLAD1_LABEL_SAFE bits and the trace switch (set by the backend), why the next flush happens
		u32 m_vd1_label_safe = 0;
		bool m_vd1_ltrace = false;
		char m_vd1_flush_why = '?';
		virtual void vd1_label_note(char /*kind*/, u32 /*a*/, u32 /*b*/) {}
		u32 fifo_ret_addr = RSX_CALL_STACK_EMPTY;
		u32 saved_fifo_ret = RSX_CALL_STACK_EMPTY;
		u32 restore_fifo_cmd = 0;
		u32 restore_fifo_count = 0;

		// Occlusion query
		bool zcull_surface_active = false;
		std::unique_ptr<reports::ZCULL_control> zcull_ctrl;

		// Framebuffer setup
		rsx::gcm_framebuffer_info m_surface_info[rsx::limits::color_buffers_count];
		rsx::gcm_framebuffer_info m_depth_surface_info;
		framebuffer_layout m_framebuffer_layout{};

		// Overlays
		rsx::overlays::display_manager* m_overlay_manager = nullptr;

		atomic_t<u64> m_display_rate_fetch_count = 0;
		atomic_t<f64> m_cached_display_rate = 60.;
		f64 get_cached_display_refresh_rate();
		virtual f64 get_display_refresh_rate() const = 0;

		// Invalidated memory range
		address_range32 m_invalidated_memory_range;

		// Profiler
		rsx::profiling_timer m_profiler;
		frame_statistics_t m_frame_stats{};
		u64 m_vd1_last_flip = 0, m_vd1_last_idle = 0; // vanillad1: RSX timers (P3)

		// Savestates related
		u32 m_pause_after_x_flips = 0;

		// Context
		context* m_ctx = nullptr;

		// Host DMA
		std::unique_ptr<RSXDMAWriter> m_host_dma_ctrl;

		// Draw call management
		draw_command_processor m_draw_processor;

	public:
		atomic_t<u64> new_get_put = u64{umax};
		u32 restore_point = 0;
		u32 dbg_step_pc = 0;
		u32 last_known_code_start = 0;
		atomic_t<u32> external_interrupt_lock{ 0 };
		atomic_t<bool> external_interrupt_ack{ false };
		atomic_t<u32> is_initialized{0};

		bool is_fifo_idle() const;
		void flush_fifo();

		// Returns [count of found commands, PC of their start]
		std::pair<u32, u32> try_get_pc_of_x_cmds_backwards(s32 count, u32 get) const;

		void recover_fifo(std::source_location src_loc = std::source_location::current());

		static void fifo_wake_delay(u64 div = 1);
		u32 get_fifo_cmd() const;

		void dump_regs(std::string&, std::any& custom_data) const override;
		void cpu_wait(bs_t<cpu_flag> old) override;

		static constexpr u32 id_base = 0x5555'5555; // See get_current_cpu_thread()

		// Performance approximation counters
		struct
		{
			atomic_t<u64> idle_time{ 0 };  // Time spent idling in microseconds
			u64 vd1_idle_total = 0;         // vanillad1: RSX timers (P3): idle_time before get_load's resets
			u64 last_update_timestamp = 0; // Timestamp of last load update
			u64 FIFO_idle_timestamp = 0;   // Timestamp of when FIFO queue becomes idle
			FIFO::state state = FIFO::state::running;
			u32 approximate_load = 0;
			u32 sampled_frames = 0;
		}
		performance_counters;

		enum class flip_request : u32
		{
			emu_requested = 1,
			native_ui = 2,

			any = emu_requested | native_ui
		};

		atomic_bitmask_t<flip_request> async_flip_requested{};
		u8 async_flip_buffer{ 0 };

		surface_scaling_config_t resolution_scaling_config{};

		void capture_frame(const std::string& name) const;
		const backend_configuration& get_backend_config() const { return backend_config; }

		const draw_command_processor* draw_processor() const { return &m_draw_processor; }

	public:
		shared_ptr<named_thread<ppu_thread>> intr_thread;

		// I hate this flag, but until hle is closer to lle, its needed
		bool isHLE{ false };
		bool serialized = false;

		u32 flip_status = CELL_GCM_DISPLAY_FLIP_STATUS_DONE;
		int debug_level = CELL_GCM_DEBUG_LEVEL0;

		atomic_t<bool> requested_vsync{true};
		atomic_t<bool> enable_second_vhandler{false};

		bool send_event(u64, u64, u64);

		std::array<bool, 16> m_textures_dirty;
		std::array<bool, 4> m_vertex_textures_dirty;
		rsx::framebuffer_creation_context m_current_framebuffer_context = rsx::framebuffer_creation_context::context_draw;

		rsx::atomic_bitmask_t<rsx::eng_interrupt_reason> m_eng_interrupt_mask;
		rsx::bitmask_t<rsx::pipeline_state> m_graphics_state;

		u64 ROP_sync_timestamp = 0;

		program_hash_util::fragment_program_utils::fragment_program_metadata current_fp_metadata = {};
		program_hash_util::vertex_program_utils::vertex_program_metadata current_vp_metadata = {};
		// vanillad1: depth-only draws that ignore their fragment program use the NOP program (RSXThread.cpp)
		bool m_fp_nop_substituted = false;
		u32 m_fp_original_textures_mask = 0; // textures the real program reads
		// vanillad1: start scan cap (X301.1): counts for the 10-s log line
		struct vd1_fpscan_t { u32 ticks, prefetch, longscan, capped, full, by_set, by_flip, by_write; u64 last_ms; } m_vd1_fpscan{};
		// vanillad1: X527 FPMRU / VPHINT (RSXThread.cpp): the backend names the programs its lookup found (after get_graphics_pipeline)
		void vd1_prog_note(const void* vertex_program, const void* fragment_program);

		std::array<std::unique_ptr<rsx::sampled_image_descriptor_base>, rsx::limits::fragment_textures_count> fs_sampler_state = {};
		std::array<std::unique_ptr<rsx::sampled_image_descriptor_base>, rsx::limits::vertex_textures_count> vs_sampler_state = {};

		std::array<u32, 4> get_color_surface_addresses() const;
		u32 get_zeta_surface_address() const;

	protected:
		void get_framebuffer_layout(rsx::framebuffer_creation_context context, framebuffer_layout &layout);
		bool get_scissor(areau& region, bool clip_viewport);

		// Notify framebuffer layout has been committed.
		// FIXME: This should not be here
		void on_framebuffer_layout_updated();

		RSXVertexProgram current_vertex_program = {};
		RSXFragmentProgram current_fragment_program = {};

		vertex_program_texture_state current_vp_texture_state = {};
		fragment_program_texture_state current_fp_texture_state = {};

		program_cache_hint_t m_program_cache_hint;

		// Runs shader prefetch and resolves pipeline status flags
		void analyse_current_rsx_pipeline();

		// Prefetch and analyze the currently active fragment program ucode
		void prefetch_fragment_program();

		// vanillad1: depth-only draw whose fragment program output can't matter (RSXThread.cpp)
		bool fragment_program_output_is_unused();

		// Prefetch and analyze the currently active vertex program ucode
		void prefetch_vertex_program();

		// Update fragment program export configuration. Can invalidate the current program.
		rsx::flags32_t get_fragment_program_export_config();

		// Gets the current vertex program and associated state. Can invalidate the bound progam.
		void get_current_vertex_program(const std::array<std::unique_ptr<rsx::sampled_image_descriptor_base>, rsx::limits::vertex_textures_count>& sampler_descriptors);

		// Gets current fragment program and associated fragment state. Can invalidate the bound program.
		void get_current_fragment_program(const std::array<std::unique_ptr<rsx::sampled_image_descriptor_base>, rsx::limits::fragment_textures_count>& sampler_descriptors);

		// vanillad1: X536 PREC (live SP60; VKGSRender::load_program, the program record): identities made where the content is
		// first read (RSXThread.cpp: prefetch_fragment_program's candidate, prefetch_vertex_program's E20 entry), and the key's
		// readers of what get_current_fragment_program / get_current_vertex_program read. 0 = unknown (the record is not used).
		u32 m_vd1_prec_fp_ident = 0;       // 1 = the NOP substitute
		u32 m_vd1_prec_vp_ident = 0;
		u32 m_vd1_prec_fp_stats[7]{};      // candidate hits, misses, check-mode analysis different (read and cleared by the backend);
		                                   // vanillad1: X536 record: misses into an occupied slot, an empty one; identities found by content, new
		u32 m_vd1_prec_unit_stats[5]{};    // unit identities kept, interned (new); compares skipped (no resolve mark); check: changed without a mark;
		                                   // vanillad1: X536 record: found in the intern table
		// vanillad1: X536 record: an identity was made since the backend's last record step (its miss diagnostic reads and clears them)
		bool m_vd1_prec_fp_born = false;
		bool m_vd1_prec_vp_born = false;
		bool m_vd1_prec_unit_born = false;
		// vanillad1: X536 merge: the fragment units whose record inputs (5 registers since X536 record, the descriptor fields) may have changed
		// since vd1_prec_unit_ids last read them: set by VKGSRender::load_texture_env at every point that can change them,
		// read and cleared (for the units it reads) by vd1_prec_unit_ids. All set at start. RSX thread only.
		u16 m_vd1_prec_unit_marks = 0xffff;
		bool vd1_prec_exhausted() const;   // vanillad1: X536 record: the identities ran out: nothing is keyed from then on
		void vd1_prec_fp_inputs(u32* out) const; // 6 words
		bool vd1_prec_unit_ids(u32* out, u32 mode); // 16 words; mode = SP60 (2 = check: every unit compared); false = a unit has no identity
		u16 vd1_prec_fp_written_mask() const;
		bool vd1_prec_vp_post(u32* out) const;   // 4 words; false = not recordable

	public:
		bool invalidate_fragment_program(u32 dst_dma, u32 dst_offset, u32 size);
		void on_framebuffer_options_changed(u32 opt);

	public:
		u64 target_rsx_flip_time = 0;
		u64 int_flip_index = 0;
		u64 last_guest_flip_timestamp = 0;
		u64 last_host_flip_timestamp = 0;

		vm::ptr<void(u32)> flip_handler = vm::null;
		vm::ptr<void(u32)> user_handler = vm::null;
		vm::ptr<void(u32)> vblank_handler = vm::null;
		vm::ptr<void(u32)> queue_handler = vm::null;
		atomic_t<u64> vblank_count{0};
		bool capture_current_frame = false;

		u64 vblank_at_flip = umax;
		u64 flip_notification_count = 0;
		void post_vblank_event(u64 post_event_time);

	public:
		atomic_t<bool> sync_point_request = false;
		atomic_t<bool> pause_on_draw = false;
		bool in_begin_end = false;

		std::queue<desync_fifo_cmd_info> recovered_fifo_cmds_history;
		std::deque<frame_time_t> frame_times;
		u32 prevent_preempt_increase_tickets = 0;
		u64 preempt_fail_old_preempt_count = 0;

		atomic_t<s32> async_tasks_pending{ 0 };

		reports::conditional_render_eval cond_render_ctrl;

		virtual u64 get_cycles() = 0;
		virtual ~thread();

		static constexpr auto thread_name = "rsx::thread"sv;

	protected:
		thread(utils::serial* ar);

		thread() : thread(static_cast<utils::serial*>(nullptr)) {}

		virtual void on_task();
		virtual void on_exit();

		/**
		 * Execute a backend local task queue
		 */
		virtual void do_local_task(FIFO::state state);

		virtual void emit_geometry(u32) {}

		void run_FIFO();

	public:
		thread(const thread&) = delete;
		thread& operator=(const thread&) = delete;
		void save(utils::serial& ar);

		virtual void clear_surface(u32 /*arg*/) {}
		virtual void begin();
		virtual void end();
		virtual void execute_nop_draw();

		virtual void on_init_thread() = 0;
		virtual void on_frame_end(u32 buffer, bool forced = false);
		virtual void flip(const display_flip_info_t& info) = 0;
		virtual u64 timestamp();
		virtual bool on_access_violation(u32 /*address*/, bool /*is_writing*/) { return false; }
		virtual void on_invalidate_memory_range(const address_range32 & /*range*/, rsx::invalidation_cause) {}
		virtual void notify_tile_unbound(u32 /*tile*/) {}

		// control
		virtual void renderctl(u32 request_code, void* args);

		// zcull
		void notify_zcull_info_changed();
		void clear_zcull_stats(u32 type);
		void check_zcull_status(bool framebuffer_swap);
		void get_zcull_stats(u32 type, vm::addr_t sink);
		u32  copy_zcull_stats(u32 memory_range_start, u32 memory_range, u32 destination);

		void enable_conditional_rendering(vm::addr_t ref);
		void disable_conditional_rendering();
		virtual void begin_conditional_rendering(const std::vector<reports::occlusion_query_info*>& sources);
		virtual void end_conditional_rendering();

		// sync
		void sync();
		flags32_t read_barrier(u32 memory_address, u32 memory_range, bool unconditional);
		virtual void write_barrier(u32 /*memory_address*/, u32 /*memory_range*/) {}
		virtual void sync_hint(FIFO::interrupt_hint hint, reports::sync_hint_payload_t payload);
		virtual bool release_GCM_label(u32 /*type*/, u32 /*address*/, u32 /*value*/) { return false; }

	protected:

		/**
		 * Computes VRAM requirements needed to upload raw vertex streams
		 * result.first contains persistent memory requirements
		 * result.second contains volatile memory requirements
		 */
		std::pair<u32, u32> calculate_memory_requirements(const vertex_input_layout& layout, u32 first_vertex, u32 vertex_count);

		void evaluate_cpu_usage_reduction_limits();

	private:
		shared_mutex m_mtx_task;

		void handle_emu_flip(u32 buffer);
		void handle_invalidated_memory_range();

	public:

		draw_command_processor& GRAPH_frontend() { return m_draw_processor; }

		/**
		 * Notify that a section of memory has been mapped
		 * If there is a notify_memory_unmapped request on this range yet to be handled,
		 * handles it immediately.
		 */
		void on_notify_memory_mapped(u32 address_base, u32 size);

		/**
		 * Notify that a section of memory is to be unmapped
		 * Any data held in the defined range is discarded
		 * Sets optional unmap event data
		 */
		void on_notify_pre_memory_unmapped(u32 address_base, u32 size, std::vector<std::pair<u64, u64>>& event_data);

		/**
		 * Notify that a section of memory has been unmapped
		 * Any data held in the defined range is discarded
		 */
		void on_notify_post_memory_unmapped(u64 event_data1, u64 event_data2);

		/**
		 * Notify to check internal state during semaphore wait
		 */
		virtual void on_semaphore_acquire_wait() {}

		/**
		 * Load an image from memory with optional scaling and rotation.
		 * Returns false to tell the HW decoder to perform the operation on the CPU as a fallback when the operation cannot be safely accelerated.
		 */
		virtual bool scaled_image_from_memory(const blit_src_info& /*src_info*/, const blit_dst_info& /*dst_info*/, bool /*interpolate*/) { return false; }
		// vanillad1: GPU lighting (X300.2): NV308A is about to write 0x60606060 to a lighting slot's "G-buffer ready" word
		virtual void vd1_gpu_light_ready(u32 /*ready_word_ea*/) {}
		// vanillad1: G-buffer byte on the GPU (X300.7): the NV0039 copy held back (nv0039::buffer_notify), for the pass to take
		vd1_nv0039_args m_vd1_nv0039_held{};
		u32 m_vd1_nv0039_released = 0;   // held copies that ran after all (logged by the pass every 10 s)
		// vanillad1: sdsm on the GPU (X301.2): VANILLAD1_GPU_SDSM (VKGSRender.cpp). The label hook: NV308A is about to write one
		// word into main memory (sdsm's start label when the address is its sync word). The self-jump hook: the FIFO spins on a
		// jump-to-self at ea (spinning = still a jump); the backend may finish sdsm there and zero the block.
		bool m_vd1_sdsm_on = false;
		u32 m_vd1_sdsm_wait_ea = 0; // vanillad1: X548.1 instruments: sdsm's self-jump block (set at its label), for FRAME / RSXWAIT
		virtual void vd1_sdsm_label(u32 /*ea*/, u32 /*value*/) {}
		virtual void vd1_sdsm_selfjump(u32 /*ea*/, bool /*spinning*/) {}
		// vanillad1: X548.3 T2 I-cut (re/notes/X548.3/icut_builder.md): what the hooks above (NV308A's vd1_color_back: the
		// lighting word, then sdsm's label) write in guest memory for ONE 32-bit word `value` into ea, decided from guest memory
		// now by the backend, next to the hooks and with their tests: [lo, hi) a range a hook may write (lo >= hi: none); held =
		// the held NV0039 copy is released (its range is the previous NV0039's, A's own). false = not knowable before the hook
		// runs (sdsm's label: B's surface write-backs, a late frame's outputs; a backend without the rule): the word keeps its
		// fence. Called on A (mode 3, before the post) and on B (the check, right before the hooks): const, guest reads only.
		struct vd1_hook_writes_t
		{
			u64 lo = 0, hi = 0;
			bool held = false;
		};
		virtual bool vd1_hook_writes(u32 /*ea*/, u32 /*value*/, vd1_hook_writes_t& /*out*/) const { return false; }
		// vanillad1: X548.3 T2 review I2: the hooks' REAL writes. While vd1_color_back (on B) runs the hooks of a word A posted
		// without its stop, A's ranges are here; each hook write site (the lighting swap's tile counter, vd1_release_held's
		// copy, sdsm's guest writes) reports its write, and one outside every range is counted (nv308a.cpp books it with the
		// I-cut's check): a write the rule above does not name shows up as a measured miss. Off (on = false) everywhere else.
		struct vd1_hook_cut_t
		{
			bool on = false;
			u64 lo[2]{}, hi[2]{};        // A's ranges [lo, hi) (lo >= hi: none): the hook's own, the held copy's
			u32 writes = 0, outside = 0; // writes reported, of them outside every range
			u64 out_lo = 0, out_hi = 0;  // the first one outside
		};
		// a function-local thread_local: a static data member's initializer cannot use the struct's default member initializers
		// inside the enclosing class (clang: "needed within definition of enclosing class")
		static vd1_hook_cut_t& tl_vd1_hook_cut() { static thread_local vd1_hook_cut_t c{}; return c; }
		static void vd1_hook_note_write(u64 lo, u64 len)
		{
			auto& c = tl_vd1_hook_cut();
			if (!c.on || !len)
			{
				return;
			}
			c.writes++;
			const u64 hi = lo + len;
			for (u32 i = 0; i < 2; i++)
			{
				if (lo >= c.lo[i] && hi <= c.hi[i])
				{
					return;
				}
			}
			if (!c.outside++)
			{
				c.out_lo = lo;
				c.out_hi = hi;
			}
		}


		// Program public "get" handlers
		virtual std::pair<std::string, std::string> get_programs() const { return std::make_pair("", ""); }

		bool is_current_vertex_program_instanced() const { return !!(current_vertex_program.ctrl & RSX_SHADER_CONTROL_INSTANCED_CONSTANTS); }

		virtual bool is_current_program_interpreted() const { return false; }

	public:
		void reset();
		void init(u32 ctrlAddress);

		// Emu App/Game flip, only immediately flips when called from rsxthread
		bool request_emu_flip(u32 buffer);

		void pause();
		void unpause();
		void wait_pause();

		// vanillad1: X548.3 T2 (SP80=3 / 4, the two threads; re/notes/X548.3/t2tb_builder.md "The interface"). B = this thread.
		// B's draw flag: in modes 3-4 B's own (vd1_s2::g_b.in_draw, set from the events in stream order), in modes 0-2
		// in_begin_end as before (B's tests of the draw state: the local tasks, the flip)
		bool vd1_b_in_draw() const;
	protected:
		// B's loop in modes 3-4 (on_task calls it; it returns when the mode leaves 3-4 or the thread stops)
		void vd1_b_run();
		// B's answer to a pause request, modes 3-4: only with A quiet (vd1_at::a_quiet) and the stream run to A's stop (the ack
		// then means both halves stopped, B drained: s2_plan constraint 1). False: not yet (the caller keeps taking the stream).
		bool vd1_b_try_pause();
		// The RSX thread stops (on_exit): A is told to exit, B throws away what A still posts and answers A's fault until A's loop
		// ended, then A's thread is joined (vd1_at::shutdown)
		void vd1_b_shutdown();
		// B's local work in modes 3-4 (on_task's block, B's parts): local tasks, the zcull unit, the host DMA control
		void vd1_b_local(FIFO::state st);
		u32 m_vd1_b_cycles = 0;
	public:

		// Get RSX approximate load in %
		u32 get_load();

		// Get stats object
		frame_statistics_t& get_stats() { return m_frame_stats; }
		bool profiling_enabled() const { return m_profiler.enabled; } // vanillad1: RSX timers (P3)

		// Returns true if the current thread is the active RSX thread
		inline bool is_current_thread() const
		{
			return !!cpu_thread::get_current<rsx::thread>();
		}
	};

	inline thread* get_current_renderer()
	{
		return g_fxo->try_get<rsx::thread>();
	}

	inline const backend_configuration& get_renderer_backend_config()
	{
		return g_fxo->get<rsx::thread>().get_backend_config();
	}
}
