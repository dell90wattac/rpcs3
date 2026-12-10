#pragma once

#include "upscalers/upscaling.h"

#include "vkutils/descriptors.h"
#include "vkutils/data_heap.h"
#include "vkutils/ex.h"
#include "vkutils/instance.h"
#include "vkutils/sync.h"
#include "vkutils/swapchain.h"

#include "VKGSRenderTypes.hpp"
#include "VKTextureCache.h"
#include "VKRenderTargets.h"
#include "VKFormats.h"
#include "VKOverlays.h"
#include "VKProgramBuffer.h"
#include "VKFramebuffer.h"
#include "VKShaderInterpreter.h"
#include "VKQueryPool.h"

#include "Emu/RSX/GSRender.h"
#include "Emu/RSX/Host/RSXDMAWriter.h"
#include <functional>
#include <initializer_list>

using namespace vk::vmm_allocation_pool_; // clang workaround.
using namespace vk::upscaling_flags_;     // ditto

using vs_binding_table_t = decltype(VKVertexProgram::binding_table);
using fs_binding_table_t = decltype(VKFragmentProgram::binding_table);

namespace vk
{
	using host_data_t = rsx::host_gpu_context_t;
}

void vd1_purge_upload_caches(); // vanillad1: index and multi-block vertex caches (X302): VKVertexBuffers.cpp
void vd1_vx_shutdown();         // vanillad1: X527.15 SP24: VKVertexBuffers.cpp
// vanillad1: X527.21 OFFSCREEN (SP48): VKVertexBuffers.cpp; true = this draw is proven wholly outside its view
bool vd1_off_draw(u32 mode, u32 gate, bool depth_only, vk::texture_cache& tc, const vk::render_device& dev, u64 max_view);

// vanillad1: X536 build 2 texture (SP61): who marked the samplers dirty (VKGSRender::m_vd1_sdm_src's bits; the RMEMO 10-s line).
// flip and unattributed have no setter bit: a draw that saw the mark with the flip index moved, or with no bit at all
enum vd1_sdm_t : u32
{
	vd1_sdm_fault, vd1_sdm_unmap, vd1_sdm_pressure, vd1_sdm_tile, vd1_sdm_fault_wb, vd1_sdm_rb32, vd1_sdm_blit, vd1_sdm_gpu_light,
	vd1_sdm_sdsm, vd1_sdm_stale, vd1_sdm_rung, vd1_sdm_flip, vd1_sdm_unattributed, vd1_sdm_count
};

class VKGSRender : public GSRender, public ::rsx::reports::ZCULL_control
{
private:
	enum frame_context_state : u32
	{
		dirty = 1
	};

	enum flush_queue_state : u32
	{
		ok = 0,
		flushing = 1,
		deadlock = 2
	};

private:
	const VKFragmentProgram *m_fragment_prog = nullptr;
	const VKVertexProgram *m_vertex_prog = nullptr;
	vk::glsl::program *m_program = nullptr;
	// vanillad1: X527.14n PGSAME (live SP45, load_program): the previous lookup's topology, restart flag and render pass;
	// whether the properties were decoded again since; whether that lookup left them as they were (a pipeline found)
	bool m_vd1_pg_decoded = true, m_vd1_pg_valid = false;
	VkPrimitiveTopology m_vd1_pg_topology{};
	VkBool32 m_vd1_pg_restart{};
	u64 m_vd1_pg_rp = 0;
	// vanillad1: X527.14p PHASE (live SP47, VKDraw.cpp end()): set while end() times a draw; the inner steps add their ticks here
	bool m_vd1_ph_on = false;
	u64 m_vd1_ph_inner[6]{}; // texture resolves (upload_texture), get_current_*_program, the pipeline lookup, its compile / link, vertex upload, program bind
	vk::glsl::program *m_prev_program = nullptr;
	vk::pipeline_props m_pipeline_properties;

	const vs_binding_table_t* m_vs_binding_table = nullptr;
	const fs_binding_table_t* m_fs_binding_table = nullptr;

public:
	// vanillad1: X536 rungs 41-43 (SP57; re/notes/X536/design.md): load_program sets it at the rung's point and returns true;
	// end() (VKDraw.cpp) drops the draw and clears it. RSX thread only.
	bool m_vd1_rung_stop = false;

private:
	// vanillad1: X536 PREC (live SP60: 1 use, 2 check; VKGSRender.cpp, load_program): the program record. On a repeat,
	// load_program's work (get_current_*_program, the state compare, both program searches, the pipeline lookup, the binding
	// tables) is not run: a key of the identities made where the content is first read and the words that work reads, and a
	// value of everything it leaves. 4,096 entries (1,024 sets of 4 ways), the key's 64-bit hash compared first, then the
	// whole key. Emptied with the program cache's clear() (its maps never replace an element or a pipeline until then).
	static constexpr u32 vd1_prec_key_words = 40;
	struct vd1_prec_key_t
	{
		u32 w[vd1_prec_key_words];
	};
	struct vd1_prec_val_t
	{
		vk::glsl::program* pipe;
		const VKVertexProgram* vp;
		const VKFragmentProgram* fp;
		u32 props_id;   // the properties the lookup left (after its validation), interned
		u32 props_slot; // ... in this slot of the intern table (a hit needs the slot to still hold that identity)
		u32 props_key;  // vanillad1: X536 record: the same state with topology, restart flag and render pass key zeroed, interned (the next key's word 3)
		// the fragment side, kept when get_current_fragment_program ran (key word 0, bit 0)
		u32 fp_ctrl;
		u32 fp_texcoord;
		u32 fp_mrt;
		bool fp_two_sided;
		bool zeta_cyclic;  // zeta_address_is_cyclic as it left it
		u16 ref_mask;      // the units it cleared in current_fp_texture_state
		u16 written_mask;  // the units it wrote texture parameters for
		rsx::fragment_program_texture_state fp_tex_state;  // current_fragment_program.texture_state
		rsx::fragment_program_texture_state fp_unit_state; // current_fp_texture_state (the referenced units' bits)
		rsx::fragment_program_texture_config::TIU_slot params[16]; // texture_params (the written units)
	};
	struct vd1_prec_props_t
	{
		u32 id; // 0 = empty
		u64 hash;
		vk::pipeline_props props;
	};
	struct vd1_prec_table_t
	{
		std::array<u64, 4096> tag{};
		std::array<vd1_prec_key_t, 4096> key{};
		std::array<vd1_prec_val_t, 4096> val{};
		std::array<u8, 1024> way{};
		std::array<vd1_prec_props_t, 2048> props{}; // the pipeline state interned: 512 sets of 4 ways (X536 record: was 256 sets; it now also holds the normalised states)
		std::array<u8, 512> props_way{};
		u32 next_props_id = 1;
		// vanillad1: X536 record (r2): per entry bit 0 = hit since the replacement pointer last passed it (second chance),
		// bit 1 = hit since it was stored (the diagnostic); both cleared by a store
		std::array<u8, 4096> flags{};
		// vanillad1: X536 record (r2), the diagnostic: the hashes of evicted keys (direct-mapped), and per (fragment identity,
		// vertex identity) pair the last key seen (check mode only)
		std::array<u64, 16384> evicted{};
		struct pair_t
		{
			u32 fp;
			u32 vp;
			vd1_prec_key_t key;
		};
		std::array<pair_t, 4096> pairs{};
	};
	// One load_program's record step, from vd1_prec_begin to vd1_prec_end
	struct vd1_prec_ctx_t
	{
		bool active = false;   // the record step ran (vd1_prec_end interns the properties stock leaves)
		bool decoded = false;  // m_vd1_prec_decoded holds this draw's decoded state (stock's step uses it, no second decode)
		int early = 0;         // with a program bound: the decoded state against m_pipeline_properties, 1 equal, 2 not (0 = not compared)
		bool keyed = false;    // the key was built
		bool hit = false;      // check mode: the record's entry for this key
		u32 slot = 0;          // the entry's index (a hit), or a free way / umax on a miss (X536 record r2: the victim is then picked at the store)
		u64 hash = 0;
		u32 gstate0 = 0;       // m_graphics_state when the step began
		u32 wraps = 0;         // m_vd1_prec_wraps when the step began
		vd1_prec_key_t key;    // not zeroed here (every load_program makes a context): vd1_prec_begin clears it before use
	};
	std::unique_ptr<vd1_prec_table_t> m_vd1_prec;
	u32 m_vd1_prec_props_id = 0;   // m_pipeline_properties' identity (0 = unknown: SP60 off, or not yet interned)
	// vanillad1: X536 record: m_pipeline_properties with topology, restart flag and render pass key zeroed, interned: the key's
	// word 3 for a draw without the config bit (stock overwrites exactly those three fields before its lookup); 0 = unknown
	u32 m_vd1_prec_props_key = 0;
	bool m_vd1_prec_state_born = false; // X536 record: a normalised state identity was made since the last record step
	bool m_vd1_prec_intern_new = false; // X536 record: the last vd1_prec_intern made a new identity
	u32 m_vd1_prec_clear_gen = 0;  // the program cache's clear() count the table was filled under
	u64 m_vd1_prec_stats[64]{}; // vanillad1: X536 record: 64 (the diagnostics' fields)
	vk::pipeline_props m_vd1_prec_decoded; // the state decoded by the record step, used by stock's step after a miss
	u32 vd1_prec_intern(const vk::pipeline_props& props, u32* slot);
	u32 m_vd1_prec_wraps = 0;      // the intern table's identities wrapped (every entry dropped): a step across it stores nothing
	bool vd1_prec_begin(vd1_prec_ctx_t& ctx, VkPrimitiveTopology topology, VkBool32 restart, u32 mode, bool async_interpreter);
	void vd1_prec_apply(const vd1_prec_ctx_t& ctx, const vd1_prec_val_t& v);
	void vd1_prec_end(vd1_prec_ctx_t& ctx, u32 mode);
	void vd1_prec_tick(u32 mode);

	vk::texture_cache m_texture_cache;
	vk::surface_cache m_rtts;

	std::unique_ptr<vk::buffer> null_buffer;
	std::unique_ptr<vk::buffer_view> null_buffer_view;

	std::unique_ptr<vk::upscaler> m_upscaler;
	output_scaling_mode m_output_scaling{output_scaling_mode::bilinear};

	std::unique_ptr<vk::buffer> m_cond_render_buffer;
	u64 m_cond_render_sync_tag = 0;

	shared_mutex m_sampler_mutex;
	atomic_t<bool> m_samplers_dirty = { true };
	std::unique_ptr<vk::sampler> m_stencil_mirror_sampler;
	std::array<vk::sampler*, rsx::limits::fragment_textures_count> fs_sampler_handles{};
	// vanillad1: X527.14g SMEMO (live SP32, VKDraw.cpp load_texture_env): per fragment unit, its last 4 samplers, each with a reference of its own
	std::array<std::array<vk::sampler*, 4>, rsx::limits::fragment_textures_count> m_vd1_smemo{};
	std::array<u32, rsx::limits::fragment_textures_count> m_vd1_smemo_next{};
	u32 m_vd1_smemo_stats[3]{}; // hits, misses, check-mode mismatches
	// vanillad1: X527.14i RMEMO (live SP31=2, 3 = check; VKDraw.cpp load_texture_env): a fragment unit's whole resolve by its
	// 9 registers: the finished descriptor and its sampler (a reference of the memo's own), valid while the texture cache's
	// update tag and the surface store's cache tag are those it was stored with; emptied whenever the samplers are dirty
	struct vd1_rmemo_t
	{
		bool valid = false;
		u32 regs[9]{};
		u32 flags = 0;
		u64 ctag = 0, stag = 0, btag = 0; // btag: X527.14j, the section's 1 MiB block epoch (X527.15's vd1_epoch)
		std::vector<u8> bytes; // X527.14m (SP31 = 4 / 5): a texture under 8,192 texels: the 4 KiB from its address at the store
		vk::texture_cache::sampled_image_descriptor desc{};
		vk::sampler* smp = nullptr;
		u8 lod_shift = 0;
		u32 bgen = 0; // vanillad1: X536 build 2 texture (SP61): m_vd1_rm_blit_gen at the store
		bool x302 = false; // vanillad1: X536 build 2 texture (SP61=3 shadow): the unit ended on an X302 bind memo hit (refused by the narrower rule)
		u32 ioaddr = 0;    // vanillad1: X536 build 2 texture (SP61=3 shadow): rsx::get_address(offset, location) at the store (0 = not taken)
	};
	std::array<vd1_rmemo_t, 512> m_vd1_rmemo{}; // X527.14l: 128 sets x 4 ways
	std::array<u8, 128> m_vd1_rmemo_way{}; // X527.14l: each set's next way to replace
	bool m_vd1_rmemo_any = false; // an entry was stored since the last emptying
	// vanillad1: X536 build 2 texture (SP61, re/notes/X536/build2_texture.md): RMEMO not emptied by a blit. Every setter of
	// m_samplers_dirty also sets its source bit (counted by load_texture_env's RMEMO line). With SP61 >= 1 a blit's mark is held
	// in m_vd1_blit_dirty instead of m_samplers_dirty: load_texture_env reads the two together for everything stock does with the
	// mark (every unit resolved again, the X302 memo emptied, TEXU's counts), and only RMEMO's emptying reads m_samplers_dirty
	// alone, so any other source, known or not (the flip, a fault, an unmap ...), still empties it. The sources: vd1_sdm_t above
	// the class.
	atomic_t<u32> m_vd1_sdm_src = { 0 }; // the setters' bits since a draw last read them (fault and unmap: other threads)
	bool m_vd1_blit_dirty = false;       // SP61 >= 1: a blit's mark (RSX thread only: blits run in the FIFO, NV3089)
	u32 m_vd1_rm_blit_gen = 0;           // moved when a blit-only mark kept a non-empty RMEMO (SP61 >= 1)
	void vd1_sdm(u32 src) { m_vd1_sdm_src.fetch_or(1u << src); }
	std::array<vk::sampler*, rsx::limits::vertex_textures_count> vs_sampler_handles{};

	std::unique_ptr<vk::buffer_view> m_persistent_attribute_storage;
	std::unique_ptr<vk::buffer_view> m_volatile_attribute_storage;
	vk::buffer_view* m_vd1_vx_bind = nullptr; // vanillad1: X527.15 SP24: this draw's persistent blocks from the slot buffer (VKVertexBuffers.cpp)
	u64 m_vd1_dm_bound[2]{}; // vanillad1: X527.17j DMERGE review 1: the persistent / volatile views bound for this SP40 clause
	VkBuffer m_vd1_ix_buffer = VK_NULL_HANDLE; // vanillad1: X527.15 SP23=3: this draw's index list from the slot buffer

	VkDependencyInfoKHR m_async_compute_dependency_info {};
	VkMemoryBarrier2KHR m_async_compute_memory_barrier {};

	std::pair<const vs_binding_table_t*, const fs_binding_table_t*> get_binding_table() const;

public:
	//vk::fbo draw_fbo;
	std::unique_ptr<vk::vertex_cache> m_vertex_cache;
	std::unique_ptr<vk::shader_cache> m_shaders_cache;

private:
	std::unique_ptr<vk::program_cache> m_prog_buffer;

	std::unique_ptr<vk::swapchain_base> m_swapchain;
	vk::instance m_instance;
	vk::render_device *m_device;

	//Vulkan internals
	std::unique_ptr<vk::query_pool_manager> m_occlusion_query_manager;
	bool m_occlusion_query_active = false;
	rsx::reports::occlusion_query_info *m_active_query_info = nullptr;
	u32 m_vd1_zflip_flips = 0, m_vd1_zflip_open = 0, m_vd1_zflip_armed = 0, m_vd1_zflip_closed = 0, m_vd1_zflip_rearmed = 0; // vanillad1: X542
	u64 m_vd1_zflip_last = 0; // vanillad1: X542
	std::vector<vk::occlusion_data> m_occlusion_map;

	shared_mutex m_secondary_cb_guard;
	vk::command_pool m_secondary_command_buffer_pool;
	vk::command_buffer_chain<VK_MAX_ASYNC_CB_COUNT> m_secondary_cb_list;
	// vanillad1: label batching (P9): the open batch of host labels has its own ring (m_secondary_cb_list.get() is used by others)
	vk::command_buffer_chain<VK_MAX_ASYNC_CB_COUNT> m_vd1_label_cb_list;
	vk::command_buffer_chunk* m_vd1_label_cb = nullptr;
	u32 m_vd1_label_count = 0;
	u64 m_vd1_label_last_id = 0;
	// vanillad1: label safety (X421): when the open batch began, the label addresses in it (bit 8), the trace and the stall dump
	u64 m_vd1_label_open_t = 0;
	u32 m_vd1_batch_addr[64]{};
	u32 m_vd1_batch_naddr = 0;
	void vd1_ltrace(char path, u32 type, u32 addr, u32 value);
	void vd1_label_note(char kind, u32 a, u32 b) override;
	void vd1_label_stall_dump(u32 get, u32 put) override;

	vk::command_pool m_command_buffer_pool;
	vk::command_buffer_chain<VK_MAX_ASYNC_CB_COUNT> m_primary_cb_list;
	vk::command_buffer_chunk* m_current_command_buffer = nullptr;

	std::unique_ptr<vk::buffer> m_host_object_data;
	vk::framebuffer_holder* m_draw_fbo = nullptr;

	sizeu m_swapchain_dims{};
	bool swapchain_unavailable = false;
	bool should_reinitialize_swapchain = false;

	u64 m_last_heap_sync_time = 0;
	u32 m_texbuffer_view_size = 0;

	vk::data_heap m_attrib_ring_info;                         // Vertex data
	vk::data_heap m_fragment_constants_ring_info;             // Fragment program constants
	vk::data_heap m_transform_constants_ring_info;            // Transform program constants
	vk::data_heap m_fragment_env_ring_info;                   // Fragment environment params
	vk::data_heap m_vertex_env_ring_info;                     // Vertex environment params
	vk::data_heap m_fragment_texture_params_ring_info;        // Fragment texture params
	vk::data_heap m_vertex_layout_ring_info;                  // Vertex layout structure
	vk::data_heap m_index_buffer_ring_info;                   // Index data
	vk::data_heap m_texture_upload_buffer_ring_info;          // Texture upload heap
	vk::data_heap m_raster_env_ring_info;                     // Raster control such as polygon and line stipple
	vk::data_heap m_instancing_buffer_ring_info;              // Instanced rendering data (constants indirection table + instanced constants)

	vk::data_heap m_fragment_instructions_buffer;             // Interpreter FP block
	vk::data_heap m_vertex_instructions_buffer;               // Interpreter VP block

	rsx::simple_array<vk::data_heap*> m_flushable_data_heaps; // List of heaps that can be 'dirty' and need manual flush

	VkDescriptorBufferInfoEx m_vertex_env_buffer_info {};
	VkDescriptorBufferInfoEx m_fragment_env_buffer_info {};
	VkDescriptorBufferInfoEx m_vertex_layout_stream_info {};
	VkDescriptorBufferInfoEx m_vertex_constants_buffer_info {};
	VkDescriptorBufferInfoEx m_fragment_constants_buffer_info {};
	VkDescriptorBufferInfoEx m_fragment_texture_params_buffer_info {};
	VkDescriptorBufferInfoEx m_raster_env_buffer_info {};
	VkDescriptorBufferInfoEx m_instancing_indirection_buffer_info {};
	VkDescriptorBufferInfoEx m_instancing_constants_array_buffer_info{};

	VkDescriptorBufferInfoEx m_vertex_instructions_buffer_info {};
	VkDescriptorBufferInfoEx m_fragment_instructions_buffer_info {};

	rsx::simple_array<u8> m_multidraw_parameters_buffer;
	u64 m_xform_constants_dynamic_offset = 0;          // We manage transform_constants dynamic offset manually to alleviate performance penalty of doing a hot-patch of constants.
	u64 m_vertex_env_dynamic_offset = 0;
	u64 m_vertex_layout_dynamic_offset = 0;
	u32 m_draw_parameters_index = 0;                   // vanillad1: draw parameters through the instance base (X302): current subdraw id + layout offset id
	u64 m_fragment_constants_dynamic_offset = 0;
	u64 m_fragment_env_dynamic_offset = 0;
	u64 m_texture_parameters_dynamic_offset = 0;
	u64 m_stipple_array_dynamic_offset = 0;

	std::unique_ptr<rsx::data_heap::bulk_allocator<256, 96>> m_vertex_env_allocator;
	std::unique_ptr<rsx::data_heap::bulk_allocator<256, 16>> m_transform_constants_allocator;
	std::unique_ptr<rsx::data_heap::bulk_allocator<256, 16>> m_fragment_constants_allocator;

	std::vector<vk::frame_context_t> m_frame_context_storage;
	u32 m_max_async_frames = 0u;
	// Temp frame context to use if the real frame queue is overburdened. Only used for storage
	vk::frame_context_t m_aux_frame_context;

	u32 m_current_queue_index = 0;
	vk::frame_context_t* m_current_frame = nullptr;
	std::deque<vk::frame_context_t*> m_queued_frames;

	VkViewport m_viewport {};
	VkRect2D m_scissor {};

	std::vector<u8> m_draw_buffers;

	shared_mutex m_flush_queue_mutex;
	vk::flush_request_task m_flush_requests;

	ullong m_last_cond_render_eval_hint = 0;

	// Offloader thread deadlock recovery
	rsx::atomic_bitmask_t<flush_queue_state> m_queue_status;
	utils::address_range32 m_offloader_fault_range;
	rsx::invalidation_cause m_offloader_fault_cause;

	vk::draw_call_t m_current_draw {};
	u64 m_current_renderpass_key = 0;
	VkRenderPass m_cached_renderpass = VK_NULL_HANDLE;
	std::vector<vk::image*> m_fbo_images;

	std::unique_ptr<vk::image> m_overlay_recording_img;

	//Vertex layout
	rsx::vertex_input_layout m_vertex_layout;

	// vanillad1: vertex layout reuse (X302): what analyse_inputs_interleaved last read
	struct vd1_layout_key_t
	{
		bool valid = false;
		u32 input_mask = 0;
		u32 frequency_mask = 0;
		u32 format[16]{};
		u32 offset[16]{};
		u8 register_size[16]{};
	}
	m_vd1_layout_key;

	vk::shader_interpreter m_shader_interpreter;
	u32 m_interpreter_state;

#if defined(HAVE_X11) && defined(HAVE_VULKAN)
	Display *m_display_handle = nullptr;
#endif

public:
	u64 get_cycles() final;
	~VKGSRender() override;

	VKGSRender(utils::serial* ar) noexcept;
	VKGSRender() noexcept : VKGSRender(nullptr) {}

private:
	void prepare_rtts(rsx::framebuffer_creation_context context);

	void close_and_submit_command_buffer(
		vk::fence* fence = nullptr,
		VkSemaphore wait_semaphore = VK_NULL_HANDLE,
		VkSemaphore signal_semaphore = VK_NULL_HANDLE,
		VkPipelineStageFlags pipeline_stage_flags = VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT);

	void flush_command_queue(bool hard_sync = false, bool do_not_switch = false);
	void queue_swap_request();
	void frame_context_cleanup(vk::frame_context_t *ctx);
	void advance_queued_frames();
	void present(vk::frame_context_t *ctx);
	bool reinitialize_swapchain();

	vk::viewable_image* get_present_source(vk::present_surface_info* info, const rsx::avconf& avconfig);

	void begin_render_pass();
	void close_render_pass();
	VkRenderPass get_render_pass();
	void invalidate_render_pass();

	void update_draw_state();
	void check_present_status();

	vk::vertex_upload_info upload_vertex_data();
	rsx::simple_array<u8> m_scratch_mem;

	bool load_program();
	void load_program_env();

	// vanillad1: X527.17i BINDSKIP (live SP43): load_program_env's buffer binds, one memo per call site (VKGSRender.cpp)
	struct vd1_bind_memo_t
	{
		const void* program = nullptr;
		u32 set = 0;
		u32 binding = umax;
		VkBuffer buffer = VK_NULL_HANDLE;
		u64 offset = 0;
		u64 range = 0;
		u64 resource = 0;
		u64 stamp = 0;
	};
	std::array<vd1_bind_memo_t, 12> m_vd1_bind_memo{};
	void vd1_bind_buffer(u32 site, const VkDescriptorBufferInfoEx& info, u32 set, u32 binding);
	void update_vertex_env(u32 id, const vk::vertex_upload_info& vertex_info);
	void upload_transform_constants(const rsx::io_buffer& buffer);

	void load_texture_env();
	bool bind_texture_env();
	bool bind_interpreter_texture_env();

public:
	void init_buffers(rsx::framebuffer_creation_context context, bool skip_reading = false);
	void set_viewport();
	void set_scissor(bool clip_viewport);
	void bind_viewport();

	// Sync
	void write_barrier(u32 address, u32 range) override;
	void sync_hint(rsx::FIFO::interrupt_hint hint, rsx::reports::sync_hint_payload_t payload) override;
	bool release_GCM_label(u32 type, u32 address, u32 data) override;
	void vd1_label_flush() override; // vanillad1: label batching (P9)

	void begin_occlusion_query(rsx::reports::occlusion_query_info* query) override;
	void end_occlusion_query(rsx::reports::occlusion_query_info* query) override;
	bool check_occlusion_query_status(rsx::reports::occlusion_query_info* query) override;
	void get_occlusion_query_result(rsx::reports::occlusion_query_info* query) override;
	void discard_occlusion_query(rsx::reports::occlusion_query_info* query) override;

	// External callback in case we need to suddenly submit a commandlist unexpectedly, e.g in a violation handler
	void emergency_query_cleanup(vk::command_buffer* commands);

	// External callback to handle out of video memory problems
	bool on_vram_exhausted(rsx::problem_severity severity);

	// Handle pool creation failure due to fragmentation
	void on_descriptor_pool_fragmentation(bool is_fatal);

	// Conditional rendering
	void begin_conditional_rendering(const std::vector<rsx::reports::occlusion_query_info*>& sources) override;
	void end_conditional_rendering() override;

	// Host sync object
	std::pair<volatile vk::host_data_t*, VkBuffer> map_host_object_data() const;
	void on_guest_texture_read(const vk::command_buffer& cmd);

	// GRAPH backend
	void patch_transform_constants(rsx::context* ctx, u32 index, u32 count) override;

	// Misc
	bool is_current_program_interpreted() const override;

protected:
	void clear_surface(u32 mask) override;
	void begin() override;
	void end() override;
	void emit_geometry(u32 sub_index) override;

	void on_init_thread() override;
	void on_exit() override;
	void flip(const rsx::display_flip_info_t& info) override;

	void renderctl(u32 request_code, void* args) override;

	void do_local_task(rsx::FIFO::state state) override;
	bool scaled_image_from_memory(const rsx::blit_src_info& src, const rsx::blit_dst_info& dst, bool interpolate) override;
	// vanillad1: GPU lighting (X300.2): VANILLAD1_GPU_LIGHT (VKGSRender.cpp)
	void vd1_gpu_light_ready(u32 ready_word_ea) override;
	std::unique_ptr<vk::buffer> m_vd1_gl_readback;
	std::string m_vd1_gl_spu_file;   // a dump waiting for the SPU's result (written at the next ready word)
	u32 m_vd1_gl_spu_ea[4]{};        // light target, its pitch, G-buffer A, w | h << 16
	// vanillad1: sdsm on the GPU (X301.2): VANILLAD1_GPU_SDSM (VKGSRender.cpp)
	void vd1_sdsm_label(u32 ea, u32 value) override;
	void vd1_sdsm_selfjump(u32 ea, bool spinning) override;
	bool vd1_hook_writes(u32 ea, u32 value, vd1_hook_writes_t& out) const override; // vanillad1: X548.3 T2 I-cut (VKGSRender.cpp)
	void vd1_sdsm_retire(bool timed_out_ok);
	struct vd1_sdsm_pending_t
	{
		u32 state = 0;          // 0 none, 1 recorded (the GPU pass in flight), 2 the SPUs' job (stats only)
		u32 mode = 0;           // the mode the frame was recorded in
		u32 wait_ea = 0;        // the self-jump block (P[0x25c])
		u32 w = 0, h = 0;
		bool check = false;     // this frame is compared with the SPUs' output
		u64 t_label = 0;        // get_system_time() at the label
		u32 rb_bounds = 0, rb_ha = 0, rb_hb = 0, rb_q = 0, rb_lin = 0, rb_len = 0;   // the readback layout (bytes)
		std::array<u8, 0x2b0> P{};
	};
	vd1_sdsm_pending_t m_vd1_sd{};
	std::unique_ptr<vk::buffer> m_vd1_sd_work;       // device local: input, outputs, constants
	std::unique_ptr<vk::buffer> m_vd1_sd_readback;   // host visible: bounds, half_a, half_b, quarter, [linear depth]
	std::unique_ptr<vk::event> m_vd1_sd_event;       // set once the readback copies are done
	u32 m_vd1_sd_spin_ea = 0;                        // the self-jump being timed
	u64 m_vd1_sd_spin_t0 = 0, m_vd1_sd_spin_last = 0;
	// vanillad1 (X550 R2): the shadow job in native code (VKGSRender.cpp, vd1_sdsm_native.h; live SP87, SP88). The frame in
	// flight and the tile pool, made at the first native frame; its deleter stops and joins the helper threads
	struct vd1_nsd_t;
	std::unique_ptr<vd1_nsd_t, void (*)(vd1_nsd_t*)> m_vd1_nsd{ nullptr, nullptr };
	void vd1_nsdsm_boot();                    // the constructor: SP87 at boot arms the hooks; the boot line
	bool vd1_nsdsm_label(u32 P, u32 nmode);   // the label: true = native code took the frame
	void vd1_nsdsm_finish(bool late);         // the self-jump (or the next label): the last tiles, the results, the release
	void vd1_nsdsm_helper_flush(u32 ea);      // SP87=4 / 5, on a helper thread: the buffer behind the depth copy flushed early
	void vd1_nsdsm_check();                   // SP87=2: the SPUs' outputs against native code's at the release
	// vanillad1: X527 SUBN (live, VKDraw.cpp begin): draws recorded into the open primary command buffer since its last submit
	u32 m_vd1_draws_in_cb = 0;
	bool m_vd1_cfdrop_clear = false; // vanillad1: X527 CFDROP: this init_buffers comes from a full-surface depth clear
	u64 m_vd1_last_submit_us = 0;
	void vd1_subn_on_submit();
	void notify_tile_unbound(u32 tile) override;

	bool on_access_violation(u32 address, bool is_writing) override;
	void on_invalidate_memory_range(const utils::address_range32 &range, rsx::invalidation_cause cause) override;
	void on_semaphore_acquire_wait() override;
};
