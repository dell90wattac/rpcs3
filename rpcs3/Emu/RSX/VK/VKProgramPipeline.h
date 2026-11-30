#pragma once

#include "VulkanAPI.h"
#include "Emu/RSX/Program/GLSLTypes.h"

#include "vkutils/descriptors.h"
#include "vkutils/ex.h"

#include <string>
#include <vector>
#include <variant>

namespace vk
{
	namespace glsl
	{
		enum program_input_type : u32
		{
			input_type_uniform_buffer = 0,
			input_type_texel_buffer,
			input_type_texture,
			input_type_storage_buffer,
			input_type_storage_texture,
			input_type_push_constant,
			input_type_attachment,

			// Meta
			input_type_max_enum,
			input_type_undefined = 0xffff'ffff
		};

		struct bound_sampler
		{
			VkFormat format = VK_FORMAT_UNDEFINED;
			VkImage image = VK_NULL_HANDLE;
			VkComponentMapping mapping{};
		};

		struct bound_buffer
		{
			VkFormat format = VK_FORMAT_UNDEFINED;
			VkBuffer buffer = nullptr;
			u64 offset = 0;
			u64 size = 0;
		};

		struct push_constant_ref
		{
			u32 offset = 0;
			u32 size = 0;
		};

		struct program_input
		{
			::glsl::program_domain domain = ::glsl::glsl_invalid_program;
			program_input_type type = input_type_undefined;

			using bound_data_t = std::variant<bound_buffer, bound_sampler, push_constant_ref>;
			bound_data_t bound_data;

			u32 set = 0;
			u32 location = umax;
			std::string name = "undefined";

			VkFlags ex_stages = 0;

			inline bound_buffer& as_buffer() { return *std::get_if<bound_buffer>(&bound_data); }
			inline bound_sampler& as_sampler() { return *std::get_if<bound_sampler>(&bound_data); }
			inline push_constant_ref& as_push_constant() { return *std::get_if<push_constant_ref>(&bound_data); }

			inline const bound_buffer& as_buffer() const { return *std::get_if<bound_buffer>(&bound_data); }
			inline const bound_sampler& as_sampler() const { return *std::get_if<bound_sampler>(&bound_data); }
			inline const push_constant_ref& as_push_constant() const { return *std::get_if<push_constant_ref>(&bound_data); }

			static program_input make(
				::glsl::program_domain domain,
				const std::string& name,
				program_input_type type,
				u32 set,
				u32 location,
				const bound_data_t& data = bound_buffer{})
			{
				return program_input
				{
					.domain = domain,
					.type = type,
					.bound_data = data,
					.set = set,
					.location = location,
					.name = name
				};
			}

			static program_input make(
				::glsl::program_domain domain,
				std::string&& name,
				program_input_type type,
				u32 set,
				u32 location,
				const bound_data_t& data = bound_buffer{})
			{
				return program_input
				{
					.domain = domain,
					.type = type,
					.bound_data = data,
					.set = set,
					.location = location,
					.name = std::move(name)
				};
			}
		};

		class shader
		{
			::glsl::program_domain type = ::glsl::program_domain::glsl_vertex_program;
			VkShaderModule m_handle = VK_NULL_HANDLE;
			std::string m_source;
			std::vector<u32> m_compiled;

		public:
			shader() = default;
			~shader() = default;

			void create(::glsl::program_domain domain, const std::string& source);

			VkShaderModule compile();

			void destroy();

			const std::string& get_source() const;
			const std::vector<u32> get_compiled() const;

			VkShaderModule get_handle() const;
		};

		using descriptor_image_array_t = rsx::simple_array<VkDescriptorImageInfoEx>;
		using descriptor_slot_t = std::variant<
			VkDescriptorImageInfoEx,
			VkDescriptorBufferInfoEx,
			VkDescriptorBufferViewEx,
			descriptor_image_array_t>;

		struct descriptor_table_t
		{
			VkDevice m_device = VK_NULL_HANDLE;
			std::array<std::vector<program_input>, input_type_max_enum> m_inputs;

			std::unique_ptr<vk::descriptor_pool> m_descriptor_pool;
			VkDescriptorSetLayout m_descriptor_set_layout = VK_NULL_HANDLE;
			vk::descriptor_set m_descriptor_set{};
			rsx::simple_array<VkDescriptorPoolSize> m_descriptor_pool_sizes;
			rsx::simple_array<VkDescriptorType> m_descriptor_types;

			u32 m_descriptor_template_typemask = 0u;
			rsx::simple_array<VkWriteDescriptorSet> m_descriptor_template;
			u64 m_descriptor_template_cache_id = umax;

			std::vector<descriptor_slot_t> m_descriptor_slots;
			std::vector<bool> m_descriptors_dirty;
			bool m_any_descriptors_dirty = false;

			// vanillad1: X527.17 DSMRU (live SP17): the last sets this table wrote, with the slots they were written from
			struct vd1_mru_entry_t
			{
				VkDescriptorSet set = VK_NULL_HANDLE;
				u64 generation = 0;
				u64 hash = 0;
				std::vector<descriptor_slot_t> written; // not "slots": a Qt macro
			};
			// X527.17l: the number remembered by the switch: SP17=1 -> 8 (as before), 2 -> 32, 3 -> 128, 4 = check (8, stock sets,
			// the miss reasons; was 2). Grown on first use; the hashes kept apart so a miss scans one contiguous array
			static u32 vd1_mru_capacity(u32 mode) { return mode == 2 ? 32u : mode == 3 ? 128u : 8u; }
			std::vector<vd1_mru_entry_t> m_vd1_mru;
			std::vector<u64> m_vd1_mru_hash;
			u32 m_vd1_mru_next = 0;
			VkDescriptorSet vd1_mru_lookup(u32 mode, u64& hash, bool& cacheable);
			void vd1_mru_record(u32 mode, u64 hash);

			// vanillad1: X527.17c, SP17=2's miss reasons: the slots of the last set this table committed or reused
			std::vector<descriptor_slot_t> m_vd1_prev_slots;
			void vd1_why(u64 gen);
			std::string_view vd1_slot_name(u32 slot) const;

			// vanillad1: X527.17c DYNUBO (SP19, read when the program's layout is made): the uniform buffers as
			// UNIFORM_BUFFER_DYNAMIC, a bind's buffer offset passed at vkCmdBindDescriptorSets instead of written in the set
			bool m_vd1_dyn = false;
			std::vector<s32> m_vd1_dyn_index;       // binding -> its place among the dynamic offsets; -1: not dynamic
			std::vector<u32> m_vd1_dyn_offsets;     // the offsets, in binding order (Vulkan's order within the set)

			void init(VkDevice dev);
			void destroy();

			void validate() const;

			void create_descriptor_set_layout();
			void create_descriptor_pool();
			void create_descriptor_template();
			void update_descriptor_template();

			VkDescriptorSet allocate_descriptor_set();
			VkDescriptorSet commit();

			template <typename T>
			inline void notify_descriptor_slot_updated(u32 slot, const T& data)
			{
				m_descriptors_dirty[slot] = true;
				m_descriptor_slots[slot] = data;
				m_any_descriptors_dirty = true;
				vd1_stamp(slot); // vanillad1: X527.17i BINDSKIP: this binding's content changed
			}

			// vanillad1: X527.17i BINDSKIP (SP43): a stamp per binding, from one counter for all tables, renewed whenever the
			// binding's slot or (DYNUBO) its dynamic offset changes and when the table's slots are reset (init): equal stamps
			// mean "no write since", also across a program freed and another made at the same address
			std::vector<u64> m_vd1_slot_stamp;
			void vd1_stamp(u32 slot);
			u64 vd1_stamp_of(u32 slot) const { return slot < m_vd1_slot_stamp.size() ? m_vd1_slot_stamp[slot] : 0; }
		};

		enum binding_set_index : u32
		{
			// For separate shader objects
			binding_set_index_vertex = 0,
			binding_set_index_fragment = 1,

			// Aliases
			binding_set_index_compute = 0,
			binding_set_index_unified = 0,

			// Meta
			binding_set_index_max_enum = 2,
		};

		class program
		{
			VkDevice m_device = VK_NULL_HANDLE;
			VkPipeline m_pipeline = VK_NULL_HANDLE;
			VkPipelineLayout m_pipeline_layout = VK_NULL_HANDLE;

			std::variant<VkGraphicsPipelineCreateInfo, VkComputePipelineCreateInfo> m_info;
			std::array<descriptor_table_t, binding_set_index_max_enum> m_sets;
			bool m_linked = false;

			void init();
			void create_pipeline_layout();

			program& load_uniforms(const std::vector<program_input>& inputs);

		public:

			program(VkDevice dev, const VkGraphicsPipelineCreateInfo& create_info, const std::vector<program_input> &vertex_inputs, const std::vector<program_input>& fragment_inputs);
			program(VkDevice dev, const VkComputePipelineCreateInfo& create_info, const std::vector<program_input>& compute_inputs);
			program(const program&) = delete;
			program(program&& other) = delete;
			~program();

			program& link(VkPipelineCache pipeline_cache, bool separate_stages);
			program& bind(const vk::command_buffer& cmd, VkPipelineBindPoint bind_point);

			bool has_uniform(program_input_type type, std::string_view uniform_name);
			std::pair<u32, u32> get_uniform_location(::glsl::program_domain domain, program_input_type type, std::string_view uniform_name);

			void vd1_dynubo_decide(); // vanillad1: X527.17c DYNUBO (SP19): this program's uniform buffers dynamic or not
			u64 vd1_slot_stamp(u32 set_id, u32 binding_point) const; // vanillad1: X527.17i BINDSKIP (SP43)

			void bind_uniform(const VkDescriptorImageInfoEx& image_descriptor, u32 set_id, u32 binding_point);
			void bind_uniform(const VkDescriptorBufferInfoEx& buffer_descriptor, u32 set_id, u32 binding_point);
			void bind_uniform(const VkDescriptorBufferViewEx& buffer_view, u32 set_id, u32 binding_point);

			void bind_uniform_array(const std::span<const VkDescriptorImageInfoEx>& image_descriptors,u32 set_id, u32 binding_point);

			inline VkPipelineLayout layout() const { return m_pipeline_layout; }
			inline VkPipeline value() const { return m_pipeline; }
		};

		// vanillad1: X527.17 DSMRU counters (all tables; read and zeroed by the RSX thread's 10-s line):
		// commits that needed a set, hits (reused, or would-be under SP17=2), misses, an equal set of a retired subpool, uncacheable
		// X527.17l: evicted_valid = an entry overwritten while its set was still of the current subpool (size the limit)
		enum vd1_dsmru_stat : u32 { dsmru_commits, dsmru_hits, dsmru_misses, dsmru_stale, dsmru_uncacheable, dsmru_evicted_valid, dsmru_count };
		extern u64 g_vd1_dsmru[dsmru_count];

		// vanillad1: X527.17c: SP17=2's miss reasons and DYNUBO's counters, as the 10-s lines' text (read and zeroed)
		std::string vd1_dsmru_why_take();
		std::string vd1_dynubo_take();
	}
}
