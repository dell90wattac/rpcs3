#include "stdafx.h"
#include "VKProgramPipeline.h"
#include "VKResourceManager.h"
#include "vkutils/descriptors.h"
#include "vkutils/device.h"
#include "vkutils/image.h"
#include "vkutils/sampler.h"

#include "../Program/SPIRVCommon.h"
#include "Emu/vd1_live.h" // vanillad1: X527.17 DSMRU (SP17)

#include <algorithm>
#include <array>

namespace vk
{
	namespace glsl
	{
		using namespace ::glsl;

		bool operator == (const descriptor_slot_t& a, const VkDescriptorImageInfoEx& b)
		{
			const auto ptr = std::get_if<VkDescriptorImageInfoEx>(&a);
			return !!ptr &&
				ptr->resourceId == b.resourceId &&
				ptr->imageView == b.imageView &&
				ptr->sampler == b.sampler &&
				ptr->imageLayout == b.imageLayout;
		}

		bool operator == (const descriptor_slot_t& a, const VkDescriptorBufferInfoEx& b)
		{
			const auto ptr = std::get_if<VkDescriptorBufferInfoEx>(&a);
			return !!ptr &&
				ptr->resourceId == b.resourceId &&
				ptr->buffer == b.buffer &&
				ptr->offset == b.offset &&
				ptr->range == b.range;
		}

		bool operator == (const descriptor_slot_t& a, const VkDescriptorBufferViewEx& b)
		{
			const auto ptr = std::get_if<VkDescriptorBufferViewEx>(&a);
			return !!ptr && ptr->resourceId == b.resourceId;
		}

		bool operator == (const descriptor_slot_t& a, const std::span<const VkDescriptorImageInfoEx>& b)
		{
			const auto ptr = std::get_if<descriptor_image_array_t>(&a);
			return !!ptr && ptr->size() == b.size() && !std::memcmp(ptr->data(), b.data(), b.size_bytes());
		}

		VkDescriptorType to_descriptor_type(program_input_type type)
		{
			switch (type)
			{
			case input_type_uniform_buffer:
				return VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
			case input_type_texel_buffer:
				return VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER;
			case input_type_texture:
				return VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
			case input_type_storage_buffer:
				return VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
			case input_type_storage_texture:
				return VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
			case input_type_attachment:
				return VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT;
			default:
				fmt::throw_exception("Unexpected program input type %d", static_cast<int>(type));
			}
		}

		VkShaderStageFlags to_shader_stage_flags(::glsl::program_domain domain)
		{
			switch (domain)
			{
			case glsl_vertex_program:
				return VK_SHADER_STAGE_VERTEX_BIT;
			case glsl_fragment_program:
				return VK_SHADER_STAGE_FRAGMENT_BIT;
			case glsl_compute_program:
				return VK_SHADER_STAGE_COMPUTE_BIT;
			default:
				fmt::throw_exception("Unexpected domain %d", static_cast<int>(domain));
			}
		}

		const char* to_string(::glsl::program_domain domain)
		{
			switch (domain)
			{
			case glsl_vertex_program:
				return "vertex";
			case glsl_fragment_program:
				return "fragment";
			case glsl_compute_program:
				return "compute";
			default:
				fmt::throw_exception("Unexpected domain %d", static_cast<int>(domain));
			}
		}

		void shader::create(::glsl::program_domain domain, const std::string& source)
		{
			type     = domain;
			m_source = source;
		}

		VkShaderModule shader::compile()
		{
			ensure(m_handle == VK_NULL_HANDLE);

			if (!spirv::compile_glsl_to_spv(m_compiled, m_source, type, ::glsl::glsl_rules_vulkan))
			{
				rsx_log.notice("%s", m_source);
				fmt::throw_exception("Failed to compile %s shader", to_string(type));
			}

			VkShaderModuleCreateInfo vs_info;
			vs_info.codeSize = m_compiled.size() * sizeof(u32);
			vs_info.pNext    = nullptr;
			vs_info.sType    = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
			vs_info.pCode    = m_compiled.data();
			vs_info.flags    = 0;

			vkCreateShaderModule(*g_render_device, &vs_info, nullptr, &m_handle);

			return m_handle;
		}

		void shader::destroy()
		{
			m_source.clear();
			m_compiled.clear();

			if (m_handle)
			{
				vkDestroyShaderModule(*g_render_device, m_handle, nullptr);
				m_handle = nullptr;
			}
		}

		const std::string& shader::get_source() const
		{
			return m_source;
		}

		const std::vector<u32> shader::get_compiled() const
		{
			return m_compiled;
		}

		VkShaderModule shader::get_handle() const
		{
			return m_handle;
		}

		void program::init()
		{
			m_linked = false;
		}

		program::program(VkDevice dev, const VkGraphicsPipelineCreateInfo& create_info, const std::vector<program_input> &vertex_inputs, const std::vector<program_input>& fragment_inputs)
			: m_device(dev), m_info(create_info)
		{
			init();

			load_uniforms(vertex_inputs);
			load_uniforms(fragment_inputs);
		}

		program::program(VkDevice dev, const VkComputePipelineCreateInfo& create_info, const std::vector<program_input>& compute_inputs)
			: m_device(dev), m_info(create_info)
		{
			init();

			load_uniforms(compute_inputs);
		}

		program::~program()
		{
			vkDestroyPipeline(m_device, m_pipeline, nullptr);

			if (m_pipeline_layout)
			{
				vkDestroyPipelineLayout(m_device, m_pipeline_layout, nullptr);

				for (auto& set : m_sets)
				{
					set.destroy();
				}
			}
		}

		program& program::load_uniforms(const std::vector<program_input>& inputs)
		{
			ensure(!m_linked); // "Cannot change uniforms in already linked program!"

			for (auto &item : inputs)
			{
				ensure(item.set < binding_set_index_max_enum);                         // Ensure we have a valid set id
				ensure(item.location < 128u || item.type == input_type_push_constant); // Arbitrary limit but useful to catch possibly uninitialized values
				m_sets[item.set].m_inputs[item.type].push_back(item);
			}

			return *this;
		}

		program& program::link(VkPipelineCache pipeline_cache, bool separate_objects)
		{
			auto p_graphics_info = std::get_if<VkGraphicsPipelineCreateInfo>(&m_info);
			auto p_compute_info = !p_graphics_info ? std::get_if<VkComputePipelineCreateInfo>(&m_info) : nullptr;
			const bool is_graphics_pipe = p_graphics_info != nullptr;

			if (!is_graphics_pipe) [[ likely ]]
			{
				// We only support compute and graphics, so disable this for compute
				separate_objects = false;
			}

			if (!separate_objects)
			{
				// Collapse all sets into set 0 if validation passed
				auto& sink = m_sets[0];
				for (auto& set : m_sets)
				{
					if (&set == &sink)
					{
						continue;
					}

					for (auto& type_arr : set.m_inputs)
					{
						if (type_arr.empty())
						{
							continue;
						}

						auto type = type_arr.front().type;
						auto& dst = sink.m_inputs[type];
						dst.insert(dst.end(), type_arr.begin(), type_arr.end());

						// Clear
						type_arr.clear();
					}
				}

				sink.validate();
				sink.init(m_device);
			}
			else
			{
				for (auto& set : m_sets)
				{
					for (auto& type_arr : set.m_inputs)
					{
						if (type_arr.empty())
						{
							continue;
						}

						// Real set
						set.validate();
						set.init(m_device);
						break;
					}
				}
			}

			create_pipeline_layout();
			ensure(m_pipeline_layout);

			if (is_graphics_pipe)
			{
				VkGraphicsPipelineCreateInfo create_info = *p_graphics_info;
				create_info.layout = m_pipeline_layout;
				CHECK_RESULT(vkCreateGraphicsPipelines(m_device, pipeline_cache, 1, &create_info, nullptr, &m_pipeline));
			}
			else
			{
				VkComputePipelineCreateInfo create_info = *p_compute_info;
				create_info.layout = m_pipeline_layout;
				CHECK_RESULT(vkCreateComputePipelines(m_device, pipeline_cache, 1, &create_info, nullptr, &m_pipeline));
			}

			m_linked = true;
			return *this;
		}

		bool program::has_uniform(program_input_type type, std::string_view uniform_name)
		{
			for (auto& set : m_sets)
			{
				const auto& uniform = set.m_inputs[type];
				return std::any_of(uniform.cbegin(), uniform.cend(), [&uniform_name](const auto& u)
				{
					return u.name == uniform_name;
				});
			}

			return false;
		}

		std::pair<u32, u32> program::get_uniform_location(::glsl::program_domain domain, program_input_type type, std::string_view uniform_name)
		{
			for (unsigned i = 0; i < ::size32(m_sets); ++i)
			{
				const auto& type_arr = m_sets[i].m_inputs[type];
				const auto result = std::find_if(type_arr.cbegin(), type_arr.cend(), [&](const auto& u)
				{
					return u.domain == domain && u.name == uniform_name;
				});

				if (result != type_arr.end())
				{
					return { i, result->location };
				}
			}

			return { umax, umax };
		}

		void program::bind_uniform(const VkDescriptorImageInfoEx& image_descriptor, u32 set_id, u32 binding_point)
		{
			if (m_sets[set_id].m_descriptor_slots[binding_point] == image_descriptor)
			{
				return;
			}

			m_sets[set_id].notify_descriptor_slot_updated(binding_point, image_descriptor);
		}

		// vanillad1: X527.17c DYNUBO (live SP19, read as each program's layout is made: set it at the boot,
		// VANILLAD1_LIVE_SET=SP19=1). The uniform buffers' descriptors carry the ring heap's window (data_heap::window:
		// the 64 KiB partition the data lies in, or its exact range at a partition's edge), and the draw's place in the
		// window goes in a push constant. The window moves with the ring, so the sets change though the buffer does not
		// (X527.17 SP17=2: most of DSMRU's misses). With SP19 a graphics program's uniform buffers are
		// UNIFORM_BUFFER_DYNAMIC: a bind writes {buffer, 0, the window's range} and the window's start becomes the
		// binding's dynamic offset, given at vkCmdBindDescriptorSets (program::bind). The shader reads buffer + start +
		// its push-constant place, byte for byte what the stock descriptor gave (same buffer, same start, same range,
		// the same alignment rule: minUniformBufferOffsetAlignment applies to both); a VK_WHOLE_SIZE range keeps its
		// offset in the descriptor (dynamic offset 0). Declined (stock layout): compute programs, a uniform buffer
		// array, more uniform buffers than maxDescriptorSetUniformBuffersDynamic. SP19=2 also checks every dynamic
		// offset's alignment at each bind (a count; never seen = the rule holds).
		namespace
		{
			struct vd1_dynubo_stats
			{
				u64 programs = 0, declined_limit = 0, declined_array = 0, binds = 0, kept = 0, misaligned = 0, set_binds = 0;
				u32 max_ubos = 0;
			};
			vd1_dynubo_stats g_vd1_dynubo;
		}

		void program::vd1_dynubo_decide()
		{
			if (!vd1::live(vd1::lf::SP19) || !std::holds_alternative<VkGraphicsPipelineCreateInfo>(m_info) || !g_render_device)
			{
				return;
			}

			u32 ubos = 0;
			for (const auto& set : m_sets)
			{
				for (const auto& input : set.m_inputs[input_type_uniform_buffer])
				{
					ubos++;
					if (input.name.find('[') != std::string::npos)
					{
						g_vd1_dynubo.declined_array++;
						return;
					}
				}
			}

			if (!ubos)
			{
				return;
			}

			if (ubos > g_render_device->gpu().get_limits().maxDescriptorSetUniformBuffersDynamic)
			{
				g_vd1_dynubo.declined_limit++;
				return;
			}

			for (auto& set : m_sets)
			{
				set.m_vd1_dyn = !!set.m_device;
			}
			g_vd1_dynubo.programs++;
			g_vd1_dynubo.max_ubos = std::max(g_vd1_dynubo.max_ubos, ubos);
		}

		std::string vd1_dynubo_take()
		{
			auto& d = g_vd1_dynubo;
			std::string out = fmt::format("programs made dynamic %llu (up to %u uniform buffers), declined: over the device's limit %llu, "
				"an array %llu; dynamic binds %llu, of them with the slot unchanged %llu; descriptor set binds with offsets %llu; "
				"SP19=2 misaligned offsets %llu", d.programs, d.max_ubos, d.declined_limit, d.declined_array, d.binds, d.kept, d.set_binds,
				d.misaligned);
			const u64 programs = d.programs;
			const u32 max_ubos = d.max_ubos;
			d = {};
			d.programs = programs;      // made once, at the layout: the total, not per 10 s
			d.max_ubos = max_ubos;
			return out;
		}

		void program::bind_uniform(const VkDescriptorBufferInfoEx &buffer_descriptor, u32 set_id, u32 binding_point)
		{
			auto& set = m_sets[set_id];
			if (set.m_vd1_dyn && binding_point < set.m_vd1_dyn_index.size() && set.m_vd1_dyn_index[binding_point] >= 0) [[unlikely]]
			{
				// vanillad1: X527.17c DYNUBO: the window's start as the dynamic offset, the descriptor from 0
				VkDescriptorBufferInfoEx d = buffer_descriptor;
				u32 start = 0;
				if (d.range != VK_WHOLE_SIZE)
				{
					ensure(d.offset <= u32{umax});
					start = static_cast<u32>(d.offset);
					d.offset = 0;
				}
				if (auto& dyn = set.m_vd1_dyn_offsets[set.m_vd1_dyn_index[binding_point]]; dyn != start)
				{
					dyn = start;
					set.vd1_stamp(binding_point); // X527.17i BINDSKIP: the binding's effective content changed
				}
				g_vd1_dynubo.binds++;
				if (set.m_descriptor_slots[binding_point] == d)
				{
					g_vd1_dynubo.kept++;
					return;
				}

				set.notify_descriptor_slot_updated(binding_point, d);
				return;
			}

			if (set.m_descriptor_slots[binding_point] == buffer_descriptor)
			{
				return;
			}

			set.notify_descriptor_slot_updated(binding_point, buffer_descriptor);
		}

		void program::bind_uniform(const VkDescriptorBufferViewEx& buffer_view, u32 set_id, u32 binding_point)
		{
			if (m_sets[set_id].m_descriptor_slots[binding_point] == buffer_view)
			{
				return;
			}

			m_sets[set_id].notify_descriptor_slot_updated(binding_point, buffer_view);
		}

		void program::bind_uniform_array(const std::span<const VkDescriptorImageInfoEx>& image_descriptors, u32 set_id, u32 binding_point)
		{
			if (m_sets[set_id].m_descriptor_slots[binding_point] == image_descriptors)
			{
				return;
			}

			m_sets[set_id].notify_descriptor_slot_updated(binding_point, image_descriptors);
		}

		void program::create_pipeline_layout()
		{
			ensure(!m_linked);
			ensure(m_pipeline_layout == VK_NULL_HANDLE);

			rsx::simple_array<VkPushConstantRange> push_constants{};
			rsx::simple_array<VkDescriptorSetLayout> set_layouts{};

			vd1_dynubo_decide();

			for (auto& set : m_sets)
			{
				if (!set.m_device)
				{
					continue;
				}

				set.create_descriptor_set_layout();
				set_layouts.push_back(set.m_descriptor_set_layout);

				for (const auto& input : set.m_inputs[input_type_push_constant])
				{
					const auto& range = input.as_push_constant();
					push_constants.push_back({
						.stageFlags = to_shader_stage_flags(input.domain),
						.offset = range.offset,
						.size = range.size
						});
				}
			}

			VkPipelineLayoutCreateInfo create_info
			{
				.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
				.flags = 0,
				.setLayoutCount = set_layouts.size(),
				.pSetLayouts = set_layouts.data(),
				.pushConstantRangeCount = push_constants.size(),
				.pPushConstantRanges = push_constants.data()
			};
			CHECK_RESULT(vkCreatePipelineLayout(m_device, &create_info, nullptr, &m_pipeline_layout));
		}

		program& program::bind(const vk::command_buffer& cmd, VkPipelineBindPoint bind_point)
		{
			VkDescriptorSet bind_sets[binding_set_index_max_enum];
			unsigned count = 0;
			std::array<u32, 32> vd1_offsets;     // vanillad1: X527.17c DYNUBO: set 0's dynamic offsets, then set 1's
			u32 vd1_n = 0;
			bool vd1_dyn = false;

			for (auto& set : m_sets)
			{
				if (!set.m_device)
				{
					continue;
				}

				bind_sets[count++] = set.commit();   // Commit variable changes and return handle to the new set

				if (set.m_vd1_dyn) [[unlikely]]
				{
					vd1_dyn = true;
					for (const u32 o : set.m_vd1_dyn_offsets)
					{
						if (vd1_n < vd1_offsets.size()) // the device limit (vd1_dynubo_decide) keeps it far below
						{
							vd1_offsets[vd1_n++] = o;
						}
					}
				}
			}

			cmd.bind_pipeline(m_pipeline, bind_point);
			if (vd1_dyn) [[unlikely]]
			{
				if (vd1::live(vd1::lf::SP19) == 2)
				{
					const u64 align = std::max<u64>(g_render_device->gpu().get_limits().minUniformBufferOffsetAlignment, 1);
					for (u32 i = 0; i < vd1_n; ++i)
					{
						g_vd1_dynubo.misaligned += (vd1_offsets[i] % align) != 0;
					}
				}
				g_vd1_dynubo.set_binds++;
				cmd.bind_descriptor_sets({ bind_sets, count }, { vd1_offsets.data(), vd1_n }, bind_point, m_pipeline_layout);
				return *this;
			}
			cmd.bind_descriptor_sets({ bind_sets, count }, bind_point, m_pipeline_layout);
			return *this;
		}

		void descriptor_table_t::destroy()
		{
			if (!m_device)
			{
				return;
			}

			if (m_descriptor_set_layout)
			{
				vkDestroyDescriptorSetLayout(m_device, m_descriptor_set_layout, nullptr);
			}

			if (m_descriptor_pool)
			{
				m_descriptor_pool->destroy();
				m_descriptor_pool.reset();
			}

			m_device = VK_NULL_HANDLE;
		}

		void descriptor_table_t::init(VkDevice dev)
		{
			m_device = dev;

			size_t bind_slots_count = 0;
			for (auto& type_arr : m_inputs)
			{
				if (type_arr.empty() || type_arr.front().type == input_type_push_constant)
				{
					continue;
				}

				bind_slots_count += type_arr.size();
			}

			m_descriptor_slots.resize(bind_slots_count);
			std::fill(m_descriptor_slots.begin(), m_descriptor_slots.end(), descriptor_slot_t{});

			m_descriptors_dirty.resize(bind_slots_count);
			std::fill(m_descriptors_dirty.begin(), m_descriptors_dirty.end(), false);

			// vanillad1: X527.17i BINDSKIP: the slots are (re)set: every binding gets a fresh stamp
			m_vd1_slot_stamp.assign(bind_slots_count, 0);
			for (u32 i = 0; i < bind_slots_count; ++i)
			{
				vd1_stamp(i);
			}
		}

		// vanillad1: X527.17i BINDSKIP: one counter for every table (programs are linked on worker threads too: atomic)
		static atomic_t<u64> g_vd1_slot_stamp_next{0};

		void descriptor_table_t::vd1_stamp(u32 slot)
		{
			if (slot < m_vd1_slot_stamp.size())
			{
				m_vd1_slot_stamp[slot] = ++g_vd1_slot_stamp_next;
			}
		}

		u64 program::vd1_slot_stamp(u32 set_id, u32 binding_point) const
		{
			return set_id < m_sets.size() ? m_sets[set_id].vd1_stamp_of(binding_point) : 0;
		}

		VkDescriptorSet descriptor_table_t::allocate_descriptor_set()
		{
			if (!m_descriptor_pool)
			{
				create_descriptor_pool();
			}

			return m_descriptor_pool->allocate(m_descriptor_set_layout);
		}

		void descriptor_table_t::create_descriptor_template()
		{
			auto push_descriptor_slot = [this](unsigned idx, VkWriteDescriptorSet& writer)
			{
				const auto& slot = m_descriptor_slots[idx];
				const VkDescriptorType type = m_descriptor_types[idx];

				writer.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
				writer.dstBinding = idx;
				writer.descriptorCount = 1;
				writer.descriptorType = type;

				if (auto ptr = std::get_if<VkDescriptorImageInfoEx>(&slot))
				{
					m_descriptor_set.push(*ptr, type, idx);
					return;
				}

				if (auto ptr = std::get_if<VkDescriptorBufferInfoEx>(&slot))
				{
					m_descriptor_set.push(*ptr, type, idx);
					return;
				}

				if (auto ptr = std::get_if<VkDescriptorBufferViewEx>(&slot))
				{
					m_descriptor_set.push(ptr->view, type, idx);
					return;
				}

				if (auto ptr = std::get_if<descriptor_image_array_t>(&slot))
				{
					// We need to convert the VkDescriptorImageInfoEx entries back to the native vulkan variants since we're going to be flushing an array with no stride check
					auto vk_data = ptr->map(FN(static_cast<VkDescriptorImageInfo>(x)));

					writer.descriptorCount = ptr->size();
					m_descriptor_set.push(vk_data.data(), vk_data.size(), type, idx);
					return;
				}

				fmt::throw_exception("Unexpected descriptor structure at index %u", idx);
			};

			m_descriptor_template_typemask = 0u;
			m_descriptor_template.clear();

			for (unsigned i = 0; i < m_descriptor_slots.size(); ++i)
			{
				m_descriptor_template_typemask |= (1u << static_cast<u32>(m_descriptor_types[i]));
				VkWriteDescriptorSet _template{};

				push_descriptor_slot(i, _template);
				m_descriptors_dirty[i] = false;
				m_descriptor_template.push_back(_template);
			}

			m_descriptor_template_cache_id = umax;
			ensure(m_descriptor_template.size() == m_descriptor_slots.size());
		}

		void descriptor_table_t::update_descriptor_template()
		{
			auto update_descriptor_slot = [this](unsigned idx)
			{
				const auto& slot = m_descriptor_slots[idx];

				if (auto ptr = std::get_if<VkDescriptorImageInfoEx>(&slot))
				{
					m_descriptor_template[idx].pImageInfo = m_descriptor_set.store(*ptr);
					return;
				}

				if (auto ptr = std::get_if<VkDescriptorBufferInfoEx>(&slot))
				{
					m_descriptor_template[idx].pBufferInfo = m_descriptor_set.store(*ptr);
					return;
				}

				if (auto ptr = std::get_if<VkDescriptorBufferViewEx>(&slot))
				{
					m_descriptor_template[idx].pTexelBufferView = m_descriptor_set.store(ptr->view);
					return;
				}

				if (auto ptr = std::get_if<descriptor_image_array_t>(&slot))
				{
					auto vk_data = ptr->map(FN(static_cast<VkDescriptorImageInfo>(x))); // This can be optimized to update only changed ids but this is an interpreter-only feature for now
					ensure(m_descriptor_template[idx].descriptorCount == ptr->size());
					m_descriptor_template[idx].pImageInfo = m_descriptor_set.store(vk_data);
					return;
				}

				fmt::throw_exception("Unexpected descriptor structure at index %u", idx);
			};

			{
				std::lock_guard lock(m_descriptor_set);
				const bool cache_is_valid = m_descriptor_template_cache_id == m_descriptor_set.cache_id();

				for (unsigned i = 0; i < m_descriptor_slots.size(); ++i)
				{
					m_descriptor_template[i].dstSet = m_descriptor_set.value();
					if (!m_descriptors_dirty[i] && cache_is_valid)
					{
						continue;
					}

					// Update
					update_descriptor_slot(i);
					m_descriptors_dirty[i] = false;
				}
			}

			// Push
			m_descriptor_set.push(m_descriptor_template, m_descriptor_template_typemask);
			m_descriptor_template_cache_id = m_descriptor_set.cache_id();
		}

		// vanillad1: X527.17 DSMRU (live SP17). Each commit with a changed slot allocates a new set and writes every slot into it
		// (the template carries them all); the set is never written again. So a set this table wrote earlier from the same slot
		// values holds exactly what a new one would, and binding it again is the same draw, without vkAllocateDescriptorSets
		// and vkUpdateDescriptorSets (~6 % of the RSX thread at the plaza, X527.17 rsx_mining.md). Only a set of the pool's
		// current subpool is taken (same generation): a retired subpool is reset by the GC once the GPU is done with it, and
		// a set of it is never bound again. Content compared by every field (resourceId, handle, layout / offset, range);
		// a table with an image array (the shader interpreter) is not cached. 1 = reuse, 2 = check (count only, stock sets).
		u64 g_vd1_dsmru[dsmru_count]{};

		static bool vd1_slot_equal(const descriptor_slot_t& a, const descriptor_slot_t& b)
		{
			if (a.index() != b.index())
			{
				return false;
			}

			if (const auto pi = std::get_if<VkDescriptorImageInfoEx>(&a))
			{
				const auto qi = std::get_if<VkDescriptorImageInfoEx>(&b);
				return qi && pi->resourceId == qi->resourceId && pi->imageView == qi->imageView && pi->sampler == qi->sampler && pi->imageLayout == qi->imageLayout;
			}

			if (const auto pb = std::get_if<VkDescriptorBufferInfoEx>(&a))
			{
				const auto qb = std::get_if<VkDescriptorBufferInfoEx>(&b);
				return qb && pb->resourceId == qb->resourceId && pb->buffer == qb->buffer && pb->offset == qb->offset && pb->range == qb->range;
			}

			if (const auto pv = std::get_if<VkDescriptorBufferViewEx>(&a))
			{
				const auto qv = std::get_if<VkDescriptorBufferViewEx>(&b);
				return qv && pv->resourceId == qv->resourceId && pv->view == qv->view;
			}

			return false; // an image array: never equal here (not cached)
		}

		template <typename T>
		static u64 vd1_handle_bits(T handle)
		{
			static_assert(sizeof(T) == sizeof(u64));
			return std::bit_cast<u64>(handle);
		}

		static u64 vd1_mix(u64 h, u64 v)
		{
			h ^= v + 0x9E3779B97F4A7C15ull + (h << 6) + (h >> 2);
			return h;
		}

		VkDescriptorSet descriptor_table_t::vd1_mru_lookup(u32 mode, u64& hash, bool& cacheable)
		{
			g_vd1_dsmru[dsmru_commits]++;

			u64 h = 0xcbf29ce484222325ull;
			for (const auto& slot : m_descriptor_slots)
			{
				h = vd1_mix(h, static_cast<u64>(slot.index()));
				const auto pi = std::get_if<VkDescriptorImageInfoEx>(&slot);
				const auto pb = std::get_if<VkDescriptorBufferInfoEx>(&slot);
				const auto pv = std::get_if<VkDescriptorBufferViewEx>(&slot);
				if (pi)
				{
					h = vd1_mix(vd1_mix(vd1_mix(h, pi->resourceId), vd1_handle_bits(pi->imageView)), vd1_handle_bits(pi->sampler) ^ (u64{static_cast<u32>(pi->imageLayout)} << 56));
				}
				else if (pb)
				{
					h = vd1_mix(vd1_mix(vd1_mix(h, pb->resourceId), vd1_handle_bits(pb->buffer)), pb->offset ^ (pb->range << 20));
				}
				else if (pv)
				{
					h = vd1_mix(vd1_mix(h, pv->resourceId), vd1_handle_bits(pv->view));
				}
				else
				{
					g_vd1_dsmru[dsmru_uncacheable]++;
					cacheable = false;
					return VK_NULL_HANDLE;
				}
			}

			hash = h;
			cacheable = true;

			const u64 gen = m_descriptor_pool->vd1_generation();
			if (mode == 4)
			{
				vd1_why(gen); // X527.17c: which slots made this commit, and what a dynamic offset would have saved (SP17=4, was 2)
			}
			for (usz n = 0; n < m_vd1_mru_hash.size(); ++n)
			{
				if (m_vd1_mru_hash[n] != h) // X527.17l: the hashes first (one contiguous array; 0 = empty also fails mostly)
				{
					continue;
				}
				const auto& e = m_vd1_mru[n];
				if (e.set == VK_NULL_HANDLE || e.hash != h || e.written.size() != m_descriptor_slots.size())
				{
					continue;
				}

				bool same = true;
				for (usz i = 0; i < m_descriptor_slots.size() && same; ++i)
				{
					same = vd1_slot_equal(e.written[i], m_descriptor_slots[i]);
				}

				if (!same)
				{
					continue;
				}

				if (e.generation != gen)
				{
					g_vd1_dsmru[dsmru_stale]++;
					continue;
				}

				g_vd1_dsmru[dsmru_hits]++;
				return mode != 4 ? e.set : VK_NULL_HANDLE; // X527.17l: 1, 2, 3 reuse; 4 checks
			}

			g_vd1_dsmru[dsmru_misses]++;
			return VK_NULL_HANDLE;
		}

		void descriptor_table_t::vd1_mru_record(u32 mode, u64 hash)
		{
			// X527.17l: the capacity follows the switch; the arrays only grow (a smaller value then cycles over its first
			// entries; the others stay exact and are still found until their subpool retires)
			const u32 cap = vd1_mru_capacity(mode);
			if (m_vd1_mru.size() < cap)
			{
				m_vd1_mru.resize(cap);
				m_vd1_mru_hash.resize(cap, 0);
			}
			const u32 n = m_vd1_mru_next++ % cap;
			auto& e = m_vd1_mru[n];
			const u64 gen = m_descriptor_pool->vd1_generation();
			if (e.set != VK_NULL_HANDLE && e.generation == gen)
			{
				g_vd1_dsmru[dsmru_evicted_valid]++;
			}
			e.set = m_descriptor_set.value();
			e.generation = gen;
			e.hash = hash;
			e.written.assign(m_descriptor_slots.begin(), m_descriptor_slots.end());
			m_vd1_mru_hash[n] = hash;
		}

		// vanillad1: X527.17c, SP17=2's miss reasons. Each commit that needs a set (a slot changed since the last one) is
		// diffed against the slots of the table's previous commit: every changed slot is counted by its input's name and
		// the kind of change; a commit whose only changes are buffer offsets (same buffer, same range) is what DYNUBO
		// (SP19) takes away; and the MRU is searched again with buffer offsets ignored: a hit there is what DSMRU would
		// find with dynamic offsets. Check mode only: names compared as text, a few dozen entries.
		namespace
		{
			enum vd1_change : u32 { chg_offset, chg_buffer, chg_image, chg_sampler, chg_layout, chg_texel, chg_type, chg_kinds };
			constexpr const char* vd1_change_names[chg_kinds] = { "offset", "buffer", "image", "sampler", "layout", "texel", "type" };

			struct vd1_why_entry
			{
				std::string name;
				u32 kind;
				u64 n;
			};

			struct vd1_why_stats
			{
				u64 commits = 0, diffed = 0, offset_only = 0, mru_if_dynamic = 0, mru_now = 0;
				u64 changed_hist[5] = {};    // 1, 2, 3, 4-7, 8+ slots changed
				std::vector<vd1_why_entry> by_slot;
			};

			vd1_why_stats g_vd1_why;

			u32 vd1_change_kind(const descriptor_slot_t& a, const descriptor_slot_t& b)
			{
				if (a.index() != b.index())
				{
					return chg_type;
				}
				if (const auto pb = std::get_if<VkDescriptorBufferInfoEx>(&a))
				{
					const auto qb = std::get_if<VkDescriptorBufferInfoEx>(&b);
					return (pb->resourceId == qb->resourceId && pb->buffer == qb->buffer && pb->range == qb->range) ? chg_offset : chg_buffer;
				}
				if (const auto pi = std::get_if<VkDescriptorImageInfoEx>(&a))
				{
					const auto qi = std::get_if<VkDescriptorImageInfoEx>(&b);
					if (pi->resourceId != qi->resourceId || pi->imageView != qi->imageView)
					{
						return chg_image;
					}
					return pi->sampler != qi->sampler ? chg_sampler : chg_layout;
				}
				return std::get_if<VkDescriptorBufferViewEx>(&a) ? chg_texel : chg_type;
			}

			bool vd1_slot_equal_but_offset(const descriptor_slot_t& a, const descriptor_slot_t& b)
			{
				if (const auto pb = std::get_if<VkDescriptorBufferInfoEx>(&a))
				{
					const auto qb = std::get_if<VkDescriptorBufferInfoEx>(&b);
					return qb && pb->resourceId == qb->resourceId && pb->buffer == qb->buffer && pb->range == qb->range;
				}
				return vd1_slot_equal(a, b);
			}
		}

		std::string_view descriptor_table_t::vd1_slot_name(u32 slot) const
		{
			for (const auto& type_arr : m_inputs)
			{
				for (const auto& input : type_arr)
				{
					if (input.location == slot && input.type != input_type_push_constant)
					{
						return input.name;
					}
				}
			}
			return "?";
		}

		void descriptor_table_t::vd1_why(u64 gen)
		{
			auto& w = g_vd1_why;
			w.commits++;
			if (m_vd1_prev_slots.size() == m_descriptor_slots.size())
			{
				w.diffed++;
				u32 changed = 0;
				bool offset_only = true;
				for (u32 i = 0; i < ::size32(m_descriptor_slots); ++i)
				{
					if (vd1_slot_equal(m_vd1_prev_slots[i], m_descriptor_slots[i]))
					{
						continue;
					}
					changed++;
					const u32 kind = vd1_change_kind(m_vd1_prev_slots[i], m_descriptor_slots[i]);
					offset_only = offset_only && kind == chg_offset;
					const std::string_view name = vd1_slot_name(i);
					auto it = std::find_if(w.by_slot.begin(), w.by_slot.end(), [&](const vd1_why_entry& e) { return e.kind == kind && e.name == name; });
					if (it == w.by_slot.end())
					{
						w.by_slot.push_back({ std::string(name), kind, 0 });
						it = w.by_slot.end() - 1;
					}
					it->n++;
				}
				w.offset_only += changed && offset_only;
				w.changed_hist[changed <= 3 ? (changed ? changed - 1 : 0) : changed < 8 ? 3 : 4] += changed ? 1 : 0;
			}

			for (const auto& e : m_vd1_mru)
			{
				if (e.set == VK_NULL_HANDLE || e.generation != gen || e.written.size() != m_descriptor_slots.size())
				{
					continue;
				}
				bool exact = true, loose = true;
				for (usz i = 0; i < m_descriptor_slots.size() && loose; ++i)
				{
					exact = exact && vd1_slot_equal(e.written[i], m_descriptor_slots[i]);
					loose = vd1_slot_equal_but_offset(e.written[i], m_descriptor_slots[i]);
				}
				if (loose)
				{
					w.mru_if_dynamic++;
					w.mru_now += exact;
					break;
				}
			}

			m_vd1_prev_slots.assign(m_descriptor_slots.begin(), m_descriptor_slots.end());
		}

		std::string vd1_dsmru_why_take()
		{
			auto& w = g_vd1_why;
			if (!w.commits)
			{
				return {};
			}
			std::sort(w.by_slot.begin(), w.by_slot.end(), [](const vd1_why_entry& a, const vd1_why_entry& b) { return a.n > b.n; });
			std::string out = fmt::format("commits %llu (diffed %llu): only buffer offsets changed %llu (%.1f %%); MRU hit with offsets ignored %llu "
				"(%.1f %%, exact %llu); slots changed 1/2/3/4-7/8+: %llu/%llu/%llu/%llu/%llu; by slot:", w.commits, w.diffed, w.offset_only,
				w.diffed ? 100.0 * static_cast<double>(w.offset_only) / static_cast<double>(w.diffed) : 0.0, w.mru_if_dynamic,
				100.0 * static_cast<double>(w.mru_if_dynamic) / static_cast<double>(w.commits), w.mru_now,
				w.changed_hist[0], w.changed_hist[1], w.changed_hist[2], w.changed_hist[3], w.changed_hist[4]);
			for (usz i = 0; i < w.by_slot.size() && i < 14; ++i)
			{
				fmt::append(out, " %s/%s %llu", w.by_slot[i].name, vd1_change_names[w.by_slot[i].kind], w.by_slot[i].n);
			}
			w = {};
			return out;
		}

		VkDescriptorSet descriptor_table_t::commit()
		{
			if (!m_descriptor_set)
			{
				m_any_descriptors_dirty = true;
				std::fill(m_descriptors_dirty.begin(), m_descriptors_dirty.end(), false);
			}

			// Check if we need to actually open a new set
			if (!m_any_descriptors_dirty)
			{
				return m_descriptor_set.value();
			}

			// vanillad1: X527.17 DSMRU: an earlier set written from these very slots. The per-slot dirty flags stay set, so the
			// next real update refreshes those template entries as stock would have here.
			u64 vd1_hash = 0;
			bool vd1_cacheable = false;
			if (const u32 vd1_mode = vd1::live(vd1::lf::SP17); vd1_mode && m_descriptor_pool && !m_descriptor_template.empty())
			{
				if (const VkDescriptorSet vd1_hit = vd1_mru_lookup(vd1_mode, vd1_hash, vd1_cacheable); vd1_hit != VK_NULL_HANDLE)
				{
					m_descriptor_set = vd1_hit; // init(): the same hand-over stock does to a new set
					m_descriptor_set.on_bind();
					m_any_descriptors_dirty = false;
					return m_descriptor_set.value();
				}
			}

			m_descriptor_set = allocate_descriptor_set();

			if (!m_descriptor_template.empty()) [[ likely ]]
			{
				// Run pointer updates. Optimized for cached back-to-back updates which are quite frequent.
				update_descriptor_template();
			}
			else
			{
				// Creating the template also seeds initial values
				create_descriptor_template();
			}

			m_descriptor_set.on_bind();
			m_any_descriptors_dirty = false;

			if (vd1_cacheable) // vanillad1: X527.17 DSMRU: this set now holds exactly the slots
			{
				vd1_mru_record(vd1::live(vd1::lf::SP17), vd1_hash);
			}

			return m_descriptor_set.value();
		}

		void descriptor_table_t::create_descriptor_set_layout()
		{
			ensure(m_descriptor_set_layout == VK_NULL_HANDLE);

			rsx::simple_array<VkDescriptorSetLayoutBinding> bindings;
			bindings.reserve(16);

			m_descriptor_pool_sizes.clear();
			m_descriptor_pool_sizes.reserve(input_type_max_enum);

			std::unordered_map<u32, VkDescriptorType> descriptor_type_map;

			auto descriptor_count = [](std::string_view name) -> u32
			{
				const auto start = name.find_last_of("[");
				if (start == std::string::npos)
				{
					return 1;
				}

				const auto end = name.find_last_of("]");
				ensure(end != std::string::npos && start < end, "Invalid variable name");

				const std::string_view array_size = name.substr(start + 1, end - start - 1);
				if (const auto count = std::atoi(array_size.data());
					count > 0)
				{
					return count;
				}

				return 1;
			};

			for (const auto& type_arr : m_inputs)
			{
				if (type_arr.empty() || type_arr.front().type == input_type_push_constant)
				{
					continue;
				}

				VkDescriptorType type = to_descriptor_type(type_arr.front().type);
				if (m_vd1_dyn && type == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER) // vanillad1: X527.17c DYNUBO (SP19)
				{
					type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC;
				}
				m_descriptor_pool_sizes.push_back({ .type = type });

				for (const auto& input : type_arr)
				{
					VkDescriptorSetLayoutBinding binding
					{
						.binding = input.location,
						.descriptorType = type,
						.descriptorCount = descriptor_count(input.name),
						.stageFlags = to_shader_stage_flags(input.domain) | input.ex_stages
					};
					bindings.push_back(binding);

					descriptor_type_map[input.location] = type;
					m_descriptor_pool_sizes.back().descriptorCount += binding.descriptorCount;
				}
			}

			m_descriptor_types.resize(::size32(m_descriptors_dirty));

			for (u32 i = 0; i < ::size32(m_descriptors_dirty); ++i)
			{
				if (descriptor_type_map.find(i) == descriptor_type_map.end())
				{
					fmt::throw_exception("Invalid input structure. Some input bindings were not declared!");
				}
				m_descriptor_types[i] = descriptor_type_map[i];
			}

			// vanillad1: X527.17c DYNUBO: each dynamic binding's place among the offsets vkCmdBindDescriptorSets takes
			// (ordered by binding number within the set: Vulkan's rule)
			m_vd1_dyn_index.assign(m_descriptor_types.size(), -1);
			m_vd1_dyn_offsets.clear();
			for (u32 i = 0; m_vd1_dyn && i < ::size32(m_descriptor_types); ++i)
			{
				if (m_descriptor_types[i] == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC)
				{
					m_vd1_dyn_index[i] = static_cast<s32>(m_vd1_dyn_offsets.size());
					m_vd1_dyn_offsets.push_back(0);
				}
			}

			if (m_vd1_dyn)      // a layout with a dynamic binding may have no update-after-bind ones: the writes go at once
			{
				m_descriptor_set.vd1_no_update_after_bind();
			}
			m_descriptor_set_layout = vk::descriptors::create_layout(bindings, m_vd1_dyn);
		}

		void descriptor_table_t::create_descriptor_pool()
		{
			m_descriptor_pool = std::make_unique<descriptor_pool>();
			m_descriptor_pool->create(*vk::g_render_device, m_descriptor_pool_sizes, 16u, 4096u);
		}

		void descriptor_table_t::validate() const
		{
			// Check for overlapping locations
			std::set<u32> taken_locations;

			for (auto& type_arr : m_inputs)
			{
				if (type_arr.empty() ||
					type_arr.front().type == input_type_push_constant)
				{
					continue;
				}

				for (const auto& input : type_arr)
				{
					ensure(taken_locations.find(input.location) == taken_locations.end(), "Overlapping input locations found.");
					taken_locations.insert(input.location);
				}
			}
		}
	}
}
