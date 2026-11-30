#include "commands.h"
#include "device.h"
#include "shared.h"
#include "sync.h"
#include "util/logs.hpp"

namespace vk
{
	// This queue flushing method to be implemented by the backend as behavior depends on config
	void queue_submit(const queue_submit_t& submit_info, VkBool32 flush);

	void command_pool::create(vk::render_device& dev, u32 queue_family_id)
	{
		owner = &dev;
		queue_family = queue_family_id;

		VkCommandPoolCreateInfo infos = {};
		infos.flags            = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT | VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
		infos.sType            = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
		infos.queueFamilyIndex = queue_family;

		CHECK_RESULT(vkCreateCommandPool(dev, &infos, nullptr, &pool));
	}

	void command_pool::destroy()
	{
		if (!pool)
			return;

		vkDestroyCommandPool((*owner), pool, nullptr);
		pool = nullptr;
	}

	vk::render_device& command_pool::get_owner() const
	{
		return (*owner);
	}

	u32 command_pool::get_queue_family() const
	{
		return queue_family;
	}

	command_pool::operator VkCommandPool() const
	{
		return pool;
	}

	void command_buffer::create(command_pool& cmd_pool)
	{
		VkCommandBufferAllocateInfo infos = {};
		infos.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
		infos.commandBufferCount = 1;
		infos.commandPool = +cmd_pool;
		infos.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
		CHECK_RESULT(vkAllocateCommandBuffers(cmd_pool.get_owner(), &infos, &commands));

		m_submit_fence = new fence(cmd_pool.get_owner());
		pool = &cmd_pool;
	}

	void command_buffer::destroy()
	{
		vkFreeCommandBuffers(pool->get_owner(), (*pool), 1, &commands);

		if (m_submit_fence)
		{
			//vkDestroyFence(pool->get_owner(), m_submit_fence, nullptr);
			delete m_submit_fence;
			m_submit_fence = nullptr;
		}
	}

	void command_buffer::reset()
	{
		// vanillad1: X527 CSREC: a primary-chain buffer is reset through the stream while the RSX thread encodes; a direct
		// reset first replays the stream (the primary pool is touched by one thread at a time)
		if (vd1_deferrable) [[unlikely]]
		{
			if (vk::vd1_cs_rec_active())
			{
				vk::vd1_cs_rec_reset(commands, 0);
				return;
			}

			vk::vd1_cs_rec_quiesce();
		}

		// Do the driver reset
		CHECK_RESULT(vkResetCommandBuffer(commands, 0));
	}

	void command_buffer::clear_state_cache()
	{
		m_bound_pipelines[0] = VK_NULL_HANDLE;
		m_bound_pipelines[1] = VK_NULL_HANDLE;
		m_bound_descriptor_sets[0] = VK_NULL_HANDLE;
		vd1_dyn.stencil_valid = false; // vanillad1: dynamic state cache (X302)
		vd1_dyn.blend_valid = false;
	}

	void command_buffer::begin()
	{
		if (m_submit_fence && is_pending)
		{
			wait_for_fence(m_submit_fence);
			is_pending = false;

			//CHECK_RESULT(vkResetFences(pool->get_owner(), 1, &m_submit_fence));
			m_submit_fence->reset();
			reset();
		}

		if (is_open)
			return;

		VkCommandBufferInheritanceInfo inheritance_info = {};
		inheritance_info.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_INFO;

		VkCommandBufferBeginInfo begin_infos = {};
		begin_infos.pInheritanceInfo = &inheritance_info;
		begin_infos.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
		begin_infos.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;

		// vanillad1: X527 CSREC: the mode is latched here for the whole recording (a live flip applies from the next buffer)
		vd1_rec_mode = vd1_deferrable ? static_cast<u8>(vk::vd1_cs_rec_begin_mode()) : u8{0};
		if (vd1_rec_mode)
		{
			vk::vd1_cs_rec_begin(commands, begin_infos.flags, vd1_rec_mode);
		}
		else
		{
			if (vd1_deferrable)
			{
				vk::vd1_cs_rec_quiesce(); // recorded directly: nothing of the stream may still be pending on this pool
			}

			CHECK_RESULT(vkBeginCommandBuffer(commands, &begin_infos));
		}

		is_open = true;

		clear_state_cache();
	}

	void command_buffer::end()
	{
		if (!is_open)
		{
			rsx_log.error("commandbuffer->end was called but commandbuffer is not in a recording state");
			return;
		}

		if (vd1_rec_mode) // vanillad1: X527 CSREC: END packet; CSREC=1 replays it all here, 2/3 at the submit
		{
			vd1_seal_token = vk::vd1_cs_seal(commands);
			vd1_rec_mode = 0;
		}
		else
		{
			CHECK_RESULT(vkEndCommandBuffer(commands));
		}

		is_open = false;
	}

	void command_buffer::submit(queue_submit_t& submit_info, VkBool32 flush)
	{
		if (is_open)
		{
			rsx_log.error("commandbuffer->submit was called whilst the command buffer is in a recording state");
			return;
		}

		// Check for hanging queries to avoid driver hang
		ensure((flags & cb_has_open_query) == 0); // "close and submit of commandbuffer with a hanging query!"

		if (!submit_info.pfence)
		{
			submit_info.pfence = m_submit_fence;
			is_pending = bool(submit_info.pfence);
		}

		submit_info.commands = this->commands;
		submit_info.vd1_replay_token = std::exchange(vd1_seal_token, 0); // vanillad1: X527 CSREC
		queue_submit(submit_info, flush);
		clear_flags();
	}

	void command_buffer::bind_pipeline(VkPipeline pipeline, VkPipelineBindPoint bind_point) const
	{
		ensure(is_open && bind_point <= VK_PIPELINE_BIND_POINT_COMPUTE);
		auto& cached = m_bound_pipelines[static_cast<int>(bind_point)];
		if (cached == pipeline)
		{
			return;
		}

		cached = pipeline;
		vkCmdBindPipeline(commands, bind_point, pipeline);
	}

	void command_buffer::bind_descriptor_sets(
		const std::span<VkDescriptorSet>& sets,
		const std::span<u32>& dynamic_offsets,
		VkPipelineBindPoint bind_point,
		VkPipelineLayout pipe_layout) const
	{
		const u32 num_sets = ::size32(sets);
		ensure(num_sets <= 2);

		const bool same_sets = !memcmp(sets.data(), m_bound_descriptor_sets.data(), sets.size_bytes());
		if (same_sets && dynamic_offsets.empty())
		{
			return;
		}

		// vanillad1: X527.17c DYNUBO: the same sets with the same dynamic offsets as the last bind are bound already
		const u32 n = ::size32(dynamic_offsets);
		if (same_sets && n <= m_vd1_bound_offsets.size() && n == m_vd1_bound_offsets_n &&
			!memcmp(dynamic_offsets.data(), m_vd1_bound_offsets.data(), dynamic_offsets.size_bytes()))
		{
			return;
		}

		std::memcpy(m_bound_descriptor_sets.data(), sets.data(), sets.size_bytes());
		if (n <= m_vd1_bound_offsets.size())
		{
			std::memcpy(m_vd1_bound_offsets.data(), dynamic_offsets.data(), dynamic_offsets.size_bytes());
			m_vd1_bound_offsets_n = n;
		}
		else
		{
			m_vd1_bound_offsets_n = umax;
		}
		vkCmdBindDescriptorSets(commands, bind_point, pipe_layout, 0, num_sets, sets.data(), n, dynamic_offsets.data());
	}

	void command_buffer::bind_descriptor_sets(
		const std::span<VkDescriptorSet>& sets,
		VkPipelineBindPoint bind_point,
		VkPipelineLayout pipe_layout) const
	{
		const u32 num_sets = ::size32(sets);
		ensure(is_open && num_sets <= 2);

		if (!memcmp(sets.data(), m_bound_descriptor_sets.data(), sets.size_bytes()))
		{
			return;
		}

		std::memcpy(m_bound_descriptor_sets.data(), sets.data(), sets.size_bytes());
		m_vd1_bound_offsets_n = 0; // vanillad1: X527.17c DYNUBO: bound with no dynamic offsets
		vkCmdBindDescriptorSets(commands, bind_point, pipe_layout, 0, num_sets, sets.data(), 0, nullptr);
	}
}
