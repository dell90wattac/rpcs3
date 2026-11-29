#pragma once

#include "../VulkanAPI.h"
#include "device.h"
#include "sync.h"

#include <span>

namespace vk
{
	class command_pool
	{
		vk::render_device* owner = nullptr;
		VkCommandPool pool       = nullptr;
		u32 queue_family         = 0;

	public:
		command_pool()  = default;
		~command_pool() = default;

		void create(vk::render_device& dev, u32 queue_family);
		void destroy();

		vk::render_device& get_owner() const;
		u32 get_queue_family() const;

		operator VkCommandPool() const;
	};

	struct queue_submit_t
	{
		VkQueue queue = VK_NULL_HANDLE;
		fence* pfence = nullptr;
		VkCommandBuffer commands = VK_NULL_HANDLE;
		std::array<VkSemaphore, 4> wait_semaphores {};
		std::array<VkSemaphore, 4> signal_semaphores {};
		std::array<VkPipelineStageFlags, 4> wait_stages {};
		u32 wait_semaphores_count = 0;
		u32 signal_semaphores_count = 0;
		u64 vd1_replay_token = 0; // vanillad1: X527 CSREC: the stream position this buffer's packets end at (0 = none); replayed before the submit

		queue_submit_t() = default;
		queue_submit_t(VkQueue queue_, vk::fence* fence_)
			: queue(queue_), pfence(fence_) {}

		queue_submit_t(const queue_submit_t& other)
		{
			std::memcpy(static_cast<void*>(this), &other, sizeof(queue_submit_t));
		}

		inline queue_submit_t& wait_on(VkSemaphore semaphore, VkPipelineStageFlags stage)
		{
			::at32(wait_semaphores, wait_semaphores_count) = semaphore;
			wait_stages[wait_semaphores_count++] = stage;
			return *this;
		}

		inline queue_submit_t& queue_signal(VkSemaphore semaphore)
		{
			::at32(signal_semaphores, signal_semaphores_count++) = semaphore;
			return *this;
		}
	};

	class command_buffer
	{
	protected:
		bool is_open = false;
		bool is_pending = false;
		fence* m_submit_fence = nullptr;

		command_pool* pool = nullptr;
		VkCommandBuffer commands = nullptr;

		// State cache
		mutable std::array<VkDescriptorSet, 2> m_bound_descriptor_sets {{ VK_NULL_HANDLE }};
		mutable std::array<u32, 16> m_vd1_bound_offsets{};  // vanillad1: X527.17c DYNUBO: the last bind's dynamic offsets
		mutable u32 m_vd1_bound_offsets_n = 0;
		mutable std::array<VkPipeline, 2> m_bound_pipelines{{ VK_NULL_HANDLE }};

		void clear_state_cache();

	public:
		enum access_type_hint
		{
			flush_only, // Only to be submitted/opened/closed via command flush
			all         // Auxiliary, can be submitted/opened/closed at any time
		}
		access_hint = flush_only;

		// vanillad1: dynamic state cache (X302): the last stencil and blend values recorded (VKDraw.cpp update_draw_state)
		struct vd1_dynamic_state_t
		{
			bool stencil_valid = false;
			bool blend_valid = false;
			u32 stencil[6]{}; // front write, compare, reference; back write, compare, reference
			f32 blend[4]{};
		}
		vd1_dyn;

		// vanillad1: X527 C1 stage 3 (CSREC): the primary chain's buffers go through the packet stream (vd1_cmdstream.h)
		bool vd1_deferrable = false; // set by command_buffer_chain::vd1_mark_deferrable (VKGSRender's primary chain only)
		u8 vd1_rec_mode = 0;         // CSREC mode latched at begin(); 0 = recorded directly
		u64 vd1_seal_token = 0;      // end() of a deferred recording -> carried by the next submit

		enum command_buffer_data_flag : u32
		{
			cb_has_occlusion_task = 0x01,
			cb_has_blit_transfer  = 0x02,
			cb_has_dma_transfer   = 0x04,
			cb_has_open_query     = 0x08,
			cb_load_occluson_task = 0x10,
			cb_has_conditional_render = 0x20,
			cb_reload_dynamic_state   = 0x40
		};
		u32 flags = 0;

	public:
		command_buffer() = default;
		~command_buffer() = default;

		void create(command_pool& cmd_pool);
		void destroy();
		void reset();

		void begin();
		void end();
		void submit(queue_submit_t& submit_info, VkBool32 flush = VK_FALSE);

		// Abstractions with caching
		void bind_pipeline(VkPipeline pipeline, VkPipelineBindPoint bind_point) const;
		void bind_descriptor_sets(const std::span<VkDescriptorSet>& sets, VkPipelineBindPoint bind_point, VkPipelineLayout pipe_layout) const;
		void bind_descriptor_sets(const std::span<VkDescriptorSet>& sets, const std::span<u32>& dynamic_offsets, VkPipelineBindPoint bind_point, VkPipelineLayout pipe_layout) const;

		// Properties
		command_pool& get_command_pool() const { return *pool; }
		u32 get_queue_family() const { return pool->get_queue_family(); }
		bool is_recording() const { return is_open; }

		void clear_flags() { flags = 0; }
		void set_flag(command_buffer_data_flag flag) { flags |= flag; }

		operator VkCommandBuffer() const
		{
			return commands;
		}
	};
}
