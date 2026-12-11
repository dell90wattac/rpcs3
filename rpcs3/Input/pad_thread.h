#pragma once

#include "util/types.hpp"
#include "util/atomic.hpp"
#include "Emu/Io/pad_types.h"
#include "Emu/Io/pad_config.h"
#include "Emu/Io/pad_config_types.h"
#include "Input/mouse_gyro_handler.h"
#include "Utilities/mutex.h"

#include <map>
#include <set>
#include <mutex>
#include <string_view>
#include <string>

class PadHandlerBase;

class pad_thread
{
public:
	pad_thread(void* curthread, void* curwindow, std::string_view title_id); // void * instead of QThread * and QWindow * because of include in emucore
	pad_thread(const pad_thread&) = delete;
	pad_thread& operator=(const pad_thread&) = delete;
	~pad_thread();

	void operator()();

	PadInfo& GetInfo() { return m_info; }
	std::array<std::shared_ptr<Pad>, CELL_PAD_MAX_PORT_NUM>& GetPads() { return m_pads; }
	void SetRumble(u32 pad, u8 large_motor, u8 small_motor);
	void SetIntercepted(bool intercepted);

	s32 AddLddPad();
	void UnregisterLddPad(u32 handle);

	void open_home_menu();

	std::map<pad_handler, std::shared_ptr<PadHandlerBase>>& get_handlers() { return m_handlers; }

	static std::shared_ptr<PadHandlerBase> GetHandler(pad_handler type);
	static void InitPadConfig(cfg_pad& cfg, pad_handler type, std::shared_ptr<PadHandlerBase>& handler);

	static auto constexpr thread_name = "Pad Thread"sv;

	mouse_gyro_handler& get_mouse_gyro() { return m_mouse_gyro; }

protected:
	void Init();
	void InitLddPad(u32 handle, const u32* port_status);

	// List of all handlers
	std::map<pad_handler, std::shared_ptr<PadHandlerBase>> m_handlers;

	// Used for pad_handler::keyboard
	void* m_curthread = nullptr;
	void* m_curwindow = nullptr;

	PadInfo m_info{ 0, 0, false };
	std::array<std::shared_ptr<Pad>, CELL_PAD_MAX_PORT_NUM> m_pads{};
	std::array<bool, CELL_PAD_MAX_PORT_NUM> m_pads_connected{};

	u32 num_ldd_pad = 0;

private:
	void apply_copilots();
	void update_pad_states();

	u32 m_mask_start_press_to_resume = 0;
	u64 m_track_start_press_begin_timestamp = 0;
	bool m_resume_emulation_flag = false;
	bool m_ps_button_pressed = false;
	atomic_t<bool> m_home_menu_open = false;

	mouse_gyro_handler m_mouse_gyro;
};

namespace pad
{
	extern atomic_t<pad_thread*> g_pad_thread;
	extern shared_mutex g_pad_mutex;
	extern std::string g_title_id;
	extern atomic_t<bool> g_enabled;
	extern atomic_t<bool> g_reset;
	extern atomic_t<bool> g_started;
	extern atomic_t<bool> g_home_menu_requested;

	static inline class pad_thread* get_pad_thread(bool relaxed = false)
	{
		if (relaxed)
		{
			return g_pad_thread.observe();
		}

		return ensure(g_pad_thread.load());
	}

	static inline void set_enabled(bool enabled)
	{
		g_enabled = enabled;
	}

	static inline void reset(std::string_view title_id)
	{
		g_title_id = title_id;
		g_reset = true;
	}

	static inline void SetIntercepted(bool intercepted)
	{
		std::lock_guard lock(g_pad_mutex);
		const auto handler = get_pad_thread();
		handler->SetIntercepted(intercepted);
	}
}

// vanillad1: mouse layer (F551): VANILLAD1_MOUSE=<settings json> (the launcher's captures/mouseaim.json).
// The game window (gs_frame) fills this from the mouse; the pad thread hands it to the game through a guest block that
// the game patch patches/mouse_layer.yml reads in the game's own frame (the look in a world, the menu cursor), and
// sets `mode` from what the game says ran last: 1 a world's look, 2 a menu cursor, 0 neither.
struct vd1_mouse_state
{
	atomic_t<s32> raw_dx{0};         // counts since the pad thread last took them (exchange 0)
	atomic_t<s32> raw_dy{0};
	atomic_t<u32> pointer_x{0};      // f32 bits: the pointer on the game's 1280 x 720 picture
	atomic_t<u32> pointer_y{0};
	atomic_t<u32> pointer_seq{0};    // +1 each pointer move
	atomic_t<u32> buttons{0};        // bit 0 left, 1 right, 2 middle, 3 back, 4 forward (only while held)
	atomic_t<s32> wheel{0};          // notches since the pad thread last took them
	atomic_t<u32> mode{0};           // pad thread -> window: 0 neither, 1 world, 2 menu
	atomic_t<bool> held{false};      // window -> pad thread: the pointer is the game's (focused, Alt up, over the picture)
	atomic_t<bool> on{true};         // pad thread -> window: the settings' "enabled" (false: the player plays with a controller)
	atomic_t<u32> menu_seq{0};       // pad thread -> window: +1 each time a menu starts (the window puts its pointer on the cursor)
	atomic_t<u32> cursor_x{0};       // pad thread -> window, f32 bits: the game's cursor and its bounds (1280 x 720)
	atomic_t<u32> cursor_y{0};
	atomic_t<u32> bound_x{0};
	atomic_t<u32> bound_y{0};
	atomic_t<u32> bound_w{0};
	atomic_t<u32> bound_h{0};
	// F551 part K, the key layer: the keys held now by their RPCS3 names (keyboard_pad_handler::GetKeyNames: "E",
	// "Shift Left", "Mouse Middle"), the wheel's notches since the pad thread took them; the window fills them
	std::mutex keys_mutex;
	std::set<std::string> keys;
	std::set<std::string> claimed;   // the keys the key layer's actions fitting the mode use: the pad profile ignores them
	atomic_t<s32> wheel_up{0};
	atomic_t<s32> wheel_down{0};
	// F551 part G1: the device in use (the last that did something): 0 none yet, 1 the keyboard and mouse, 2 a
	// PlayStation pad, 3 another pad; the pad thread writes it to the block (+0x8c) for the button icons
	atomic_t<u32> device{0};
};

vd1_mouse_state& vd1_mouse();
bool vd1_mouse_enabled();
bool vd1_key_claimed(const std::string& name); // F551: a key the key layer's actions use
