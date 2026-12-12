#include "stdafx.h"
#include "pad_thread.h"
#include "product_info.h"
#include "ds3_pad_handler.h"
#include "ds4_pad_handler.h"
#include "dualsense_pad_handler.h"
#include "skateboard_pad_handler.h"
#include "ps_move_handler.h"
#ifdef _WIN32
#include "xinput_pad_handler.h"
#include "mm_joystick_handler.h"
#elif HAVE_LIBEVDEV
#include "evdev_joystick_handler.h"
#endif
#ifdef HAVE_SDL3
#include "sdl_pad_handler.h"
#endif
#ifndef ANDROID
#include "keyboard_pad_handler.h"
#endif
#include "Emu/Io/Null/NullPadHandler.h"
#include "Emu/Io/interception.h"
#include "Emu/Io/PadHandler.h"
#include "Emu/Io/pad_config.h"
#include "Emu/System.h"
#include "Emu/system_config.h"
#include "Emu/RSX/RSXThread.h" // vanillad1: virtual pad (P17)
#include "util/yaml.hpp" // vanillad1: the key layer (F551)
#include "Emu/system_utils.hpp" // vanillad1: pad reload flag (X234)
#include "Emu/RSX/Overlays/HomeMenu/overlay_home_menu.h"
#include "Emu/RSX/Overlays/overlay_message.h"
#include "Emu/Cell/lv2/sys_usbd.h"
#include "Emu/Cell/Modules/cellGem.h"
#include "Emu/Cell/timers.hpp"
#include "Utilities/Thread.h"
#include "util/atomic.hpp"

LOG_CHANNEL(sys_log, "SYS");

extern void pad_state_notify_state_change(usz index, u32 state);
extern bool is_input_allowed();
extern std::string g_input_config_override;

namespace pad
{
	atomic_t<pad_thread*> g_pad_thread = nullptr;
	shared_mutex g_pad_mutex;
	std::string g_title_id;
	atomic_t<bool> g_started{false};
	atomic_t<bool> g_reset{false};
	atomic_t<bool> g_enabled{true};
	atomic_t<bool> g_home_menu_requested{false};
}

namespace rsx
{
	void set_native_ui_flip();
}

struct pad_setting
{
	u32 port_status = 0;
	u32 device_capability = 0;
	u32 device_type = 0;
	u32 class_type = 0;
	u16 vendor_id = 0;
	u16 product_id = 0;
	bool is_ldd_pad = false;
};

pad_thread::pad_thread(void* curthread, void* curwindow, std::string_view title_id) : m_curthread(curthread), m_curwindow(curwindow)
{
	pad::g_title_id = title_id;
	pad::g_pad_thread = this;
	pad::g_started = false;
}

pad_thread::~pad_thread()
{
	pad::g_pad_thread = nullptr;
}

void pad_thread::Init()
{
	std::lock_guard lock(pad::g_pad_mutex);

	// Reset mouse-based gyro state
	m_mouse_gyro.set_enabled(g_cfg.io.mouse_based_gyro_enabled.get());

	// Cache old settings if possible
	std::array<pad_setting, CELL_PAD_MAX_PORT_NUM> pad_settings;
	for (u32 i = 0; i < CELL_PAD_MAX_PORT_NUM; i++) // max 7 pads
	{
		if (m_pads[i])
		{
			pad_settings[i] =
			{
				m_pads[i]->m_port_status,
				m_pads[i]->m_device_capability,
				m_pads[i]->m_device_type,
				m_pads[i]->m_class_type,
				m_pads[i]->m_vendor_id,
				m_pads[i]->m_product_id,
				m_pads[i]->ldd
			};
		}
		else
		{
			pad_settings[i] =
			{
				CELL_PAD_STATUS_DISCONNECTED,
				CELL_PAD_CAPABILITY_PS3_CONFORMITY | CELL_PAD_CAPABILITY_PRESS_MODE | CELL_PAD_CAPABILITY_ACTUATOR,
				CELL_PAD_DEV_TYPE_STANDARD,
				CELL_PAD_PCLASS_TYPE_STANDARD,
				0,
				0,
				false
			};
		}
	}

	num_ldd_pad = 0;

	m_info.now_connect = 0;

	m_handlers.clear();

	g_cfg_input_configs.load();

	std::string active_config = g_cfg_input_configs.active_configs.get_value(pad::g_title_id);

	if (active_config.empty())
	{
		active_config = g_cfg_input_configs.active_configs.get_value(g_cfg_input_configs.global_key);
	}

	input_log.notice("Using input configuration: '%s' (override='%s')", active_config, g_input_config_override);

	// Load in order to get the pad handlers
	if (!g_cfg_input.load(pad::g_title_id, active_config))
	{
		input_log.notice("Loaded empty pad config");
	}

	// Adjust to the different pad handlers
	for (usz i = 0; i < g_cfg_input.player.size(); i++)
	{
		std::shared_ptr<PadHandlerBase> handler;
		pad_thread::InitPadConfig(g_cfg_input.player[i]->config, g_cfg_input.player[i]->handler, handler);
	}

	// Reload with proper defaults
	if (!g_cfg_input.load(pad::g_title_id, active_config))
	{
		input_log.notice("Reloaded empty pad config");
	}

	input_log.trace("Using pad config:\n%s", g_cfg_input);

#ifndef ANDROID
	std::shared_ptr<keyboard_pad_handler> keyptr;
#endif

	// Always have a Null Pad Handler
	std::shared_ptr<NullPadHandler> nullpad = std::make_shared<NullPadHandler>();
	m_handlers.emplace(pad_handler::null, nullpad);

	for (u32 i = 0; i < CELL_PAD_MAX_PORT_NUM; i++) // max 7 pads
	{
		cfg_player* cfg = g_cfg_input.player[i];
		std::shared_ptr<PadHandlerBase> cur_pad_handler;

		const pad_handler handler_type = pad_settings[i].is_ldd_pad ? pad_handler::null : cfg->handler.get();

		if (m_handlers.contains(handler_type))
		{
			cur_pad_handler = m_handlers[handler_type];
		}
		else
		{
			if (handler_type == pad_handler::keyboard)
			{
#ifndef ANDROID
				keyptr = std::make_shared<keyboard_pad_handler>();
				keyptr->moveToThread(static_cast<QThread*>(m_curthread));
				keyptr->SetTargetWindow(static_cast<QWindow*>(m_curwindow));
				cur_pad_handler = keyptr;
#else
				cur_pad_handler = nullpad;
#endif
			}
			else
			{
				cur_pad_handler = GetHandler(handler_type);
			}
			m_handlers.emplace(handler_type, cur_pad_handler);
		}
		cur_pad_handler->Init();

		std::shared_ptr<Pad> pad = std::make_shared<Pad>(handler_type, i, CELL_PAD_STATUS_DISCONNECTED, pad_settings[i].device_capability, pad_settings[i].device_type);
		m_pads[i] = pad;

		if (pad_settings[i].is_ldd_pad)
		{
			InitLddPad(i, &pad_settings[i].port_status);
		}
		else
		{
			if (!cur_pad_handler->bindPadToDevice(pad))
			{
				// Failed to bind the device to cur_pad_handler so binds to NullPadHandler
				input_log.error("Failed to bind device '%s' to handler %s. Falling back to NullPadHandler.", cfg->device.to_string(), handler_type);
				nullpad->bindPadToDevice(pad);
			}

			input_log.notice("Pad %d: device='%s', handler=%s, VID=0x%x, PID=0x%x, class_type=0x%x, class_profile=0x%x",
				i, cfg->device.to_string(), pad->m_pad_handler, pad->m_vendor_id, pad->m_product_id, pad->m_class_type, pad->m_class_profile);

			if (pad->m_pad_handler != pad_handler::null)
			{
				input_log.notice("Pad %d: config=\n%s", i, cfg->to_string());
			}

			// If the user changes the emulated controller, then simulate unplugging and plugging in a new controller
			if (m_pads_connected[i] && (pad_settings[i].class_type != pad->m_class_type || pad_settings[i].vendor_id != pad->m_vendor_id || pad_settings[i].product_id != pad->m_product_id))
			{
				pad->m_disconnection_timer = get_system_time() + 30'000ull;
			}
		}

		pad->is_fake_pad = ((g_cfg.io.move == move_handler::real || g_cfg.io.move == move_handler::fake) && i >= (static_cast<u32>(CELL_PAD_MAX_PORT_NUM) - static_cast<u32>(CELL_GEM_MAX_NUM)))
			|| (pad->m_class_type >= CELL_PAD_FAKE_TYPE_FIRST && pad->m_class_type < CELL_PAD_FAKE_TYPE_LAST);
		connect_usb_controller(i, input::get_product_by_vid_pid(pad->m_vendor_id, pad->m_product_id));
	}

	// Set copilots
	for (usz i = 0; i < m_pads.size(); i++)
	{
		auto& pad = m_pads[i];
		if (!pad)
			continue;

		pad->copilots.clear();

		if (pad->is_copilot())
			continue;

		for (usz j = 0; j < m_pads.size(); j++)
		{
			auto& other = m_pads[j];
			if (i == j || !other || other->copilot_player() != i)
				continue;

			pad->copilots.push_back(other);
		}
	}

	// Initialize active mouse and keyboard. Activate pad handler if one exists.
	input::set_mouse_and_keyboard(m_handlers.contains(pad_handler::keyboard) ? input::active_mouse_and_keyboard::pad : input::active_mouse_and_keyboard::emulated);
}

void pad_thread::SetRumble(u32 pad, u8 large_motor, u8 small_motor)
{
	if (pad >= m_pads.size() || !m_pads[pad])
		return;

	const u64 now_us = get_system_time();

	m_pads[pad]->m_last_rumble_time_us = now_us;
	m_pads[pad]->m_vibrate_motors[0].value = large_motor;
	m_pads[pad]->m_vibrate_motors[1].value = small_motor;

	// Rumble copilots as well
	for (const auto& copilot : m_pads[pad]->copilots)
	{
		if (copilot && copilot->is_connected())
		{
			copilot->m_last_rumble_time_us = now_us;
			copilot->m_vibrate_motors[0].value = large_motor;
			copilot->m_vibrate_motors[1].value = small_motor;
		}
	}
}

void pad_thread::SetIntercepted(bool intercepted)
{
	if (intercepted)
	{
		m_info.system_info |= CELL_PAD_INFO_INTERCEPTED;
		m_info.ignore_input = true;
	}
	else
	{
		m_info.system_info &= ~CELL_PAD_INFO_INTERCEPTED;
	}
}

// vanillad1: virtual pad (P17): VANILLAD1_VPAD=<name>: Player 1's virtual pad, a shared-memory block written by tools/vpad.py
// (docs in tools/rpcs3/src_patches/pad_vpad.py)
struct vd1_vpad_block
{
	u32 magic, version;
	u64 flip, polls;
	u32 buttons;
	u8 lx, ly, rx, ry;
	u32 sticks, seq;
	u64 until_flip;
	u32 ack_seq, reserved;
	u64 ack_flip;
};
static_assert(sizeof(vd1_vpad_block) == 64);
constexpr u32 vd1_vpad_magic = 0x31445056;

static vd1_vpad_block* vd1_vpad()
{
	static vd1_vpad_block* s_block = []() -> vd1_vpad_block*
	{
		const char* env = std::getenv("VANILLAD1_VPAD");
		if (!env || !*env) return nullptr;
#ifdef _WIN32
		const std::string name = std::string("Local\\vanillad1_vpad_") + env;
		const HANDLE h = CreateFileMappingA(INVALID_HANDLE_VALUE, nullptr, PAGE_READWRITE, 0, sizeof(vd1_vpad_block), name.c_str());
		if (!h)
		{
			input_log.error("vanillad1: VANILLAD1_VPAD: CreateFileMapping(%s) failed (%u)", name, static_cast<u32>(GetLastError()));
			return nullptr;
		}
		auto* b = static_cast<vd1_vpad_block*>(MapViewOfFile(h, FILE_MAP_ALL_ACCESS, 0, 0, sizeof(vd1_vpad_block)));
		if (!b)
		{
			input_log.error("vanillad1: VANILLAD1_VPAD: MapViewOfFile(%s) failed (%u)", name, static_cast<u32>(GetLastError()));
			return nullptr;
		}
		if (b->magic != vd1_vpad_magic)
		{
			std::memset(b, 0, sizeof(vd1_vpad_block));
			b->lx = b->ly = b->rx = b->ry = 128;
			b->version = 1;
			b->magic = vd1_vpad_magic;
		}
		input_log.success("vanillad1: virtual pad on Player 1: shared memory %s (VANILLAD1_VPAD)", name);
		return b;
#else
		input_log.error("vanillad1: VANILLAD1_VPAD=%s: the virtual pad is Windows only", env);
		return nullptr;
#endif
	}();
	return s_block;
}

static bool vd1_vpad_apply(Pad& pad)
{
	vd1_vpad_block* b = vd1_vpad();
	if (!b) return false;
	volatile vd1_vpad_block* vb = b;

	const auto rsxthr = rsx::get_current_renderer();
	const u64 flip = rsxthr ? rsxthr->int_flip_index : 0;
	vb->flip = flip;
	vb->polls = vb->polls + 1;

	const u32 seq = vb->seq;
	const u64 until = vb->until_flip;
	if (!seq || flip >= until) return false;

	const u32 buttons = vb->buttons;
	const u32 sticks = vb->sticks;
	const u8 lx = vb->lx, ly = vb->ly, rx = vb->rx, ry = vb->ry;
	if (vb->ack_seq != seq)
	{
		vb->ack_flip = flip;
		vb->ack_seq = seq;
	}

	for (ButtonExternal& button : pad.m_buttons_external)
	{
		const u32 mask = button.m_offset == CELL_PAD_BTN_OFFSET_DIGITAL2 ? (buttons & 0xff)
			: button.m_offset == CELL_PAD_BTN_OFFSET_DIGITAL1 ? ((buttons >> 8) & 0x1ff) : 0u;
		if (mask & button.m_outKeyCode)
		{
			button.m_pressed = true;
			button.m_value = 255;
		}
	}

	for (AnalogStickExternal& stick : pad.m_sticks_external)
	{
		if ((sticks & 1) && stick.m_offset == CELL_PAD_BTN_OFFSET_ANALOG_LEFT_X) stick.m_value = lx;
		if ((sticks & 1) && stick.m_offset == CELL_PAD_BTN_OFFSET_ANALOG_LEFT_Y) stick.m_value = ly;
		if ((sticks & 2) && stick.m_offset == CELL_PAD_BTN_OFFSET_ANALOG_RIGHT_X) stick.m_value = rx;
		if ((sticks & 2) && stick.m_offset == CELL_PAD_BTN_OFFSET_ANALOG_RIGHT_Y) stick.m_value = ry;
	}
	return buttons || sticks;
}

// vanillad1: mouse layer (F551): VANILLAD1_MOUSE=<settings json>. The game patch patches/opt/mouse_layer.yml (source
// patches/src/mouse_layer.s) reads the guest block 0x01acb600..0x01acb6a0 in the game's own frame (big-endian; F = this
// fork writes it, G = the game's caves):
//   +0x00 u32 magic 'NFM1' (F: the caves act only with it)   +0x04 u32 flags (F): bit 0 the pointer owns the menu cursor
//   +0x08 / +0x0c f32 the pointer (F; 1280 x 720)   +0x10 u32 its seq (F)   +0x14 buttons, +0x18 wheel (F, info)
//   +0x1c f32 the extra aim-down-sights factor (F; 1.0 = the game's own zoom scale only)
//   +0x24 u32 steps of the cursor the game reads (G)   +0x38 / +0x3c f32 that cursor (G)   +0x40..+0x4c its min, size (G)
//   +0x50 u32 look ticks (G: user 0's look update ran)   +0x54 u32 looks the mouse turned (G)
//   +0x68 / +0x6c s32 the mouse counts ever (F)   +0x80 f32 k yaw (F; -radians a count), +0x84 k pitch (F; inverted: -)
// The mode follows the ticks: the read cursor stepped in the last 150 ms = a menu (it wins: a menu over a world), else a
// look update = a world, else neither (loads, cutscenes, orbit's flight). In a world the left / right buttons are fire / aim by the player's layout,
// elsewhere Cross / Circle; the counts are kept only in a world with the pointer held. A menu's start leaves the cursor
// where the game put it (the window moves its pointer there); the pointer owns the cursor from its first move until the
// left stick (keys or a pad) moves it. Log: "vanillad1: mouse layer on (F551) ..." once.
constexpr u32 vd1_mouse_block = 0x01ACB600;
constexpr u32 vd1_mouse_magic = 0x4E464D31; // 'NFM1'

static vd1_mouse_state s_vd1_mouse;

vd1_mouse_state& vd1_mouse()
{
	return s_vd1_mouse;
}

static const std::string& vd1_mouse_path()
{
	static const std::string s_path = []()
	{
		const char* env = std::getenv("VANILLAD1_MOUSE");
		return std::string(env ? env : "");
	}();
	return s_path;
}

bool vd1_mouse_enabled()
{
	return !vd1_mouse_path().empty();
}

struct vd1_mouse_settings
{
	f32 sens_deg = 0.03f; // degrees per count (tools/mouseaim.py SENS_DEG)
	f32 ads = 0.6f;
	bool invert = false;
	bool enabled = true;
};

// {"sens": 0.03, "ads": 0.6, "invert": false, "enabled": true} (tools/controls.py write_mouse); a key missing or bad keeps its value
static void vd1_mouse_read_settings(vd1_mouse_settings& s)
{
	fs::file f(vd1_mouse_path());
	if (!f) return;
	const std::string text = f.to_string();

	const auto value_at = [&](std::string_view key) -> std::string_view
	{
		const usz k = text.find(fmt::format("\"%s\"", key));
		if (k == umax) return {};
		usz v = text.find(':', k);
		if (v == umax) return {};
		v++;
		while (v < text.size() && (text[v] == ' ' || text[v] == '\t')) v++;
		usz e = v;
		while (e < text.size() && text[e] != ',' && text[e] != '}' && text[e] != '\n' && text[e] != '\r') e++;
		return std::string_view(text).substr(v, e - v);
	};
	const auto number = [&](std::string_view key, f32& out, f32 lo, f32 hi)
	{
		const std::string v(value_at(key));
		if (v.empty()) return;
		char* end = nullptr;
		const f32 n = std::strtof(v.c_str(), &end);
		if (end != v.c_str() && n > lo && n < hi) out = n;
	};
	const auto flag = [&](std::string_view key, bool& out)
	{
		const std::string_view v = value_at(key);
		if (v.starts_with("true")) out = true;
		else if (v.starts_with("false")) out = false;
	};
	number("sens", s.sens_deg, 0.0f, 10.0f);
	number("ads", s.ads, 0.0f, 10.0f);
	flag("invert", s.invert);
	flag("enabled", s.enabled);
}

// vanillad1: the key layer (F551 part K): <the settings' folder>/keybinds.json (the launcher writes it from the Controls
// screen; read again within 0.5 s of a change, so a rebind is live). {"actions": [{"name", "keys": [RPCS3 key names, or
// "Wheel Up" / "Wheel Down"], "pad": [pad buttons: Cross Circle Square Triangle L1 R1 L2 R2 L3 R3 Start Select Up Down Left
// Right], "kind": press | tap | hold | toggle, "ms": n, "when": world | menu | any}]}. press: the buttons while a key is
// held; tap: the buttons for ms at a key's press, whatever the key does after; hold: at least ms, and on while a key is
// held; toggle: a key's press latches the buttons on or off (a world action's latch drops when the world does); edge: a
// tap at the press and another at the release (a hold made of the game's own toggle: crouch). A wheel notch is a press of
// its name for one tap. A key is the action's only while the action fits the mode (world, menu), so one key can be a
// world action and still its pad button in the menus; a press or hold works only when the press began in a fitting
// mode. The game's rules (which button aims, how long a hold is) live in the file.
struct vd1_action
{
	std::string name;
	std::vector<std::string> keys;
	std::vector<std::string> pad; // pad buttons or game actions (fire, aim...): resolved each tick by the player's layout
	int kind = 0;                // 0 press, 1 tap, 2 hold, 3 toggle, 4 weapon, 5 edge (a tap at the press and at the release)
	u32 ms = 120;
	int when = 0;                // 0 any, 1 world, 2 menu
	bool was = false, latched = false;
	bool armed = false;          // this press began while the action fitted the mode (a press or hold works only then)
	bool gate = false;           // "interact": a prompt was offered during this press (it holds to the release)
	std::chrono::steady_clock::time_point held_since{}, hold_until{};   // "interact" with no prompt: Square's own hold
	std::chrono::steady_clock::time_point until{};
	int slot = -1;               // weapon: 0 primary, 1 special, 2 heavy
	int taps = 0;                // weapon: taps still to send
	std::chrono::steady_clock::time_point next{};
};

static bool vd1_pad_bits(const std::string& b, u32& d1, u32& d2)
{
	static const std::map<std::string, std::pair<u32, u32>> s_bits = {
		{"Cross", {0, CELL_PAD_CTRL_CROSS}}, {"Circle", {0, CELL_PAD_CTRL_CIRCLE}}, {"Square", {0, CELL_PAD_CTRL_SQUARE}},
		{"Triangle", {0, CELL_PAD_CTRL_TRIANGLE}}, {"L1", {0, CELL_PAD_CTRL_L1}}, {"R1", {0, CELL_PAD_CTRL_R1}},
		{"L2", {0, CELL_PAD_CTRL_L2}}, {"R2", {0, CELL_PAD_CTRL_R2}}, {"L3", {CELL_PAD_CTRL_L3, 0}}, {"R3", {CELL_PAD_CTRL_R3, 0}},
		{"Start", {CELL_PAD_CTRL_START, 0}}, {"Select", {CELL_PAD_CTRL_SELECT, 0}}, {"Up", {CELL_PAD_CTRL_UP, 0}},
		{"Down", {CELL_PAD_CTRL_DOWN, 0}}, {"Left", {CELL_PAD_CTRL_LEFT, 0}}, {"Right", {CELL_PAD_CTRL_RIGHT, 0}}};
	const auto it = s_bits.find(b);
	if (it == s_bits.end()) return false;
	d1 |= it->second.first;
	d2 |= it->second.second;
	return true;
}

// The game's own layouts (re/notes/F551/pad_layouts.md, the tag 0x80b1a0a9's order): game action -> pad buttons for the
// layout byte (options +0x11, 0..6); with the swap (options +0x1b == 0, every account here) L1 <-> L2 and R1 <-> R2.
static const char* const vd1_action_names[] = {"fire", "aim", "grenade", "melee", "super", "jump", "crouch", "reload", "switch", "sprint"};
static const char* const vd1_layouts[7][10] = {
	// fire    aim     grenade melee   super       jump     crouch    reload    switch      sprint
	{"R2", "L2", "L1", "R1", "L1 R1", "Cross", "Circle", "Square", "Triangle", "L3"}, // 0 default
	{"R2", "L2", "L1", "R3", "L1 R3", "Cross", "Circle", "Square", "Triangle", "L3"}, // 1 green thumb
	{"R2", "L2", "L1", "R1", "L1 R1", "Cross", "R3", "Square", "Triangle", "L3"},     // 2 puppeteer
	{"L2", "R2", "R1", "L1", "L1 R1", "Cross", "Circle", "Square", "Triangle", "R3"}, // 3 mirror
	{"R2", "L1", "R1", "L2", "L2 R1", "Cross", "Circle", "Square", "Triangle", "L3"}, // 4 brawler
	{"R2", "L2", "R1", "R3", "Cross", "L1", "Circle", "Square", "Triangle", "L3"},    // 5 jumper
	{"R2", "L2", "R1", "R3", "R1 R3", "Cross", "Circle", "Square", "Triangle", "L3"}, // 6 cold shoulder
};

// "flag0".."flag31": not a button: the bit in the block's +0x88 while the action is on (a game patch reads it)
static int vd1_flag_bit(const std::string& name)
{
	if (!name.starts_with("flag") || name.size() < 5 || name.size() > 6) return -1;
	int n = 0;
	for (usz i = 4; i < name.size(); i++)
	{
		if (name[i] < '0' || name[i] > '9') return -1;
		n = n * 10 + (name[i] - '0');
	}
	return n < 32 ? n : -1;
}

static bool vd1_is_game_action(const std::string& name)
{
	if (vd1_flag_bit(name) >= 0) return true;
	if (name == "interact") return true;   // reload's button, pressed only while the game offers a prompt
	for (const char* n : vd1_action_names) if (name == n) return true;
	return false;
}

// An interact prompt offered to user 0 now (re/notes/F551/switch_reload.md "Interact"): 1 yes, 0 no, -1 not readable
// (then "interact" presses as before: better a reload than an interact that never comes)
static int vd1_prompt_offered()
{
	const auto u32_at = [](u32 addr, u32& out) -> bool
	{
		if (!addr || !vm::check_addr(addr, vm::page_readable, 4)) return false;
		out = *vm::_ptr<u32>(addr);
		return true;
	};
	u32 t = 0, p = 0, base = 0, h = 0, tab = 0, stride = 0, mask = 0, c = 0, off = 0, slot = 0;
	if (!u32_at(0x0197FA80, t) || !u32_at(t + 4, p)) return -1;
	p &= 0xffff;
	if (!u32_at(0x0197F9D4, t) || !u32_at(t + 4, base)) return -1;
	if (!u32_at(base + 0x27b0 * p + 0x24a0, h)) return -1;
	if (h == umax) return 0;
	if (!u32_at(0x018AEDA8, tab) || !u32_at(0x018AEDAC, stride) || !u32_at(0x018AEDC4, mask)) return -1;
	c = tab + (h & 0x1fff) * stride;
	if (!u32_at(c + 8, off)) return -1;
	c -= off & mask;
	if (!u32_at(c + 0x13c, slot) || !vm::check_addr(c + 0x16d, vm::page_readable, 1)) return -1;
	return slot != umax && *vm::_ptr<u8>(c + 0x16d) == 2 ? 1 : 0;
}

// The player's layout now: {layout 0..6, swap}; no options block yet: the default with the swap (the game's own rule)
static std::pair<u32, bool> vd1_layout_now()
{
	const u32 opts = *vm::_ptr<u32>(0x018DA75C);
	if (!opts || !vm::check_addr(opts + 8, vm::page_readable, 0x20)) return {0, true};
	const u32 layout = *vm::_ptr<u8>(opts + 8 + 0x11);
	return {layout < 7 ? layout : 0, *vm::_ptr<u8>(opts + 8 + 0x1b) == 0};
}

// A pad button or a game action -> its bits for the player's layout now
static bool vd1_resolve(const std::string& name, u32& d1, u32& d2)
{
	if (!vd1_is_game_action(name)) return vd1_pad_bits(name, d1, d2);
	const auto [layout, swap] = vd1_layout_now();
	usz i = 0;
	while (name != vd1_action_names[i]) i++;
	u32 b1 = 0, b2 = 0;
	for (const std::string& b : fmt::split(vd1_layouts[layout][i], {" "})) vd1_pad_bits(b, b1, b2);
	if (swap)
	{
		const u32 l2 = b2 & CELL_PAD_CTRL_L2, r2 = b2 & CELL_PAD_CTRL_R2, l1 = b2 & CELL_PAD_CTRL_L1, r1 = b2 & CELL_PAD_CTRL_R1;
		b2 &= ~(CELL_PAD_CTRL_L2 | CELL_PAD_CTRL_R2 | CELL_PAD_CTRL_L1 | CELL_PAD_CTRL_R1);
		b2 |= (l2 ? CELL_PAD_CTRL_L1 : 0) | (l1 ? CELL_PAD_CTRL_L2 : 0) | (r2 ? CELL_PAD_CTRL_R1 : 0) | (r1 ? CELL_PAD_CTRL_R2 : 0);
	}
	d1 |= b1;
	d2 |= b2;
	return true;
}

static std::vector<vd1_action> vd1_load_actions(const std::string& path)
{
	std::vector<vd1_action> out;
	fs::file f(path);
	if (!f) return out;
	auto [root, error] = yaml_load(f.to_string());
	if (!error.empty())
	{
		input_log.error("vanillad1: key layer: %s: %s", path, error);
		return out;
	}
	// no exceptions in this build: as<T>(fallback) never throws; a bad value takes the fallback
	for (const auto& a : root["actions"])
	{
		vd1_action act;
		act.name = a["name"].as<std::string>(std::string("?"));
		for (const auto& k : a["keys"])
		{
			const std::string key = k.as<std::string>(std::string());
			if (!key.empty()) act.keys.push_back(key);
		}
		bool ok = true;
		for (const auto& b : a["pad"])
		{
			const std::string name = b.as<std::string>(std::string());
			u32 t1 = 0, t2 = 0;
			if (vd1_is_game_action(name) || vd1_pad_bits(name, t1, t2)) act.pad.push_back(name);
			else ok = false;
		}
		const std::string kind = a["kind"].as<std::string>(std::string("press"));
		act.kind = kind == "tap" ? 1 : kind == "hold" ? 2 : kind == "toggle" ? 3 : kind == "weapon" ? 4 : kind == "edge" ? 5 : 0;
		act.slot = a["slot"].as<int>(-1);
		if (act.kind == 4 && (act.slot < 0 || act.slot > 2)) act.kind = -1;   // skipped below
		act.ms = std::clamp(a["ms"].as<u32>(120u), 16u, 5000u);
		const std::string when = a["when"].as<std::string>(std::string("any"));
		act.when = when == "world" ? 1 : when == "menu" ? 2 : 0;
		if (!ok || act.kind < 0 || act.keys.empty() || act.pad.empty())
		{
			input_log.error("vanillad1: key layer: action '%s' skipped (no keys, or a pad button not known)", act.name);
			continue;
		}
		out.push_back(std::move(act));
	}
	return out;
}

bool vd1_key_claimed(const std::string& name)
{
	if (!vd1_mouse_enabled() || name.empty()) return false;
	vd1_mouse_state& st = vd1_mouse();
	std::lock_guard lock(st.keys_mutex);
	return st.claimed.contains(name);
}

// The slot the game is going to for user 0 (re/notes/F551/switch_reload.md): s32 *(*0x018e6ac0 + 0x88); -1 unknown
static s32 vd1_desired_slot()
{
	const u32 base = *vm::_ptr<u32>(0x018E6AC0);
	if (!base || !vm::check_addr(base + 0x88, vm::page_readable, 4)) return -1;
	return static_cast<s32>(static_cast<u32>(*vm::_ptr<u32>(base + 0x88)));
}

// F551 part G: the button icon tables from the same file: {"icons": {"world": [33], "menu": [33], "pad": [33]}}, a
// character per PlayStation glyph U+E000..U+E020 (0 = keep the glyph; the last is the disc drawn under a face button,
// a square backdrop under key caps); the block's +0xa0 gets the one for the device
// in use and the mode each tick (patches/opt/button_icons.yml reads it). The launcher works them out from the bindings.
static std::array<std::array<u16, 33>, 3> s_vd1_icons{};

static void vd1_load_icons(const std::string& path)
{
	s_vd1_icons = {};
	fs::file f(path);
	if (!f) return;
	auto [root, error] = yaml_load(f.to_string());
	if (!error.empty()) return;
	const char* const names[3] = {"world", "menu", "pad"};
	for (usz t = 0; t < 3; t++)
	{
		usz i = 0;
		for (const auto& v : root["icons"][names[t]])
		{
			if (i >= 33) break;
			const u32 c = v.as<u32>(0u);
			s_vd1_icons[t][i++] = static_cast<u16>(c <= 0xffff ? c : 0);
		}
	}
}

// The key layer's pad bits now (mode: 0 neither, 1 world, 2 menu); the actions file read again when it changes; the keys
// the actions fitting the mode use are claimed (the pad profile and the mouse's own clicks leave them); off: none.
// flags: the bits of the actions on now that name "flagN" (the block's +0x88)
// F551: the Ghost's nav mode, judged by its buttons (vd1_mouse_apply): until this time "interact" may hold Square with
// no prompt (Summon Vehicle). Outside it a held Square with nothing near reloads (live, 2026-12-11), so the hold stays
// gated there.
static std::chrono::steady_clock::time_point s_vd1_nav_until{};

static void vd1_keys_apply(u32 mode, bool enabled, u32& d1, u32& d2, u32& flags)
{
	using clock = std::chrono::steady_clock;
	static std::vector<vd1_action> s_actions;
	static std::string s_path;
	static std::string s_text;          // the file as last read (a change of any kind reloads it)
	static clock::time_point s_next{};
	static u32 s_claim_mode = umax;
	const clock::time_point now = clock::now();

	if (now >= s_next)
	{
		s_next = now + std::chrono::milliseconds(500);
		if (s_path.empty())
		{
			const std::string& m = vd1_mouse_path();
			const usz slash = m.find_last_of("/\\");
			s_path = (slash == umax ? std::string() : m.substr(0, slash + 1)) + "keybinds.json";
		}
		// by the content, not the time: two changes within a second (the time's grain) were missed (live, 2026-12-11)
		fs::file kf(s_path);
		std::string text = kf ? kf.to_string() : std::string("\x01none");
		if (text != s_text)
		{
			s_text = std::move(text);
			s_actions = vd1_load_actions(s_path);
			vd1_load_icons(s_path);
			input_log.success("vanillad1: key layer: %u action(s) from %s", static_cast<u32>(s_actions.size()), s_path);
			s_claim_mode = umax;
		}
	}
	if (!enabled)
	{
		// the player plays with a controller: no key is an action's (the icons still follow the pad in use)
		s_claim_mode = umax;
		vd1_mouse_state& st = vd1_mouse();
		std::lock_guard lock(st.keys_mutex);
		st.claimed.clear();
		return;
	}
	if (mode != s_claim_mode)
	{
		s_claim_mode = mode;
		std::set<std::string> claimed;
		for (const vd1_action& a : s_actions)
		{
			if (a.when == 0 || static_cast<u32>(a.when) == mode) claimed.insert(a.keys.begin(), a.keys.end());
		}
		vd1_mouse_state& st = vd1_mouse();
		std::lock_guard lock(st.keys_mutex);
		st.claimed = std::move(claimed);
	}
	if (s_actions.empty()) return;

	vd1_mouse_state& st = vd1_mouse();
	std::set<std::string> keys;
	{
		std::lock_guard lock(st.keys_mutex);
		keys = st.keys;
	}
	const s32 up = st.wheel_up.exchange(0), down = st.wheel_down.exchange(0);
	if (up > 0) keys.insert("Wheel Up");
	if (down > 0) keys.insert("Wheel Down");

	for (vd1_action& a : s_actions)
	{
		const bool fits = a.when == 0 || static_cast<u32>(a.when) == mode;
		bool down_now = false;
		for (const std::string& k : a.keys) down_now = down_now || keys.contains(k);
		const bool pressed = down_now && !a.was;
		const bool released = !down_now && a.was;
		const bool was_armed = a.armed;
		a.was = down_now;
		if (pressed)
		{
			a.armed = fits;
			a.held_since = now;
			a.hold_until = {};
		}
		if (!down_now)
		{
			a.armed = false;
			a.gate = false;
		}
		if (!fits)
		{
			if (a.when == 1) a.latched = false;
			continue;
		}
		bool on = false;
		switch (a.kind)
		{
		case 1: // tap
			if (pressed) a.until = now + std::chrono::milliseconds(a.ms);
			on = now < a.until;
			break;
		case 2: // hold
			if (pressed) a.until = now + std::chrono::milliseconds(a.ms);
			on = (down_now && a.armed) || now < a.until;
			break;
		case 5: // edge: a tap at the press, another at the release (after the first and a gap as long)
			if (pressed)
			{
				a.until = now + std::chrono::milliseconds(a.ms);
				a.taps = 0;
			}
			else if (released && was_armed)
			{
				a.taps = 1;
				a.next = std::max(now, a.until + std::chrono::milliseconds(a.ms));
			}
			if (a.taps > 0 && now >= a.next)
			{
				a.until = now + std::chrono::milliseconds(a.ms);
				a.taps = 0;
			}
			on = now < a.until;
			break;
		case 3: // toggle
			if (pressed) a.latched = !a.latched;
			on = a.latched;
			break;
		case 4: // weapon: the slot to go to, by the game's own switch rules (re/notes/F551/switch_reload.md): a tap
		        // (< 0.3 s) goes 0 -> 1 and anything else -> primary; a hold (0.3 s) goes to the heavy
		{
			if (pressed)
			{
				const s32 cur = vd1_desired_slot();
				a.taps = 0;
				a.until = {};
				if (a.slot == 2 && cur != 2) a.until = now + std::chrono::milliseconds(a.ms);   // the hold
				if (a.slot == 0 && cur != 0) a.taps = 1;
				if (a.slot == 1) a.taps = cur == 0 || cur < 0 ? 1 : cur == 2 ? 2 : 0;
				a.next = now;
			}
			if (now < a.until)
			{
				on = true;
			}
			else if (a.taps > 0 && now >= a.next)
			{
				// one tap: down 100 ms, then up 100 ms before the next
				const auto t = now - a.next;
				if (t < std::chrono::milliseconds(100)) on = true;
				else if (t >= std::chrono::milliseconds(200)) { a.taps--; a.next = now; }
			}
			break;
		}
		default: // press (an "interact" hold without a prompt runs to its own end: hold_until)
			on = (down_now && a.armed) || now < a.hold_until;
			break;
		}
		if (on)
		{
			for (const std::string& b : a.pad)
			{
				if (const int bit = vd1_flag_bit(b); bit >= 0)
				{
					flags |= 1u << bit;
					continue;
				}
				if (b == "interact")
				{
					// held to the release once a prompt was offered (the hold must not drop mid-way: a reload)
					if (!a.gate) a.gate = vd1_prompt_offered() != 0;
					if (a.gate)
					{
						vd1_resolve("reload", d1, d2);
						continue;
					}
					// no prompt offered, the Ghost out (Summon Vehicle, the user 2026-12-11): Square once the key is
					// held 250 ms, then for 600 ms at least, so it never reads as a tap
					if (now < s_vd1_nav_until && now - a.held_since >= std::chrono::milliseconds(250))
					{
						if (a.hold_until == std::chrono::steady_clock::time_point{}) a.hold_until = now + std::chrono::milliseconds(600);
						vd1_resolve("reload", d1, d2);
					}
					continue;
				}
				vd1_resolve(b, d1, d2);
			}
		}
	}
}

static void vd1_mouse_apply(Pad& pad)
{
	if (!vd1_mouse_enabled()) return;

	vd1_mouse_state& st = vd1_mouse();
	using clock = std::chrono::steady_clock;
	static vd1_mouse_settings s_set;
	static clock::time_point s_next_read{}, s_t_look{}, s_t_cursor{};
	static u32 s_last_look = 0, s_last_cursor = 0, s_seen_seq = 0, s_last_mode = 0;
	static s32 s_total_dx = 0, s_total_dy = 0;
	static bool s_logged = false, s_owns = false;

	const u32 a = vd1_mouse_block;
	if (!vm::check_addr(a, static_cast<u8>(vm::page_readable | vm::page_writable), 0x100))
	{
		st.mode = 0;
		st.raw_dx.exchange(0);
		st.raw_dy.exchange(0);
		st.wheel.exchange(0);
		return;
	}

	const clock::time_point now = clock::now();
	if (!s_logged)
	{
		s_logged = true;
		input_log.success("vanillad1: mouse layer on (F551): block 0x%08x, settings %s", a, vd1_mouse_path());
	}
	if (now >= s_next_read)
	{
		s_next_read = now + std::chrono::milliseconds(500);
		vd1_mouse_read_settings(s_set);
		st.on = s_set.enabled;
		// G1: a player who chose the keyboard and mouse uses them from the start (the HUD's prompt icons are laid out
		// once while the game starts, before any input: they take the icon table in force then)
		if (st.device == 0 && s_set.enabled) st.device = 1;
	}

	const auto rd = [a](u32 off) -> u32 { return *vm::_ptr<u32>(a + off); };
	const u32 look = rd(0x50);
	const u32 cursor = rd(0x24);
	if (look != s_last_look) { s_last_look = look; s_t_look = now; }
	if (cursor != s_last_cursor) { s_last_cursor = cursor; s_t_cursor = now; }
	const bool menu = now - s_t_cursor < std::chrono::milliseconds(150);
	const bool world = !menu && now - s_t_look < std::chrono::milliseconds(150);
	const u32 mode = menu ? 2 : world ? 1 : 0;

	st.cursor_x = rd(0x38);
	st.cursor_y = rd(0x3c);
	st.bound_x = rd(0x40);
	st.bound_y = rd(0x44);
	st.bound_w = rd(0x48);
	st.bound_h = rd(0x4c);
	if (mode == 2 && s_last_mode != 2)
	{
		s_owns = false;     // the cursor starts where the game puts it; the window moves its pointer there
		st.menu_seq++;
	}
	s_last_mode = mode;
	st.mode = mode;

	const bool held = st.held && s_set.enabled;
	const s32 dx = st.raw_dx.exchange(0);
	const s32 dy = st.raw_dy.exchange(0);
	const s32 wheel = st.wheel.exchange(0); // the wheel's jobs come with the key layer (F551 part K)
	// G1: the keyboard and mouse in use when it moves, clicks or a key is down (the pads: vd1_device_note)
	bool kbm = dx || dy || wheel || (held && st.buttons);
	if (!kbm)
	{
		std::lock_guard lock(st.keys_mutex);
		kbm = !st.keys.empty();
	}
	if (kbm) st.device = 1;
	if (world && held)
	{
		s_total_dx += dx;
		s_total_dy += dy;
	}

	const u32 seq = st.pointer_seq;
	if (seq != s_seen_seq)
	{
		s_seen_seq = seq;
		if (menu && held) s_owns = true;
	}
	for (const AnalogStickExternal& stick : pad.m_sticks_external)
	{
		// the left stick moved by keys or a pad: the cursor is the stick's until the mouse moves again
		if ((stick.m_offset == CELL_PAD_BTN_OFFSET_ANALOG_LEFT_X || stick.m_offset == CELL_PAD_BTN_OFFSET_ANALOG_LEFT_Y)
			&& std::abs(static_cast<s32>(stick.m_value) - 128) > 48)
		{
			s_owns = false;
		}
	}
	if (!held) s_owns = false;

	const f32 k = s_set.sens_deg * 0.017453292f;
	const auto wr = [a](u32 off) { return vm::get_super_ptr<u32>(a + off); };
	*vm::get_super_ptr<f32>(a + 0x08) = std::bit_cast<f32>(st.pointer_x.load());
	*vm::get_super_ptr<f32>(a + 0x0c) = std::bit_cast<f32>(st.pointer_y.load());
	*wr(0x10) = seq;
	*wr(0x14) = held ? st.buttons.load() : 0u;
	*vm::get_super_ptr<s32>(a + 0x18) = wheel;
	*vm::get_super_ptr<f32>(a + 0x1c) = 1.0f;
	*vm::get_super_ptr<s32>(a + 0x68) = s_total_dx;
	*vm::get_super_ptr<s32>(a + 0x6c) = s_total_dy;
	*vm::get_super_ptr<f32>(a + 0x80) = -k;
	*vm::get_super_ptr<f32>(a + 0x84) = s_set.invert ? -k : k;
	*wr(0x04) = (menu && s_owns) ? 1u : 0u;
	*wr(0x00) = vd1_mouse_magic;

	// the buttons: fire / aim in a world, Cross / Circle elsewhere (menus, loads, cutscenes); then the key layer's actions
	const u32 b = held ? st.buttons.load() : 0;
	u32 d1 = 0, d2 = 0;
	u32 flags = 0;
	// the Ghost's nav mode: on after Select held 0.3 s (the game's own way out of it); off at Circle or L3, at a new
	// Select press, or 20 s after the last hold (the game leaves it in other ways too: then a held E may reload)
	{
		static clock::time_point s_sel_since{};
		static bool s_sel_was = false;
		bool sel = false, out = false;
		for (const ButtonExternal& eb : pad.m_buttons_external)
		{
			if (!eb.m_pressed) continue;
			if (eb.m_offset == CELL_PAD_BTN_OFFSET_DIGITAL1 && eb.m_outKeyCode == CELL_PAD_CTRL_SELECT) sel = true;
			if ((eb.m_offset == CELL_PAD_BTN_OFFSET_DIGITAL2 && eb.m_outKeyCode == CELL_PAD_CTRL_CIRCLE)
				|| (eb.m_offset == CELL_PAD_BTN_OFFSET_DIGITAL1 && eb.m_outKeyCode == CELL_PAD_CTRL_L3)) out = true;
		}
		if (sel && !s_sel_was)
		{
			s_sel_since = now;
			s_vd1_nav_until = {};
		}
		if (sel && now - s_sel_since >= std::chrono::milliseconds(300)) s_vd1_nav_until = now + std::chrono::seconds(20);
		if (out) s_vd1_nav_until = {};
		s_sel_was = sel;
	}
	vd1_keys_apply(mode, s_set.enabled, d1, d2, flags);
	*wr(0x88) = flags;
	*wr(0x8c) = st.device;
	// part G: the icon table for the device in use (the keyboard: the menus' or the world's keys; another pad: A B X Y)
	{
		const u32 dev = st.device;
		const std::array<u16, 33>* tab = dev == 1 ? &s_vd1_icons[mode == 2 ? 1 : 0] : dev == 3 ? &s_vd1_icons[2] : nullptr;
		for (u32 i = 0; i < 33; i++) *vm::get_super_ptr<u16>(a + 0xa0 + 2 * i) = tab ? (*tab)[i] : u16{0};
	}
	// F551: the character menu's tabs (roster, character, inventory, settings) take a click. The game's row has no
	// cursor targets (L1 / R1 only), so a click on a label becomes the L1 / R1 taps that reach it. The menu is the
	// cursor's screen with the tag 0x80830010 (screen +0x10; orbit's is 0x8084c015); it opens on "character"; every L1 /
	// R1 edge reaching the game moves the tab (the row does not wrap). A click on an end tab presses three times
	// (extra presses do nothing at the end), so a count gone wrong comes right again.
	static u32 s_prev_screen = 0;
	static s32 s_tab = 1, s_tab_taps = 0;
	static bool s_tab_l1 = false, s_tab_r1 = false, s_tab_click = false, s_prev_left = false;
	static clock::time_point s_tab_t{};
	const u32 scr = rd(0x2c);
	const bool tabs = menu && scr && vm::check_addr(scr + 0x10, vm::page_readable, 4) && *vm::_ptr<u32>(scr + 0x10) == 0x80830010u;
	if (scr != s_prev_screen)
	{
		s_prev_screen = scr;
		if (tabs) { s_tab = 1; s_tab_taps = 0; }
	}
	const bool left = (b & 1) != 0;
	if (tabs && left && !s_prev_left)
	{
		const f32 px = std::bit_cast<f32>(st.pointer_x.load()), py = std::bit_cast<f32>(st.pointer_y.load());
		static constexpr f32 xs[5] = {92.0f, 168.0f, 272.0f, 374.0f, 466.0f};     // the labels' spans, 1280 x 720
		if (py >= 16.0f && py <= 68.0f && px >= xs[0] && px < xs[4])
		{
			s32 k = 0;
			while (k < 3 && px >= xs[k + 1]) k++;
			s_tab_taps = k == 0 ? -3 : k == 3 ? 3 : k - s_tab;
			s_tab_t = now;
			s_tab_click = true;
		}
	}
	if (!left) s_tab_click = false;
	s_prev_left = left;
	if (s_tab_taps != 0)
	{
		// one tap: 100 ms down, 250 ms up (the tab's slide takes the next press only after it)
		const auto t = now - s_tab_t;
		if (t < std::chrono::milliseconds(100)) d2 |= s_tab_taps > 0 ? CELL_PAD_CTRL_R1 : CELL_PAD_CTRL_L1;
		else if (t >= std::chrono::milliseconds(350)) { s_tab_taps += s_tab_taps > 0 ? -1 : 1; s_tab_t = now; }
		if (!tabs) s_tab_taps = 0;
	}

	// in a world the left / right buttons are fire / aim by the player's own layout (L1 / R1 with the game's swap);
	// elsewhere Cross / Circle; either gives way to an action that holds that button in this mode (rebound in the launcher)
	if ((b & 1) && !vd1_key_claimed("Mouse Left") && !s_tab_click) { if (world) vd1_resolve("fire", d1, d2); else d2 |= CELL_PAD_CTRL_CROSS; }
	if ((b & 2) && !vd1_key_claimed("Mouse Right")) { if (world) vd1_resolve("aim", d1, d2); else d2 |= CELL_PAD_CTRL_CIRCLE; }

	// the tab count follows every L1 / R1 that reaches the game on the menu (keys, pads and ours)
	if (tabs)
	{
		bool l1 = (d2 & CELL_PAD_CTRL_L1) != 0, r1 = (d2 & CELL_PAD_CTRL_R1) != 0;
		for (const ButtonExternal& bt : pad.m_buttons_external)
		{
			if (bt.m_offset != CELL_PAD_BTN_OFFSET_DIGITAL2 || !bt.m_pressed) continue;
			if (bt.m_outKeyCode == CELL_PAD_CTRL_L1) l1 = true;
			if (bt.m_outKeyCode == CELL_PAD_CTRL_R1) r1 = true;
		}
		if (l1 && !s_tab_l1) s_tab = std::max(0, s_tab - 1);
		if (r1 && !s_tab_r1) s_tab = std::min(3, s_tab + 1);
		s_tab_l1 = l1;
		s_tab_r1 = r1;
	}
	if (!d1 && !d2) return;

	for (ButtonExternal& button : pad.m_buttons_external)
	{
		const u32 mask = button.m_offset == CELL_PAD_BTN_OFFSET_DIGITAL2 ? d2 : button.m_offset == CELL_PAD_BTN_OFFSET_DIGITAL1 ? d1 : 0u;
		if (mask & button.m_outKeyCode)
		{
			button.m_pressed = true;
			button.m_value = 255;
		}
	}
}

// F551 part G1: a pad that does something (a button pressed, a stick pushed past the middle) is the device in use: a
// PlayStation pad (the DS3 / DS4 / DualSense handlers, or Sony's vendor id through SDL) or another
static void vd1_device_note(const Pad& p, pad_handler h)
{
	if (h == pad_handler::null || h == pad_handler::keyboard) return;
	bool active = false;
	for (const Button& b : p.m_buttons)
	{
		if (b.m_pressed && b.m_value > 64) { active = true; break; }
	}
	if (!active)
	{
		for (const AnalogStick& s : p.m_sticks)
		{
			if (std::abs(static_cast<s32>(s.m_value) - 128) > 64) { active = true; break; }
		}
	}
	if (!active) return;
	const bool sony = h == pad_handler::ds3 || h == pad_handler::ds4 || h == pad_handler::dualsense || p.m_vendor_id == 0x054C;
	vd1_mouse().device = sony ? 2 : 3;
}

void pad_thread::apply_copilots()
{
	const auto normalize = [](s32 value)
	{
		return (value - 128) / 127.0f;
	};

	std::lock_guard lock(pad::g_pad_mutex);

	for (auto& pad : m_pads)
	{
		if (!pad || !pad->is_connected())
		{
			continue;
		}

		pad->m_buttons_external.resize(pad->m_buttons.size());

		for (usz i = 0; i < pad->m_buttons.size(); i++)
		{
			const Button& src = pad->m_buttons[i];
			ButtonExternal& dst = pad->m_buttons_external[i];

			dst.m_offset = src.m_offset;
			dst.m_outKeyCode = src.m_outKeyCode;
			dst.m_value = src.m_value;
			dst.m_pressed = src.m_pressed;
		}

		for (usz i = 0; i < pad->m_sticks.size(); i++)
		{
			const AnalogStick& src = pad->m_sticks[i];
			AnalogStickExternal& dst = pad->m_sticks_external[i];

			dst.m_offset = src.m_offset;
			dst.m_value = src.m_value;
		}

		if (pad->copilots.empty() || pad->is_copilot())
		{
			continue;
		}

		// Merge buttons
		for (const auto& copilot : pad->copilots)
		{
			if (!copilot || !copilot->is_connected())
			{
				continue;
			}

			for (ButtonExternal& button : pad->m_buttons_external)
			{
				for (const Button& other : copilot->m_buttons)
				{
					if (button.m_offset == other.m_offset && button.m_outKeyCode == other.m_outKeyCode)
					{
						if (other.m_pressed)
						{
							button.m_pressed = true;

							if (button.m_value < other.m_value)
							{
								button.m_value = other.m_value;
							}
						}

						break;
					}
				}
			}
		}

		// Merge sticks
		for (AnalogStickExternal& stick : pad->m_sticks_external)
		{
			f32 accumulated_value = normalize(stick.m_value);

			for (const auto& copilot : pad->copilots)
			{
				if (!copilot || !copilot->is_connected())
				{
					continue;
				}

				for (const AnalogStick& other : copilot->m_sticks)
				{
					if (stick.m_offset == other.m_offset)
					{
						accumulated_value += normalize(other.m_value);
						break;
					}
				}
			}

			stick.m_value = static_cast<u16>(std::round(std::clamp(accumulated_value * 127.0f + 128.0f, 0.0f, 255.0f)));
		}
	}

	// vanillad1: the device in use (F551 part G1), from each pad's own buttons before the virtual pad's
	if (vd1_mouse_enabled())
	{
		for (usz i = 0; i < m_pads.size() && i < g_cfg_input.player.size(); i++)
		{
			if (m_pads[i] && m_pads[i]->is_connected()) vd1_device_note(*m_pads[i], g_cfg_input.player[i]->handler.get());
		}
	}

	// vanillad1: virtual pad (P17): Player 1 takes the virtual pad's buttons and sticks on top
	if (m_pads[0] && m_pads[0]->is_connected())
	{
		// F551 part G, a test aid: VANILLAD1_VPAD_DEVICE=2 (a PlayStation pad) or 3 (another, Xbox) makes the virtual pad
		// count as that pad when it presses something (the icons switch as with a real one; no pad on the test PC)
		static const u32 s_vpad_device = []() -> u32
		{
			const char* env = std::getenv("VANILLAD1_VPAD_DEVICE");
			return env && (env[0] == '2' || env[0] == '3') ? static_cast<u32>(env[0] - '0') : 0u;
		}();
		if (vd1_vpad_apply(*m_pads[0]) && s_vpad_device && vd1_mouse_enabled()) vd1_mouse().device = s_vpad_device;
		vd1_mouse_apply(*m_pads[0]); // vanillad1: mouse layer (F551)
	}
}

void pad_thread::update_pad_states()
{
	for (usz i = 0; i < m_pads.size(); i++)
	{
		const auto& pad = m_pads[i];

		// Simulate unplugging and plugging in a new controller
		if (pad && pad->m_disconnection_timer > 0)
		{
			const bool is_connected = pad->is_connected();
			const u64 now = get_system_time();

			if (is_connected && now < pad->m_disconnection_timer)
			{
				pad->m_port_status &= ~CELL_PAD_STATUS_CONNECTED;
				pad->m_port_status |= CELL_PAD_STATUS_ASSIGN_CHANGES;
			}
			else if (!is_connected && now >= pad->m_disconnection_timer)
			{
				pad->m_port_status |= CELL_PAD_STATUS_CONNECTED + CELL_PAD_STATUS_ASSIGN_CHANGES;
				pad->m_disconnection_timer = 0;
			}
		}

		const bool connected = pad && !pad->is_fake_pad && pad->is_connected();

		if (m_pads_connected[i] == connected)
			continue;

		pad_state_notify_state_change(i, connected ? CELL_PAD_STATUS_CONNECTED : CELL_PAD_STATUS_DISCONNECTED);

		m_pads_connected[i] = connected;
	}
}

void pad_thread::operator()()
{
	Init();

	const bool is_vsh = Emu.IsVsh();

	pad::g_reset = false;
	pad::g_started = true;

	bool mode_changed = true;

	atomic_t<pad_handler_mode> pad_mode{g_cfg.io.pad_mode.get()};
	std::vector<std::unique_ptr<named_thread<std::function<void()>>>> threads;

	const auto stop_threads = [&threads]()
	{
		input_log.notice("Stopping pad threads...");

		for (auto& thread : threads)
		{
			// Join thread (ordered explicitly)
			thread.reset();
		}

		threads.clear();

		input_log.notice("Pad threads stopped");
	};

	const auto start_threads = [this, &threads, &pad_mode]()
	{
		if (pad_mode == pad_handler_mode::single_threaded)
		{
			return;
		}

		input_log.notice("Starting pad threads...");

#if defined(__APPLE__)
		// Let's keep hid handlers on the same thread
		std::vector<std::shared_ptr<PadHandlerBase>> hid_handlers;
		std::vector<std::shared_ptr<PadHandlerBase>> handlers;

		for (const auto& [type, handler] : m_handlers)
		{
			switch (type)
			{
			case pad_handler::null:
				break;
			case pad_handler::ds3:
			case pad_handler::ds4:
			case pad_handler::dualsense:
			case pad_handler::skateboard:
			case pad_handler::move:
				hid_handlers.push_back(handler);
				break;
			default:
				handlers.push_back(handler);
				break;
			}
		}

		if (!hid_handlers.empty())
		{
			threads.push_back(std::make_unique<named_thread<std::function<void()>>>("HID Thread", [handlers = std::move(hid_handlers)]()
			{
				while (thread_ctrl::state() != thread_state::aborting)
				{
					if (!pad::g_enabled || !is_input_allowed())
					{
						thread_ctrl::wait_for(30'000);
						continue;
					}

					for (auto& handler : handlers)
					{
						handler->process();
					}

					u64 pad_sleep = g_cfg.io.pad_sleep;

					if (Emu.IsPaused())
					{
						pad_sleep = std::max<u64>(pad_sleep, 30'000);
					}

					thread_ctrl::wait_for(pad_sleep);
				}
			}));
		}

		for (const auto& handler : handlers)
		{
#else
		for (const auto& [type, handler] : m_handlers)
		{
			if (type == pad_handler::null) continue;
#endif
			threads.push_back(std::make_unique<named_thread<std::function<void()>>>(fmt::format("%s Thread", handler->m_type), [handler]()
			{
				while (thread_ctrl::state() != thread_state::aborting)
				{
					if (!pad::g_enabled || !is_input_allowed())
					{
						thread_ctrl::wait_for(30'000);
						continue;
					}

					handler->process();

					u64 pad_sleep = g_cfg.io.pad_sleep;

					if (Emu.IsPaused())
					{
						pad_sleep = std::max<u64>(pad_sleep, 30'000);
					}

					thread_ctrl::wait_for(pad_sleep);
				}
			}));
		}

		input_log.notice("Pad threads started");
	};

	while (thread_ctrl::state() != thread_state::aborting)
	{
		if (!pad::g_enabled || !is_input_allowed())
		{
			m_resume_emulation_flag = false;
			m_mask_start_press_to_resume = 0;
			thread_ctrl::wait_for(30'000);
			continue;
		}

		// vanillad1: pad reload flag (X234): <config>/input_configs/reload.flag (checked twice a second): delete it and reload the input
		// configuration as the Pads dialog does (tools/padmode.ps1 -Live writes the profile, then the flag)
		{
			static u64 s_vd1_flag_check = 0;
			const u64 vd1_now = get_system_time();
			if (vd1_now - s_vd1_flag_check >= 500'000)
			{
				s_vd1_flag_check = vd1_now;
				const std::string vd1_flag = rpcs3::utils::get_input_config_dir() + "reload.flag";
				if (fs::is_file(vd1_flag))
				{
					fs::remove_file(vd1_flag);
					input_log.success("vanillad1: %s found: reloading the input configuration (pad::reset)", vd1_flag);
					pad::reset(Emu.GetTitleID());
				}
			}
		}

		// Update variables
		const bool needs_reset = pad::g_reset && pad::g_reset.exchange(false);
		const pad_handler_mode new_pad_mode = g_cfg.io.pad_mode.get();
		mode_changed |= new_pad_mode != pad_mode.exchange(new_pad_mode);

		// Reset pad handlers if necessary
		if (needs_reset || mode_changed)
		{
			mode_changed = false;

			stop_threads();

			if (needs_reset)
			{
				Init();
			}
			else
			{
				input_log.success("The pad mode was changed to %s", pad_mode.load());
			}

			start_threads();
		}

		u32 connected_devices = 0;

		if (pad_mode == pad_handler_mode::single_threaded)
		{
			for (auto& handler : m_handlers)
			{
				handler.second->process();
				connected_devices += handler.second->connected_devices;
			}
		}
		else
		{
			for (auto& handler : m_handlers)
			{
				connected_devices += handler.second->connected_devices;
			}
		}

		apply_copilots();

		if (Emu.IsRunning())
		{
			update_pad_states();

			// Apply mouse-based gyro emulation.
			// Intentionally bound to Player 1 only.
			m_mouse_gyro.apply_gyro(m_pads[0]);
		}

		m_info.now_connect = connected_devices + num_ldd_pad;

		// The ignore_input section is only reached when a dialog was closed and the pads are still intercepted.
		// As long as any of the listed buttons is pressed, cellPadGetData will ignore all input (needed for Hotline Miami).
		// ignore_input was added because if we keep the pads intercepted, then some games will enter the menu due to unexpected system interception (tested with Ninja Gaiden Sigma).
		if (m_info.ignore_input && !(m_info.system_info & CELL_PAD_INFO_INTERCEPTED))
		{
			bool any_button_pressed = false;

			for (usz i = 0; i < m_pads.size() && !any_button_pressed; i++)
			{
				const auto& pad = m_pads[i];

				if (!pad->is_connected())
					continue;

				for (const Button& button : pad->m_buttons)
				{
					if (button.m_pressed && (
						(button.m_offset == CELL_PAD_BTN_OFFSET_DIGITAL1 && (
							button.m_outKeyCode == CELL_PAD_CTRL_START ||
							button.m_outKeyCode == CELL_PAD_CTRL_SELECT)) ||
						(button.m_offset == CELL_PAD_BTN_OFFSET_DIGITAL2 && (
							button.m_outKeyCode == CELL_PAD_CTRL_CROSS ||
							button.m_outKeyCode == CELL_PAD_CTRL_CIRCLE ||
							button.m_outKeyCode == CELL_PAD_CTRL_TRIANGLE ||
							button.m_outKeyCode == CELL_PAD_CTRL_SQUARE))
						))
					{
						any_button_pressed = true;
						break;
					}
				}
			}

			if (!any_button_pressed)
			{
				m_info.ignore_input = false;
			}
		}

		// Handle home menu if requested
		if (!is_vsh && !m_home_menu_open && Emu.IsRunning())
		{
			bool ps_button_pressed = false;

			for (usz i = 0; i < m_pads.size() && !ps_button_pressed; i++)
			{
				if (i > 0 && g_cfg.io.lock_overlay_input_to_player_one)
					break;

				const auto& pad = m_pads[i];

				if (!pad->is_connected())
					continue;

				// Check if an LDD pad pressed the PS button (bit 0 of the first button)
				// NOTE: Rock Band 3 doesn't seem to care about the len. It's always 0.
				if (pad->ldd /*&& pad->ldd_data.len >= 1 */&& !!(pad->ldd_data.button[0] & CELL_PAD_CTRL_LDD_PS))
				{
					ps_button_pressed = true;
					break;
				}

				for (const Button& button : pad->m_buttons)
				{
					if (button.m_offset == CELL_PAD_BTN_OFFSET_DIGITAL1 && button.m_outKeyCode == CELL_PAD_CTRL_PS && button.m_pressed)
					{
						ps_button_pressed = true;
						break;
					}
				}
			}

			// Make sure we call this function only once per button press
			if ((ps_button_pressed && !m_ps_button_pressed) || pad::g_home_menu_requested.exchange(false))
			{
				open_home_menu();
			}

			m_ps_button_pressed = ps_button_pressed;
		}

		// Handle paused emulation (if triggered by home menu).
		if (m_home_menu_open && g_cfg.misc.pause_during_home_menu)
		{
			// Reset resume control if the home menu is open
			m_resume_emulation_flag = false;
			m_mask_start_press_to_resume = 0;
			m_track_start_press_begin_timestamp = 0;

			// Update UI
			rsx::set_native_ui_flip();
			thread_ctrl::wait_for(33'000);
			continue;
		}

		if (m_resume_emulation_flag)
		{
			m_resume_emulation_flag = false;

			Emu.BlockingCallFromMainThread([]()
			{
				Emu.Resume();
			});
		}

		u64 pad_sleep = g_cfg.io.pad_sleep;

		if (Emu.GetStatus(false) == system_state::paused)
		{
			pad_sleep = std::max<u64>(pad_sleep, 30'000);

			u64 timestamp = get_system_time();
			u32 pressed_mask = 0;

			for (usz i = 0; i < m_pads.size(); i++)
			{
				const auto& pad = m_pads[i];

				if (!pad->is_connected())
					continue;

				for (const Button& button : pad->m_buttons)
				{
					if (button.m_offset == CELL_PAD_BTN_OFFSET_DIGITAL1 && button.m_outKeyCode == CELL_PAD_CTRL_START && button.m_pressed)
					{
						pressed_mask |= 1u << i;
						break;
					}
				}
			}

			m_mask_start_press_to_resume &= pressed_mask;

			if (!pressed_mask || timestamp - m_track_start_press_begin_timestamp >= 700'000)
			{
				m_track_start_press_begin_timestamp = timestamp;

				if (std::exchange(m_mask_start_press_to_resume, u32{umax}))
				{
					m_mask_start_press_to_resume = 0;
					m_track_start_press_begin_timestamp = 0;

					sys_log.success("Resuming emulation using the START button in a few seconds...");

					auto msg_ref = std::make_shared<atomic_t<u32>>(1);
					rsx::overlays::queue_message(localized_string_id::EMULATION_RESUMING, 2'000'000, msg_ref);

					m_resume_emulation_flag = true;

					for (u32 i = 0; i < 40; i++)
					{
						if (Emu.GetStatus(false) != system_state::paused)
						{
							// Abort if emulation has been resumed by other means
							m_resume_emulation_flag = false;
							msg_ref->release(0);
							break;
						}

						thread_ctrl::wait_for(50'000);
						rsx::set_native_ui_flip();
					}
				}
			}
		}
		else
		{
			// Reset resume control if caught a state of unpaused emulation
			m_mask_start_press_to_resume = 0;
			m_track_start_press_begin_timestamp = 0;
		}

		thread_ctrl::wait_for(pad_sleep);
	}

	stop_threads();
}

void pad_thread::InitLddPad(u32 handle, const u32* port_status)
{
	if (handle >= m_pads.size())
	{
		return;
	}

	static const input::product_info product = input::get_product_info(input::product_type::playstation_3_controller);

	auto& pad = m_pads[handle];
	pad->ldd = true;
	pad->Init
	(
		port_status ? *port_status : CELL_PAD_STATUS_CONNECTED | CELL_PAD_STATUS_ASSIGN_CHANGES | CELL_PAD_STATUS_CUSTOM_CONTROLLER,
		CELL_PAD_CAPABILITY_PS3_CONFORMITY,
		CELL_PAD_DEV_TYPE_LDD,
		CELL_PAD_PCLASS_TYPE_STANDARD,
		product.pclass_profile,
		product.vendor_id,
		product.product_id,
		50
	);

	input_log.notice("Pad %d: LDD, VID=0x%x, PID=0x%x, class_type=0x%x, class_profile=0x%x",
		handle, pad->m_vendor_id, pad->m_product_id, pad->m_class_type, pad->m_class_profile);

	num_ldd_pad++;
}

s32 pad_thread::AddLddPad()
{
	// Look for first null pad
	for (u32 i = 0; i < CELL_PAD_MAX_PORT_NUM; i++)
	{
		if (g_cfg_input.player[i]->handler == pad_handler::null && !m_pads[i]->ldd)
		{
			InitLddPad(i, nullptr);
			return i;
		}
	}

	return -1;
}

void pad_thread::UnregisterLddPad(u32 handle)
{
	auto& pad = ::at32(m_pads, handle);

	pad->ldd = false;
	pad->m_port_status &= ~CELL_PAD_STATUS_CONNECTED;
	pad->m_port_status |= CELL_PAD_STATUS_ASSIGN_CHANGES;

	num_ldd_pad--;
}

std::shared_ptr<PadHandlerBase> pad_thread::GetHandler(pad_handler type)
{
	switch (type)
	{
	case pad_handler::null:
		return std::make_shared<NullPadHandler>();
	case pad_handler::keyboard:
#ifdef ANDROID
		return std::make_shared<NullPadHandler>();
#else
		return std::make_shared<keyboard_pad_handler>();
#endif
	case pad_handler::ds3:
		return std::make_shared<ds3_pad_handler>();
	case pad_handler::ds4:
		return std::make_shared<ds4_pad_handler>();
	case pad_handler::dualsense:
		return std::make_shared<dualsense_pad_handler>();
	case pad_handler::skateboard:
		return std::make_shared<skateboard_pad_handler>();
	case pad_handler::move:
		return std::make_shared<ps_move_handler>();
#ifdef _WIN32
	case pad_handler::xinput:
		return std::make_shared<xinput_pad_handler>();
	case pad_handler::mm:
		return std::make_shared<mm_joystick_handler>();
#endif
#ifdef HAVE_SDL3
	case pad_handler::sdl:
		return std::make_shared<sdl_pad_handler>();
#endif
#ifdef HAVE_LIBEVDEV
	case pad_handler::evdev:
		return std::make_shared<evdev_joystick_handler>();
#endif
	}

	return nullptr;
}

void pad_thread::InitPadConfig(cfg_pad& cfg, pad_handler type, std::shared_ptr<PadHandlerBase>& handler)
{
	// We need to restore the original defaults first.
	cfg.restore_defaults();

	if (!handler)
	{
		handler = GetHandler(type);
	}

	ensure(!!handler);

	// Set and apply actual defaults depending on pad handler
	handler->init_config(&cfg);
}

extern bool send_open_home_menu_cmds();
extern void send_close_home_menu_cmds();
extern bool close_osk_from_ps_button();

void pad_thread::open_home_menu()
{
	// Check if the OSK is open and can be closed
	if (!close_osk_from_ps_button())
	{
		rsx::overlays::queue_message(get_localized_string(localized_string_id::CELL_OSK_DIALOG_BUSY));
		return;
	}

	if (auto manager = g_fxo->try_get<rsx::overlays::display_manager>())
	{
		if (m_home_menu_open.exchange(true))
		{
			return;
		}

		if (!send_open_home_menu_cmds())
		{
			m_home_menu_open = false;
			return;
		}

		input_log.notice("opening home menu...");

		const error_code result = manager->create<rsx::overlays::home_menu_dialog>()->show([this](s32 status)
		{
			input_log.notice("closing home menu with status %d", status);

			m_home_menu_open = false;

			send_close_home_menu_cmds();
		});

		(result ? input_log.error : input_log.notice)("opened home menu with result %d", s32{result});
	}
}
