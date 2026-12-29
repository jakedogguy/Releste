/*
 * releste_bridge.c — Ultra-fast headless C bridge around ccleste (PICO-8 Celeste Classic).
 *
 * Compiles as a shared library (libreleste.so) with zero external dependencies beyond libc/libm.
 * Keeps upstream assets/ccleste/celeste.c completely untouched while providing:
 *   - Direct deterministic room loading & fast stepping (100k+ steps/s)
 *   - Rich structured state extraction (player kinematics, active objects, 16x16 semantic grids)
 *   - Built-in headless 128x128 RGB software renderer with authentic PICO-8 palette + sprites
 *   - Snapshot save/restore for curriculum learning and replay verification
 */

#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#include "../assets/ccleste/tilemap.h"
#include "../assets/ccleste/celeste.c"

/* ---------- PICO-8 16-color palette (RGB) ---------- */
static const uint8_t P8_PALETTE[16][3] = {
    {  0,   0,   0}, /*  0 black       */
    { 29,  43,  83}, /*  1 dark-blue   */
    {126,  37,  83}, /*  2 dark-purple */
    {  0, 135,  81}, /*  3 dark-green  */
    {171,  82,  54}, /*  4 brown       */
    { 95,  87,  79}, /*  5 dark-grey   */
    {194, 195, 199}, /*  6 light-grey  */
    {255, 241, 232}, /*  7 white       */
    {255,   0,  77}, /*  8 red         */
    {255, 163,   0}, /*  9 orange      */
    {255, 236,  39}, /* 10 yellow      */
    {  0, 228,  54}, /* 11 green       */
    { 41, 173, 255}, /* 12 blue        */
    {131, 118, 156}, /* 13 lavender    */
    {255, 119, 168}, /* 14 pink        */
    {255, 204, 170}, /* 15 light-peach */
};

/* ---------- Runtime bridge state ---------- */
static uint8_t g_buttons = 0;
static bool g_render_enabled = false;
static uint8_t g_fb_idx[128 * 128];
static uint8_t g_gfx[128 * 64];
static bool g_gfx_loaded = false;
static uint8_t g_pal[16];
static int g_cam_x = 0;
static int g_cam_y = 0;

static inline void fb_pset(int x, int y, int c) {
    x -= g_cam_x;
    y -= g_cam_y;
    if ((unsigned)x < 128u && (unsigned)y < 128u) {
        g_fb_idx[y * 128 + x] = g_pal[c & 15];
    }
}

static void fb_rectfill(int x0, int y0, int x1, int y1, int c) {
    if (x0 > x1) { int t = x0; x0 = x1; x1 = t; }
    if (y0 > y1) { int t = y0; y0 = y1; y1 = t; }
    x0 -= g_cam_x; x1 -= g_cam_x;
    y0 -= g_cam_y; y1 -= g_cam_y;
    if (x1 < 0 || y1 < 0 || x0 >= 128 || y0 >= 128) return;
    if (x0 < 0) x0 = 0;
    if (y0 < 0) y0 = 0;
    if (x1 > 127) x1 = 127;
    if (y1 > 127) y1 = 127;
    uint8_t col = g_pal[c & 15];
    for (int y = y0; y <= y1; y++) {
        memset(&g_fb_idx[y * 128 + x0], col, (size_t)(x1 - x0 + 1));
    }
}

static void fb_circfill(int cx, int cy, int r, int c) {
    if (r < 0) return;
    for (int dy = -r; dy <= r; dy++) {
        for (int dx = -r; dx <= r; dx++) {
            if (dx * dx + dy * dy <= r * r + r) {
                fb_pset(cx + dx, cy + dy, c);
            }
        }
    }
}

static void fb_line(int x0, int y0, int x1, int y1, int c) {
    int dx = abs(x1 - x0), sx = x0 < x1 ? 1 : -1;
    int dy = -abs(y1 - y0), sy = y0 < y1 ? 1 : -1;
    int err = dx + dy;
    for (;;) {
        fb_pset(x0, y0, c);
        if (x0 == x1 && y0 == y1) break;
        int e2 = 2 * err;
        if (e2 >= dy) { err += dy; x0 += sx; }
        if (e2 <= dx) { err += dx; y0 += sy; }
    }
}

static void fb_spr(int sprite, int x, int y, int cols, int rows, int flipx, int flipy) {
    if (!g_gfx_loaded || sprite < 0 || sprite >= 128) return;
    int sx0 = (sprite % 16) * 8;
    int sy0 = (sprite / 16) * 8;
    int w = (cols > 0 ? cols : 1) * 8;
    int h = (rows > 0 ? rows : 1) * 8;
    for (int py = 0; py < h; py++) {
        int sy = sy0 + (flipy ? (h - 1 - py) : py);
        if ((unsigned)sy >= 64u) continue;
        for (int px = 0; px < w; px++) {
            int sx = sx0 + (flipx ? (w - 1 - px) : px);
            if ((unsigned)sx >= 128u) continue;
            uint8_t pix = g_gfx[sy * 128 + sx] & 15;
            if (pix != 0) { /* color 0 is transparent in PICO-8 */
                fb_pset(x + px, y + py, pix);
            }
        }
    }
}

static int releste_pico8_callback(CELESTE_P8_CALLBACK_TYPE calltype, ...) {
    va_list args;
    va_start(args, calltype);
    int ret = 0;

    switch (calltype) {
        case CELESTE_P8_BTN: {
            int b = va_arg(args, int);
            ret = (b >= 0 && b < 6) ? ((g_buttons >> b) & 1) : 0;
            break;
        }
        case CELESTE_P8_MGET: {
            int tx = va_arg(args, int);
            int ty = va_arg(args, int);
            if ((unsigned)tx < 128u && (unsigned)ty < 64u) {
                ret = tilemap_data[ty * 128 + tx];
            } else {
                ret = 0;
            }
            break;
        }
        case CELESTE_P8_FGET: {
            int t = va_arg(args, int);
            int f = va_arg(args, int);
            if ((unsigned)t < 128u && (unsigned)f < 8u) {
                ret = (tile_flags[t] & (1 << f)) != 0;
            } else {
                ret = 0;
            }
            break;
        }
        case CELESTE_P8_PAL: {
            int a = va_arg(args, int);
            int b = va_arg(args, int);
            if (g_render_enabled) {
                g_pal[a & 15] = (uint8_t)(b & 15);
            }
            break;
        }
        case CELESTE_P8_PAL_RESET: {
            for (int i = 0; i < 16; i++) g_pal[i] = (uint8_t)i;
            break;
        }
        case CELESTE_P8_CAMERA: {
            int x = va_arg(args, int);
            int y = va_arg(args, int);
            g_cam_x = x;
            g_cam_y = y;
            break;
        }
        case CELESTE_P8_RECTFILL: {
            int x0 = va_arg(args, int);
            int y0 = va_arg(args, int);
            int x1 = va_arg(args, int);
            int y1 = va_arg(args, int);
            int c  = va_arg(args, int);
            if (g_render_enabled) fb_rectfill(x0, y0, x1, y1, c);
            break;
        }
        case CELESTE_P8_CIRCFILL: {
            int x = va_arg(args, int);
            int y = va_arg(args, int);
            int r = va_arg(args, int);
            int c = va_arg(args, int);
            if (g_render_enabled) fb_circfill(x, y, r, c);
            break;
        }
        case CELESTE_P8_LINE: {
            int x0 = va_arg(args, int);
            int y0 = va_arg(args, int);
            int x1 = va_arg(args, int);
            int y1 = va_arg(args, int);
            int c  = va_arg(args, int);
            if (g_render_enabled) fb_line(x0, y0, x1, y1, c);
            break;
        }
        case CELESTE_P8_SPR: {
            int sprite = va_arg(args, int);
            int x      = va_arg(args, int);
            int y      = va_arg(args, int);
            int cols   = va_arg(args, int);
            int rows   = va_arg(args, int);
            int flipx  = va_arg(args, int);
            int flipy  = va_arg(args, int);
            if (g_render_enabled) fb_spr(sprite, x, y, cols, rows, flipx, flipy);
            break;
        }
        case CELESTE_P8_MAP: {
            int mx   = va_arg(args, int);
            int my   = va_arg(args, int);
            int tx   = va_arg(args, int);
            int ty   = va_arg(args, int);
            int mw   = va_arg(args, int);
            int mh   = va_arg(args, int);
            int mask = va_arg(args, int);
            if (g_render_enabled) {
                for (int dy = 0; dy < mh; dy++) {
                    for (int dx = 0; dx < mw; dx++) {
                        int sx = mx + dx;
                        int sy = my + dy;
                        if ((unsigned)sx < 128u && (unsigned)sy < 64u) {
                            int tile = tilemap_data[sy * 128 + sx];
                            if (tile > 0 && (mask == 0 || (tile_flags[tile] & mask))) {
                                fb_spr(tile, tx + dx * 8, ty + dy * 8, 1, 1, 0, 0);
                            }
                        }
                    }
                }
            }
            break;
        }
        case CELESTE_P8_MUSIC:
        case CELESTE_P8_SFX:
        case CELESTE_P8_PRINT:
        default:
            break;
    }

    va_end(args);
    return ret;
}

/* ---------- Exported C ABI for Python ctypes ---------- */

#ifdef _WIN32
#define RELESTE_API __declspec(dllexport)
#else
#define RELESTE_API
#endif

typedef struct {
    float player_x;
    float player_y;
    float spd_x;
    float spd_y;
    float rem_x;
    float rem_y;
    float dash_target_x;
    float dash_target_y;
    int32_t djump;
    int32_t max_djump;
    int32_t dash_time;
    int32_t grace;
    int32_t jbuffer;
    int32_t facing;          /* -1 left, +1 right */
    int32_t on_ground;
    int32_t wall_left;
    int32_t wall_right;
    int32_t player_alive;    /* 1 if OBJ_PLAYER active */
    int32_t player_spawning; /* 1 if OBJ_PLAYER_SPAWN active */
    int32_t room_x;
    int32_t room_y;
    int32_t level_idx;       /* 0..30 (31=title) */
    int32_t deaths;
    int32_t got_fruit_count;
    int32_t has_key;
    int32_t has_dashed;
    int32_t will_restart;
    int32_t frames;
    int32_t freeze;
    int32_t num_active_objs;
} RelesteState;

RELESTE_API void releste_load_gfx(const uint8_t *indices_128x64) {
    if (!indices_128x64) return;
    memcpy(g_gfx, indices_128x64, sizeof(g_gfx));
    g_gfx_loaded = true;
}

RELESTE_API void releste_init(uint32_t seed) {
    for (int i = 0; i < 16; i++) g_pal[i] = (uint8_t)i;
    g_buttons = 0;
    g_cam_x = 0;
    g_cam_y = 0;
    Celeste_P8_set_call_func(releste_pico8_callback);
    Celeste_P8_set_rndseed(seed);
    Celeste_P8_init();
}

static OBJ* find_player_obj(void) {
    for (int i = 0; i < MAX_OBJECTS; i++) {
        if (objects[i].active && objects[i].type == OBJ_PLAYER) {
            return &objects[i];
        }
    }
    return NULL;
}

static bool has_player_spawn_obj(void) {
    for (int i = 0; i < MAX_OBJECTS; i++) {
        if (objects[i].active && objects[i].type == OBJ_PLAYER_SPAWN) {
            return true;
        }
    }
    return false;
}

/*
 * Jump directly to level_idx in [0..30], resetting counters and advancing
 * through the initial PLAYER_SPAWN jump-in animation so the agent starts
 * immediately in full control.
 */
RELESTE_API int releste_load_room(int level_idx, uint32_t seed) {
    if (level_idx < 0) level_idx = 0;
    if (level_idx > 30) level_idx = 30;

    releste_init(seed);

    for (int i = 0; i < FRUIT_COUNT; i++) got_fruit[i] = false;
    frames = 0;
    seconds = 0;
    minutes = 0;
    deaths = 0;
    music_timer = 0;
    start_game = false;
    has_key = false;
    has_dashed = false;
    will_restart = false;
    delay_restart = 0;
    freeze = 0;
    shake = 0;
    /* Double-dash unlocks after collecting the big chest in level 21 (2200m). */
    max_djump = (level_idx >= 22) ? 2 : 1;

    int rx = level_idx % 8;
    int ry = level_idx / 8;
    load_room(rx, ry);

    /* Fast-forward through PLAYER_SPAWN animation (typically ~25 frames). */
    g_buttons = 0;
    for (int f = 0; f < 90; f++) {
        if (find_player_obj() != NULL) break;
        Celeste_P8_update();
    }
    return (find_player_obj() != NULL) ? 1 : 0;
}

/*
 * Step the simulation by `frame_skip` frames with the given 6-bit button mask:
 *   bit 0: LEFT, bit 1: RIGHT, bit 2: UP, bit 3: DOWN, bit 4: JUMP, bit 5: DASH
 * Returns early if the player dies or changes room so events are never missed.
 */
RELESTE_API int releste_step(uint8_t buttons_mask, int frame_skip) {
    if (frame_skip < 1) frame_skip = 1;
    g_buttons = buttons_mask & 0x3F;

    int start_level = level_index();
    int start_deaths = deaths;
    int steps_taken = 0;

    for (int i = 0; i < frame_skip; i++) {
        Celeste_P8_update();
        steps_taken++;
        if (level_index() != start_level || deaths != start_deaths || will_restart) {
            break;
        }
    }
    return steps_taken;
}

/*
 * Wait out any room-transition spawn animation (when agent advances to next room).
 */
RELESTE_API int releste_wait_for_spawn(int max_frames) {
    g_buttons = 0;
    int waited = 0;
    while (waited < max_frames && find_player_obj() == NULL) {
        Celeste_P8_update();
        waited++;
    }
    return (find_player_obj() != NULL) ? 1 : 0;
}

RELESTE_API void releste_get_state(RelesteState *out) {
    memset(out, 0, sizeof(*out));
    out->room_x = room.x;
    out->room_y = room.y;
    out->level_idx = level_index();
    out->deaths = deaths;
    out->max_djump = max_djump;
    out->has_key = has_key ? 1 : 0;
    out->has_dashed = has_dashed ? 1 : 0;
    out->will_restart = will_restart ? 1 : 0;
    out->frames = frames;
    out->freeze = freeze;

    int fruit_cnt = 0;
    for (int i = 0; i < FRUIT_COUNT; i++) {
        if (got_fruit[i]) fruit_cnt++;
    }
    out->got_fruit_count = fruit_cnt;

    int active_cnt = 0;
    for (int i = 0; i < MAX_OBJECTS; i++) {
        if (objects[i].active) active_cnt++;
    }
    out->num_active_objs = active_cnt;
    out->player_spawning = has_player_spawn_obj() ? 1 : 0;

    OBJ *p = find_player_obj();
    if (p != NULL) {
        out->player_alive = 1;
        out->player_x = p->x;
        out->player_y = p->y;
        out->spd_x = p->spd.x;
        out->spd_y = p->spd.y;
        out->rem_x = p->rem.x;
        out->rem_y = p->rem.y;
        out->dash_target_x = p->dash_target.x;
        out->dash_target_y = p->dash_target.y;
        out->djump = p->djump;
        out->dash_time = p->dash_time;
        out->grace = p->grace;
        out->jbuffer = p->jbuffer;
        out->facing = p->flip_x ? -1 : 1;

        int hx = (int)p->x + p->hitbox.x;
        int hy = (int)p->y + p->hitbox.y;
        int hw = p->hitbox.w;
        int hh = p->hitbox.h;
        out->on_ground  = solid_at(hx, hy + 1, hw, hh) ? 1 : 0;
        out->wall_left  = solid_at(hx - 1, hy, hw, hh) ? 1 : 0;
        out->wall_right = solid_at(hx + 1, hy, hw, hh) ? 1 : 0;
    }
}

/*
 * Fill a 6-channel 16x16 float32 semantic grid representing the current room:
 *   ch 0: solid terrain & fake walls / solid fall_floors / platforms
 *   ch 1: ice tiles (no wall-jump / slippery)
 *   ch 2: spikes (tiles 17, 27, 43, 59)
 *   ch 3: helpful interactables (springs, active balloons, moving platforms, clouds)
 *   ch 4: objectives & collectibles (strawberries, fly_fruit, key, chest, big_chest, flag)
 *   ch 5: player position (soft 1.0 at player tile)
 */
RELESTE_API void releste_get_semantic_grid(float *out_6x16x16) {
    memset(out_6x16x16, 0, sizeof(float) * 6 * 16 * 16);

    float *ch_solid = out_6x16x16 + 0 * 256;
    float *ch_ice   = out_6x16x16 + 1 * 256;
    float *ch_spike = out_6x16x16 + 2 * 256;
    float *ch_help  = out_6x16x16 + 3 * 256;
    float *ch_goal  = out_6x16x16 + 4 * 256;
    float *ch_play  = out_6x16x16 + 5 * 256;

    /* 1. Static tilemap for current room */
    for (int ty = 0; ty < 16; ty++) {
        for (int tx = 0; tx < 16; tx++) {
            int tile = tile_at(tx, ty);
            int idx = ty * 16 + tx;
            if (tile > 0 && tile < 128) {
                if (tile_flags[tile] & 1) ch_solid[idx] = 1.0f;
                if (tile_flags[tile] & 16) ch_ice[idx] = 1.0f;
                if (tile == 17 || tile == 27 || tile == 43 || tile == 59) {
                    ch_spike[idx] = 1.0f;
                }
            }
        }
    }

    /* 2. Dynamic active objects */
    for (int i = 0; i < MAX_OBJECTS; i++) {
        OBJ *o = &objects[i];
        if (!o->active) continue;

        int cx = (int)((o->x + 4.0f) / 8.0f);
        int cy = (int)((o->y + 4.0f) / 8.0f);
        if (cx < 0) cx = 0; else if (cx > 15) cx = 15;
        if (cy < 0) cy = 0; else if (cy > 15) cy = 15;
        int idx = cy * 16 + cx;

        switch (o->type) {
            case OBJ_PLAYER:
                ch_play[idx] = 1.0f;
                break;
            case OBJ_FALL_FLOOR:
                if (o->state == 0) ch_solid[idx] = 0.8f;
                else if (o->state == 1) ch_solid[idx] = 0.4f;
                break;
            case OBJ_FAKE_WALL:
                ch_solid[idx] = 0.6f;
                ch_goal[idx] = 0.5f;
                break;
            case OBJ_PLATFORM:
                ch_solid[idx] = 0.9f;
                ch_help[idx] = 0.8f;
                if (cx + 1 < 16) {
                    ch_solid[cy * 16 + cx + 1] = 0.9f;
                    ch_help[cy * 16 + cx + 1] = 0.8f;
                }
                break;
            case OBJ_SPRING:
                if (o->hide_for <= 0) ch_help[idx] = 1.0f;
                break;
            case OBJ_BALLOON:
                if (o->timer <= 0) ch_help[idx] = 1.0f;
                break;
            case OBJ_FRUIT:
            case OBJ_FLY_FRUIT:
            case OBJ_KEY:
            case OBJ_CHEST:
            case OBJ_BIG_CHEST:
            case OBJ_FLAG:
                ch_goal[idx] = 1.0f;
                break;
            default:
                break;
        }
    }
}

/*
 * Render current frame to 128x128x3 uint8 RGB buffer (no SDL/X11 required).
 */
RELESTE_API void releste_render_rgb(uint8_t *out_rgb_128x128x3) {
    memset(g_fb_idx, 0, sizeof(g_fb_idx));
    g_cam_x = 0;
    g_cam_y = 0;
    g_render_enabled = true;
    int saved_freeze = freeze;
    freeze = 0; /* ensure we still draw during hitstop frames for crisp replays */
    Celeste_P8_draw();
    freeze = saved_freeze;
    g_render_enabled = false;

    for (int i = 0; i < 128 * 128; i++) {
        const uint8_t *rgb = P8_PALETTE[g_fb_idx[i] & 15];
        out_rgb_128x128x3[i * 3 + 0] = rgb[0];
        out_rgb_128x128x3[i * 3 + 1] = rgb[1];
        out_rgb_128x128x3[i * 3 + 2] = rgb[2];
    }
}

RELESTE_API size_t releste_state_size(void) {
    return Celeste_P8_get_state_size();
}

RELESTE_API void releste_save_state(void *buf) {
    Celeste_P8_save_state(buf);
}

RELESTE_API void releste_load_state(const void *buf) {
    Celeste_P8_load_state(buf);
}
