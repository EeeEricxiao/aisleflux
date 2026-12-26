#ifndef AISLEFLUX_H
#define AISLEFLUX_H

#include <stdint.h>

#if defined(__wasm__)
#define AF_API __attribute__((visibility("default")))
#elif defined(_WIN32)
#define AF_API __declspec(dllexport)
#else
#define AF_API __attribute__((visibility("default")))
#endif

enum {
    AF_MAX_TILES = 16384,
    AF_MAX_FREE = 10000,
    AF_MAX_ROBOTS = 4096,
    AF_MAX_STEPS = 65535,
    AF_INPUTS = 32,
    AF_HIDDEN = 8,
    AF_WEIGHTS = AF_INPUTS * (AF_HIDDEN + 1) + AF_HIDDEN,
    AF_WEIGHT_SCALE = 256,
    AF_MAX_WEIGHT = 2048,
    AF_STATS = 10,
    AF_INSPECT = 5 * (AF_INPUTS + 4),
};

enum af_policy { AF_PIBT, AF_KEEP, AF_LANE, AF_LINEAR, AF_NEURAL };
enum af_error {
    AF_OK,
    AF_SIZE,
    AF_TILES,
    AF_DISCONNECTED,
    AF_ROBOTS,
    AF_ASSIGNMENT,
    AF_POLICY,
    AF_HORIZON,
    AF_MODEL,
    AF_ARGUMENT,
};

/* Opaque objects. Allocate 8-byte-aligned memory in the caller. A Graph is immutable
 * after construction and may be shared across threads. Each State belongs to one
 * caller and must stay paired with its Graph for the entire run. */
typedef struct af_graph Graph;
typedef struct af_state State;

AF_API uint32_t af_version(void);
AF_API uint32_t af_graph_bytes(uint32_t free_count);
AF_API uint32_t af_state_bytes(void);

/* tiles: width * height bytes in row-major order. '#' walls, '.' floor, 'o' stations.
 * With no explicit stations, all floor cells are stations. */
AF_API int af_graph_init(Graph *g, uint32_t capacity, const uint8_t *tiles, uint32_t width,
                         uint32_t height);

/* assignments may be NULL for seeded starts and first jobs. Otherwise, supply
 * 2 * count entries [start, goal, ...] as zero-based row-major tile indices.
 * weights: 32 (linear) or 296 (neural) signed Q8 integers, NULL for heuristics.
 * drain: 1 for dead-end corridor priority, 0 for plain PIBT ordering. */
AF_API int af_reset(const Graph *g, State *s, uint32_t count, uint32_t seed, int policy,
                    const int16_t *weights, const uint16_t *assignments, int drain);

/* trajectory may be NULL. Otherwise it receives (steps + 1) * count * 2 entries
 * [position, goal, ...], including the current frame. */
AF_API int af_run(const Graph *g, State *s, uint32_t steps, uint16_t *trajectory);
AF_API void af_stats(const State *s, int32_t out[AF_STATS]);

/* Optional decision trace. Before af_run set a 0-based robot index (-1 disables).
 * After a tick, read north, east, south, west, wait rows. Each row contains tile
 * (-1 for a wall), availability at proposal time, integer score, executed flag,
 * then 32 Q5 features. A reserved cell can be legal geometrically but unavailable. */
AF_API int af_watch(State *s, int robot);
AF_API void af_inspect(const State *s, int32_t out[AF_INSPECT]);

#endif
