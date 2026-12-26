/* Direct C ABI tests. Run with address and undefined behavior sanitizers in CI. */
#include "aisleflux.h"

#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { SIDE = 8, AREA = SIDE * SIDE, STEPS = 64 };

static uint32_t stream = 21801;
static uint32_t draw(void) {
    stream = 1664525u * stream + 1013904223u;
    return stream;
}

static void check_trace(uint16_t *data, int count, int32_t *stats) {
    int jobs = 0, waits = 0;
    for (int t = 0; t <= STEPS; t++) {
        uint16_t *now = data + 2 * count * t;
        int seen[AREA] = {0};
        for (int i = 0; i < count; i++) {
            int pos = now[2 * i];
            int goal = now[2 * i + 1];
            assert(pos < AREA && goal < AREA && pos != goal);
            assert(!seen[pos]);
            seen[pos] = 1;
            if (!t)
                continue;
            uint16_t *prev = now - 2 * count;
            int from = prev[2 * i];
            assert(abs(from / SIDE - pos / SIDE) + abs(from % SIDE - pos % SIDE) <= 1);
            waits += from == pos;
            jobs += pos == prev[2 * i + 1];
            assert((pos == prev[2 * i + 1]) == (goal != prev[2 * i + 1]));
            for (int j = 0; j < i; j++)
                assert(prev[2 * j] != pos || now[2 * j] != from);
        }
    }
    assert(stats[0] == STEPS && stats[1] == jobs && stats[3] == waits);
    assert(stats[4] >= stats[5] && stats[6] < count);
}

int main(void) {
    assert(af_version() == 1 && !af_graph_bytes(0) && !af_graph_bytes(AF_MAX_FREE + 1));
    uint32_t capacity = af_graph_bytes(AREA);
    Graph *g = malloc(capacity);
    State *s = malloc(af_state_bytes());
    assert(g && s);
    uint8_t floor[AREA];
    memset(floor, '.', sizeof(floor));
    assert(af_graph_init(g, capacity - 1, floor, SIDE, SIDE) == AF_SIZE);
    assert(af_graph_init(g, capacity, floor, UINT32_MAX, 1) == AF_SIZE);
    assert(af_graph_init(g, capacity, (const uint8_t *)".#.", 3, 1) == AF_DISCONNECTED);
    assert(af_graph_init(g, capacity, (const uint8_t *)"o.", 2, 1) == AF_TILES);
    assert(af_graph_init(g, capacity, floor, SIDE, SIDE) == AF_OK);
    assert(af_reset(g, s, AREA + 1, 0, AF_PIBT, NULL, NULL, 0) == AF_ROBOTS);
    assert(af_reset(g, s, 1, 0, -1, NULL, NULL, 0) == AF_POLICY);
    assert(af_reset(g, s, 3, 0, AF_NEURAL, NULL, NULL, 0) == AF_MODEL);
    int16_t parameters[AF_WEIGHTS] = {AF_MAX_WEIGHT + 1};
    assert(af_reset(g, s, 3, 0, AF_LINEAR, parameters, NULL, 0) == AF_MODEL);
    uint16_t invalid[] = {0, 1, 0, 2};
    assert(af_reset(g, s, 2, 0, AF_PIBT, NULL, invalid, 1) == AF_ASSIGNMENT);

    int trials = 0;
    for (int k = 0; k < 1024; k++) {
        int n = 0;
        for (int i = 0; i < AREA; i++) {
            floor[i] = draw() % 100 < 18 ? '#' : '.';
            n += floor[i] == '.';
        }
        int code = af_graph_init(g, capacity, floor, SIDE, SIDE);
        if (code == AF_DISCONNECTED)
            continue;
        assert(code == AF_OK);
        int count = 1 + (int)(draw() % (unsigned)n);
        for (int i = 0; i < AF_WEIGHTS; i++)
            parameters[i] = (int16_t)((int)(draw() % (2 * AF_MAX_WEIGHT + 1)) - AF_MAX_WEIGHT);
        uint32_t seed = draw();
        assert(af_reset(g, s, (uint32_t)count, seed, k % 5, parameters, NULL, k % 2) == AF_OK);
        assert(af_run(g, s, AF_MAX_STEPS + 1, NULL) == AF_HORIZON);
        assert(af_watch(s, count) == AF_ROBOTS);
        assert(af_watch(s, count - 1) == AF_OK);
        uint16_t *trace = malloc((size_t)(STEPS + 1) * 2 * count * sizeof(*trace));
        assert(trace);
        assert(af_run(g, s, STEPS, trace) == AF_OK);
        int32_t info[AF_INSPECT], stats[AF_STATS];
        af_inspect(s, info);
        int executed = 0;
        for (int j = 0; j < 5; j++)
            executed += info[j * (AF_INPUTS + 4) + 3];
        assert(executed == 1);
        af_stats(s, stats);
        check_trace(trace, count, stats);
        free(trace);
        trials++;
    }
    assert(trials > 300);
    free(g);
    free(s);
    printf("%d C ABI stress episodes passed\n", trials);
    return 0;
}
