#include "aisleflux.h"

#include <stddef.h>

#ifdef __wasm__
/* The freestanding build has no host imports, including libc. */
void *memset(void *dst, int c, size_t n) {
    for (size_t i = 0; i < n; i++)
        ((uint8_t *)dst)[i] = (uint8_t)c;
    return dst;
}
void *memcpy(void *dst, const void *src, size_t n) {
    for (size_t i = 0; i < n; i++)
        ((uint8_t *)dst)[i] = ((const uint8_t *)src)[i];
    return dst;
}
#else
#include <string.h>
#endif

enum {
    NORTH,
    EAST,
    SOUTH,
    WEST,
    WAIT,
    CELLS = AF_MAX_FREE + 1,
    ROW = AF_INPUTS + 4,
    Q = 32,
    UNIT = Q * AF_WEIGHT_SCALE,
    FRONT_BONUS = 1 << 24,
};

static const int dx[5] = {0, 1, 0, -1, 0};
static const int dy[5] = {-1, 0, 1, 0, 0};

/* Internal cell and agent ids start at one. Zero denotes wall or no agent. */
typedef struct {
    uint16_t to[5], tile, station;
    uint16_t spur, outward, inward;
    uint8_t degree;
    int8_t lane[4];
} Cell;

struct af_graph {
    Cell cell[CELLS];
    uint16_t index[AF_MAX_TILES], stations[CELLS];
    uint16_t entrance[CELLS];
    uint32_t n, area, n_stations, n_spurs;
    uint16_t distance[];
};

typedef struct {
    uint16_t pos, goal, next, origin_distance, jobs, age, drought;
    uint8_t last, choice;
} Robot;

typedef struct {
    int16_t x, y, occupancy, waits;
} Signal;

typedef struct {
    uint16_t robot;
    uint8_t remaining, directions[5];
} Frame;

struct af_state {
    Robot robots[AF_MAX_ROBOTS + 1];
    Frame stack[AF_MAX_ROBOTS];
    uint16_t order[AF_MAX_ROBOTS], finished[AF_MAX_ROBOTS];
    uint16_t occupied[CELLS], reserved[CELLS];
    Signal signal[CELLS];
    uint8_t demand[CELLS];
    uint32_t count, seed;
    int policy, watched, drain;
    uint16_t load[CELLS];
    int16_t weights[AF_WEIGHTS];
    int32_t stats[AF_STATS], inspect[AF_INSPECT];
};

enum { TICKS, JOBS, PROGRESS, WAITS, INHERITANCES, BACKTRACKS, PEAK_DEPTH, MAX_AGE, WORK, BLOCKED };

uint32_t af_version(void) {
    return 1;
}
uint32_t af_graph_bytes(uint32_t n) {
    if (n < 2 || n > AF_MAX_FREE)
        return 0;
    return (uint32_t)(sizeof(Graph) + (n + 1) * (n + 1) * sizeof(uint16_t));
}
uint32_t af_state_bytes(void) {
    return (uint32_t)sizeof(State);
}

static const uint16_t *distances(const Graph *g, uint16_t goal) {
    return g->distance + (g->n + 1) * goal;
}

/* A spur is a maximal non-branching path from a leaf to (but excluding)
 * its first junction. A line with no junction offers no passing bay. */
static void find_spurs(Graph *g) {
    for (uint16_t tip = 1; tip <= g->n; ++tip) {
        if (g->cell[tip].degree != 1)
            continue;
        uint16_t prev = 0, here = tip;
        while (here && g->cell[here].degree < 3) {
            Cell *c = &g->cell[here];
            uint16_t next = 0;
            for (int d = 0; d < 4; ++d)
                if (c->to[d] && c->to[d] != prev)
                    next = c->to[d];
            c->inward = prev;
            c->outward = next;
            prev = here;
            here = next;
        }
        if (!here)
            continue;
        uint16_t spur = (uint16_t)++g->n_spurs;
        g->entrance[spur] = prev;
        for (uint16_t c = prev; c; c = g->cell[c].inward)
            g->cell[c].spur = spur;
    }
}

int af_graph_init(Graph *g, uint32_t capacity, const uint8_t *tiles, uint32_t width,
                  uint32_t height) {
    if (!g || !tiles || !width || !height || width > AF_MAX_TILES / height ||
        capacity < sizeof(Graph))
        return AF_SIZE;
    memset(g, 0, sizeof(Graph));
    g->area = width * height;
    for (uint32_t i = 0; i < g->area; ++i) {
        if (tiles[i] == '#')
            continue;
        if (tiles[i] != '.' && tiles[i] != 'o')
            return AF_TILES;
        if (g->n == AF_MAX_FREE)
            return AF_SIZE;
        uint16_t id = (uint16_t)++g->n;
        g->index[i] = id;
        g->cell[id].tile = (uint16_t)i;
        if (tiles[i] == 'o') {
            g->stations[++g->n_stations] = id;
            g->cell[id].station = (uint16_t)g->n_stations;
        }
    }
    if (g->n < 2 || capacity < af_graph_bytes(g->n))
        return AF_SIZE;
    if (g->n_stations == 1)
        return AF_TILES;
    if (!g->n_stations) {
        g->n_stations = g->n;
        for (uint16_t a = 1; a <= g->n; ++a)
            g->stations[a] = g->cell[a].station = a;
    }

    for (uint16_t a = 1; a <= g->n; ++a) {
        Cell *c = &g->cell[a];
        uint32_t i = c->tile, x = i % width, y = i / width;
        c->to[NORTH] = y ? g->index[i - width] : 0;
        c->to[EAST] = x + 1 < width ? g->index[i + 1] : 0;
        c->to[SOUTH] = y + 1 < height ? g->index[i + width] : 0;
        c->to[WEST] = x ? g->index[i - 1] : 0;
        c->to[WAIT] = a;
        c->lane[NORTH] = (x & 1) ? 1 : -1;
        c->lane[SOUTH] = -c->lane[NORTH];
        c->lane[EAST] = (y & 1) ? 1 : -1;
        c->lane[WEST] = -c->lane[EAST];
        for (int d = 0; d < 4; d++)
            c->degree += (c->to[d] != 0);
    }
    find_spurs(g);
    /* Every possible goal gets an immutable reverse BFS table. Unused rows
     * in station-only maps remain untouched. Queue length checks connectivity. */
    uint16_t queue[AF_MAX_FREE];
    for (uint32_t k = 1; k <= g->n_stations; k++) {
        uint16_t goal = g->stations[k];
        uint16_t *dist = g->distance + goal * (g->n + 1);
        memset(dist, 0xff, (g->n + 1) * sizeof(*dist));
        uint32_t tail = 0;
        queue[tail++] = goal;
        dist[goal] = 0;
        for (uint32_t head = 0; head < tail; ++head) {
            uint16_t a = queue[head];
            for (int d = 0; d < 4; ++d) {
                uint16_t b = g->cell[a].to[d];
                if (b && dist[b] == UINT16_MAX) {
                    dist[b] = (uint16_t)(dist[a] + 1);
                    queue[tail++] = b;
                }
            }
        }
        if (tail != g->n)
            return AF_DISCONNECTED;
    }
    return AF_OK;
}

/* Randomness is indexed, never consumed by search. A robot's kth assignment
 * is invariant to how quickly that robot or any other robot finishes work. */
static uint32_t mix(uint32_t x) {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    return x ^ (x >> 16);
}

static void assign(const Graph *g, State *s, uint32_t agent) {
    Robot *r = &s->robots[agent];
    uint16_t omit = g->cell[r->pos].station;
    uint32_t draw = mix(s->seed ^ 0xe3271241u ^ (agent * 0x9e3779b9u) ^ (r->jobs * 0x85ebca6bu));
    uint32_t j = 1 + draw % (g->n_stations - (omit != 0));
    if (omit && j >= omit)
        j++;
    r->goal = g->stations[j];
    r->origin_distance = distances(g, r->goal)[r->pos];
}

int af_reset(const Graph *g, State *s, uint32_t count, uint32_t seed, int policy,
             const int16_t *weights, const uint16_t *assignments, int drain) {
    if (!g || !s)
        return AF_ARGUMENT;
    if (!count || count > g->n || count > AF_MAX_ROBOTS)
        return AF_ROBOTS;
    if (policy < AF_PIBT || policy > AF_NEURAL)
        return AF_POLICY;
    memset(s, 0, sizeof(*s));
    s->count = count;
    s->seed = seed;
    s->policy = policy;
    s->drain = drain && g->n_spurs;

    if (policy >= AF_LINEAR) {
        if (!weights)
            return AF_MODEL;
        int n = policy == AF_LINEAR ? AF_INPUTS : AF_WEIGHTS;
        for (int i = 0; i < n; i++) {
            if (weights[i] < -AF_MAX_WEIGHT || weights[i] > AF_MAX_WEIGHT)
                return AF_MODEL;
            s->weights[i] = weights[i];
        }
    }

    uint16_t pool[AF_MAX_FREE];
    if (!assignments)
        for (uint16_t j = 0; j < g->n; j++)
            pool[j] = (uint16_t)(j + 1);
    for (uint32_t j = 0; j < count; j++) {
        uint16_t id = (uint16_t)(j + 1);
        s->order[j] = id;
        Robot *r = &s->robots[id];
        r->last = WAIT;
        if (assignments) {
            uint16_t a = assignments[2 * j], b = assignments[2 * j + 1];
            if (a >= g->area || b >= g->area || a == b)
                return AF_ASSIGNMENT;
            r->pos = g->index[a];
            r->goal = g->index[b];
            if (!r->pos || s->occupied[r->pos] || !g->cell[r->goal].station)
                return AF_ASSIGNMENT;
            r->origin_distance = distances(g, r->goal)[r->pos];
        } else {
            uint32_t i = j + mix(seed ^ (id * 0xc2b2ae35u)) % (g->n - j);
            r->pos = pool[i];
            pool[i] = pool[j];
            assign(g, s, id);
        }
        s->occupied[r->pos] = id;
    }
    return AF_OK;
}

static int min_i(int a, int b) {
    return a < b ? a : b;
}

static void features(const Graph *g, const State *s, const Robot *r, int d, int inherited,
                     int16_t f[AF_INPUTS]) {
    uint16_t a = r->pos, b = g->cell[a].to[d];
    const Cell *src = &g->cell[a], *dst = &g->cell[b];
    const uint16_t *dist = distances(g, r->goal);
    const Signal *sig = &s->signal[b];
    const Robot *other = &s->robots[s->occupied[b]];
    int moving = d != WAIT;
    int occupied = moving && s->occupied[b];
    int opposing = 0;
    if (occupied) {
        const uint16_t *od = distances(g, other->goal);
        opposing = od[a] < od[b];
    }
    int exits = 0, open = 0, filled = 0;
    for (int j = 0; j < 4; j++) {
        uint16_t c = dst->to[j];
        int shorter = dist[c] < dist[b];
        exits += shorter;
        open += shorter && !s->occupied[c];
        filled += s->occupied[c] != 0;
    }
    uint16_t ahead = dst->to[d];
    uint16_t left = dst->to[(d + 3) & 3], right = dst->to[(d + 1) & 3];
    int vx = dx[d], vy = dy[d];
    const Signal *far = &s->signal[ahead];

    f[0] = Q;
    f[1] = (int16_t)((dist[a] - dist[b]) * Q);
    f[2] = !moving * Q;
    f[3] = (moving && d == r->last) * Q;
    f[4] = (moving && r->last != WAIT && (d ^ 2) == r->last) * Q;
    f[5] = (b == r->goal) * Q;
    f[6] = (dist[a] <= 3) * Q;
    f[7] = inherited * Q;
    f[8] = occupied * Q;
    f[9] = opposing * Q;
    f[10] = (occupied && other->last == d) * Q;
    f[11] = (occupied && other->last == WAIT) * Q;
    f[12] = dst->degree * 8;
    f[13] = filled * 8;
    f[14] = exits * 8;
    f[15] = open * 8;
    f[16] = (int16_t)(s->demand[b] * 8);
    f[17] = (moving && ahead && !s->occupied[ahead]) * Q;
    f[18] = (moving && dist[ahead] < dist[b]) * Q;
    f[19] = (int16_t)(moving ? src->lane[d] * Q : 0);
    f[20] = (moving && !left) * Q;
    f[21] = (moving && !right) * Q;
    f[22] = (moving && s->occupied[left]) * Q;
    f[23] = (moving && s->occupied[right]) * Q;
    f[24] = (int16_t)(sig->x * vx + sig->y * vy);
    f[25] = (int16_t)(sig->y * vx - sig->x * vy);
    f[26] = sig->occupancy;
    f[27] = sig->waits;
    f[28] = (int16_t)(far->x * vx + far->y * vy);
    f[29] = moving ? far->occupancy : 0;
    f[30] = (int16_t)(min_i(8, r->drought) * 4);
    f[31] = (int16_t)(min_i(32, dist[a]));
}

/* Inputs use 32 units per one. Parameters use 256. The K=8 inner loop is
 * intentionally contiguous for auto-vectorization. A bound of 2048 on all
 * parameters keeps accumulators and the final lexicographic bonus in int32. */
static int learned(const State *s, const int16_t f[AF_INPUTS]) {
    const int16_t *w = s->weights;
    int score = 0;
    for (int i = 0; i < AF_INPUTS; ++i)
        score += f[i] * w[i];
    if (s->policy == AF_NEURAL) {
        int z[AF_HIDDEN] = {0};
        w += AF_INPUTS;
        for (int i = 0; i < AF_INPUTS; ++i) {
            for (int j = 0; j < AF_HIDDEN; ++j)
                z[j] += f[i] * w[j];
            w += AF_HIDDEN;
        }
        for (int j = 0; j < AF_HIDDEN; ++j) {
            int v = z[j] > 0 ? min_i(z[j] / AF_WEIGHT_SCALE, 2 * Q) : 0;
            score += w[j] * v;
        }
    }
    return score;
}

static int allowed(const State *s, uint16_t a, uint16_t b) {
    if (s->reserved[b])
        return 0;
    uint16_t occupant = s->occupied[b];
    return !occupant || s->robots[occupant].next != a;
}

/* Rank proposals once per robot. Feasibility is rechecked after every return
 * from a descendant, because even a failed branch may reserve more cells. */
static void rank_actions(const Graph *g, State *s, Frame *frame, uint16_t id, int inherited) {
    const Robot *r = &s->robots[id];
    uint16_t a = r->pos;
    const Cell *c = &g->cell[a];
    const uint16_t *dist = distances(g, r->goal);
    uint32_t key = s->seed ^ (id * 0x239b961bu) ^ ((uint32_t)s->stats[TICKS] * 0xab0e9789u);
    int watch = s->watched == id;
    int front = s->order[0] == id;
    int scores[5];
    uint32_t ties[5];
    int size = 0;
    frame->robot = id;
    for (int d = 0; d < 5; d++) {
        uint16_t b = c->to[d];
        if (!b) {
            if (watch)
                s->inspect[ROW * d] = -1;
            continue;
        }
        int available = allowed(s, a, b);
        if (!available && !watch)
            continue;
        int delta = dist[a] - dist[b];
        int score = delta * UNIT;
        int16_t f[AF_INPUTS];
        if (s->policy >= AF_LINEAR || watch)
            features(g, s, r, d, inherited, f);
        if (s->policy >= AF_LINEAR) {
            score += learned(s, f);
        } else if (s->policy != AF_PIBT && d != WAIT) {
            if (!s->occupied[b])
                score += 1024;
            if (d == r->last)
                score += 512;
            if (s->policy == AF_LANE)
                score += 2048 * c->lane[d];
        }

        /* Drain a crowded spur outward. A single occupant can service its job.
         * Keep the exit clear of casual traffic, even in a failed push chain. */
        uint16_t incoming = g->cell[b].spur;
        if (s->drain && c->spur) {
            int prefer = s->load[c->spur] > 1 ? b == c->outward : delta > 0;
            if (prefer)
                score += FRONT_BONUS;
        } else if (s->drain && incoming &&
                   (s->load[incoming] || g->cell[r->goal].spur != incoming)) {
            score -= FRONT_BONUS;
        } else if (front && delta > 0)
            score += FRONT_BONUS;
        if (watch) {
            int32_t *row = s->inspect + d * ROW;
            row[0] = g->cell[b].tile;
            row[1] = available;
            row[2] = score;
            for (int j = 0; j < AF_INPUTS; j++)
                row[j + 4] = f[j];
        }
        if (!available)
            continue;
        uint32_t tie = mix(key ^ ((uint32_t)d * 0x9e3779b9u));
        int j = size++;
        while (j > 0 && (scores[j - 1] > score || (scores[j - 1] == score && ties[j - 1] > tie))) {
            scores[j] = scores[j - 1];
            ties[j] = ties[j - 1];
            frame->directions[j] = frame->directions[j - 1];
            --j;
        }
        scores[j] = score;
        ties[j] = tie;
        frame->directions[j] = (uint8_t)d;
    }
    frame->remaining = (uint8_t)size;
}

/* Iterative PIBT. A free destination or a closed rotation commits the entire
 * tentative chain. A stuck child waits and the parent resumes its ranked list.
 * Stack depth cannot exceed the number of robots: only unassigned robots push. */
static void propose(const Graph *g, State *s, uint16_t root) {
    int depth = 0;
    rank_actions(g, s, &s->stack[0], root, 0);
    for (;;) {
        Frame *frame = &s->stack[depth];
        Robot *r = &s->robots[frame->robot];
        uint16_t a = r->pos;
        int pushed = 0;
        while (frame->remaining) {
            uint8_t d = frame->directions[--frame->remaining];
            uint16_t b = g->cell[a].to[d];
            if (!allowed(s, a, b))
                continue;
            r->next = b;
            r->choice = d;
            s->reserved[b] = frame->robot;
            uint16_t child = s->occupied[b];
            if (!child || s->robots[child].next)
                return;
            ++depth;
            s->stats[INHERITANCES]++;
            if (depth > s->stats[PEAK_DEPTH])
                s->stats[PEAK_DEPTH] = depth;
            rank_actions(g, s, &s->stack[depth], child, 1);
            pushed = 1;
            break;
        }
        if (pushed)
            continue;
        r->next = a;
        r->choice = WAIT;
        s->reserved[a] = frame->robot;
        if (depth == 0)
            return;
        s->stats[BACKTRACKS]++;
        --depth;
        s->robots[s->stack[depth].robot].next = 0;
    }
}

static void prepare(const Graph *g, State *s) {
    if (s->watched)
        memset(s->inspect, 0, sizeof(s->inspect));
    if (s->policy < AF_LINEAR && !s->watched)
        return;
    memset(s->demand, 0, g->n + 1);
    for (uint32_t id = 1; id <= s->count; id++) {
        const Robot *r = &s->robots[id];
        const uint16_t *dist = distances(g, r->goal);
        const Cell *c = &g->cell[r->pos];
        for (int j = 0; j < 4; ++j) {
            uint16_t q = c->to[j];
            s->demand[q] += (dist[q] < dist[r->pos]);
        }
    }
}

static void step(const Graph *g, State *s) {
    prepare(g, s);
    if (s->drain) {
        for (uint32_t k = 1; k <= g->n_spurs; k++) {
            int n = 0;
            for (uint16_t a = g->entrance[k]; a; a = g->cell[a].inward)
                n += s->occupied[a] != 0;
            s->load[k] = (uint16_t)n;
        }
        for (uint32_t k = 1; k <= g->n_spurs; k++) {
            if (!s->load[k])
                continue;
            for (uint16_t a = g->entrance[k]; a; a = g->cell[a].inward) {
                uint16_t id = s->occupied[a];
                if (id && !s->robots[id].next)
                    propose(g, s, id);
            }
        }
    }
    for (uint32_t i = 0; i < s->count; i++) {
        uint16_t id = s->order[i];
        if (!s->robots[id].next)
            propose(g, s, id);
    }

    /* A decaying vector field, measured at departure cells. Decay signed values
     * toward zero using C99 division so native and WebAssembly builds agree. */
    for (uint32_t a = 1; a <= g->n; ++a) {
        Signal *p = &s->signal[a];
        p->x = (int16_t)(7 * p->x / 8);
        p->y = (int16_t)(7 * p->y / 8);
        p->occupancy = (int16_t)(7 * p->occupancy / 8);
        p->waits = (int16_t)(7 * p->waits / 8);
    }
    memset(s->occupied, 0, (g->n + 1) * sizeof(*s->occupied));
    uint32_t active = 0, done = 0;
    for (uint32_t i = 0; i < s->count; i++) {
        uint16_t id = s->order[i];
        Robot *r = &s->robots[id];
        const uint16_t *dist = distances(g, r->goal);
        uint16_t a = r->pos, b = r->next;
        uint8_t d = r->choice;
        int delta = dist[a] - dist[b];
        if (i == 0 && delta <= 0)
            s->stats[BLOCKED]++;
        if (s->watched == id)
            s->inspect[d * ROW + 3] = 1;
        s->stats[PROGRESS] += delta;
        s->stats[WAITS] += (a == b);
        Signal *p = &s->signal[a];
        p->x += (int16_t)(4 * dx[d]);
        p->y += (int16_t)(4 * dy[d]);
        p->occupancy += 4;
        p->waits += 4 * (d == WAIT);
        r->pos = b;
        r->last = d;
        r->next = 0;
        s->reserved[b] = 0;
        s->occupied[b] = id;
        r->age++;
        r->drought = delta > 0 ? 0 : (uint16_t)(r->drought + 1);
        if (r->age > s->stats[MAX_AGE])
            s->stats[MAX_AGE] = r->age;
        if (b == r->goal) {
            ++r->jobs;
            r->age = 0;
            s->stats[JOBS]++;
            s->stats[WORK] += r->origin_distance;
            assign(g, s, id);
            s->finished[done++] = id;
        } else {
            s->order[active++] = id;
        }
    }
    /* Stable partition implements oldest-job-first order without sorting. */
    memcpy(s->order + active, s->finished, done * sizeof(*s->order));
    s->stats[TICKS]++;
}

static void snapshot(const Graph *g, const State *s, uint16_t *out) {
    for (uint32_t id = 1; id <= s->count; id++) {
        const Robot *r = &s->robots[id];
        *out++ = g->cell[r->pos].tile;
        *out++ = g->cell[r->goal].tile;
    }
}

int af_run(const Graph *g, State *s, uint32_t steps, uint16_t *out) {
    if (!g || !s || !s->count)
        return AF_ARGUMENT;
    if (steps > AF_MAX_STEPS - (uint32_t)s->stats[TICKS])
        return AF_HORIZON;
    if (out)
        snapshot(g, s, out);
    for (uint32_t i = 0; i < steps; i++) {
        step(g, s);
        if (out) {
            out += 2 * s->count;
            snapshot(g, s, out);
        }
    }
    return AF_OK;
}

void af_stats(const State *s, int32_t out[AF_STATS]) {
    memcpy(out, s->stats, sizeof(s->stats));
}

int af_watch(State *s, int robot) {
    if (robot < -1 || robot >= (int)s->count)
        return AF_ROBOTS;
    s->watched = robot + 1;
    memset(s->inspect, 0, sizeof(s->inspect));
    return AF_OK;
}
void af_inspect(const State *s, int32_t out[AF_INSPECT]) {
    memcpy(out, s->inspect, sizeof(s->inspect));
}
