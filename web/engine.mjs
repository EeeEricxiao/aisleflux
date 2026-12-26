/** The browser and Node use exactly the same planner ABI and integer weights. */
export class Engine {
  constructor(bytes, models, rows) {
    const instance = new WebAssembly.Instance(new WebAssembly.Module(bytes));
    const e = (this.e = instance.exports);
    if (e.af_version() !== 1) throw new Error("Unsupported planner ABI");
    this.models = models;
    this.rows = rows.slice();
    const width = rows[0]?.length || 0;
    const height = rows.length;
    const map = rows.join("");
    const n = map.replaceAll("#", "").length;
    if (
      !width ||
      !height ||
      map.length > 16384 ||
      !e.af_graph_bytes(n) ||
      rows.some((r) => r.length !== width || /[^.#o]/.test(r))
    )
      throw new Error("layout");
    let end = e.__heap_base.value;
    const alloc = (length) => {
      const start = end;
      end += Math.ceil(length / 8) * 8;
      return start;
    };
    this.graph = alloc(e.af_graph_bytes(n));
    this.state = alloc(e.af_state_bytes());
    this.weights = alloc(296 * 2);
    this.statsPtr = alloc(10 * 4);
    this.infoPtr = alloc(5 * 36 * 4);
    this.scratch = alloc(Math.max(map.length, 4096 * 8));
    const pages = Math.ceil((end - e.memory.buffer.byteLength) / 65536);
    if (pages > 0) e.memory.grow(pages);
    this.mem = e.memory.buffer;
    new Uint8Array(this.mem, this.scratch, map.length).set(new TextEncoder().encode(map));
    const code = e.af_graph_init(this.graph, e.af_graph_bytes(n), this.scratch, width, height);
    if (code) throw new Error(code === 3 ? "disconnected" : code === 2 ? "stations" : "layout");
    this.free = n;
  }

  reset({ robots, seed, policy, drain = true, watch = -1, assignments = null }) {
    const p = ["pibt", "keep", "lane", "linear", "neural"].indexOf(policy);
    if (
      p < 0 ||
      !Number.isInteger(robots) ||
      robots < 1 ||
      robots > Math.min(this.free, 4096) ||
      !Number.isInteger(seed) ||
      seed < 0 ||
      seed > 4294967295 ||
      !Number.isInteger(watch) ||
      watch < -1 ||
      watch >= robots
    )
      throw new Error("options");
    this.robots = 0;
    if (p >= 3) {
      const w = this.models[policy];
      if (
        !w ||
        w.length !== (p === 3 ? 32 : 296) ||
        w.some((x) => !Number.isInteger(x) || Math.abs(x) > 2048)
      )
        throw new Error("weights");
      new Int16Array(this.mem, this.weights, w.length).set(w);
    }
    if (assignments) {
      if (
        Array.isArray(assignments) &&
        assignments.every((v) => Array.isArray(v) && v.length === 2)
      ) {
        assignments = assignments.flat();
      }
      if (
        assignments.length !== 2 * robots ||
        assignments.some((x) => !Number.isInteger(x) || x < 0 || x > 16383)
      )
        throw new Error("assignments");
      new Uint16Array(this.mem, this.scratch, assignments.length).set(assignments);
    }
    const status = this.e.af_reset(
      this.graph,
      this.state,
      robots,
      seed,
      p,
      p < 3 ? 0 : this.weights,
      assignments ? this.scratch : 0,
      drain ? 1 : 0
    );
    if (status || this.e.af_watch(this.state, watch)) throw new Error("reset");
    this.robots = robots;
    this.watch = watch;
    this.time = 0;
  }

  stats() {
    this.e.af_stats(this.state, this.statsPtr);
    return new Int32Array(this.mem, this.statsPtr, 10).slice();
  }

  run(ticks) {
    if (!this.robots || !Number.isInteger(ticks) || ticks < 0 || ticks + this.time > 65535)
      throw new Error("horizon");
    const stride = this.robots * 2;
    const frames = new Uint16Array((ticks + 1) * stride);
    const pair = new Uint16Array(this.mem, this.scratch, stride * 2);
    const info = new Int32Array(this.mem, this.infoPtr, 5 * 36);
    const decisions = this.watch < 0 ? null : new Int32Array(ticks * info.length);
    if (this.e.af_run(this.graph, this.state, 0, this.scratch)) throw new Error("snapshot");
    frames.set(pair.subarray(0, stride));
    for (let t = 0; t < ticks; ++t) {
      if (this.e.af_run(this.graph, this.state, 1, this.scratch)) throw new Error("step");
      frames.set(pair.subarray(stride), (t + 1) * stride);
      if (decisions) {
        this.e.af_inspect(this.state, this.infoPtr);
        decisions.set(info, t * info.length);
      }
    }
    this.time += ticks;
    return { frames, decisions, stats: this.stats() };
  }
}

/** Check every motion and job in a fresh seeded browser episode without WASM. */
export function verify(rows, spec, frames) {
  const { robots: n, seed, ticks } = spec;
  const width = rows[0].length;
  const tiles = rows.join("");
  const free = [],
    docks = [];
  for (let i = 0; i < tiles.length; ++i) {
    if (tiles[i] !== "#") free.push(i);
    if (tiles[i] === "o") docks.push(i);
  }
  const goals = docks.length ? docks : free.slice();
  const ordinal = new Int32Array(tiles.length).fill(-1);
  goals.forEach((tile, i) => {
    ordinal[tile] = i;
  });
  const mix = (value) => {
    let x = Math.imul(value ^ (value >>> 16), 0x7feb352d);
    x = Math.imul(x ^ (x >>> 15), 0x846ca68b);
    return (x ^ (x >>> 16)) >>> 0;
  };
  const goal = (id, job, pos) => {
    const hash = mix(
      seed ^ 0xe3271241 ^ Math.imul(id + 1, 0x9e3779b9) ^ Math.imul(job, 0x85ebca6b)
    );
    const omit = ordinal[pos];
    const pick = hash % (goals.length - Number(omit >= 0));
    return goals[pick + Number(omit >= 0 && pick >= omit)];
  };
  if (frames.length !== (ticks + 1) * n * 2) throw new Error("size");
  const owner = new Int32Array(tiles.length).fill(-1);
  const count = new Int32Array(n);
  const jobs = new Int32Array(ticks + 1);
  const waits = new Int32Array(ticks + 1);
  for (let id = 0; id < n; ++id) {
    const i = id + (mix(seed ^ Math.imul(id + 1, 0xc2b2ae35)) % (free.length - id));
    const pos = free[i];
    free[i] = free[id];
    if (frames[2 * id] !== pos || frames[2 * id + 1] !== goal(id, 0, pos)) throw new Error("start");
    owner[pos] = id;
  }
  const nextOwner = new Int32Array(tiles.length);
  for (let t = 1; t <= ticks; ++t) {
    nextOwner.fill(-1);
    jobs[t] = jobs[t - 1];
    waits[t] = waits[t - 1];
    for (let id = 0; id < n; ++id) {
      const q = (t * n + id) * 2;
      const a = frames[q - 2 * n],
        b = frames[q],
        g = frames[q - 2 * n + 1];
      const dy = Math.abs(Math.floor(a / width) - Math.floor(b / width));
      if (b >= tiles.length || tiles[b] === "#" || Math.abs((a % width) - (b % width)) + dy > 1)
        throw new Error("motion");
      if (nextOwner[b] !== -1) throw new Error("vertex");
      if (a !== b && owner[b] !== -1 && frames[(t * n + owner[b]) * 2] === a)
        throw new Error("swap");
      nextOwner[b] = id;
      if (a === b) ++waits[t];
      if (b === g) ++jobs[t];
      if (frames[q + 1] !== (b === g ? goal(id, ++count[id], b) : g)) throw new Error("job");
    }
    owner.set(nextOwner);
  }
  return { jobs, waits };
}
