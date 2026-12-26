let planner,
  signature = "";

self.onmessage = ({ data }) => {
  const { id, spec, rows, bytes, models, followOnly } = data;
  try {
    const key = rows.join("\n");
    if (!planner || key !== signature) {
      planner = new Engine(bytes, models, rows);
      signature = key;
    }
    function simulate(options) {
      planner.reset(options);
      const r = planner.run(options.ticks);
      const counts = verify(rows, options, r.frames);
      if (counts.jobs.at(-1) !== r.stats[1] || counts.waits.at(-1) !== r.stats[3]) {
        throw new Error("audit");
      }
      return { ...r, ...counts };
    }
    const current = simulate(spec);
    const result = { id, current };
    if (!followOnly) {
      const other = simulate({ ...spec, watch: -1, policy: spec.reference });
      result.other = { jobs: other.jobs, waits: other.waits };
    }
    const transfers = Object.values(current).map((a) => a.buffer);
    if (result.other) transfers.push(result.other.jobs.buffer, result.other.waits.buffer);
    self.postMessage(result, transfers);
  } catch (err) {
    self.postMessage({ id, error: err.message });
  }
};
