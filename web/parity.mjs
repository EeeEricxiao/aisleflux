import { readFileSync } from "node:fs";
import { createHash } from "node:crypto";
import { strict as assert } from "node:assert";
import { Engine, verify } from "./engine.mjs";

const binary = readFileSync(process.argv[2]);
const { cases, models } = JSON.parse(readFileSync(process.argv[3], "utf8"));
const digest = (array) => createHash("sha256").update(array).digest("hex");
const wasm = new WebAssembly.Module(binary);
assert.deepEqual(WebAssembly.Module.imports(wasm), []);
let count = 0;
for (const test of cases) {
  const planner = new Engine(binary, models, test.rows);
  planner.reset(test);
  const r = planner.run(test.ticks);
  assert.equal(digest(r.frames), test.frames);
  assert.equal(digest(r.decisions), test.decisions);
  assert.deepEqual([...r.stats], test.stats);
  if (!test.assignments) {
    const a = verify(test.rows, test, r.frames);
    assert.equal(a.jobs.at(-1), r.stats[1]);
    assert.equal(a.waits.at(-1), r.stats[3]);
    const corrupted = r.frames.slice();
    corrupted[2 * test.robots] = 65535;
    assert.throws(() => verify(test.rows, test, corrupted), /motion/);
  }
  count += test.robots * test.ticks;
}
assert.throws(() => new Engine(binary, models, [".#."]), /disconnected/);
assert.throws(() => new Engine(binary, models, ["o."]), /stations/);
const g = new Engine(binary, models, ["..", ".."]);
assert.throws(() => g.reset({ robots: 5, policy: "pibt", seed: 0 }), /options/);
console.log(cases.length, "native/WASM episodes identical,", count, "transitions");
