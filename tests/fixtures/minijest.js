// A tiny stand-in for jest, for offline tests: runs test files that use describe / test / expect
// and writes jest's JSON report (--json --outputFile=F). Supports -t <regex> and file arguments.
const fs = require("fs"), path = require("path");
const args = process.argv.slice(2);
let out = null, pattern = null; const files = [];
for (let i = 0; i < args.length; i++) {
  const a = args[i];
  if (a.startsWith("--outputFile=")) out = a.slice(13);
  else if (a === "-t") pattern = new RegExp(args[++i]);
  else if (!a.startsWith("--")) files.push(a);
}
function find(dir) {
  return fs.readdirSync(dir, { withFileTypes: true }).flatMap(e => e.name === "node_modules" || e.name.startsWith(".") ? [] :
    e.isDirectory() ? find(path.join(dir, e.name)) : /\.test\.js$/.test(e.name) ? [path.join(dir, e.name)] : []);
}
const targets = (files.length ? files : find(".")).map(f => path.resolve(f));
const results = []; let failedAny = false;
for (const file of targets) {
  const tests = [], stack = [];
  global.describe = (name, fn) => { stack.push(name); fn(); stack.pop(); };
  global.test = global.it = (name, fn) => tests.push({ full: [...stack, name].join(" "), title: name, anc: [...stack], fn });
  global.expect = v => ({ toBe: w => { if (!Object.is(v, w)) throw new Error(`expected ${w}, received ${v}`); },
                         toEqual: w => { if (JSON.stringify(v) !== JSON.stringify(w)) throw new Error(`expected ${JSON.stringify(w)}`); } });
  let loadError = null;
  try { delete require.cache[file]; require(file); } catch (e) { loadError = e; }
  const assertions = loadError ? [] : tests.map(t => {
    if (pattern && !pattern.test(t.full)) return { fullName: t.full, title: t.title, ancestorTitles: t.anc, status: "pending", failureMessages: [] };
    try { t.fn(); return { fullName: t.full, title: t.title, ancestorTitles: t.anc, status: "passed", failureMessages: [] }; }
    catch (e) { return { fullName: t.full, title: t.title, ancestorTitles: t.anc, status: "failed", failureMessages: [String(e)] }; }
  });
  const failed = loadError || assertions.some(a => a.status === "failed");
  failedAny = failedAny || failed;
  results.push({ name: file, status: failed ? "failed" : "passed", message: loadError ? `Test suite failed to run\n${loadError}` : "",
                 assertionResults: assertions });
}
if (out) fs.writeFileSync(out, JSON.stringify({ success: !failedAny, testResults: results }));
for (const r of results) for (const a of r.assertionResults) console.log(`${a.status.toUpperCase()} ${a.fullName}`);
process.exit(failedAny ? 1 : 0);
