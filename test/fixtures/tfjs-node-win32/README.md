# Mock `@tensorflow/tfjs-node` install trees (win32, plus one healthy Linux tree)

Synthetic post-install trees for `@tensorflow/tfjs-node@4.22.0`: mostly the shape it has **on Windows**, i.e. what `installTensorflowAddon()` in `polyfill.ts` is meant to repair, plus one healthy Linux (`posix-shaped`) tree that must stay untouched and silent. They exist so the repair logic can be exercised on Linux without Windows, Wine, or network.

**These trees are not loadable.** `tfjs_binding.node`, `tensorflow.dll` and `libtensorflow.so.*` are short text placeholders, and `dist/index.js` throws. Only names, nesting and the presence/absence of files are faithful. Nothing here can be `require()`d or `dlopen()`ed, and no test does either.

## Derivation: what a real win32 install contains

Sources read in the installed package (`node_modules/.pnpm/@tensorflow+tfjs-node@4.22.0_*/node_modules/@tensorflow/tfjs-node/`), not from memory. Line numbers refer to that copy of 4.22.0.

Install order on Windows, from `package.json` `scripts.install` = `node scripts/install.js`:

1. npm unpacks the tfjs-node tarball. It contains `package.json`, `dist/`, `scripts/`, `src/`, `binding.gyp`, `README.md`, but **no `lib/` and no `deps/`**. (Evidence: in the Linux install here, `lib/napi-v8/tfjs_binding.node` is dated Oct 22 2024, the prebuilt artifact date, while the containing directories are dated at install time.)
2. `scripts/install.js:206-213` — `run()`: if `deps/lib/tensorflow.dll` is missing, `cleanDeps()` (`:128-133`) wipes and recreates `deps/`, then `downloadLibtensorflow(build)`.
3. `install.js:144-145` — the libtensorflow zip (`.../cpu-windows-x86_64-2.9.1.zip`, url built at `:113`) is downloaded and unpacked into `deps/` by `resources.downloadAndUnpackResource`.
4. `install.js:150-159` — if the zip was flat, `deps/lib/tensorflow.dll` does not exist yet, so a flat `deps/tensorflow.dll` is renamed into `deps/lib/tensorflow.dll`, after `ensureDir(depsLibPath)`.
5. `install.js:183` — `node-pre-gyp install --fallback-to-build` downloads the prebuilt addon tarball and unpacks it into `module_path` with `strip: 1` (`@mapbox/node-pre-gyp/lib/install.js`: `const to = opts.module_path` … `tar.extract({ cwd: to, strip: 1 })`), giving `lib/napi-v8/tfjs_binding.node`.
6. `install.js:188-196` — on win32 only, `node scripts/deps-stage.js symlink <modulePath>` runs. `scripts/deps-stage.js:56-71` symlinks `deps/lib/tensorflow.dll` to `<modulePath>/tensorflow.dll` (relative link, `:62-65`) and falls back to a copy when symlinking fails (`:66-70`).
7. `install.js:197` — `revertAddonName()` restores `binary` in `package.json`.

The broken state this fix targets is step 6 not having happened while steps 1-5 did. Two concrete paths to that: `install.js:184-187` calls `process.exit(1)` when node-pre-gyp fails, so the staging call at `:190` never runs; and a postinstall skipped entirely (`--ignore-scripts`) or killed after the addon was unpacked leaves the same shape.

| Path (relative to the package dir) | Created by | Notes |
| --- | --- | --- |
| `package.json` | npm tarball | `binary.module_path` = `./lib/napi-v{napi_build_version}`; `deps-constants.js:20-22` turns it into `lib/napi-v<process.versions.napi>`; install.js `:69-77` temporarily overwrites `binary.package_name` and `:79-83` reverts it |
| `dist/`, `scripts/`, `src/`, `binding.gyp` | npm tarball | no `lib/`, no `deps/` in the published package |
| `deps/` | `install.js:132` (`cleanDeps`) or `:140` (`ensureDir`) | emptied on every install where the DLL is missing (`:206-213`) |
| `deps/lib/tensorflow.dll` | libtensorflow zip, with `install.js:157-158` for a flat zip | the source the fix copies from; name comes from `deps-constants.js:67-68` (win32 branch) |
| `deps/lib/tensorflow_framework.dll` | never on win32 | `deps-constants.js:69` and `:72` set both framework names to `''` on win32 |
| `deps/include/…`, `deps/LICENSE`, `deps/THIRD_PARTY_TF_C_LICENSES` | libtensorflow zip | never read by the fix; omitted from the fixtures |
| `lib/napi-v8/tfjs_binding.node` | step 5 (node-pre-gyp, `install.js:183`) | when the prebuilt addon is used, the tarball holds exactly `napi-v8/tfjs_binding.node` (`build-and-upload-windows-addon.bat:10`); `strip: 1` places it at `lib/napi-v8/` because `module_path` is `./lib/napi-v8`. A locally built addon lands in `lib/napi-v${process.versions.napi}` instead |
| `lib/napi-v8/tensorflow.dll` | step 6 (`deps-stage.js:56-71`, called from `install.js:190`) | symlink into `../deps/lib/tensorflow.dll`, copy fallback; **this is the file missing in the broken state** |

Four things worth knowing when reading the fix:

- There is no platform check: the fix keys on whether any candidate dir holds `tensorflow.dll`. A Linux tree (`deps/lib/libtensorflow.so.2.9.1`, no `.dll` anywhere) makes it return quietly, which is the intended behaviour and what `posix-shaped` guards.
- `lib/napi-v8` is not a Windows signal. The Linux install on this machine has the same directory and the same `tfjs_binding.node`, so the fix cannot use directory shape to tell the platforms apart.
- Google stopped publishing Windows prebuilts after `napi-v8` (3.18.0), so an install that downloads the prebuilt addon has exactly `lib/napi-v8/tfjs_binding.node`. A locally built addon lands in `lib/napi-v${process.versions.napi}` instead, which is why the fix scans `lib/` for every `napi-v*` dir and copies into each one that holds a binding, instead of hardcoding a version.
- The scan needs `lib/` to exist. A package dir without `lib/` is a real state (pnpm with build scripts blocked, offline install, failed postinstall), so the scan is wrapped and returns quietly; `no-lib` guards that.

Not verified (no network used): which libtensorflow zip layouts actually ship. `install.js:150-159` handles both a flat `tensorflow.dll` and a `lib/tensorflow.dll`, so the fixtures assume only the end state `deps/lib/tensorflow.dll`.

## Scenarios

| Scenario | Tree (relative to the package dir) | Expected outcome |
| --- | --- | --- |
| `broken` | `lib/napi-v8/tfjs_binding.node`, `deps/lib/tensorflow.dll`, no `lib/napi-v8/tensorflow.dll` | the primary repair: one copy from `deps/lib` into `lib/napi-v8` |
| `healthy` | `broken` plus `lib/napi-v8/tensorflow.dll` | nothing to do; the file must not be rewritten (test compares inode, mtime and bytes) |
| `stale-napi` | bindings in `lib/napi-v8` and `lib/napi-v10`, DLL only in `deps/lib` | every dir holding a binding is repaired, so both get a byte-equal `tensorflow.dll`, and no other file appears |
| `stale-only-v10` | binding only in `lib/napi-v10`, DLL only in `deps/lib` | the repair lands in `lib/napi-v10`; `lib/napi-v8` must not be created |
| `no-deps` | `lib/napi-v8/tfjs_binding.node`, no `deps/` | returns without throwing and without creating anything |
| `posix-shaped` | `lib/napi-v8/tfjs_binding.node`, `deps/lib/libtensorflow.so.2.9.1`, no `.dll` anywhere | healthy Linux tree: no copy, and no bytes on stdout or stderr |
| `no-lib` | only `package.json` and `dist/index.js`: no `lib/`, no `deps/` | blocked postinstall: no throw (a `readdirSync` on the missing `lib/` must not escape), nothing created, no output |

Every scenario also gets `package.json` and a placeholder `dist/index.js` (the `main` target, so `require.resolve` has something real to return) and a `manifest.json` **next to** the package dir recording provenance. `manifest.json` is generator metadata and is not part of a real install.

## Generate

```sh
node test/fixtures/gen-win32-tree.mjs              # all scenarios
node test/fixtures/gen-win32-tree.mjs broken       # one scenario
node test/fixtures/gen-win32-tree.mjs --out /tmp/x --force
```

Output goes to `/tmp/opencode/tfjs-node-win32/<scenario>/node_modules/@tensorflow/tfjs-node/` by default (not checked in; the trees are regenerated, never committed). `--force` deletes and rebuilds a scenario dir, and refuses if that dir has no `manifest.json`, i.e. if this generator did not create it.

## Test

`package.json` has no test runner — `pnpm test` is `tsc --noEmit`. The suite uses Node's built-in `node:test` and runs through `ts-node` (already a devDependency):

```sh
npx ts-node test/install-tensorflow-addon.test.ts
```

`npx tsc --noEmit` typechecks the same file and covers it in the repo-wide check.

## How the test reaches a fixture without editing `polyfill.ts`

`installTensorflowAddon()` resolves its own target through `eval('require.resolve("@tensorflow/tfjs-node")')`, and a fixture cannot win that lookup: the real package is in `./node_modules`, so `NODE_PATH` and module aliases lose to the parent-directory lookup. The test therefore patches `Module._resolveFilename` for that one request for the duration of a single call (`with_pkg_dir()` in the test), then restores it. Nothing global survives a test.

A cleaner seam, left for a later step (the tests keep using the resolver patch for now), is an optional option object whose default preserves today's behaviour:

```diff
-export function installTensorflowAddon() {
+export function installTensorflowAddon(options: { pkg_dir?: string } = {}) {
   let path = eval('require("path")')
   let fs = eval('require("fs")')
 
   // resolve the package directory of @tensorflow/tfjs-node
   let pkg_dir: string
-  try {
-    pkg_dir = eval('require.resolve("@tensorflow/tfjs-node")')
-  } catch (error) {
-    // tfjs-node is not installed
-    return
+  if (options.pkg_dir) {
+    pkg_dir = options.pkg_dir
+  } else {
+    try {
+      pkg_dir = eval('require.resolve("@tensorflow/tfjs-node")')
+    } catch (error) {
+      // tfjs-node is not installed
+      return
+    }
   }
```

## Provenance

- Derived from the installed `@tensorflow/tfjs-node@4.22.0` (`scripts/install.js`, `scripts/deps-constants.js`, `scripts/deps-stage.js`, `scripts/build-and-upload-windows-addon.bat`, `package.json`) and `@mapbox/node-pre-gyp@1.0.9` (`lib/install.js`).
- Fixture introduced for `bbf3ee9` "patch: auto fix the bug of missing tensorflow.dll"; `tensorflow-helpers` 2.0.2.
- Generated on 2026-11-16 on Linux x86_64, Node v24.22.1. That Node reports `process.versions.napi` = 10, so `lib/napi-v10` is the running-napi dir here; the fixtures use `napi-v8` and `napi-v10` explicitly so the cases do not depend on the Node version.
