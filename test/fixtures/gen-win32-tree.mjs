#!/usr/bin/env node
/**
 * Generate mock post-install trees for `@tensorflow/tfjs-node`: mostly the
 * shape it has on Windows, i.e. what `installTensorflowAddon()` (polyfill.ts)
 * is meant to repair, plus one healthy Linux (`posix-shaped`) tree so the fix
 * can be shown to stay silent when there is no `tensorflow.dll`.
 *
 * The trees are NOT loadable: `tfjs_binding.node` and `tensorflow.dll` are
 * short text placeholders. Only names and nesting are faithful. See
 * `test/fixtures/tfjs-node-win32/README.md` for the script-line derivation.
 *
 * Usage:
 *   node test/fixtures/gen-win32-tree.mjs [--out <dir>] [--force] [scenario ...]
 *
 * With no scenario names all scenarios are generated. Default --out is
 * /tmp/opencode/tfjs-node-win32.
 */
import fs from 'node:fs'
import path from 'node:path'
import { fileURLToPath } from 'node:url'

/** Package metadata copied from the installed @tensorflow/tfjs-node@4.22.0. */
let PACKAGE_JSON = {
  name: '@tensorflow/tfjs-node',
  version: '4.22.0',
  main: 'dist/index.js',
  scripts: { install: 'node scripts/install.js' },
  binary: {
    module_name: 'tfjs_binding',
    module_path: './lib/napi-v{napi_build_version}',
    host: 'https://storage.googleapis.com/tf-builds/pre-built-binary',
    remote_path: './napi-v{napi_build_version}/{version}/',
    napi_versions: [3, 4, 5, 6, 7, 8],
  },
}

/** Text placeholders. Nothing loads them; the bytes only need to be compareable. */
function binding_placeholder(scenario) {
  return `PLACEHOLDER tfjs_binding.node (scenario: ${scenario}) - not a loadable addon\n`
}

function dll_placeholder(scenario) {
  return `PLACEHOLDER tensorflow.dll (scenario: ${scenario}) - not a real DLL\n`
}

function deps_placeholder(scenario, file) {
  if (file === 'tensorflow.dll') return dll_placeholder(scenario)
  return `PLACEHOLDER ${file} (scenario: ${scenario}) - not a real shared library\n`
}

/**
 * Compact spec. `napi_dirs` (optional) maps a lib/napi-v* directory to the
 * files it holds; `deps_lib_files` lists what deps/lib holds. On win32 that is
 * `tensorflow.dll` (from the libtensorflow zip plus install.js:151-158); a
 * healthy Linux tree instead holds `libtensorflow.so.2.9.1`. `note` overrides
 * the manifest note when the scenario needs a specific explanation.
 */
export let SCENARIOS = {
  /**
   * The state the fix repairs: the binding is unpacked, the libtensorflow DLL
   * is staged in deps/lib, but deps-stage.js never linked it next to the
   * binding (install.js:189-195 did not run / failed silently).
   */
  broken: {
    napi_dirs: { 'napi-v8': ['tfjs_binding.node'] },
    deps_lib_files: ['tensorflow.dll'],
  },
  /** Already staged: correct tree, the fix must be a no-op. */
  healthy: {
    napi_dirs: { 'napi-v8': ['tfjs_binding.node', 'tensorflow.dll'] },
    deps_lib_files: ['tensorflow.dll'],
  },
  /**
   * Two binding dirs: v8 and v10 both hold a binding, the DLL only in
   * deps/lib. Every binding dir is a copy target, so both must be repaired.
   */
  'stale-napi': {
    napi_dirs: {
      'napi-v8': ['tfjs_binding.node'],
      'napi-v10': ['tfjs_binding.node'],
    },
    deps_lib_files: ['tensorflow.dll'],
  },
  /**
   * Only a v10 binding dir exists, no v8: what a Windows install looks like
   * when the addon was built locally on a newer Node (Google stopped
   * publishing win32 prebuilts after napi-v8/3.18.0). The repair must land in
   * v10 and must not invent a lib/napi-v8.
   */
  'stale-only-v10': {
    napi_dirs: { 'napi-v10': ['tfjs_binding.node'] },
    deps_lib_files: ['tensorflow.dll'],
  },
  /**
   * Partial / blocked postinstall: the addon was unpacked (node-pre-gyp run
   * by hand, or a step that ran before the deps download) but no libtensorflow
   * staging exists, so deps/ is absent. Must return quietly, not throw.
   */
  'no-deps': {
    napi_dirs: { 'napi-v8': ['tfjs_binding.node'] },
  },
  /**
   * Healthy Linux install: the binding is present, deps/lib holds a .so and
   * there is no tensorflow.dll anywhere. Must stay completely silent - this
   * is the guard against the old cross-platform warning.
   */
  'posix-shaped': {
    napi_dirs: { 'napi-v8': ['tfjs_binding.node'] },
    deps_lib_files: ['libtensorflow.so.2.9.1'],
    platform_modelled: 'linux-x86_64 (healthy)',
  },
  /**
   * Blocked postinstall with no lib/ at all: the package dir exists but neither
   * the addon nor deps/ was ever unpacked (pnpm with build scripts blocked,
   * offline install, failed postinstall). The fix scans lib/, so it must not
   * assume the directory exists.
   */
  'no-lib': {
    note: 'Blocked postinstall: the package dir has neither lib/ nor deps/ (e.g. pnpm with build scripts blocked). installTensorflowAddon() must return quietly instead of throwing ENOENT.',
    platform_modelled: 'any (blocked postinstall)',
  },
}

function write_file(file, content) {
  fs.mkdirSync(path.dirname(file), { recursive: true })
  fs.writeFileSync(file, content)
}

function list_files(dir) {
  let out = []
  for (let entry of fs.readdirSync(dir, { withFileTypes: true })) {
    let full = path.join(dir, entry.name)
    if (entry.isDirectory()) {
      for (let nested of list_files(full)) {
        out.push(path.join(entry.name, nested))
      }
    } else {
      out.push(entry.name)
    }
  }
  return out.sort()
}

/**
 * Materialise one scenario. Returns the package directory
 * (<out>/<scenario>/node_modules/@tensorflow/tfjs-node).
 */
export function generate(options) {
  let { scenario, out, force } = options
  let spec = SCENARIOS[scenario]
  if (!spec) {
    throw new Error(
      `Unknown scenario "${scenario}". Known: ${Object.keys(SCENARIOS).join(', ')}`,
    )
  }

  let scenario_dir = path.join(out, scenario)
  let pkg_dir = path.join(
    scenario_dir,
    'node_modules',
    '@tensorflow',
    'tfjs-node',
  )

  if (fs.existsSync(scenario_dir)) {
    let manifest_file = path.join(scenario_dir, 'manifest.json')
    if (!force) {
      throw new Error(
        `${scenario_dir} already exists; pass --force to regenerate it`,
      )
    }
    if (!fs.existsSync(manifest_file)) {
      // Refuse to delete a directory this generator did not create.
      throw new Error(
        `${scenario_dir} has no manifest.json, refusing to remove it`,
      )
    }
    fs.rmSync(scenario_dir, { recursive: true, force: true })
  }

  write_file(path.join(pkg_dir, 'package.json'), JSON.stringify(PACKAGE_JSON, null, 2) + '\n')
  // `main` target: only present so require.resolve() can return a real file.
  write_file(
    path.join(pkg_dir, 'dist', 'index.js'),
    '// PLACEHOLDER - the mock tree cannot be required, only stat()ed.\n' +
      "throw new Error('placeholder tfjs-node package, not loadable')\n",
  )

  for (let [napi_dir, files] of Object.entries(spec.napi_dirs || {})) {
    for (let file of files) {
      let content =
        file === 'tfjs_binding.node'
          ? binding_placeholder(scenario)
          : dll_placeholder(scenario)
      write_file(path.join(pkg_dir, 'lib', napi_dir, file), content)
    }
  }

  for (let file of spec.deps_lib_files || []) {
    write_file(
      path.join(pkg_dir, 'deps', 'lib', file),
      deps_placeholder(scenario, file),
    )
  }

  let manifest = {
    scenario,
    generated_by: 'test/fixtures/gen-win32-tree.mjs',
    generated_at: new Date().toISOString(),
    placeholder: true,
    loadable: false,
    note:
      spec.note ||
      'Mock @tensorflow/tfjs-node post-install tree: names and nesting only, every binary is a text placeholder.',
    package: '@tensorflow/tfjs-node@4.22.0',
    platform_modelled: spec.platform_modelled || 'win32-x86_64',
    provenance: {
      derived_from:
        'installed @tensorflow/tfjs-node@4.22.0 scripts/install.js, scripts/deps-constants.js, scripts/deps-stage.js, scripts/build-and-upload-windows-addon.bat',
      fixture_introduced_in: 'bbf3ee9 (installTensorflowAddon)',
      upstream_napi_versions: [3, 4, 5, 6, 7, 8],
    },
    files: list_files(pkg_dir),
  }
  write_file(
    path.join(scenario_dir, 'manifest.json'),
    JSON.stringify(manifest, null, 2) + '\n',
  )

  return pkg_dir
}

function main(argv) {
  let out = '/tmp/opencode/tfjs-node-win32'
  let force = false
  let names = []
  for (let i = 0; i < argv.length; i++) {
    let arg = argv[i]
    if (arg === '--out') {
      out = path.resolve(argv[++i])
    } else if (arg.startsWith('--out=')) {
      out = path.resolve(arg.slice('--out='.length))
    } else if (arg === '--force') {
      force = true
    } else if (arg === '--help' || arg === '-h') {
      console.log('usage: node gen-win32-tree.mjs [--out <dir>] [--force] [scenario ...]')
      console.log('scenarios: ' + Object.keys(SCENARIOS).join(', '))
      return
    } else if (arg.startsWith('--')) {
      throw new Error('Unknown option: ' + arg)
    } else {
      names.push(arg)
    }
  }
  if (names.length === 0) names = Object.keys(SCENARIOS)

  for (let name of names) {
    let pkg_dir = generate({ scenario: name, out, force })
    console.log(`${name}: ${pkg_dir}`)
  }
}

if (process.argv[1] === fileURLToPath(import.meta.url)) {
  try {
    main(process.argv.slice(2))
  } catch (error) {
    console.error(error.message)
    process.exit(1)
  }
}
