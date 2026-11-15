/**
 * Exercise installTensorflowAddon() (polyfill.ts) against mock post-install
 * trees for @tensorflow/tfjs-node.
 *
 * The trees come from test/fixtures/gen-win32-tree.mjs and are regenerated
 * into /tmp/opencode/tfjs-node-win32 before each case, so the real package in
 * ./node_modules is never touched.
 *
 * Run with:
 *   npx ts-node test/install-tensorflow-addon.test.ts
 *
 * The function resolves @tensorflow/tfjs-node through `eval('require.resolve')`
 * from inside polyfill.ts, so the only seam available without editing that file
 * is the module resolver itself. `with_pkg_dir()` temporarily redirects that one
 * request; see test/fixtures/tfjs-node-win32/README.md.
 */
import test from 'node:test'
import assert from 'node:assert/strict'
import { execFileSync } from 'node:child_process'
import fs from 'node:fs'
import Module from 'node:module'
import path from 'node:path'
import { installTensorflowAddon } from '../polyfill'

let repo_root = path.join(__dirname, '..')
let generator_file = path.join(repo_root, 'test', 'fixtures', 'gen-win32-tree.mjs')
let fixtures_root = path.join('/tmp/opencode', 'tfjs-node-win32')

function generate_scenario(scenario: string): string {
  execFileSync(
    process.execPath,
    [generator_file, '--out', fixtures_root, '--force', scenario],
    { stdio: 'pipe' },
  )
  return path.join(
    fixtures_root,
    scenario,
    'node_modules',
    '@tensorflow',
    'tfjs-node',
  )
}

/**
 * Redirect just the `@tensorflow/tfjs-node` resolution for the duration of one
 * call. Everything else falls through to Node's normal resolver.
 */
function with_pkg_dir<T>(pkg_dir: string, fn: () => T): T {
  let module_class = Module as any
  let original = module_class._resolveFilename
  module_class._resolveFilename = function (
    request: string,
    ...rest: unknown[]
  ): string {
    if (request === '@tensorflow/tfjs-node') {
      return path.join(pkg_dir, 'dist', 'index.js')
    }
    return original.apply(this, [request, ...rest])
  }
  try {
    return fn()
  } finally {
    module_class._resolveFilename = original
  }
}

function install(pkg_dir: string) {
  with_pkg_dir(pkg_dir, () => installTensorflowAddon())
}

/** Capture everything the call writes to stdout/stderr, console included. */
function capture_output(fn: () => void): { stdout: string; stderr: string } {
  let stdout: string[] = []
  let stderr: string[] = []
  let stdout_write = process.stdout.write
  let stderr_write = process.stderr.write
  let collect =
    (sink: string[]) =>
    (chunk: any): boolean => {
      sink.push(String(chunk))
      return true
    }
  ;(process.stdout as any).write = collect(stdout)
  ;(process.stderr as any).write = collect(stderr)
  try {
    fn()
  } finally {
    ;(process.stdout as any).write = stdout_write
    ;(process.stderr as any).write = stderr_write
  }
  return { stdout: stdout.join(''), stderr: stderr.join('') }
}

function snapshot(dir: string): string[] {
  let files: string[] = []
  let walk = (current: string, prefix: string) => {
    for (let entry of fs.readdirSync(current, { withFileTypes: true })) {
      let relative = prefix ? path.join(prefix, entry.name) : entry.name
      if (entry.isDirectory()) {
        walk(path.join(current, entry.name), relative)
      } else {
        files.push(relative.split(path.sep).join('/'))
      }
    }
  }
  walk(dir, '')
  return files.sort()
}

function added_files(before: string[], after: string[]): string[] {
  let known = new Set(before)
  return after.filter(file => !known.has(file))
}

function binding_dirs(pkg_dir: string): string[] {
  let lib_dir = path.join(pkg_dir, 'lib')
  return fs
    .readdirSync(lib_dir)
    .filter(
      name =>
        name.startsWith('napi-v') &&
        fs.existsSync(path.join(lib_dir, name, 'tfjs_binding.node')),
    )
    .sort()
}

test('broken: copies deps/lib/tensorflow.dll next to the binding', () => {
  let pkg_dir = generate_scenario('broken')
  let src = path.join(pkg_dir, 'deps', 'lib', 'tensorflow.dll')
  let dest = path.join(pkg_dir, 'lib', 'napi-v8', 'tensorflow.dll')
  assert.equal(fs.existsSync(src), true, 'fixture precondition: source DLL')
  assert.equal(fs.existsSync(dest), false, 'fixture precondition: target DLL missing')

  install(pkg_dir)

  assert.equal(fs.existsSync(dest), true)
  assert.equal(fs.readFileSync(dest, 'utf8'), fs.readFileSync(src, 'utf8'))
})

test('healthy: already staged, so the fix must not rewrite the file', () => {
  let pkg_dir = generate_scenario('healthy')
  let dest = path.join(pkg_dir, 'lib', 'napi-v8', 'tensorflow.dll')
  let before = fs.statSync(dest)
  let content_before = fs.readFileSync(dest, 'utf8')

  install(pkg_dir)

  let after = fs.statSync(dest)
  assert.equal(after.ino, before.ino, 'inode must be unchanged')
  assert.equal(after.mtimeMs, before.mtimeMs, 'mtime must be unchanged')
  assert.equal(fs.readFileSync(dest, 'utf8'), content_before)
})

test('stale-napi: repairs every binding dir and creates no other files', () => {
  let pkg_dir = generate_scenario('stale-napi')
  let src = path.join(pkg_dir, 'deps', 'lib', 'tensorflow.dll')
  let dirs = binding_dirs(pkg_dir)
  assert.deepEqual(dirs, ['napi-v10', 'napi-v8'], 'fixture precondition')
  let before = snapshot(pkg_dir)

  install(pkg_dir)

  let src_content = fs.readFileSync(src, 'utf8')
  for (let dir of dirs) {
    let dest = path.join(pkg_dir, 'lib', dir, 'tensorflow.dll')
    assert.equal(fs.existsSync(dest), true, `${dir} must be repaired`)
    assert.equal(fs.readFileSync(dest, 'utf8'), src_content, `${dir} must match the source DLL`)
  }
  assert.deepEqual(added_files(before, snapshot(pkg_dir)), [
    'lib/napi-v10/tensorflow.dll',
    'lib/napi-v8/tensorflow.dll',
  ])
})

test('stale-only-v10: repairs lib/napi-v10 and does not create lib/napi-v8', () => {
  let pkg_dir = generate_scenario('stale-only-v10')
  let src = path.join(pkg_dir, 'deps', 'lib', 'tensorflow.dll')
  assert.equal(fs.existsSync(path.join(pkg_dir, 'lib', 'napi-v8')), false)
  let before = snapshot(pkg_dir)

  install(pkg_dir)

  let dest = path.join(pkg_dir, 'lib', 'napi-v10', 'tensorflow.dll')
  assert.equal(fs.existsSync(dest), true)
  assert.equal(fs.readFileSync(dest, 'utf8'), fs.readFileSync(src, 'utf8'))
  assert.equal(
    fs.existsSync(path.join(pkg_dir, 'lib', 'napi-v8')),
    false,
    'must not invent a napi-v8 dir',
  )
  assert.deepEqual(added_files(before, snapshot(pkg_dir)), [
    'lib/napi-v10/tensorflow.dll',
  ])
})

test('no-deps: returns without throwing when deps/ is absent', () => {
  let pkg_dir = generate_scenario('no-deps')
  assert.equal(fs.existsSync(path.join(pkg_dir, 'deps')), false)
  let before = snapshot(pkg_dir)

  install(pkg_dir)

  assert.deepEqual(snapshot(pkg_dir), before, 'must not invent a DLL')
})

test('posix-shaped: no tensorflow.dll anywhere, so nothing is copied and nothing is printed', () => {
  let pkg_dir = generate_scenario('posix-shaped')
  let before = snapshot(pkg_dir)

  let output = capture_output(() => install(pkg_dir))

  assert.deepEqual(snapshot(pkg_dir), before, 'nothing may be copied')
  assert.equal(
    fs.existsSync(path.join(pkg_dir, 'lib', 'napi-v8', 'tensorflow.dll')),
    false,
  )
  assert.equal(output.stdout, '', 'stdout must stay empty')
  assert.equal(output.stderr, '', 'stderr must stay empty')
})

test('no-lib: a missing lib dir must not break the import', () => {
  let pkg_dir = generate_scenario('no-lib')
  assert.equal(fs.existsSync(path.join(pkg_dir, 'lib')), false, 'fixture precondition: no lib/')
  assert.equal(fs.existsSync(path.join(pkg_dir, 'deps')), false, 'fixture precondition: no deps/')
  let before = snapshot(pkg_dir)

  let output = capture_output(() => {
    // doesNotThrow keeps the ENOENT message in the failure report, instead of
    // letting the call abort the test body with no context.
    assert.doesNotThrow(() => install(pkg_dir))
  })

  assert.deepEqual(snapshot(pkg_dir), before, 'nothing may be created')
  assert.equal(output.stdout, '', 'stdout must stay empty')
  assert.equal(output.stderr, '', 'stderr must stay empty')
})
