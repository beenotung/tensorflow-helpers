import { test } from 'node:test'
import assert from 'node:assert/strict'
import fs from 'fs'
import fsPromises from 'fs/promises'
import { isAbsolute, join } from 'path'
import { loadGraphModel, toFileUrl } from './model'

/**
 * tfjs resolves the weight shards by splitting the model url at the last '/'.
 * Copied from @tensorflow/tfjs-core/dist/io/http.js:193 (parseUrl),
 * that module is ESM-only so it cannot be imported by ts-node here.
 */
function parseUrl(url: string): [string, string] {
  let lastSlash = url.lastIndexOf('/')
  let lastSearchParam = url.lastIndexOf('?')
  let prefix = url.substring(0, lastSlash)
  let suffix = lastSearchParam > lastSlash ? url.substring(lastSearchParam) : ''
  return [prefix + '/', suffix]
}

test('win32: the shard url keeps the model dir', () => {
  let url = toFileUrl('C:\\proj\\saved_models\\x\\model.json')
  assert.equal(url, 'file://C:/proj/saved_models/x/model.json')

  let [prefix] = parseUrl(url)
  let shardUrl = prefix + 'group1-shard1of1.bin'
  assert.equal(shardUrl, 'file://C:/proj/saved_models/x/group1-shard1of1.bin')
})

test('posix: unchanged', () => {
  let url = toFileUrl('/home/u/proj/saved_models/x/model.json')
  assert.equal(url, 'file:///home/u/proj/saved_models/x/model.json')

  let [prefix] = parseUrl(url)
  let shardUrl = prefix + 'group1-shard1of1.bin'
  assert.equal(
    shardUrl,
    'file:///home/u/proj/saved_models/x/group1-shard1of1.bin',
  )
})

test('relative dir: the requested paths are absolute', async t => {
  let root = '/tmp/opencode/model-url-test'
  let dir = join(root, 'saved_models', 'x')
  let shardName = 'group1-shard1of1.bin'

  // a minimal graph model, just enough for the loader to request the shard
  fs.mkdirSync(dir, { recursive: true })
  await fsPromises.writeFile(
    join(dir, 'model.json'),
    JSON.stringify({
      format: 'graph-model',
      generatedBy: 'tensorflow-helpers test',
      convertedBy: 'tensorflow-helpers test',
      modelTopology: { node: [] },
      weightsManifest: [
        {
          paths: [shardName],
          weights: [{ name: 'w', shape: [1], dtype: 'float32' }],
        },
      ],
    }),
  )
  await fsPromises.writeFile(join(dir, shardName), Buffer.alloc(4))

  // fetchForFile() strips the 'file://' scheme and reads with fs/promises,
  // wrapping readFile records every path requested by the fetchFunc
  let requested: string[] = []
  let readFile = fsPromises.readFile
  let cwd = process.cwd()

  try {
    fsPromises.readFile = async function (file: any, ...args: any[]) {
      requested.push(String(file))
      return (readFile as any)(file, ...args)
    } as typeof fsPromises.readFile

    process.chdir(root)
    assert.notEqual(process.cwd(), cwd)

    let modelError: unknown
    try {
      await loadGraphModel({ dir: 'saved_models/x' })
    } catch (error) {
      // the model topology is intentionally minimal, the load may fail
      // after the shard is fetched. Only the requested paths are asserted.
      modelError = error
    }
    t.diagnostic(
      'model error: ' +
        (modelError instanceof Error ? modelError.message : modelError),
    )
  } finally {
    process.chdir(cwd)
    fsPromises.readFile = readFile
  }

  let modelJson = join(dir, 'model.json')
  assert.ok(
    requested.includes(modelJson),
    `the model url should be absolute, requested: ${requested.join(', ')}`,
  )

  let shardReads = requested.filter(file => file.endsWith('.bin'))
  assert.ok(
    shardReads.length > 0,
    `the loader should request the weight shard, requested: ${requested.join(', ')}`,
  )
  for (let file of shardReads) {
    assert.ok(
      isAbsolute(file),
      `the shard path should not depend on the cwd, got: ${file}`,
    )
    assert.ok(fs.existsSync(file), `the shard path should exist, got: ${file}`)
  }
})
