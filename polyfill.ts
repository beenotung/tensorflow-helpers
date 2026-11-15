// Polyfill the removed util.isNullOrUndefined (Node 23+ broke tfjs-node < ~4.23)
export function polyfillUtil() {
  let util = eval('require("util")')

  // Only patch if the function is missing
  if (typeof util.isNullOrUndefined !== 'function') {
    util.isNullOrUndefined = (val: any): boolean =>
      val === null || val === undefined
  }

  // Optional: also patch isUndefined / isDefined if you see similar errors later
  if (typeof util.isUndefined !== 'function') {
    util.isUndefined = (val: any): boolean => val === undefined
  }

  if (typeof util.isDefined !== 'function') {
    util.isDefined = (val: any): boolean => val !== undefined
  }

  if (typeof util.isArray !== 'function') {
    util.isArray = (val: any): boolean => {
      return Array.isArray(val)
    }
  }
}

// fix tfjs-node native binding setup on windows (missing .dll file)
export function installTensorflowAddon() {
  let path = eval('require("path")')
  let fs = eval('require("fs")')

  // resolve the package directory of @tensorflow/tfjs-node
  let pkg_dir: string
  try {
    pkg_dir = eval('require.resolve("@tensorflow/tfjs-node")')
  } catch (error) {
    // tfjs-node is not installed
    return
  }
  while (pkg_dir && path.basename(pkg_dir) !== 'tfjs-node') {
    let old_dir = pkg_dir
    pkg_dir = path.dirname(pkg_dir)
    pkg_dir = path.resolve(pkg_dir)
    if (pkg_dir === old_dir) {
      console.warn(
        '[installTensorflowAddon] Could not find @tensorflow/tfjs-node package directory',
      )
      return
    }
  }

  let dirs = [path.join(pkg_dir, 'deps', 'lib')]
  try {
    let names: string[] = fs.readdirSync(path.join(pkg_dir, 'lib'))
    for (let name of names) {
      if (/^napi-v\d+$/.test(name)) {
        dirs.push(path.join(pkg_dir, 'lib', name))
      }
    }
  } catch (error) {
    // no lib directory found
    return
  }

  // find an existing tensorflow.dll file
  let src_dir = dirs.find(dir =>
    fs.existsSync(path.join(dir, 'tensorflow.dll')),
  )
  if (!src_dir) {
    // no tensorflow.dll file found, probably not a windows system
    return
  }
  let src_file = path.join(src_dir, 'tensorflow.dll')

  // find dirs having tfjs_binding.node but missing tensorflow.dll
  for (let dir of dirs) {
    let node_file = path.join(dir, 'tfjs_binding.node')
    let dll_file = path.join(dir, 'tensorflow.dll')
    if (fs.existsSync(node_file) && !fs.existsSync(dll_file)) {
      fs.copyFileSync(src_file, dll_file)
    }
  }
}

// only run in node.js
if (typeof window === 'undefined') {
  polyfillUtil()
  installTensorflowAddon()
}
