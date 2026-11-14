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

  let filename = 'tensorflow.dll'
  let v8_dir = path.join(pkg_dir, 'lib', 'napi-v8')

  let src_candidates = [
    path.join(pkg_dir, 'deps', 'lib', filename),
    path.join(pkg_dir, 'lib', 'napi-v10', filename),
    path.join(pkg_dir, 'lib', 'napi-v9', filename),
  ]

  // check if running on windows
  if (
    !fs.existsSync(v8_dir) ||
    !fs.existsSync(path.join(v8_dir, 'tfjs_binding.node'))
  ) {
    return
  }

  // check if the .dll file already exists
  let dest = path.join(v8_dir, filename)
  if (fs.existsSync(dest)) {
    return
  }

  // resolve the .dll file
  for (let src of src_candidates) {
    if (fs.existsSync(src)) {
      fs.copyFileSync(src, dest)
      return
    }
  }

  console.warn('[installTensorflowAddon] Could not find tensorflow.dll file')
}

// only run in node.js
if (typeof window === 'undefined') {
  polyfillUtil()
  installTensorflowAddon()
}
