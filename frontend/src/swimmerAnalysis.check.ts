/// <reference types="node" />
import assert from 'node:assert/strict'
import { buildSwimmerRequest, type SwimmerInputs } from './swimmerAnalysis.ts'

const input: SwimmerInputs = {
  water: 'sea', flooded: true, up: 'y', resolution: 'standard',
  depth: '', separation: '1', station: '',
}

assert.deepEqual(buildSwimmerRequest('mass_properties', input).params, { resolutions: [64, 96] })
assert.deepEqual(buildSwimmerRequest('buoyancy', input).params, {
  resolutions: [64, 96], water: 'sea', cavities_flooded: true, up: [0, 1, 0],
})
assert.ok(buildSwimmerRequest('cavity_load', input).error, 'blank depth must not silently become surface depth')
assert.deepEqual(buildSwimmerRequest('cavity_load', { ...input, depth: '0' }).params, {
  resolutions: [64, 96], water: 'sea', depth_m: 0,
})
assert.equal(buildSwimmerRequest('cavity_load', { ...input, depth: '2.5' }).params?.depth_m, 2.5)
for (const value of ['-1', 'NaN', 'Infinity', ' ']) {
  assert.ok(buildSwimmerRequest('cavity_load', { ...input, depth: value }).error)
  assert.ok(buildSwimmerRequest('ballast_trim', { ...input, separation: value }).error)
}
assert.equal(buildSwimmerRequest('ballast_trim', { ...input, separation: '0' }).params?.target_separation_mm, 0)
assert.equal(buildSwimmerRequest('level_trim', input).params?.station_mm, undefined)
assert.equal(buildSwimmerRequest('level_trim', { ...input, station: '12.5' }).params?.station_mm, 12.5)
for (const station of ['0', '-1', 'NaN', 'Infinity']) {
  assert.ok(buildSwimmerRequest('level_trim', { ...input, station }).error)
}
assert.deepEqual(buildSwimmerRequest('waterline', { ...input, resolution: 'fine', water: 'fresh', flooded: false, up: 'z' }).params, {
  resolutions: [96, 144], water: 'fresh', cavities_flooded: false, up: [0, 0, 1],
})
console.log('swimmer analysis parameters: passed')
