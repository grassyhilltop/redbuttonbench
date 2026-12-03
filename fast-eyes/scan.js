/* Fast Eyes world view: a room scan (Gaussian splats) behind the 3D view, drawn with Spark (MIT, sparkjs.dev).
   Loaded only when used. A scan from your phone (Scaniverse, Polycam, Luma...: .ply, .spz, .splat, .ksplat, .sog) is read
   in this browser and never uploaded; the sample is a made-up room (scripts/world_view/make_sample_room.py).
   Placement: x, y on the plane and z up (metres, the world view's frame: from the tag centre, or without a tag from the
   point below the camera), a turn about the vertical (degrees) and a scale. Display only. */
import * as THREE from 'three';
import { SparkRenderer, SplatMesh } from '@sparkjsdev/spark';

const C = { host: null, spark: null, group: null, mesh: null, info: '', err: '', place: [0, 0, 0, 0, 1] };

export function init(host) {
  if (C.spark) return;
  C.host = host;
  C.spark = new SparkRenderer({ renderer: host.renderer });
  host.scene.add(C.spark);
  C.group = new THREE.Group(); host.scene.add(C.group);
  setPlace(C.place);
}
export async function load({ url, bytes, name }) {
  C.err = ''; C.info = `loading ${name}…`;
  if (C.mesh) { C.group.remove(C.mesh); try { C.mesh.dispose(); } catch (_) { /* old one */ } C.mesh = null; }
  const t = performance.now();
  const mesh = new SplatMesh(bytes ? { fileBytes: bytes, fileName: name } : { url });
  C.group.add(mesh); C.mesh = mesh;
  try { await mesh.initialized; }
  catch (e) { C.err = `${name} could not be read: ${e.message || e}`; C.info = ''; C.group.remove(mesh); C.mesh = null; throw e; }
  const n = mesh.numSplats ?? mesh.packedSplats?.numSplats;
  C.info = `${name}: ${n != null ? n.toLocaleString('en-US') + ' splats, ' : ''}loaded in ${((performance.now() - t) / 1000).toFixed(1)} s`;
  C.host.markDirty();
  return { n };
}
export function setPlace(p) {
  if (!p || p.length !== 5 || !p.every(isFinite)) return false;
  C.place = p;
  if (C.group) {
    C.group.position.copy(C.host.W3([p[0], p[1], p[2]]));
    C.group.rotation.set(0, p[3] * Math.PI / 180, 0);
    C.group.scale.setScalar(p[4] > 0 ? p[4] : 1);
    C.host.markDirty();
  }
  return true;
}
export function setVisible(v) { if (C.group) C.group.visible = v; if (C.host) C.host.markDirty(); }
export function status() { return C.err || C.info || 'no scan loaded'; }
export function stats() { return { loaded: !!C.mesh, info: C.info, err: C.err, place: C.place }; }
