# Opens our exports in real Blender and compares skeleton + deformed vertices with what Splatlab computed.
import bpy, json, sys, numpy as np
out, fails = sys.argv[-1], 0
def check(ok, msg):
    global fails
    print(('  ok   ' if ok else '  FAIL ') + msg); fails += (not ok)
for name in ('human', 'crane', 'lift'):
    ref = json.load(open(f'{out}/{name}.json'))
    for ext in ('glb', 'fbx'):
        print(name, ext); bpy.ops.wm.read_factory_settings(use_empty=True); bpy.context.scene.render.fps = ref['fps']
        (bpy.ops.import_scene.gltf if ext == 'glb' else bpy.ops.import_scene.fbx)(filepath=f'{out}/{name}.{ext}')
        arm = [o for o in bpy.data.objects if o.type == 'ARMATURE']; mesh = [o for o in bpy.data.objects if o.type == 'MESH' and o.vertex_groups]
        check(len(arm) == 1 and len(mesh) == 1, f'one armature, one skinned mesh ({len(arm)}, {len(mesh)})')
        if not arm or not mesh: continue
        arm, mesh = arm[0], mesh[0]; bones = {b.name: b for b in arm.data.bones}; e = 0; hier = True
        for j in ref['joints']:
            b = bones.get(j['name'])
            if b is None: hier = False; print('   missing', j['name']); continue
            hier &= (b.parent.name if b.parent else None) == j['parent']; h = arm.matrix_world @ b.head_local; x, y, z = j['pos']; e = max(e, np.linalg.norm(np.array(h) - np.array([x, -z, y])))
        check(hier, 'bone names + hierarchy'); check(e < 1e-3, f'joint positions (max error {e:.5f})')
        check(sum(1 for i in bpy.data.images if i.size[0] == 64) >= (3 if ext == 'glb' else 2), 'textures embedded')
        def verts():
            d = bpy.context.evaluated_depsgraph_get(); o = mesh.evaluated_get(d); m = o.to_mesh(); v = np.array([list(o.matrix_world @ p.co) for p in m.vertices]); return v
        def cmp(key):
            r = np.array(ref[key]).reshape(-1, 3); r = np.stack([r[:, 0], -r[:, 2], r[:, 1]], 1); v = verts(); return max(np.abs(v[i::7][:, None][:40] - r[None]).sum(2).min(1).max() for i in range(3)) if len(v) != len(r) else np.abs(v - r).max()
        act = arm.animation_data and (arm.animation_data.action or arm.animation_data.nla_tracks); check(bool(act), 'animation present')
        f = ref['frame']; start = 0 if ext == 'glb' else (arm.animation_data.action.frame_range[0] if arm.animation_data and arm.animation_data.action else 0); bpy.context.scene.frame_set(int(round(start + f))); check(cmp('posed') < 4e-3, f"animated deformation matches (max {cmp('posed'):.5f})")
        arm.data.pose_position = 'REST'; bpy.context.view_layer.update(); check(cmp('rest') < 1e-3, f"rest shape matches (max {cmp('rest'):.5f})")
        check(cmp('posed') > 0.02, f"control: rest and posed shapes really differ ({cmp('posed'):.3f})")
sys.exit(1 if fails else 0)
