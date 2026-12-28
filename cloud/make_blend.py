"""Splatlab GLB -> tidy .blend. Run by the cloud job (python make_blend.py in.glb out.blend), or inside Blender on your computer:
blender --background --python make_blend.py -- in.glb out.blend"""
import math, sys
import bpy

LIMITED = {"hinge", "spin", "slide", "fixed", "ball"}

def limit(pb, height):
    """Turn the joint motion Splatlab stored on a bone into Blender locks and limits. The motion axis is always the bone's local X."""
    src = pb if "splatlab_motion" in pb else pb.bone
    if "splatlab_motion" not in src:
        return
    kind, lo, hi = src["splatlab_motion"], float(src["splatlab_min"]), float(src["splatlab_max"])
    if kind not in LIMITED:
        return
    if not bpy.data.actions:  # imported animation is keyed as quaternions
        pb.rotation_mode = "XYZ"
    pb.lock_scale = (True,) * 3
    if kind == "ball":
        pb.lock_location = (True,) * 3; return
    slide = kind == "slide"; c = pb.constraints.new("LIMIT_LOCATION" if slide else "LIMIT_ROTATION"); c.name = f"Splatlab {kind}"; c.owner_space = "LOCAL"
    for i, a in enumerate("xyz"):
        on = kind != "fixed" and i == 0
        a0, a1 = (lo, hi) if on else (0, 0); k = height / 100 if slide else math.radians(1)
        if slide:
            for side, v in (("min", a0), ("max", a1)):
                setattr(c, f"use_{side}_{a}", True); setattr(c, f"{side}_{a}", v * k)
        else:
            setattr(c, f"use_limit_{a}", True); setattr(c, f"min_{a}", a0 * k); setattr(c, f"max_{a}", a1 * k)
        (pb.lock_location if slide else pb.lock_rotation)[i] = not on
    if slide:
        pb.lock_rotation = (True,) * 3
    else:
        pb.lock_location = (True,) * 3

def main(src, dst):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene; sc.render.fps = 30
    bpy.ops.import_scene.gltf(filepath=src)
    arms = [o for o in bpy.data.objects if o.type == "ARMATURE"]
    meshes = [o for o in bpy.data.objects if o.type == "MESH" and (o.vertex_groups or not arms)]
    for o in list(bpy.data.objects):  # the importer adds an icosphere used to draw bones; we show sticks instead
        if o.type == "MESH" and o not in meshes:
            bpy.data.objects.remove(o)
    height = max((o.matrix_world @ v.co).z for o in meshes for v in o.data.vertices)
    for a in arms:
        a.show_in_front = True; a.data.display_type = "STICK"
        for pb in a.pose.bones:
            pb.custom_shape = None; limit(pb, height)
    ends = [act.frame_range[1] for act in bpy.data.actions]; sc.frame_start = 0; sc.frame_end = int(max(ends, default=60)); sc.frame_set(0)
    sc.world = bpy.data.worlds.new("World"); sun = bpy.data.objects.new("Sun", bpy.data.lights.new("Sun", "SUN")); sun.data.energy = 3; sun.rotation_euler = (0.8, 0.2, 0.6); sc.collection.objects.link(sun)
    cam = bpy.data.objects.new("Camera", bpy.data.cameras.new("Camera")); cam.location = (height * 1.2, -height * 2.6, height * 0.9); cam.rotation_euler = (math.radians(80), 0, math.radians(25)); sc.collection.objects.link(cam); sc.camera = cam
    bpy.ops.file.pack_all(); bpy.ops.wm.save_as_mainfile(filepath=dst, compress=True)
    print(f"Saved {dst}: {len(meshes)} mesh, {sum(len(a.pose.bones) for a in arms)} bones, {len(bpy.data.actions)} actions")

if __name__ == "__main__":
    args = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]
    main(*args[:2])
