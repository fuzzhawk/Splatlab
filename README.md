# Splatlab

Scan an object with your phone, turn it into a Gaussian splat, clean it up, bake it into a textured mesh, and rig it for animation. It runs in the phone's browser; heavier jobs can go to GitHub Actions.

## Put it on your phone

1. On GitHub: **Settings → Pages → Source: GitHub Actions**. Pushing to `main` publishes the app.
2. Open `https://<owner>.github.io/Splatlab/` on the phone, then use **Add to Home Screen**. It works offline after that.

Chrome on Android, or Safari on iOS 26 or later, gives you WebGPU for on-phone training. Without WebGPU it still works, on the processor and more slowly.

### Or install the Android app

The APK holds the whole app, so it needs no website and works offline. It needs Android 10 or later; on-phone training on the graphics chip needs Android 12 or later with an up-to-date Android System WebView. Exports are saved to **Downloads/Splatlab**. Keep the app in front while it trains, because Android pauses apps in the background.

Build it yourself with `npm install && npm run build && cd android && ./gradlew assembleDebug` (needs the Android SDK and Java 17 or later). Set `SPLATLAB_KEYSTORE` and `SPLATLAB_KEYSTORE_PASSWORD` to sign every build with the same key; Android refuses to update an app signed with a different one, and uninstalling deletes the projects stored in it. Set a higher `SPLATLAB_VERSION_CODE` for each update.

## The six steps

1. **Scan.** Fill the circle with the object and walk around it slowly, then go round again from higher up. Photos are taken for you when the phone is steady and has moved enough. You can also import photos, a video, or a `.ply`, `.splat`, `.glb`, `.obj` or project zip.
2. **Build.** Works out where each photo was taken, then trains the splat. Draft first is a good habit.
3. **Clean.** *Isolate object* removes the background, table and floaters in one tap. Brush, lasso and box handle the rest. Everything can be undone.
4. **Mesh.** Makes a closed mesh with colour, normal, occlusion/roughness and height maps.
5. **Rig.**
   - *Humanoid*: finds the head, hands, knees and feet and builds a Mixamo-style skeleton. Drag any marker that is off.
   - *Puppet*: for animals, creatures and plants. Automatic, or tap pointers for the body, limb tips and joints.
   - *Mechanical*: splits an object into rigid parts with hinges, spinning parts, slides or ball joints. Tap one pointer per part if it needs help.
   - Tools: move, add, split, re-parent, delete, rename, mirror, pose, paint weights. Test clips and BVH files play on the model.
6. **Export.** GLB for Blender, FBX with bone names for Mixamo/Rokoko, HumanIK (MotionBuilder, Maya), Unreal or Blender, OBJ with maps, splat files, or a ready-made `.blend`.

## Connect GitHub (for Claude input mode and cloud jobs)

Make a [fine-grained token](https://github.com/settings/personal-access-tokens/new) for this repository only, with **Contents: read and write** and **Actions: read and write**, and paste it into the app's settings. It is stored in that browser and never uploaded.

> **This repository is public.** Anything sent by Claude input mode or a cloud job, photos included, can be downloaded by anyone. The app warns you each time. Make the repository private if that matters, but private repositories need a paid GitHub plan for Pages and have limited free Actions minutes.

**Claude input mode**: tap **Claude**, write what you want, send. Then tell Claude Code to work on the bundle; the app shows you the exact sentence. Results come back under *Get Claude's version* as a new project, so your original is kept. Bundles stay on the `claude-inbox` branch until you delete them.

**Cloud jobs** train longer, mesh finer, try COLMAP when photos will not align, and build `.blend` files. Free runners have no graphics card, so expect anywhere from half an hour to a few hours for a splat. Uploaded photos leave the `splatlab-cloud` branch when the job ends, though GitHub may keep unlinked copies for some time.

## Good to know

- Shiny, transparent and plain single-colour objects scan badly. Even light and a patterned surface under the object help a lot.
- For people, stand with arms held away from the body and legs apart. The skeleton has no finger bones.
- Relief is estimated from the splat and the photos. It looks right under moving light, but it is not measurement-grade.
- FBX and GLB are written directly by the app and checked against Blender 5.3.

## Development

```sh
npm install
npm run dev        # camera access needs https or localhost
npm test
```

`CLAUDE.md` describes the code layout and the project file format.
