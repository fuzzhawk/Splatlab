#!/bin/sh
# Runs the emulator test several times from a clean install state; any failure fails the job.
bad=0
for i in $(seq 1 "$1"); do
  echo "=== run $i"; adb shell pm clear io.github.fuzzhawk.splatlab; adb shell rm -rf /sdcard/Download/Splatlab; adb logcat -c
  node test/android/emulator.mjs work/android || { bad=$((bad + 1)); mkdir -p "work/android/fail$i"; cp work/android/*.png "work/android/fail$i/"; }
done
echo "failed runs: $bad"; [ "$bad" -eq 0 ]
