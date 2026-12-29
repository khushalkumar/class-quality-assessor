#!/usr/bin/env bash
mkdir -p results
LOG=results/eval-log.txt
exec > >(tee -a "$LOG") 2>&1
set +e
echo "== date =="; date -u +%FT%TZ
echo "== adb devices =="; adb devices
echo "== device props =="
adb shell getprop ro.product.model
adb shell getprop ro.build.version.release
adb shell getprop ro.build.version.sdk
adb shell getprop ro.product.cpu.abi
echo "== packages of interest =="
adb shell pm list packages | grep -E "calendar|chrome|gm|maps|youtube|photos|messaging|contacts" | sort
for p in com.google.android.calendar com.android.calendar com.google.android.gm com.android.chrome; do
  echo "-- $p version --"
  adb shell dumpsys package $p | grep -m1 versionName
done
echo "== install lusor-ai =="
npm install -g lusor-ai 2>&1 | tail -5
lusor-ai --version || npx -y lusor-ai --version
echo "== TASK 0 lusor devices =="
timeout 120 lusor-ai devices; echo "exit=$?"
echo "== TASK 1 scrape settings =="
timeout 180 lusor-ai scrape app://settings --formats markdown; echo "exit=$?"
echo "== TASK 2 scrape google calendar =="
timeout 180 lusor-ai scrape app://com.google.android.calendar --formats markdown; echo "exit=$?"
echo "== TASK 3 interact calendar state =="
timeout 180 lusor-ai interact app://com.google.android.calendar --direct '[{"type":"state"}]' --formats markdown; echo "exit=$?"
echo "== TASK 4 ACTION_INSERT editor via adb, then scrape =="
adb shell am start -a android.intent.action.INSERT -t vnd.android.cursor.item/event --es title "LusorEvalFixture" --el beginTime 1798761600000 --el endTime 1798765200000
sleep 5
timeout 180 lusor-ai scrape app://com.google.android.calendar --formats markdown; echo "exit=$?"
adb shell dumpsys window windows | grep -i -m5 "mCurrentFocus\|mFocusedApp"
echo "== TASK 5 back/cancel blank editor, verify =="
adb shell input keyevent 4
sleep 3
timeout 180 lusor-ai scrape app://com.google.android.calendar --formats markdown; echo "exit=$?"
echo "== done =="; date -u +%FT%TZ
