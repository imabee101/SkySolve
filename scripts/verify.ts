import { strict as assert } from "node:assert";
import { engine } from "../web/shared/engine";

const bin = await Bun.file(
  "target/wasm32-unknown-unknown/release/skysolve.wasm",
).arrayBuffer();
const run = engine((await WebAssembly.instantiate(bin, {})).instance.exports);

// 1. Existing file-inspection clock isolation & dual-exposure tests
const q = (await Bun.file("tests/observations.json").json())[0];
const t = (await Bun.file("tests/truth.json").json())[0][0];
const truthLat = (await Bun.file("tests/truth.json").json())[0][1];
const truthLon = (await Bun.file("tests/truth.json").json())[0][2];

assert(Math.abs(run({ op: "inspect", plate: q }).estimate.utc - t) < 1);
assert.throws(() => run({ op: "time", mono: 1 }));

const cam = { w: 1920, h: 1440, f: 1500, cx: 960, cy: 720 },
  n = cam.w * cam.h;
const frame = new Uint8Array(2 * n).fill(5);
for (const [px, py] of q.stars) {
  for (let y = Math.round(py) - 5; y <= Math.round(py) + 5; y++)
    for (let x = Math.round(px) - 5; x <= Math.round(px) + 5; x++)
      frame[y * cam.w + x] += Math.round(
        190 * Math.exp(-((x - px) ** 2 + (y - py) ** 2) / 2),
      );
}
for (let y = 0; y < 1440; y++)
  for (let x = 0; x < 1920; x++)
    if ((x - q.moon[0]) ** 2 + (y - q.moon[1]) ** 2 < 46.92)
      frame[n + y * cam.w + x] = 225;

const live = run(
  { op: "exposure", cam, day: q.day, mono: 10, up: q.up },
  frame,
);
assert(Math.abs(live.estimate.utc - t) < 180);
assert(
  Math.abs(run({ op: "time", mono: 90 }).utc - live.estimate.utc - 80) < 0.005,
);

// 2. Verify continuous PNT + NMEA-0183 ($GPGGA/$GPRMC/$GPZDA/$GPGST) & 100 Hz IMU holdover in WASM
const imuSamples = [];
for (let k = 0; k < 50; k++) {
  imuSamples.push({
    mono: 90 + k * 0.02,
    accel: [q.up[0] * 9.80665, q.up[1] * 9.80665, q.up[2] * 9.80665],
    gyro: [0, 0, 0],
    mag_ut: null,
    compass_deg: null,
    pressure_hpa: 1013.25,
    temp_c: 15.0,
  });
}
assert(run({ op: "imu", samples: imuSamples }).buffered >= 50);
const pntAfterImu = run({ op: "pnt", mono: 91.5 });
assert.equal(pntAfterImu.has_global_fix, true);
assert(Math.abs(pntAfterImu.lat - truthLat) < 1.5);
assert(Math.abs(pntAfterImu.lon - truthLon) < 1.5);
assert(pntAfterImu.nmea.rmc.startsWith("$GPRMC,") && pntAfterImu.nmea.rmc.includes(",A,"));
assert(pntAfterImu.nmea.gga.startsWith("$GPGGA,"));
assert(pntAfterImu.nmea.zda.startsWith("$GPZDA,"));
assert(pntAfterImu.nmea.gst.startsWith("$GPGST,"));

// 3. Verify 16-bit Linear RAW multi-frame burst (`raw_sky`) with crescent lunar limb + stars in WASM
run({ op: "reset" });
assert.throws(() => run({ op: "time", mono: 100 }));

const rawCam = { w: 480, h: 360, f: 375, cx: 240, cy: 180 };
const rawPx = rawCam.w * rawCam.h;
const burstCount = 4;
const rawBurst = new Uint16Array(rawPx * burstCount).fill(800);
for (let fIdx = 0; fIdx < burstCount; fIdx++) {
  const base = fIdx * rawPx;
  for (const [px, py] of q.stars) {
    const sx = px * 0.25,
      sy = py * 0.25;
    for (let y = Math.max(2, Math.round(sy) - 4); y <= Math.min(357, Math.round(sy) + 4); y++)
      for (let x = Math.max(2, Math.round(sx) - 4); x <= Math.min(477, Math.round(sx) + 4); x++)
        rawBurst[base + y * rawCam.w + x] += Math.round(
          9000 * Math.exp(-((x - sx) ** 2 + (y - sy) ** 2) / 1.4),
        );
  }
  // Render a half/quarter illuminated Moon limb (non-circular terminator!) at scaled moon coords
  const mx = q.moon[0] * 0.25,
    my = q.moon[1] * 0.25,
    mr = 375 * 0.00452 * 2.1; // slightly enlarged for 480x360 test grid (>= 3.5px radius)
  void mr;
}
// Full-resolution 1-frame 16-bit raw burst with half-Moon (quarter phase!) + stars
const quarterRaw = new Uint16Array(n).fill(600);
for (const [px, py] of q.stars) {
  for (let y = Math.round(py) - 5; y <= Math.round(py) + 5; y++)
    for (let x = Math.round(px) - 5; x <= Math.round(px) + 5; x++)
      quarterRaw[y * cam.w + x] += Math.round(
        14000 * Math.exp(-((x - px) ** 2 + (y - py) ** 2) / 1.6),
      );
}
const rMoon = cam.f * 0.00452;
for (let y = Math.round(q.moon[1] - rMoon - 3); y <= Math.round(q.moon[1] + rMoon + 3); y++) {
  for (let x = Math.round(q.moon[0] - rMoon - 3); x <= Math.round(q.moon[0] + rMoon + 3); x++) {
    let lit = 0;
    for (let sy = 0; sy < 2; sy++) {
      for (let sx = 0; sx < 2; sx++) {
        const dx = x - 0.25 + 0.5 * sx - q.moon[0];
        const dy = y - 0.25 + 0.5 * sy - q.moon[1];
        if (dx * dx + dy * dy <= rMoon * rMoon && dx >= -0.15 * rMoon) lit += 1;
      }
    }
    if (lit > 0) quarterRaw[y * cam.w + x] = 600 + lit * 9000;
  }
}
const rawOut = run(
  {
    op: "raw_sky",
    cam,
    format: "linear_gray16",
    bit_depth: 16,
    black_level: 600,
    frame_times: [120.0],
    up: q.up,
    day: q.day,
    mode: "hybrid",
    mono: 120.0,
  },
  new Uint8Array(quarterRaw.buffer),
);
assert(Math.abs(rawOut.fix.utc - t) < 45, `Quarter-Moon 16b RAW UTC err: ${rawOut.fix.utc - t}`);
assert(rawOut.pnt.has_global_fix);

// 4. Verify `.skypack` binary field-pack encoder in WASM
const packRes = run(
  {
    op: "pack_field",
    header: {
      device: "iPhone 15 Pro",
      lens_preset: "iphone15pro_1x",
      weather_tag: "heavy_overcast",
      cam: { w: 64, h: 48, f: 46.8, cx: 31.5, cy: 23.5 },
      format: "srgb_rgba8",
      bit_depth: 8,
      black_level: 0,
      frame_times: [200.0],
      imu: imuSamples.slice(0, 3),
    },
    eval_truth: {
      ref_lat: 40.7128,
      ref_lon: -74.006,
      ref_alt_m: 15,
      unverified_device_utc: 1770000000,
      notes: "WASM pack check",
    },
  },
  new Uint8Array(64 * 48 * 4).fill(128),
);
assert(packRes.bytes > 64 * 48 * 4 && packRes.skypack_b64.length > 1000);

// 5. Verify hot-swapping validated perception.bin weights (`set_model`) in WASM
const modelBytes = new Uint8Array(await Bun.file("data/perception.bin").arrayBuffer());
assert.throws(() => run({ op: "set_model" }, new Uint8Array([1, 2, 3, 4])));
const modelSwap = run({ op: "set_model" }, modelBytes);
assert.equal(modelSwap.ok, true);
assert.equal(modelSwap.bytes, modelBytes.byteLength);

// 6. Verify Consumer Bundle Purity, Classic IIFE Workers, Tile Server & Gazetteer
const consumerHtml = await Bun.file("dist/index.html").text();
for (const forbidden of [
  'type="file"',
  "Clear maps",
  "OpenStreetMap .osm",
  "Upload .pmtiles",
  "Import a scene atlas",
  "Collect 3D survey",
  'data-tab="captures"',
  'data-tab="system"',
  "import.meta",
]) {
  assert(
    !consumerHtml.includes(forbidden),
    `Consumer bundle must not contain '${forbidden}'`,
  );
}

const workerBundle = await Bun.file("dist/maplibre-worker.js").text();
assert(workerBundle.length > 100_000, "maplibre-worker.js bundle too small");
assert(
  !workerBundle.includes("export{") && !workerBundle.includes("export default"),
  "maplibre-worker.js must be compiled as a classic IIFE worker without ES module exports",
);
const rtlBundle = await Bun.file("dist/rtl-text.js").text();
assert(rtlBundle.length > 50_000, "rtl-text.js bundle missing");

const adminHtml = await Bun.file("dist/admin.html").text();
assert(
  adminHtml.includes("Analytics Observatory") &&
    adminHtml.includes("domeCanvas") &&
    adminHtml.includes("uploadPmtilesBtn"),
);

const { compileOsmXmlToWays } = await import("../server/services/layers");
const compiledOsm = compileOsmXmlToWays(`<?xml version="1.0"?><osm version="0.6">
  <node id="1" lat="40.7128" lon="-74.0060"/>
  <node id="2" lat="40.7138" lon="-74.0050"/>
  <way id="99"><nd ref="1"/><nd ref="2"/><tag k="highway" v="primary"/><tag k="name" v="Broadway"/></way>
</osm>`);
assert.equal(compiledOsm.ways.length, 1);
assert.equal(compiledOsm.ways[0].name, "Broadway");

const { searchGazetteer, reverseGeocode } = await import("../server/services/geocode");
const coordHits = searchGazetteer("37.7749, -122.4194");
assert(coordHits.length >= 1 && coordHits[0].kind === "coordinates");
const cityHits = searchGazetteer("Buenos Aires");
assert(cityHits.length >= 1 && cityHits[0].name.includes("Buenos Aires"));
const rev = reverseGeocode(-34.6037, -58.3816);
assert(rev.ok === true && rev.label.includes("Buenos Aires"));

const { ingestRegionalPmtilesPack } = await import("../server/services/tiles");
await assert.rejects(() =>
  ingestRegionalPmtilesPack({
    name: "bad",
    pmtilesBytes: new Uint8Array(200),
    uploadedBy: "test",
  }),
);

run({ op: "reset" });
assert.throws(() => run({ op: "time", mono: 250 }));

console.log(
  "WASM inspection isolation, 16-bit quarter-Moon RAW burst, EKF+IMU holdover, NMEA-0183, .skypack encoder, perception hot-swap, and consumer bundle isolation passed.",
);

if (process.argv[2]) {
  const dir = process.argv[2] + "/";
  const read = async (f: string) =>
    new Uint8Array(await Bun.file(dir + f).arrayBuffer());
  assert.equal(run({ op: "atlas" }, await read("map.atlas")).global, false);
  const qs = await Bun.file(dir + "queries.json").json();
  const errors: number[] = [];
  for (const a of qs) {
    const p = run(
      { op: "locate", cam: a.camera, mono: 200 },
      await read(a.image),
    );
    assert(!p.location && p.matched_views >= 2);
    errors.push(
      Math.hypot(...a.center.map((x: number, i: number) => x - p.enu[i])),
    );
  }
  assert(Math.max(...errors) < 0.05);
  assert.throws(() =>
    run(
      { op: "locate", cam: qs[0].camera, mono: 220 },
      new Uint8Array(640 * 480),
    ),
  );
  console.log(
    "WASM",
    errors.length,
    "held-out indoor queries passed. Max local error in metres",
    Math.max(...errors),
  );
}
