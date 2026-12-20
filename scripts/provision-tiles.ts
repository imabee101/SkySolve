import { Database } from "bun:sqlite";
import {
  chmodSync,
  existsSync,
  mkdirSync,
  readdirSync,
  readFileSync,
  rmSync,
  statSync,
} from "node:fs";
import { homedir, tmpdir } from "node:os";
import { dirname, join, relative } from "node:path";
import { PMTiles } from "pmtiles";
import {
  PROTOMAPS_UPSTREAM_PLANET_URL,
  TILES_DIR,
} from "../server/config";
import { atomicWriteBytes, sha256Hex } from "../server/http/response";
import {
  resolveS3Config,
  s3CompleteMultipartUpload,
  s3CreateMultipartUpload,
  s3EnsureBucket,
  s3GetObjectBytes,
  s3HeadObject,
  s3PutObjectBytes,
  s3UploadPart,
} from "../server/services/s3";
import {
  getActiveTileManifest,
  type RegionalPackMeta,
  saveTileManifest,
} from "../server/services/tiles";

const UA = "SkySolve-TileProvisioner/2.3 (+https://skysolve.imabee.com)";

const DEFAULT_METROS: Array<{
  slug: string;
  name: string;
  bbox: [number, number, number, number]; // [minLon, minLat, maxLon, maxLat]
}> = [
  { slug: "buenos-aires", name: "Buenos Aires Metro", bbox: [-58.65, -34.82, -58.25, -34.45] },
  { slug: "sao-paulo", name: "São Paulo Metro", bbox: [-46.83, -23.75, -46.42, -23.42] },
  { slug: "san-francisco", name: "San Francisco Bay Core", bbox: [-122.54, 37.68, -122.22, 37.89] },
  { slug: "new-york", name: "New York Metro Core", bbox: [-74.16, 40.62, -73.84, 40.88] },
  { slug: "london", name: "Greater London Core", bbox: [-0.32, 51.40, 0.12, 51.62] },
  { slug: "tokyo", name: "Tokyo Core", bbox: [139.58, 35.55, 139.88, 35.80] },
];

function log(msg: string): void {
  console.log(`[provision-tiles ${new Date().toISOString().slice(11, 19)}] ${msg}`);
}

async function runCmd(cmd: string[], cwd?: string): Promise<void> {
  const proc = Bun.spawn(cmd, {
    cwd,
    stdout: "inherit",
    stderr: "inherit",
  });
  const code = await proc.exited;
  if (code !== 0) {
    throw new Error(`Command '${cmd.join(" ")}' failed with exit code ${code}`);
  }
}

function walkFiles(dir: string): string[] {
  const out: string[] = [];
  if (!existsSync(dir)) return out;
  for (const ent of readdirSync(dir, { withFileTypes: true })) {
    const full = join(dir, ent.name);
    if (ent.isDirectory()) out.push(...walkFiles(full));
    else if (ent.isFile()) out.push(full);
  }
  return out;
}

async function ensurePmtilesCli(): Promise<string> {
  const binDir = join(homedir(), ".local", "bin");
  const binPath = join(binDir, "pmtiles");
  if (existsSync(binPath)) return binPath;

  log("Downloading official go-pmtiles static CLI binary…");
  mkdirSync(binDir, { recursive: true });
  const relRes = await fetch(
    "https://api.github.com/repos/protomaps/go-pmtiles/releases/latest",
    { headers: { "User-Agent": UA } },
  );
  if (!relRes.ok) throw new Error(`Failed to fetch go-pmtiles release: ${relRes.status}`);
  const relJson = (await relRes.json()) as {
    assets: Array<{ name: string; browser_download_url: string }>;
  };
  const asset = relJson.assets.find(
    (a) =>
      a.name.includes("Linux_x86_64") &&
      a.name.endsWith(".tar.gz"),
  );
  if (!asset) throw new Error("No Linux_x86_64 tar.gz asset found in go-pmtiles release");

  const scratch = join(tmpdir(), `pmtiles-cli-${Date.now()}`);
  mkdirSync(scratch, { recursive: true });
  try {
    const tgzPath = join(scratch, "pmtiles.tar.gz");
    const dl = await fetch(asset.browser_download_url, { headers: { "User-Agent": UA } });
    if (!dl.ok) throw new Error(`Download failed: ${dl.status}`);
    await Bun.write(tgzPath, new Uint8Array(await dl.arrayBuffer()));
    await runCmd(["tar", "-xzf", tgzPath, "-C", scratch]);
    await Bun.write(binPath, Bun.file(join(scratch, "pmtiles")));
    chmodSync(binPath, 0o755);
    log(`Installed pmtiles CLI to ${binPath}`);
    return binPath;
  } finally {
    rmSync(scratch, { recursive: true, force: true });
  }
}

async function provisionFontsAndSprites(): Promise<void> {
  const s3Cfg = resolveS3Config();
  const markerCheck = s3Cfg
    ? await s3HeadObject("assets/sprites/v4/light@2x.png", s3Cfg)
    : null;
  const localSpriteCheck = join(TILES_DIR, "assets/sprites/v4/light@2x.png");
  if (markerCheck?.exists && existsSync(localSpriteCheck)) {
    log("Protomaps SDF fonts and v4 @2x sprites already provisioned in S3 & local cache.");
    return;
  }

  log("Downloading Protomaps basemaps-assets (SDF Unicode fonts + v4 @2x sprites)…");
  const scratch = join(tmpdir(), `skysolve-assets-${Date.now()}`);
  mkdirSync(scratch, { recursive: true });
  try {
    const res = await fetch(
      "https://codeload.github.com/protomaps/basemaps-assets/tar.gz/refs/heads/main",
      { headers: { "User-Agent": UA } },
    );
    if (!res.ok) throw new Error(`basemaps-assets download failed: ${res.status}`);
    const tgz = join(scratch, "assets.tar.gz");
    await Bun.write(tgz, new Uint8Array(await res.arrayBuffer()));
    await runCmd(["tar", "-xzf", tgz, "-C", scratch]);

    const extractedRoot = join(scratch, "basemaps-assets-main");
    const targets: Array<{ abs: string; rel: string; ct: string }> = [];

    for (const f of walkFiles(join(extractedRoot, "fonts"))) {
      if (!f.endsWith(".pbf")) continue;
      targets.push({
        abs: f,
        rel: `fonts/${relative(join(extractedRoot, "fonts"), f)}`,
        ct: "application/x-protobuf",
      });
    }
    for (const f of walkFiles(join(extractedRoot, "sprites/v4"))) {
      if (!f.endsWith(".json") && !f.endsWith(".png")) continue;
      targets.push({
        abs: f,
        rel: `sprites/v4/${relative(join(extractedRoot, "sprites/v4"), f)}`,
        ct: f.endsWith(".json") ? "application/json; charset=utf-8" : "image/png",
      });
    }

    log(`Mirroring ${targets.length} font/sprite assets to local cache & S3…`);
    let idx = 0;
    const workers = Array.from({ length: 16 }, async () => {
      while (idx < targets.length) {
        const cur = targets[idx++];
        const bytes = new Uint8Array(readFileSync(cur.abs));
        const localDest = join(TILES_DIR, "assets", cur.rel);
        mkdirSync(dirname(localDest), { recursive: true, mode: 0o700 });
        atomicWriteBytes(localDest, bytes, 0o600);
        if (s3Cfg) {
          await s3PutObjectBytes(`assets/${cur.rel}`, bytes, cur.ct, s3Cfg);
        }
      }
    });
    await Promise.all(workers);
    log(`Completed mirroring ${targets.length} font & sprite files.`);
  } finally {
    rmSync(scratch, { recursive: true, force: true });
  }
}

async function provisionGazetteer(): Promise<void> {
  const s3Cfg = resolveS3Config();
  const localDbPath = join(TILES_DIR, "places.sqlite");
  const remoteHead = s3Cfg
    ? await s3HeadObject("gazetteer/places.sqlite", s3Cfg)
    : null;
  if (existsSync(localDbPath) && statSync(localDbPath).size > 1_000_000 && remoteHead?.exists) {
    log("FTS5 global gazetteer (places.sqlite) already provisioned.");
    return;
  }

  log("Downloading GeoNames cities5000 global gazetteer…");
  const scratch = join(tmpdir(), `skysolve-geonames-${Date.now()}`);
  mkdirSync(scratch, { recursive: true });
  try {
    const zipPath = join(scratch, "cities5000.zip");
    const res = await fetch("https://download.geonames.org/export/dump/cities5000.zip", {
      headers: { "User-Agent": UA },
    });
    if (!res.ok) throw new Error(`GeoNames download failed: ${res.status}`);
    await Bun.write(zipPath, new Uint8Array(await res.arrayBuffer()));
    await runCmd(["python3", "-m", "zipfile", "-e", zipPath, scratch]);

    const txtContent = readFileSync(join(scratch, "cities5000.txt"), "utf8");
    const buildDbPath = join(scratch, "places.sqlite");
    const db = new Database(buildDbPath, { create: true });
    db.exec(`
      PRAGMA journal_mode = OFF;
      PRAGMA synchronous = OFF;
      CREATE TABLE places (
        geonameid INTEGER PRIMARY KEY,
        name TEXT NOT NULL,
        ascii_name TEXT NOT NULL,
        admin1 TEXT NOT NULL,
        country_code TEXT NOT NULL,
        lat REAL NOT NULL,
        lon REAL NOT NULL,
        population INTEGER NOT NULL,
        feature_code TEXT NOT NULL,
        lat_bucket INTEGER NOT NULL,
        lon_bucket INTEGER NOT NULL
      );
      CREATE VIRTUAL TABLE places_fts USING fts5(
        name,
        ascii_name,
        alternates,
        country_code,
        tokenize = 'unicode61 remove_diacritics 2'
      );
    `);

    const insPlace = db.prepare(
      `INSERT OR REPLACE INTO places
        (geonameid, name, ascii_name, admin1, country_code, lat, lon, population, feature_code, lat_bucket, lon_bucket)
       VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11)`,
    );
    const insFts = db.prepare(
      `INSERT INTO places_fts (rowid, name, ascii_name, alternates, country_code)
       VALUES (?1, ?2, ?3, ?4, ?5)`,
    );

    let count = 0;
    const lines = txtContent.split("\n");
    const tx = db.transaction(() => {
      for (const line of lines) {
        if (!line) continue;
        const cols = line.split("\t");
        if (cols.length < 15) continue;
        const id = Number(cols[0]);
        const name = cols[1]?.trim();
        const ascii = (cols[2] || name || "").trim();
        const alts = (cols[3] || "").split(",").slice(0, 12).join(" ");
        const lat = Number(cols[4]);
        const lon = Number(cols[5]);
        const fcode = (cols[7] || "PPL").trim();
        const cc = (cols[8] || "").trim();
        const admin1 = (cols[10] || "").trim();
        const pop = Number(cols[14] || 0);
        if (!id || !name || !Number.isFinite(lat) || !Number.isFinite(lon)) continue;
        insPlace.run(
          id,
          name,
          ascii,
          /^\d+$/.test(admin1) ? "" : admin1,
          cc,
          lat,
          lon,
          pop,
          fcode,
          Math.round(lat),
          Math.round(lon),
        );
        insFts.run(id, name, ascii, alts, cc);
        count++;
      }
    });
    tx();
    db.exec(`
      CREATE INDEX idx_places_grid ON places(lat_bucket, lon_bucket);
      INSERT INTO places_fts(places_fts) VALUES('optimize');
      VACUUM;
    `);
    db.close();

    const dbBytes = new Uint8Array(readFileSync(buildDbPath));
    mkdirSync(TILES_DIR, { recursive: true, mode: 0o700 });
    atomicWriteBytes(localDbPath, dbBytes, 0o600);
    if (s3Cfg) {
      await s3PutObjectBytes(
        "gazetteer/places.sqlite",
        dbBytes,
        "application/vnd.sqlite3",
        s3Cfg,
      );
    }
    log(`Built & uploaded FTS5 gazetteer (${count.toLocaleString()} places, ${(dbBytes.byteLength / (1024 * 1024)).toFixed(1)} MiB).`);
  } finally {
    rmSync(scratch, { recursive: true, force: true });
  }
}

async function extractAndUploadPmtiles(opts: {
  pmtilesCli: string;
  sourceUrl: string;
  s3Key: string;
  maxZoom: number;
  bbox?: [number, number, number, number];
}): Promise<{ bytes: number; sha256: string }> {
  const s3Cfg = resolveS3Config();
  if (!s3Cfg) throw new Error("S3 config required for archive upload");

  const existing = await s3HeadObject(opts.s3Key, s3Cfg);
  if (existing?.exists && existing.size > 1024) {
    log(`S3 archive ${opts.s3Key} already exists (${(existing.size / (1024 * 1024)).toFixed(1)} MiB).`);
    return { bytes: existing.size, sha256: existing.etag.replace(/"/g, "") };
  }

  const scratch = join(tmpdir(), `skysolve-pm-${Date.now()}-${Math.random().toString(36).slice(2, 7)}`);
  mkdirSync(scratch, { recursive: true });
  const outPath = join(scratch, "extract.pmtiles");
  try {
    const args = [
      opts.pmtilesCli,
      "extract",
      opts.sourceUrl,
      outPath,
      `--maxzoom=${opts.maxZoom}`,
    ];
    if (opts.bbox) {
      args.push(`--bbox=${opts.bbox.join(",")}`);
    }
    log(`Extracting ${opts.s3Key} (maxzoom=${opts.maxZoom}${opts.bbox ? ` bbox=${opts.bbox.join(",")}` : ""})…`);
    await runCmd(args);

    const bytes = new Uint8Array(readFileSync(outPath));
    const digest = sha256Hex(bytes);
    log(`Uploading ${opts.s3Key} (${(bytes.byteLength / (1024 * 1024)).toFixed(1)} MiB) to ${s3Cfg.endpoint}…`);
    await s3PutObjectBytes(opts.s3Key, bytes, "application/vnd.pmtiles", s3Cfg);
    return { bytes: bytes.byteLength, sha256: digest };
  } finally {
    rmSync(scratch, { recursive: true, force: true });
  }
}

async function resolveLatestPlanetBuild(): Promise<{
  url: string;
  key: string;
  size: number;
}> {
  try {
    const res = await fetch("https://build-metadata.protomaps.dev/builds.json", {
      headers: { "User-Agent": UA },
      signal: AbortSignal.timeout(8000),
    });
    if (res.ok) {
      const list = (await res.json()) as Array<{ key: string; size: number }>;
      if (Array.isArray(list) && list.length > 0) {
        const latest = list[list.length - 1];
        return {
          url: `https://build.protomaps.com/${latest.key}`,
          key: latest.key,
          size: latest.size,
        };
      }
    }
  } catch {}
  const fallbackHead = await fetch(PROTOMAPS_UPSTREAM_PLANET_URL, {
    method: "HEAD",
    headers: { "User-Agent": UA },
  });
  const sz = Number(fallbackHead.headers.get("content-length") || 0);
  const fname = PROTOMAPS_UPSTREAM_PLANET_URL.split("/").pop() || "planet-v4.pmtiles";
  return {
    url: PROTOMAPS_UPSTREAM_PLANET_URL,
    key: fname,
    size: sz,
  };
}

interface MultipartCheckpoint {
  target_s3_key: string;
  source_url: string;
  total_size: number;
  part_size: number;
  upload_id: string;
  completed_parts: Array<{ partNumber: number; etag: string }>;
}

async function syncFullPlanetStreamToS3(): Promise<void> {
  const s3Cfg = resolveS3Config();
  if (!s3Cfg) throw new Error("S3 configuration required for --sync-full-planet");
  await s3EnsureBucket(s3Cfg);

  const build = await resolveLatestPlanetBuild();
  if (!build.size || build.size < 1_000_000_000) {
    throw new Error(`Unexpected upstream planet build size: ${build.size}`);
  }
  const targetS3Key = `basemaps/planet-${build.key}`;
  const head = await s3HeadObject(targetS3Key, s3Cfg);
  if (head?.exists && head.size === build.size) {
    log(`Full planet ${targetS3Key} (${(build.size / 1e9).toFixed(2)} GB) is already complete in NUC S3!`);
    const manifest = await getActiveTileManifest(true);
    if (manifest.planet_vector_key !== targetS3Key) {
      manifest.planet_vector_key = targetS3Key;
      manifest.planet_sync = {
        status: "completed",
        target_key: targetS3Key,
        uploaded_bytes: build.size,
        total_bytes: build.size,
        updated_at: new Date().toISOString(),
      };
      await saveTileManifest(manifest);
    }
    return;
  }

  const PART_SIZE = 64 * 1024 * 1024; // 64 MiB parts (~2,144 parts for 131 GiB)
  const totalParts = Math.ceil(build.size / PART_SIZE);
  const checkpointKey = "basemaps/.planet-sync-checkpoint.json";

  let ckpt: MultipartCheckpoint | null = null;
  try {
    const rawCkpt = await s3GetObjectBytes(checkpointKey, s3Cfg);
    if (rawCkpt) {
      const parsed = JSON.parse(new TextDecoder().decode(rawCkpt.bytes)) as MultipartCheckpoint;
      if (
        parsed.target_s3_key === targetS3Key &&
        parsed.total_size === build.size &&
        parsed.part_size === PART_SIZE &&
        parsed.upload_id
      ) {
        ckpt = parsed;
        log(
          `Resuming S3 multipart upload ${ckpt.upload_id} (${ckpt.completed_parts.length}/${totalParts} parts done)…`,
        );
      }
    }
  } catch {}

  if (!ckpt) {
    const uploadId = await s3CreateMultipartUpload(
      targetS3Key,
      "application/vnd.pmtiles",
      s3Cfg,
    );
    ckpt = {
      target_s3_key: targetS3Key,
      source_url: build.url,
      total_size: build.size,
      part_size: PART_SIZE,
      upload_id: uploadId,
      completed_parts: [],
    };
    await s3PutObjectBytes(
      checkpointKey,
      new TextEncoder().encode(JSON.stringify(ckpt)),
      "application/json",
      s3Cfg,
    );
    log(`Initiated S3 multipart upload ${uploadId} for ${targetS3Key} (${totalParts} parts of 64 MiB)…`);
  }

  const doneSet = new Map<number, string>(
    ckpt.completed_parts.map((p) => [p.partNumber, p.etag]),
  );

  for (let partNum = 1; partNum <= totalParts; partNum++) {
    if (doneSet.has(partNum)) continue;

    const start = (partNum - 1) * PART_SIZE;
    const end = Math.min(build.size, start + PART_SIZE) - 1;
    const expectedLen = end - start + 1;

    const res = await fetch(build.url, {
      headers: {
        Range: `bytes=${start}-${end}`,
        "User-Agent": UA,
      },
    });
    if (res.status !== 206 && res.status !== 200) {
      throw new Error(`Upstream range ${start}-${end} failed with HTTP ${res.status}`);
    }
    const chunk = new Uint8Array(await res.arrayBuffer());
    if (chunk.byteLength !== expectedLen) {
      throw new Error(
        `Short read on part #${partNum}: got ${chunk.byteLength}, expected ${expectedLen}`,
      );
    }

    const etag = await s3UploadPart(
      targetS3Key,
      ckpt.upload_id,
      partNum,
      chunk,
      s3Cfg,
    );
    ckpt.completed_parts.push({ partNumber: partNum, etag });
    doneSet.set(partNum, etag);

    if (partNum % 4 === 0 || partNum === totalParts) {
      const uploadedBytes = Math.min(build.size, doneSet.size * PART_SIZE);
      await s3PutObjectBytes(
        checkpointKey,
        new TextEncoder().encode(JSON.stringify(ckpt)),
        "application/json",
        s3Cfg,
      );
      const manifest = await getActiveTileManifest(true);
      manifest.planet_sync = {
        status: "syncing",
        target_key: targetS3Key,
        uploaded_bytes: uploadedBytes,
        total_bytes: build.size,
        updated_at: new Date().toISOString(),
      };
      await saveTileManifest(manifest);
      const pct = ((uploadedBytes / build.size) * 100).toFixed(1);
      log(
        `Planet stream progress: ${pct}% (${(uploadedBytes / 1e9).toFixed(2)} / ${(build.size / 1e9).toFixed(2)} GB)`,
      );
    }
  }

  log(`Completing S3 multipart upload for ${targetS3Key}…`);
  await s3CompleteMultipartUpload(
    targetS3Key,
    ckpt.upload_id,
    ckpt.completed_parts,
    s3Cfg,
  );

  const verifiedHead = await s3HeadObject(targetS3Key, s3Cfg);
  if (!verifiedHead?.exists || verifiedHead.size !== build.size) {
    throw new Error(
      `Post-upload verification size mismatch on ${targetS3Key}: got ${verifiedHead?.size}, expected ${build.size}`,
    );
  }

  const manifest = await getActiveTileManifest(true);
  manifest.planet_vector_key = targetS3Key;
  manifest.planet_sync = {
    status: "completed",
    target_key: targetS3Key,
    uploaded_bytes: build.size,
    total_bytes: build.size,
    updated_at: new Date().toISOString(),
  };
  await saveTileManifest(manifest);
  log(`Full global z0–z15 planet cutover complete: s3://${s3Cfg.bucket}/${targetS3Key}`);
}

async function main(): Promise<void> {
  const args = new Set(process.argv.slice(2));
  if (args.has("--sync-full-planet")) {
    await syncFullPlanetStreamToS3();
    return;
  }

  mkdirSync(TILES_DIR, { recursive: true, mode: 0o700 });
  const s3Cfg = resolveS3Config();
  if (s3Cfg) {
    const ok = await s3EnsureBucket(s3Cfg);
    if (!ok) {
      throw new Error(`Could not verify/create S3 bucket '${s3Cfg.bucket}' at ${s3Cfg.endpoint}`);
    }
    log(`Verified S3 bucket s3://${s3Cfg.bucket} on ${s3Cfg.endpoint}`);
  } else {
    log("Notice: S3 env vars not set; provisioning local assets & gazetteer only.");
  }

  // 1. Mirror SDF Unicode Fonts & @2x Retina Sprites
  await provisionFontsAndSprites();

  // 2. Build & Upload SQLite FTS5 + Spatial Grid Global Gazetteer (`places.sqlite`)
  await provisionGazetteer();

  if (!s3Cfg) return;

  // 3. Extract Global Base Vector PMTiles (z0–z6) & Global Base Mapterhorn Terrain PMTiles (z0–z6, 512px WebP)
  const pmtilesCli = await ensurePmtilesCli();
  const build = await resolveLatestPlanetBuild();

  const baseVecKey = "basemaps/world-base-z7.pmtiles";
  await extractAndUploadPmtiles({
    pmtilesCli,
    sourceUrl: build.url,
    s3Key: baseVecKey,
    maxZoom: 7,
  });

  const baseDemKey = "terrain/terrain-base-z6.pmtiles";
  await extractAndUploadPmtiles({
    pmtilesCli,
    sourceUrl: "https://download.mapterhorn.com/planet.pmtiles",
    s3Key: baseDemKey,
    maxZoom: 6,
  });

  // 4. Extract 6 High-Priority z0–z15 Global Metro Packs Directly into NUC S3
  const manifest = await getActiveTileManifest(true);
  manifest.base_vector_key = baseVecKey;
  manifest.base_terrain_key = baseDemKey;
  manifest.gazetteer_key = "gazetteer/places.sqlite";

  for (const metro of DEFAULT_METROS) {
    const s3Key = `basemaps/regions/${metro.slug}-z15.pmtiles`;
    const res = await extractAndUploadPmtiles({
      pmtilesCli,
      sourceUrl: build.url,
      s3Key,
      maxZoom: 15,
      bbox: metro.bbox,
    });
    const id = `pmtiles_${metro.slug}_z15`;
    const packMeta: RegionalPackMeta = {
      id,
      name: metro.name,
      s3_key: s3Key,
      local_file: null,
      sha256: res.sha256,
      bytes: res.bytes,
      min_zoom: 0,
      max_zoom: 15,
      bbox: metro.bbox,
      uploaded_by: "provision-tiles",
      uploaded_at: new Date().toISOString(),
    };
    const existingIdx = manifest.regions.findIndex((r) => r.id === id);
    if (existingIdx >= 0) manifest.regions[existingIdx] = packMeta;
    else manifest.regions.push(packMeta);
  }

  await saveTileManifest(manifest);
  void PMTiles;
  log("Tile backbone provisioning complete!");
}

main().catch((err) => {
  console.error("[provision-tiles ERROR]", err);
  process.exit(1);
});
