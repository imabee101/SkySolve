import { existsSync, mkdirSync, readFileSync as read } from "node:fs";

mkdirSync("dist", { recursive: true });

const [consumerJs, adminJs] = await Promise.all([
  Bun.build({
    entrypoints: ["web/consumer/main.ts"],
    target: "browser",
    format: "iife",
    minify: true,
  }),
  Bun.build({
    entrypoints: ["web/admin/main.ts"],
    target: "browser",
    format: "iife",
    minify: true,
  }),
]);

if (!consumerJs.success) throw consumerJs.logs;
if (!adminJs.success) throw adminJs.logs;

const landJson = read("data/land.json", "utf8");
const wasmBase64 = read(
  "target/wasm32-unknown-unknown/release/skysolve.wasm",
).toString("base64");

let consumerHtml = read("web/consumer/index.html", "utf8");
const consumerTokens: Record<string, string> = {
  APP: await consumerJs.outputs[0].text(),
  STYLE: read("web/consumer/consumer.css", "utf8"),
  ENGINE: wasmBase64,
  LAND: landJson,
};
for (const [k, v] of Object.entries(consumerTokens)) {
  consumerHtml = consumerHtml.replace("/*" + k + "*/", () => v);
}

let adminHtml = read("web/admin/admin.html", "utf8");
const adminTokens: Record<string, string> = {
  APP: await adminJs.outputs[0].text(),
  STYLE: read("web/admin/admin.css", "utf8"),
  LAND: landJson,
};
for (const [k, v] of Object.entries(adminTokens)) {
  adminHtml = adminHtml.replace("/*" + k + "*/", () => v);
}

await Bun.write("dist/index.html", consumerHtml);
await Bun.write("dist/admin.html", adminHtml);
await Bun.write(
  "dist/sw.js",
  read("web/sw.js", "utf8").replace(
    "BUILD_ID",
    Bun.hash(consumerHtml).toString(36),
  ),
);

for (const f of ["icon.svg", "manifest.webmanifest"]) {
  await Bun.write("dist/" + f, Bun.file("web/" + f));
}

if (existsSync("ios/SkySolve/Resources")) {
  await Bun.write("ios/SkySolve/Resources/index.html", consumerHtml);
}

console.log(
  `Compiled consumer (${consumerHtml.length} B) and admin (${adminHtml.length} B)`,
);
