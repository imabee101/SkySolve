import { readFileSync as read, mkdirSync, existsSync } from "node:fs";
mkdirSync("dist", { recursive: true });
const result = await Bun.build({
  entrypoints: ["web/main.ts"],
  target: "browser",
  format: "iife",
  minify: true,
});
if (!result.success) throw result.logs;
let html = read("web/index.html", "utf8");
const values = {
  APP: await result.outputs[0].text(),
  STYLE: read("web/style.css", "utf8"),
  ENGINE: read("target/wasm32-unknown-unknown/release/skysolve.wasm").toString("base64"),
  LAND: read("data/land.json", "utf8"),
};
for (const [k, v] of Object.entries(values)) html = html.replace("/*" + k + "*/", () => v);
await Bun.write("dist/index.html", html);
await Bun.write("dist/sw.js", read("web/sw.js", "utf8").replace("BUILD_ID", Bun.hash(html).toString(36)));
for (const f of ["icon.svg", "manifest.webmanifest"]) await Bun.write("dist/" + f, Bun.file("web/" + f));
if (existsSync("ios/SkySolve/Resources")) {
  await Bun.write("ios/SkySolve/Resources/index.html", html);
}
console.log("Compiled app", html.length);
