"""End-to-end browser, RBAC, and silent background coverage verification for SkySolve."""
import hashlib
import json
import math
import os
import pathlib
import struct
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parent.parent


def http_req(url: str, method: str = "GET", body: bytes | None = None, headers: dict[str, str] | None = None):
    req = urllib.request.Request(url, data=body, method=method, headers=headers or {})
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            return resp.status, dict(resp.headers), resp.read()
    except urllib.error.HTTPError as e:
        return e.code, dict(e.headers), e.read()
    except urllib.error.URLError:
        return 0, {}, b""


def extract_cookie(headers: dict[str, str]) -> str:
    for k, v in headers.items():
        if k.lower() == "set-cookie":
            return v.split(";", 1)[0]
    return ""


def verify_http_rbac_and_bundles(origin: str) -> None:
    # 1. Consumer bundle purity audit: zero file uploaders, zero XML/atlas prompts, zero admin tabs
    st, _, raw_consumer = http_req(f"{origin}/")
    assert st == 200, f"Expected 200 on /, got {st}"
    html = raw_consumer.decode("utf-8")
    forbidden_consumer_tokens = [
        'type="file"',
        "Clear maps",
        "OpenStreetMap .osm",
        "Import a scene atlas",
        "Collect 3D survey",
        "Auto-record sensor stream",
        "Inspect sky file",
        'data-tab="captures"',
        'data-tab="system"',
        'data-tab="data"',
    ]
    for token in forbidden_consumer_tokens:
        assert token not in html, f"Forbidden system/admin UI token leaked into consumer bundle: {token}"

    # 2. Unauthenticated admin routes must return 401
    for path in ["/api/admin/overview", "/api/admin/captures", "/api/admin/layers", "/api/admin/tiles/status", "/api/admin/users"]:
        code, _, _ = http_req(f"{origin}{path}")
        assert code == 401, f"Expected 401 for unauthenticated {path}, got {code}"

    # 3. Contributor session must receive 403 on all /api/admin/* endpoints
    code, hdrs, _ = http_req(
        f"{origin}/api/auth/login",
        method="POST",
        body=json.dumps({"username": "fielduser", "password": "field-password-99"}).encode(),
        headers={"Content-Type": "application/json", "Origin": origin},
    )
    assert code == 200, f"Contributor login failed: {code}"
    contrib_cookie = extract_cookie(hdrs)
    assert contrib_cookie, "Missing session cookie for contributor"

    for path in ["/api/admin/overview", "/api/admin/layers", "/api/admin/tiles/status", "/api/admin/users"]:
        code, _, _ = http_req(f"{origin}{path}", headers={"Cookie": contrib_cookie})
        assert code == 403, f"Expected 403 for contributor on {path}, got {code}"

    code, _, _ = http_req(
        f"{origin}/api/admin/layers/pmtiles",
        method="POST",
        body=b"PMTiles_forbidden_check",
        headers={"Cookie": contrib_cookie, "Origin": origin, "Content-Type": "application/octet-stream"},
    )
    assert code == 403, f"Expected 403 for contributor pmtiles upload, got {code}"

    code, _, _ = http_req(
        f"{origin}/api/admin/training/retrain",
        method="POST",
        headers={"Cookie": contrib_cookie, "Origin": origin},
    )
    assert code == 403, f"Expected 403 for contributor retrain, got {code}"

    # 3b. Contributor CAN silently stream SHA-256-verified .skypack telemetry under the hood
    w, h = 80, 60
    hdr_json = json.dumps(
        {
            "device": "iPhone 15 Pro (iOS 17.5)",
            "lens_preset": "iphone15pro_0.5x",
            "weather_tag": "clear_day",
            "cam": {"w": w, "h": h, "f": 42.0, "cx": 39.5, "cy": 29.5},
            "format": {"bayer16": "rggb"},
            "bit_depth": 16,
            "black_level": 0,
            "frame_times": [10.0, 10.06],
            "imu": [
                {
                    "mono": 9.95 + i * 0.01,
                    "accel": [0.0, 6.93, -6.93],
                    "gyro": [0.01, -0.01, 0.0],
                    "mag_ut": [22.4, 5.1, -41.8],
                    "compass_deg": None,
                    "pressure_hpa": 1014.2,
                    "temp_c": 18.0,
                }
                for i in range(15)
            ],
        }
    ).encode()
    pixels = bytearray()
    for _ in range(2):
        for y in range(h):
            for x in range(w):
                grad = 0.35 + 0.55 * (1.0 - y / h) + 0.1 * math.cos((x - 52) / 18.0)
                if (y % 2 == 0) and (x % 2 == 0):
                    val = int(max(400, min(64000, grad * 26000)))
                elif (y % 2 == 1) and (x % 2 == 1):
                    val = int(max(400, min(64000, grad * 42000)))
                else:
                    val = int(max(400, min(64000, grad * 33000)))
                pixels.extend(struct.pack("<H", val))
    eval_json = json.dumps(
        {
            "ref_lat": 37.7749,
            "ref_lon": -122.4194,
            "ref_alt_m": 18.0,
            "unverified_device_utc": 1774033200.0,
            "notes": "e2e_verification",
        }
    ).encode()
    skypack = (
        b"SKYPACK1"
        + struct.pack("<I", len(hdr_json))
        + hdr_json
        + struct.pack("<I", len(pixels))
        + bytes(pixels)
        + b"EVALTRTH"
        + struct.pack("<I", len(eval_json))
        + eval_json
    )
    pack_sha = hashlib.sha256(skypack).hexdigest()
    code, _, sync_body = http_req(
        f"{origin}/api/telemetry/skypack",
        method="POST",
        body=skypack,
        headers={
            "Cookie": contrib_cookie,
            "Origin": origin,
            "Content-Type": "application/octet-stream",
            "X-SkySolve-Content-SHA256": pack_sha,
            "Idempotency-Key": pack_sha,
        },
    )
    assert code == 200, f"Contributor telemetry upload failed: {code} {sync_body!r}"
    sync_resp = json.loads(sync_body)
    assert sync_resp.get("ok") is True and sync_resp.get("synced") is True
    assert "captures_count" not in sync_resp, "Contributor response must not leak global dataset counts"

    # 3c. Direct native iOS first-party token login (`POST /api/auth/token`) works without browser OIDC sheet
    code, _, tok_body = http_req(
        f"{origin}/api/auth/token",
        method="POST",
        body=json.dumps({"username": "fielduser", "password": "field-password-99", "client_id": "skysolve-ios"}).encode(),
        headers={"Content-Type": "application/json"},
    )
    assert code == 200, f"Native mobile login failed: {code} {tok_body!r}"
    tok_json = json.loads(tok_body)
    assert tok_json.get("ok") is True and tok_json.get("access_token") and tok_json.get("refresh_token")

    code, _, st_body = http_req(
        f"{origin}/api/status",
        headers={"Authorization": f"Bearer {tok_json['access_token']}"},
    )
    assert code == 200 and json.loads(st_body)["authenticated_user"] == "fielduser"

    # 4. Admin session succeeds on /api/admin/* and publishes pre-indexed OSM coverage
    code, hdrs, _ = http_req(
        f"{origin}/api/auth/login",
        method="POST",
        body=json.dumps({"username": "opsadmin", "password": "admin-password-99"}).encode(),
        headers={"Content-Type": "application/json", "Origin": origin},
    )
    assert code == 200, f"Admin login failed: {code}"
    admin_cookie = extract_cookie(hdrs)
    assert admin_cookie, "Missing session cookie for admin"

    osm_xml = b"""<?xml version="1.0" encoding="UTF-8"?>
<osm version="0.6">
  <node id="1" lat="37.7749" lon="-122.4194"/>
  <node id="2" lat="37.7765" lon="-122.4172"/>
  <node id="3" lat="37.7758" lon="-122.4160"/>
  <way id="10">
    <nd ref="1"/><nd ref="2"/><nd ref="3"/>
    <tag k="highway" v="primary"/>
    <tag k="name" v="Market Street"/>
  </way>
</osm>"""
    code, _, layer_body = http_req(
        f"{origin}/api/admin/layers/osm",
        method="POST",
        body=osm_xml,
        headers={
            "Cookie": admin_cookie,
            "Origin": origin,
            "Content-Type": "application/octet-stream",
            "X-SkySolve-Layer-Name": "San Francisco Core",
        },
    )
    assert code == 200, f"Admin OSM layer publish failed: {code} {layer_body!r}"
    layer_json = json.loads(layer_body)
    assert layer_json["layer"]["feature_count"] == 1

    # 5. Public consumer coverage, geocode, worker, and tile endpoints
    code, cov_hdrs, cov_raw = http_req(f"{origin}/api/public/coverage?lat=37.775&lon=-122.418")
    assert code == 200
    cov = json.loads(cov_raw)
    assert len(cov["ways"]) == 1 and cov["ways"][0]["name"] == "Market Street"
    etag = next((v for k, v in cov_hdrs.items() if k.lower() == "etag"), "")
    assert etag
    code304, _, _ = http_req(
        f"{origin}/api/public/coverage?lat=37.775&lon=-122.418",
        headers={"If-None-Match": etag},
    )
    assert code304 == 304

    code_wkr, wkr_hdrs, wkr_raw = http_req(f"{origin}/maplibre-worker.js")
    assert code_wkr == 200 and len(wkr_raw) > 100_000, f"Worker route failed: {code_wkr}"
    wkr_ct = next((v for k, v in wkr_hdrs.items() if k.lower() == "content-type"), "")
    assert "javascript" in wkr_ct

    code_geo, _, geo_raw = http_req(f"{origin}/api/public/geocode?q=Market+Street&lat=37.775&lon=-122.418")
    assert code_geo == 200 and json.loads(geo_raw)["results"][0]["name"] == "Market Street"

    code_rev, _, rev_raw = http_req(f"{origin}/api/public/geocode/reverse?lat=37.775&lon=-122.419")
    assert code_rev == 200 and "Market Street" in json.loads(rev_raw)["label"]

    code_spr, _, _ = http_req(f"{origin}/api/public/tiles/sprites/light@2x.json")
    assert code_spr == 200
    code_dem, _, dem_raw = http_req(f"{origin}/api/public/tiles/terrain/2/1/1.webp")
    assert code_dem == 200 and len(dem_raw) > 20
    code_adm_tiles, _, adm_tiles_raw = http_req(f"{origin}/api/admin/tiles/status", headers={"Cookie": admin_cookie})
    assert code_adm_tiles == 200 and json.loads(adm_tiles_raw)["ok"] is True


def run_browser_verification(origin: str, screen_dir: str | None) -> None:
    from playwright.sync_api import sync_playwright

    chrome_path = os.getenv("SKYSOLVE_CHROME")
    if not chrome_path:
        candidates = sorted(pathlib.Path.home().glob(".cache/ms-playwright/chromium-*/chrome-linux/chrome"))
        if candidates:
            chrome_path = str(candidates[-1])

    media_flags = [
        "--use-" + "fake-device-for-media-stream",
        "--use-" + "fake-ui-for-media-stream",
        "--enable-webgl",
        "--ignore-gpu-blocklist",
        "--use-angle=swiftshader",
    ]
    with sync_playwright() as pw:
        launch_kwargs = {"args": media_flags}
        if chrome_path and pathlib.Path(chrome_path).exists():
            launch_kwargs["executable_path"] = chrome_path
        browser = pw.chromium.launch(**launch_kwargs)

        # 1. Consumer Mobile & Desktop Map Verification
        consumer_ctx = browser.new_context(
            viewport={"width": 393, "height": 852},
            device_scale_factor=2,
            is_mobile=True,
            has_touch=True,
        )
        page = consumer_ctx.new_page()
        errors: list[str] = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.set_default_timeout(8000)

        page.goto(origin)
        page.wait_for_selector("#openVisorBtn")
        assert page.locator('input[type="file"]').count() == 0
        assert page.locator(".tab-bar").count() == 0
        assert "Clear maps" not in page.content()

        # Search jump to published street ("Market Street")
        page.fill("#searchInput", "Market Street")
        page.locator("#searchForm").evaluate("f => f.requestSubmit()")
        page.wait_for_timeout(350)

        if screen_dir:
            pathlib.Path(screen_dir).mkdir(parents=True, exist_ok=True)
            page.screenshot(path=str(pathlib.Path(screen_dir) / "consumer-mobile.png"))

        # Open automatic Live View camera visor (zero manual lock button)
        page.click("#openVisorBtn")
        page.wait_for_selector("#visorDialog[open]")
        page.wait_for_timeout(350)
        if screen_dir:
            page.screenshot(path=str(pathlib.Path(screen_dir) / "consumer-visor.png"))
        page.click("#visorCloseBtn")

        # Open optional read-only Stats for Nerds dialog
        page.click("#nerdStatsBtn")
        page.wait_for_selector("#nerdDialog[open]")
        page.click("#nerdCloseBtn")

        # Verify offline PWA reload
        page.evaluate("navigator.serviceWorker.ready.then(() => true)")
        consumer_ctx.set_offline(True)
        page.reload()
        page.wait_for_selector("#openVisorBtn")
        consumer_ctx.set_offline(False)
        assert not errors, f"Consumer page errors: {errors}"
        consumer_ctx.close()

        # 2. Contributor attempting /admin must hit 403 Forbidden Gate
        contrib_ctx = browser.new_context(viewport={"width": 1360, "height": 880}, device_scale_factor=2)
        cpage = contrib_ctx.new_page()
        cpage.goto(f"{origin}/admin")
        cpage.wait_for_selector("#adminUsername")
        cpage.fill("#adminUsername", "fielduser")
        cpage.fill("#adminPassword", "field-password-99")
        cpage.click("#adminLoginBtn")
        cpage.wait_for_selector("#adminForbiddenGate:not([hidden])")
        assert cpage.locator("#adminShell").is_hidden()
        contrib_ctx.close()

        # 3. Admin Console 4-Canvas Analytics Observatory & Sections Verification
        admin_ctx = browser.new_context(viewport={"width": 1400, "height": 900}, device_scale_factor=2)
        apage = admin_ctx.new_page()
        admin_errors: list[str] = []
        apage.on("pageerror", lambda e: admin_errors.append(str(e)))
        apage.goto(f"{origin}/admin")
        apage.wait_for_selector("#adminUsername")
        apage.fill("#adminUsername", "opsadmin")
        apage.fill("#adminPassword", "admin-password-99")
        apage.click("#adminLoginBtn")
        apage.wait_for_selector("#adminShell:not([hidden])")

        for cid in ["#domeCanvas", "#rgbCanvas", "#convCanvas", "#geoCanvas"]:
            w = apage.locator(cid).evaluate("c => c.width")
            assert w > 200, f"Canvas {cid} did not initialize HiDPI buffer"

        if screen_dir:
            apage.wait_for_timeout(350)
            apage.screenshot(path=str(pathlib.Path(screen_dir) / "admin-observatory.png"))

        apage.click('button[data-sec="layers"]')
        apage.wait_for_selector("text=San Francisco Core")
        if screen_dir:
            apage.screenshot(path=str(pathlib.Path(screen_dir) / "admin-coverage.png"))

        apage.click('button[data-sec="models"]')
        apage.wait_for_selector("#triggerRetrainBtn")
        if screen_dir:
            apage.screenshot(path=str(pathlib.Path(screen_dir) / "admin-models.png"))

        assert not admin_errors, f"Admin console errors: {admin_errors}"
        admin_ctx.close()
        browser.close()


def main() -> None:
    external_origin = os.getenv("SKYSOLVE_ORIGIN")
    screen_dir = os.getenv("SKYSOLVE_SCREEN_DIR")

    if external_origin:
        verify_http_rbac_and_bundles(external_origin)
        run_browser_verification(external_origin, screen_dir)
        print("Consumer isolation, RBAC security, silent coverage sync, and Admin Observatory passed.")
        return

    with tempfile.TemporaryDirectory() as td:
        port = 18765
        origin = f"http://127.0.0.1:{port}"
        env = {
            **os.environ,
            "SKYSOLVE_DATA_DIR": td,
            "PORT": str(port),
            "HOST": "127.0.0.1",
            "PUBLIC_ORIGIN": origin,
            "TILE_UPSTREAM_READTHROUGH": "false",
        }
        subprocess.run(
            ["bun", "serve.ts", "user", "create", "opsadmin", "--role", "admin"],
            cwd=ROOT,
            env={**env, "OIDC_USER_PASSWORD": "admin-password-99"},
            check=True,
            stdout=subprocess.DEVNULL,
        )
        subprocess.run(
            ["bun", "serve.ts", "user", "create", "fielduser", "--role", "contributor"],
            cwd=ROOT,
            env={**env, "OIDC_USER_PASSWORD": "field-password-99"},
            check=True,
            stdout=subprocess.DEVNULL,
        )
        srv = subprocess.Popen(
            ["bun", "serve.ts"],
            cwd=ROOT,
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
        try:
            for _ in range(40):
                code, _, _ = http_req(f"{origin}/healthz")
                if code == 200:
                    break
                time.sleep(0.15)
            else:
                raise RuntimeError("serve.ts did not become ready on /healthz")

            verify_http_rbac_and_bundles(origin)
            run_browser_verification(origin, screen_dir)
            print("Consumer isolation, RBAC security, silent coverage sync, and Admin Observatory passed.")
        finally:
            srv.terminate()
            srv.wait(timeout=5)


if __name__ == "__main__":
    main()
