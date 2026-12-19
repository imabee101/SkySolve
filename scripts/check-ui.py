"""Browser smoke test with a test camera. Start Bun first. Optional first argument is a test-only atlas."""
import os,sys,json,tempfile,pathlib
from playwright.sync_api import sync_playwright
with sync_playwright() as pw, tempfile.TemporaryDirectory() as td:
    browser=pw.chromium.launch(executable_path=os.getenv('SKYSOLVE_CHROME'),args=['--use-fake-device-for-media-stream','--use-fake-ui-for-media-stream'])
    ctx=browser.new_context(viewport={'width':393,'height':852},device_scale_factor=1,is_mobile=True,has_touch=True)
    page=ctx.new_page()
    errors=[]
    page.on("pageerror",lambda e:errors.append(str(e)))
    page.set_default_timeout(8000)
    page.goto(os.getenv('SKYSOLVE_ORIGIN','http://127.0.0.1:3000/'))
    page.wait_for_selector('text=Import a scene atlas')
    if os.getenv('SKYSOLVE_SCREEN'):page.screenshot(path=os.getenv('SKYSOLVE_SCREEN'))
    page.locator('#scan').click()
    assert 'Visual coverage' in page.locator('#title').inner_text()
    page.locator('#close').click()
    page.locator('button[data-tab=utc]').click()
    assert 'unverified' in page.locator('#source').inner_text().lower()
    page.locator('button[data-tab=data]').click()
    fixture=pathlib.Path(td)/"observation.json"
    fixture.write_text(json.dumps(json.load(open('tests/observations.json'))[0]))
    with page.expect_file_chooser() as chooser:page.locator('#inspect').click()
    chooser.value.set_files(str(fixture))
    page.wait_for_selector("text=Recorded observation")
    assert '2026-' in page.locator('#guide').inner_text()
    assert 'unverified' in page.locator('#source').inner_text().lower()
    page.locator('#close').click()
    page.locator('#collect').click()
    page.wait_for_selector("#shoot:enabled")
    page.locator('#close').click()
    if len(sys.argv)>1:
        with page.expect_file_chooser() as chooser:page.locator('#load').click()
        chooser.value.set_files(sys.argv[1])
        page.wait_for_selector('text=29 views')
    page.evaluate('navigator.serviceWorker.ready.then(()=>true)')
    ctx.set_offline(True);page.reload()
    if len(sys.argv)>1:
        page.locator('button[data-tab=data]').click()
        page.wait_for_selector('text=29 views')
    else:page.wait_for_selector('text=Import a scene atlas')
    assert not errors, errors
    print('Offline reload, test camera, file inspection and clock isolation passed.')
    browser.close()
