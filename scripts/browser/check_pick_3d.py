from playwright.sync_api import sync_playwright
S="/tmp/"
B="/home/gary/.cache/ms-playwright/chromium_headless_shell-1259/chrome-headless-shell-linux64/chrome-headless-shell"
with sync_playwright() as p:
    b=p.chromium.launch(executable_path=B,args=["--no-sandbox","--enable-unsafe-swiftshader","--use-gl=angle","--use-angle=swiftshader"])
    pg=b.new_page(viewport={"width":1200,"height":900}); errs=[]; pg.on("pageerror",lambda e:errs.append(str(e)))
    import json,urllib.request
    d=json.load(urllib.request.urlopen("http://127.0.0.1:8766/synthetic/wall.json"))
    i=next(i for i,f in enumerate(d["frames"]) if i>100 and any(o[1]==-9 for o in f) and any(o[1]==-9 for o in d["frames"][i+1])); ft=i/d["fps"]
    pg.goto(f"http://127.0.0.1:8766/#run=synthetic&ft={ft+0.03}&view=3d"); pg.wait_for_timeout(2500)
    bp=pg.evaluate("window.WALL.project3d&&window.WALL.project3d(-1)"); print("ball screen pos",bp)
    pg.mouse.click(bp[0],bp[1]); pg.wait_for_timeout(300); print("3D ball click ->",pg.evaluate("window.WALL.sel&&window.WALL.sel.id"),pg.inner_text("#info-title"))
    pid=pg.evaluate("window.WALL.sample(window.WALL.time()).find(o=>o[1]===0)[0]"); pp=pg.evaluate(f"window.WALL.project3d({pid})")
    pg.mouse.click(pp[0],pp[1]); pg.wait_for_timeout(300); print("3D player click ->",pg.evaluate("window.WALL.sel.id"),"expected",pid)
    # orbit drag must NOT select/deselect
    box=pg.locator("#box3d").bounding_box(); pg.mouse.move(box["x"]+50,box["y"]+50); pg.mouse.down(); pg.mouse.move(box["x"]+120,box["y"]+80,steps=5); pg.mouse.up(); pg.wait_for_timeout(200)
    print("after drag sel still", pg.evaluate("window.WALL.sel&&window.WALL.sel.id"))
    pg.screenshot(path=S+"ui_3d_pick.png"); print("errors",errs); b.close()
