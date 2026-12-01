# The SVG page (wfe/svg) driven headlessly: a picture uploaded, drawn, the page captured while it writes and when done.
#   python shot-svg.py URL PICTURE OUTPREFIX        (playwright's chromium)
import sys, asyncio
from playwright.async_api import async_playwright


async def main(url, pic, out):
    async with async_playwright() as p:
        b = await p.chromium.launch()
        pg = await b.new_page(viewport={"width": 1400, "height": 1100})
        logs = []
        pg.on("console", lambda m: logs.append(f"{m.type}: {m.text}"))
        pg.on("pageerror", lambda e: logs.append(f"pageerror: {e}"))
        await pg.goto(url)
        await pg.wait_for_selector("section.panel", timeout=20000)
        await pg.set_input_files("input[type=file]", pic)
        await pg.wait_for_selector("img.thumb", timeout=10000)
        await pg.click("#go")
        await pg.wait_for_timeout(6000)
        await pg.screenshot(path=out + "-live.png", full_page=True)
        await pg.wait_for_selector("figure.page", timeout=1800000)
        await pg.wait_for_timeout(800)
        await pg.screenshot(path=out + "-done.png", full_page=True)
        await pg.click("button.tab:has-text(\"Over the picture\")")
        await pg.wait_for_timeout(600)
        await pg.screenshot(path=out + "-overlay.png", full_page=True)
        print("\n".join(logs) or "no console output")
        await b.close()


asyncio.run(main(sys.argv[1], sys.argv[2], sys.argv[3]))
