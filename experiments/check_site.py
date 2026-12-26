"""Exercise the actual offline file, including its worker and native replay handoff."""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

from playwright.sync_api import Page, expect, sync_playwright

from aisleflux.replay import Replay

from .site import ROOT

WIDTHS = (320, 360, 390, 520, 670, 740, 820, 1025, 1100, 1280, 1440)


def resize(page: Page, width: int):
    page.set_viewport_size({"width": width, "height": 960})
    page.evaluate("() => new Promise(r=>requestAnimationFrame(()=>requestAnimationFrame(r)))")
    assert page.evaluate("document.documentElement.scrollWidth<=innerWidth+1"), width
    clips = page.locator(
        "button:visible,.cell:visible,.scoreline:visible,#terms>div:visible,#inputs>div:visible"
    ).evaluate_all(
        "(els)=>els.filter(e=>e.scrollWidth>e.clientWidth+2).map(x=>x.outerHTML.slice(0,96))"
    )
    assert not clips, (width, clips)


def ready(page: Page):
    expect(page.locator("#busy")).to_be_hidden(timeout=10000)
    assert not page.locator("#error").is_visible(), page.locator("#error").inner_text()


def shot(page: Page, path: Path | None, label: str, locator: str | None = None):
    if path:
        path.mkdir(exist_ok=True, parents=True)
        file = path / (label + ".png")
        if locator:
            page.locator(locator).screenshot(path=file)
        else:
            page.screenshot(path=file, full_page=True)


def export(page: Page):
    with tempfile.TemporaryDirectory() as temp, page.expect_download() as result:
        page.locator("#save").click()
        item = result.value
        assert item.suggested_filename == "run.aflux"
        target = Path(temp) / item.suggested_filename
        item.save_as(target)
        replay = Replay.load(target)
        report = replay.audit()
        replay.reproduce()
        assert report.ticks == 640
        return replay


def edit_tile(page: Page, col: int, row: int):
    pos = page.locator("#map").evaluate(
        """(canvas,[col,row])=>{
       const w=canvas.clientWidth,h=canvas.clientHeight;
       const sx=Math.min(w/27.35,h/(17*.785)),sy=Math.min(sx,h/17.05);
       return {x:(w-26*sx)/2+(col+.5)*sx,y:(h-16*sy)/2+(row+.6)*sy};
    }""",
        [col, row],
    )
    page.locator("#map").click(position=pos)


def test_dialog(page: Page):
    page.locator("#explain").click()
    expect(page.locator("#inspector")).to_be_visible()
    for choice in page.locator("#inspectDir option").all():
        page.locator("#inspectDir").select_option(choice.get_attribute("value"))
        terms = [float(s) for s in page.locator("#terms b").all_text_contents()]
        assert len(terms) == 4 and abs(sum(terms[:3]) - terms[3]) < 0.0021, terms
    page.keyboard.press("Escape")
    expect(page.locator("#inspector")).to_be_hidden()


def verify(page: Page, shots: Path | None):
    start = (ROOT / "docs/index.html").resolve().as_uri()
    page.goto(start)
    ready(page)
    assert page.locator("#time").input_value() == "96"
    expect(page.locator("#ranks .active")).to_have_count(1)
    initial = export(page)
    assert initial.policy == "neural" and initial.seed == 17
    assert int(page.locator("#score").inner_text().replace(",", "")) == sum(
        (initial.frames[1:97, :, 0] == initial.frames[:96, :, 1]).sum(axis=1)
    )
    summary = json.loads((ROOT / "results/summary.json").read_text(encoding="utf8"))
    for lang in ("en", "zh"):
        for width in WIDTHS:
            resize(page, width)
            if width in (1440, 390):
                shot(page, shots, f"{lang}-lab-{width}")
        if lang == "en":
            shot(page, shots, "dispatch", ".grid")
        page.locator("#explain").click()
        expect(page.locator("#units>div")).to_have_count(8)
        expect(page.locator("#inputs>div")).to_have_count(32)
        for w in WIDTHS:
            resize(page, w)
        shot(page, shots, lang + "-scores", "#inspector")
        page.locator("#close").click()
        page.locator("#heat").click()
        expect(page.locator("#heat")).to_have_attribute("aria-pressed", "true")
        shot(page, shots, lang + "-traffic", ".floor")
        page.locator("#heat").click()
        page.locator("#studyLink").click()
        expect(page.locator("#study")).to_be_visible()
        for key, v in summary["neural_vs"].items():
            page.locator("#baseline").select_option(key)
            assert (
                page.locator("#overview strong").first.inner_text()
                == f"{v['median_pct']:+.2f}%"
            )
            values = page.locator("#matrix .cell.gain, #matrix .cell.loss").all_text_contents()
            assert len(values) == 24
            assert (
                max(
                    abs(float(x[:-1]) - y)
                    for x, y in zip(values, v["per_cell_pct"], strict=True)
                )
                < 0.0051
            )
        page.locator("#baseline").select_option("pibt")
        for width in WIDTHS:
            resize(page, width)
            if width in (1440, 390):
                shot(page, shots, f"{lang}-study-{width}")
        page.locator("#labLink").click()
        expect(page.locator("#lab")).to_be_visible()
        page.locator("#language").click()
    expect(page.locator("html")).to_have_attribute("lang", "en")
    page.locator("#once").click()
    expect(page.locator("#time")).to_have_value("97")
    page.locator("#rewind").click()
    expect(page.locator("#time")).to_have_value("0")
    page.locator("#speed").select_option("12")
    page.locator("#toggle").click()
    page.wait_for_function("Number(document.querySelector('#time').value)>1", timeout=5000)
    page.locator("#toggle").click()
    page.locator("#time").press("End")
    expect(page.locator("#time")).to_have_value("640")
    page.locator("#time").press("Home")
    page.locator("#map").press("ArrowRight")
    expect(page.locator("#time")).to_have_value("1")
    page.locator("#nextBot").click()
    ready(page)
    expect(page.locator("#watchName")).to_contain_text("008")
    page.locator("#prevBot").click()
    ready(page)
    expect(page.locator("#watchName")).to_contain_text("007")
    t = 1
    target = int(initial.frames[t, 12, 0])
    edit_tile(page, target % 26, target // 26)
    ready(page)
    expect(page.locator("#watchName")).to_contain_text("013")

    for policy, kind in zip(
        ("keep", "lane", "linear", "pibt", "neural"),
        ("gates", "alleys", "docks", "open", "racks"),
        strict=True,
    ):
        page.locator("#policy").select_option(policy)
        ready(page)
        page.locator("#layout").select_option(kind)
        ready(page)
        test_dialog(page)
        assert export(page).policy == policy

    page.locator("#drain").uncheck()
    ready(page)
    for item, value in (("seed", "4294967295"), ("robots", "48")):
        page.locator("#" + item).fill(value)
        page.locator("#" + item).press("Tab")
        ready(page)
    replay = export(page)
    assert not replay.drain and replay.seed == 2**32 - 1 and replay.frames.shape[1] == 48
    page.locator("#edit").click()
    page.locator('[data-brush="o"]').click()
    edit_tile(page, 0, 0)
    page.locator("#apply").click()
    expect(page.locator("#error")).to_be_visible()
    expect(page.locator("#error")).to_contain_text("two docks")
    edit_tile(page, 25, 15)
    page.locator("#apply").click()
    ready(page)
    custom = export(page)
    assert custom.rows[0][0] == custom.rows[-1][-1] == "o"
    page.locator("#edit").click()
    page.locator('[data-brush="#"]').click()
    edit_tile(page, 0, 1)
    page.locator("#undo").click()
    page.locator("#apply").click()
    ready(page)
    assert export(page).rows == custom.rows
    page.locator("#edit").click()
    page.keyboard.press("Escape")
    expect(page.locator("#tools")).to_be_hidden()
    page.locator("#shuffleBtn").click()
    ready(page)
    assert export(page).seed != replay.seed


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--channel")
    p.add_argument("--shots", type=Path)
    args = p.parse_args()
    with sync_playwright() as engine:
        browser = engine.chromium.launch(channel=args.channel, headless=True)
        page = browser.new_page(
            viewport={"width": 1440, "height": 960},
            reduced_motion="reduce",
            offline=True,
            locale="en-US",
        )
        errors = []
        page.on("pageerror", lambda err: errors.append(str(err)))
        page.on(
            "request",
            lambda r: errors.append(r.url) if r.url.startswith(("http:", "https:")) else None,
        )
        page.set_default_timeout(6000)
        try:
            verify(page, args.shots)
        finally:
            browser.close()
            if errors:
                print("Page errors", errors)
        assert not errors, errors
        print(
            f"{6 * len(WIDTHS)} layouts, 5 policies, editor, controls, offline worker, audited replay exports passed"
        )


if __name__ == "__main__":
    main()
