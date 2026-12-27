"""Offline browser acceptance. No real microphone, speakers, remote assets or server."""

from __future__ import annotations

import argparse
import base64
import io
import json
import time
import wave
from pathlib import Path

import numpy as np
import torch
from playwright.sync_api import expect, sync_playwright

from hopmask import HOP, RATE
from hopmask.weights import loads

from .bundle_data import embedded

HERE = Path(__file__).parent


def pcm_bytes(x):
    f = io.BytesIO()
    with wave.open(f, "wb") as w:
        w.setparams((1, 2, RATE, len(x), "NONE", "not compressed"))
        w.writeframes(x.astype("<i2").tobytes())
    return f.getvalue()


def eventually(page, expression):
    # Playwright wait_for_function evaluates a string on the page. Keep the
    # lab's CSP in force and poll a read-only assertion through the driver.
    deadline = time.monotonic() + 8
    while time.monotonic() < deadline:
        if page.evaluate(expression):
            return
        page.wait_for_timeout(40)
    raise AssertionError(expression)


def ready(page):
    page.locator("#busy").wait_for(state="hidden", timeout=12000)
    assert page.locator("#save").is_enabled()


def save(page):
    with page.expect_download() as grab:
        page.locator("#save").click()
    download = grab.value
    with wave.open(str(download.path()), "rb") as rec:
        assert rec.getparams()[:3] == (1, 2, RATE)
        return np.frombuffer(rec.readframes(rec.getnframes()), dtype="<i2").copy()


def test_tracks(page):
    ready(page)
    assert page.locator("#samples .sample").count() == 5
    page.locator("#loop").click()
    page.locator("#play").click()
    eventually(page, "Number(document.querySelector('#seek').value) > 0.08")
    for i, track in enumerate(["noisy", "enhanced", "removed", "clean"], 1):
        page.keyboard.press(str(i))
        assert page.locator(f"[data-track={track}]").get_attribute("aria-pressed") == "true"
        assert page.locator("#play").get_attribute("data-action") == "pause"
    page.keyboard.press("2")
    for name in ("phase", "magnitude"):
        page.locator(f"[data-model={name}]").click()
        ready(page)
        eventually(page, "document.getElementById('play').dataset.action==='pause'")
        assert page.locator("[data-track=enhanced]").get_attribute("aria-pressed") == "true"
    count = "() => [window.fakeInput.runs, window.fakeInput.starts]"
    before = page.evaluate(count)
    assert before[0] == 3 and before[1] > 0
    for name in ("complex", "magnitude", "phase", "complex"):
        page.locator(f"[data-model={name}]").click()
        ready(page)
        assert page.locator("#play").get_attribute("data-action") == "pause"
    assert page.evaluate(count) == before
    page.keyboard.press("k")
    assert page.locator("#play").get_attribute("data-action") == "play"
    seek = page.locator("#seek")
    seek.press("Home")
    seek.press("ArrowRight")
    assert abs(float(seek.input_value()) - 0.1) < 0.002
    seek.press("Shift+ArrowRight")
    assert abs(float(seek.input_value()) - 1.1) < 0.002
    # The cursor is shared by all versions, even while paused.
    page.locator("[data-model=phase]").click()
    assert abs(float(seek.input_value()) - 1.1) < 0.002
    page.locator("[data-model=complex]").click()
    page.locator("#loop").click()
    for idx in (2, 1, 4, 3, 0):
        page.locator(f"[data-sample='{idx}']").click()
        ready(page)
        assert page.locator(f"[data-sample='{idx}']").get_attribute("aria-pressed") == "true"
        assert "dB" in page.locator("#quality").inner_text()
    # A new request must win even if a previous worker response is in flight.
    page.evaluate("""() => {
      [4,0,2,1].forEach(i => document.querySelectorAll('.sample')[i].click());
    }""")
    ready(page)
    assert page.locator("[data-sample='1']").get_attribute("aria-pressed") == "true"
    # Return to a cached result before an uncached prediction arrives.
    page.evaluate("""() => {
      for (const model of ["phase", "complex"]) {
        document.querySelector("[data-model="+model+"]").click();
      }
    }""")
    ready(page)
    assert page.locator("[data-model=complex]").get_attribute("aria-pressed") == "true"


def test_file(page, data):
    x = np.random.default_rng(35).integers(-11000, 11000, size=8151, dtype=np.int16)
    payload = dict(name="local <b>test</b>.wav", mimeType="audio/wav", buffer=pcm_bytes(x))
    page.locator("#file").set_input_files(payload)
    expect(page.locator("#fileName")).to_have_text(payload["name"])
    ready(page)
    assert page.locator("#fileName").text_content() == payload["name"]
    assert page.locator("#fileName b").count() == 0
    assert page.locator("[data-track=clean]").is_disabled()
    assert "Level" in page.locator("#qualityLabel").inner_text()
    page.locator("#mix").fill("0")
    np.testing.assert_array_equal(save(page), x)
    page.locator("#mix").fill("100")
    for name, model in data["models"].items():
        page.locator(f"[data-model={name}]").click()
        ready(page)
        ref = loads(base64.b64decode(model["weights"]))
        output = ref.enhance(torch.tensor(x, dtype=torch.float32)[None] / 32768)
        target = output[0].mul(32768).round().clip(-32768, 32767).numpy()
        np.testing.assert_allclose(save(page).astype(float), target, atol=1, rtol=0)
    page.locator("#file").set_input_files(dict(payload, buffer=b"invalid wav"))
    page.locator("#toast").wait_for(state="visible")
    ready(page)
    assert page.locator("#fileName").text_content() == payload["name"]
    page.locator("#back").click()
    ready(page)
    page.locator("[data-model=complex]").click()
    ready(page)


def test_worklet(page, data):
    source = (HERE / "audio-check.js").read_text(encoding="utf8").strip().removesuffix(";")
    source = source[source.index("async (") :]
    # Recover the waveform from a real OfflineAudioContext, including startup.
    x = np.random.default_rng(414).normal(0, 0.08, size=7109).astype(np.float32)
    model = data["models"]["complex"]["weights"]
    net = loads(base64.b64decode(model))
    reference = net.enhance(torch.from_numpy(x)[None])[0].numpy()
    for wet in (0.0, 0.35, 1.0):
        rendered = page.evaluate(
            source, dict(wasm=data["wasm"], weights=model, audio=x.tolist(), wet=wet)
        )
        assert not any(rendered[: 2 * HOP])
        np.testing.assert_allclose(
            rendered[2 * HOP :], (1 - wet) * x + wet * reference, atol=1e-5, rtol=0
        )
    print("Rendered worklet agrees with PyTorch at 0%, 35%, 100%. Delay is 256 samples.")


def test_live(page):
    assert page.evaluate("window.fakeInput?.ready && window.fakeInput.requests===0")
    page.locator("#live").click()
    page.locator("#loopClip").click()
    eventually(page, "document.getElementById('liveStatus').textContent.includes('blocks')")
    assert page.evaluate("window.fakeInput.requests===0")
    assert page.locator("#monitor").get_attribute("aria-pressed") == "true"
    page.locator("#bypass").click()
    assert page.locator("#bypass").get_attribute("aria-pressed") == "true"
    page.locator("#stopLive").click()
    for stop in ("stop", "close", "escape"):
        if not page.locator("#liveDialog").is_visible():
            page.locator("#live").click()
        page.locator("#mic").click()
        eventually(page, "document.getElementById('liveStatus').textContent.includes('blocks')")
        assert page.locator("#monitor").get_attribute("aria-pressed") == "false"
        if stop == "stop":
            page.locator("#stopLive").click()
        elif stop == "close":
            page.locator("#liveClose").click()
        else:
            page.keyboard.press("Escape")
        eventually(page, "window.fakeInput.tracks.every(t=>t.readyState==='ended')")
    assert page.evaluate("window.fakeInput.requests===3")
    page.evaluate("window.fakeInput.deny=true")
    page.locator("#live").click()
    page.locator("#mic").click()
    eventually(
        page, "document.getElementById('liveStatus').textContent.includes('permissions')"
    )
    assert page.locator("#mic").is_enabled() and page.locator("#monitor").is_disabled()
    # A user can close a dialog while the browser's permission prompt is open.
    # Resolve a delayed request after a separate clip session has started.
    page.evaluate("() => {window.fakeInput.deny=false; window.fakeInput.defer=true;}")
    page.locator("#mic").click()
    eventually(page, "typeof window.fakeInput.release==='function'")
    page.locator("#liveClose").click()
    page.locator("#live").click()
    page.locator("#loopClip").click()
    eventually(page, "document.getElementById('liveStatus').textContent.includes('blocks')")
    page.evaluate("window.fakeInput.release()")
    eventually(page, "window.fakeInput.tracks.every(t=>t.readyState==='ended')")
    assert page.locator("#monitor").get_attribute("aria-pressed") == "true"
    assert page.evaluate("window.fakeInput.requests===5")
    page.locator("#liveClose").click()


def test_inspection(page):
    expect(page.locator("[data-model=complex]")).to_have_attribute("aria-pressed", "true")
    page.locator("#inspection summary").click()
    page.locator("#probeBody").wait_for(state="visible")
    # The details element opens before its queued toggle event draws the rows.
    expect(page.locator("#probeCells tr")).to_have_count(3)
    cell = page.locator("#gainMap")
    rect = cell.bounding_box()
    cell.click(position={"x": rect["width"] * 0.5, "y": rect["height"] * 0.5})
    assert abs(int(page.locator("#probeBin").input_value()) - 128) <= 2
    page.locator("#probeBin").fill("0")
    assert page.locator("#endpoint").is_visible()
    page.locator("#probeTime").fill("13")
    page.locator("#probeBin").fill("31")
    assert page.locator("#probeHz").inner_text() == "968.75 Hz"
    assert page.locator("#endpoint").is_hidden()
    original = page.locator("#probeSum").inner_text()
    assert "i" in original and "NaN" not in original
    for key, n in (("phase", 1), ("magnitude", 1), ("complex", 3)):
        page.locator(f"[data-model={key}]").click()
        ready(page)
        expect(page.locator("#probeCells tr")).to_have_count(n)
        assert page.locator("#probeTime").input_value() == "13"
        assert page.locator("#probeBin").input_value() == "31"
    assert page.locator("#probeSum").inner_text() == original
    page.locator("#mix").fill("0")
    assert page.locator("#probeSum").inner_text() == original
    page.locator("#mix").fill("100")
    if page.locator("#fromPlayhead").is_visible():
        page.locator("#fromPlayhead").click()
        assert page.locator("#probeTime").input_value() == "0"
    # A clip change picks a new peak before the layout pass.
    page.locator("[data-sample='0']").click()
    ready(page)
    assert page.evaluate("Number(document.getElementById('probeBin').value)>=4")
    page.locator("#fromHistory").click()
    assert page.locator("#probeFrame").inner_text() != "0.000 s"


def test_recognition(page, report):
    chart = page.locator("#readerMap")
    page.locator("#transcription").scroll_into_view_if_needed()
    assert page.locator("#asrReader option").count() == 40
    assert page.locator("#asrCondition option").count() == 8
    for mode in (2, 1):
        page.locator(f'[data-asr="{mode}"]').click()
        for group, series in report.items():
            page.locator("#asrCondition").select_option(group)
            assert chart.locator(".reader-dot").count() == 40
            assert page.locator("#readerSummary dd").count() == (4 if group == "clean" else 5)
            totals = [
                int(page.locator(f"#asr{label}").inner_text().split()[0])
                for label in ("Fewer", "Same", "More")
            ]
            expected = [0, 0, 0]
            for r in series["rows"]:
                a, b = r["errors"][mode], r["errors"][0]
                expected[1 + (a > b) - (a < b)] += 1
            assert totals == expected, (mode, group, totals, expected)
            rendered = float(page.locator("#asrMean").inner_text().split()[0].replace("−", "-"))
            assert abs(rendered - series["intervals"][mode - 1]["mean"]) <= 0.00501
            page.locator("#asrReader").select_option("39")
            row = series["rows"][39]
            assert chart.locator(".reader-id").text_content() == f"#{row['reader']}"
            assert (
                page.locator("#readerSummary dd").nth(1).inner_text()
                == f"{row['errors'][0]} → {row['errors'][mode]}"
            )
    page.locator("#asrCondition").select_option("nonspeech")
    first = chart.locator(".reader-dot").first
    x, y = [float(first.get_attribute(k)) for k in ("cx", "cy")]
    box = chart.bounding_box()
    assert box and 0 < x < box["width"] and 0 < y < box["height"]
    chart.click(position=dict(x=x, y=y))
    assert page.locator("#asrReader").input_value() == "0"


def test_cases(page, data):
    buttons = page.locator("#caseButtons button")
    assert buttons.count() == 3 and page.locator("#samples .sample").count() == 5
    for j, metric in enumerate(("SI-SDR", "STOI", "gain")):
        page.locator('[data-model="phase"]').click()
        ready(page)
        page.locator("#mix").press("Home")
        buttons.nth(j).click()
        ready(page)
        spec = data["examples"][5 + j]
        assert (
            spec["case"]["worst"] == metric
            and spec["id"] in page.locator("#clipInfo").inner_text()
        )
        assert page.locator("#caseNote").is_visible()
        assert page.locator("#mix").input_value() == "100"
        assert page.locator('[data-model="complex"]').get_attribute("aria-pressed") == "true"
        change = float(page.locator("#quality").inner_text().split()[0])
        if metric == "gain":
            page.locator('[data-model="magnitude"]').click()
            ready(page)
            change -= float(page.locator("#quality").inner_text().split()[0])
        assert abs(change - spec["case"]["si_sdr"]) < 0.02
    page.locator('[data-model="complex"]').click()
    ready(page)
    page.locator("#samples .sample").first.click()
    ready(page)
    assert page.locator("#caseNote").is_hidden()


def layouts(page, output):
    page.locator("#toast").wait_for(state="hidden")
    if output:
        output.mkdir(exist_ok=True, parents=True)
    for lang in ["en", "zh"]:
        if lang == "zh":
            page.locator("#lang").click()
        for width, height in [
            (1440, 935),
            (1024, 850),
            (910, 850),
            (820, 1180),
            (390, 900),
            (320, 780),
        ]:
            page.set_viewport_size(dict(width=width, height=height))
            page.wait_for_timeout(80)
            assert page.evaluate("document.body.scrollWidth<=innerWidth"), (lang, width)
            assert page.evaluate("document.getElementById('plots').clientHeight>=220")
            clipped = page.evaluate("""Array.from(document.querySelectorAll(
                '.sample, .models button, .listen button, .readings>div, .screen-head, .transport,'+
                    '#caseButtons, #caseButtons button, #probeBody, .map-panel, .operand-panel, .probe-layout, .phase-panel,'+
                  '.reader-study, .scatter-shell, .reader-panel, .point-data, .cohort, #readerSummary, .table-shell'
              )).filter(v=>v.scrollWidth>v.clientWidth+2).map(v=>v.outerHTML.slice(0,80))""")
            assert not clipped, (lang, width, clipped)
            if page.locator("#transcription").is_visible():
                assert page.locator("#readerMap").evaluate(
                    "el=>el.getBoundingClientRect().height>=280"
                )
                assert page.locator("#readerMap").evaluate("""el=>[...el.querySelectorAll('text')].every(t=>{
                  const box=t.getBBox()
                  return box.x>=-1 && box.x+box.width<=el.clientWidth+1 && box.y>=-1 && box.y+box.height<=el.clientHeight+2
                })"""), (lang, width, "clipped chart label")
            if output and width in {1440, 390}:
                page.evaluate("window.scrollTo({top:0,behavior:'instant'})")
                page.screenshot(path=output / f"lab-{lang}-{width}.png")
                page.locator("#inspection").screenshot(
                    path=output / f"probe-{lang}-{width}.png"
                )
                if page.locator("#exceptions").is_visible():
                    page.locator("#exceptions").screenshot(
                        path=output / f"errors-{lang}-{width}.png"
                    )
                if page.locator("#transcription").is_visible():
                    page.locator("#transcription").screenshot(
                        path=output / f"readers-{lang}-{width}.png"
                    )
    assert page.locator("#lang").text_content() == "EN"


def check_charts(page, output):
    """Verify the rendered text extents, including fallback fonts, without a server."""
    for key in ("training", "paired", "recognition", "onset"):
        path = HERE.parent / "study" / "images" / f"{key}.svg"
        source = path.read_text(encoding="utf8")
        page.set_content('<!doctype html><meta charset="utf-8">' + source)
        result = page.evaluate("""async()=>{
          await document.fonts.ready;
          const svg=document.querySelector('svg');
          const {width,height}=svg.viewBox.baseVal;
          const boxes=Array.from(svg.querySelectorAll('text'),t=>{
            const {x,y,width:w,height:h}=t.getBBox();
            return {left:x,top:y,right:x+w,bottom:y+h,text:t.textContent}
          });
          const bad=[];
          boxes.forEach((a,i)=>{
            if(a.left<0||a.top<0||a.right>width||a.bottom>height)bad.push(['outside',a.text]);
            for(const b of boxes.slice(0,i)){
              const dx=Math.min(a.right,b.right)-Math.max(a.left,b.left);
              const dy=Math.min(a.bottom,b.bottom)-Math.max(a.top,b.top);
              if(dx>1&&dy>2)bad.push([a.text,b.text,dx,dy]);
            }
          });
          return {bad,count:boxes.length};
        }""")
        if output:
            output.mkdir(parents=True, exist_ok=True)
            page.locator("svg").screenshot(path=output / f"{key}.png")
        assert result["count"] > 20 and not result["bad"], (key, result)


def check(args):
    torch.set_num_threads(1)
    errors = []
    requests = []
    data = embedded(args.page)
    if not args.preview:
        assert set(data["models"]) == {"complex", "phase", "magnitude"}
        assert data["study"]["n"] == 824
        assert data["asr"] and b"TEST DATA" not in args.page.read_bytes()
    with sync_playwright() as p:
        options = {}
        if args.engine == "chromium":
            options["channel"] = args.channel
            options["args"] = [
                "--mute-audio",
                "--disable-background-networking",
                "--use-fake-device-for-media-stream",
            ]
        elif args.engine == "firefox":
            options["firefox_user_prefs"] = {
                "media.volume_scale": "0.0",
                "media.navigator.streams.fake": True,
            }
        browser = getattr(p, args.engine).launch(headless=True, **options)
        print(args.engine, browser.version, flush=True)
        context = browser.new_context(
            offline=True, locale="en-US", viewport={"width": 1360, "height": 900}
        )
        context.add_init_script(path=HERE / "fake-input.js")
        page = context.new_page()
        page.set_default_timeout(8000)
        page.on("pageerror", lambda e: errors.append(str(e)[:250]))
        page.on(
            "console",
            lambda m: errors.append(m.text[:250]) if m.type in {"warning", "error"} else None,
        )
        page.on(
            "request",
            lambda req: (
                requests.append(req.url[:200])
                if req.url.startswith(("http:", "https:"))
                else None
            ),
        )
        try:
            if not args.preview:
                check_charts(page, args.screens)
            page.goto(args.page.resolve().as_uri())
            ready(page)
            if not args.file_only:
                test_tracks(page)
            test_file(page, data)
            if not args.file_only:
                test_worklet(page, data)
                test_live(page)
            test_inspection(page)
            if data["study"]:
                options = [
                    (
                        f"{field}/{key}",
                        r["scores"],
                        data["reference"]["by"][field][key]["scores"],
                    )
                    for field, group in data["study"]["by"].items()
                    for key, r in group.items()
                ]
                options.append(("all", data["study"]["means"], data["reference"]["means"]))
                assert len(options) == 12
                for name, primary, reference in options:
                    page.locator("#group").select_option(name)
                    assert page.locator("#results tr").count() == 6
                    keys = [
                        "input",
                        "magnitude-173",
                        "phase-173",
                        "complex-173",
                        "rnnoise-test-shared16",
                        "rnnoise-test-native48",
                    ]
                    cells = page.locator("#results td").all_text_contents()
                    for i, key in enumerate(keys):
                        target = primary[key] if key in primary else reference[key]
                        for j, k in enumerate(("si_sdr", "snr", "stoi")):
                            assert abs(float(cells[i * 4 + j + 1]) - target[k]) <= (
                                0.000051 if k == "stoi" else 0.00501
                            ), (name, key, k)
            if data.get("asr"):
                test_recognition(page, data["asr"])
            if not args.preview:
                test_cases(page, data)
            layouts(page, args.screens)
        finally:
            browser.close()
            if errors or requests:
                print(json.dumps(dict(errors=errors, requests=requests), ensure_ascii=False))
    assert not errors and not requests
    print("Offline file processing, export, requests and layouts passed.")
    if not args.file_only:
        print("Playback, live stream and virtual input release passed.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("page", type=Path, nargs="?", default=Path("docs/index.html"))
    p.add_argument("--channel", help="Use a preinstalled browser, e.g. chrome")
    p.add_argument("--engine", choices=["chromium", "firefox", "webkit"], default="chromium")
    p.add_argument(
        "--file-only",
        action="store_true",
        help="File processing and UI for engines without Web Audio",
    )
    p.add_argument("--screens", type=Path)
    p.add_argument(
        "--preview", action="store_true", help="Allow an unfinished study for UI development"
    )
    check(p.parse_args())
