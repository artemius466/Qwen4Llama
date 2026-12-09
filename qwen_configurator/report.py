from collections import Counter
from pathlib import Path
from tempfile import NamedTemporaryFile
from xml.sax.saxutils import escape
import os
import shlex

from reportlab.graphics.shapes import Circle, Drawing, Line, String
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.platypus import KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from .common import GIB


INK = colors.HexColor("#12213a")
MUTED = colors.HexColor("#465872")
LINE = colors.HexColor("#dce4ef")
ACCENT = colors.HexColor("#2363bc")
PALE = colors.HexColor("#f1f5fb")


def powershell(args):
    return "& " + " ".join("'" + str(arg).replace("'", "''") + "'" for arg in args)


def configs(settings):
    text = (f"N {settings['experts']} | {settings['key']}/{settings['value']} | FA {settings['flash']} | "
            f"B/U {settings['batch']}/{settings['ubatch']} | D/H {settings['threads']}/{settings['batch_threads']}")
    extra = []
    if settings.get("expert_cache"):
        extra.append(f"expert cache {settings['expert_cache']} MiB, share {settings.get('cpu_share', 0)}")
    if settings.get("lazy") == "off":
        extra.append("eager table")
    if settings.get("repack"):
        extra.append("CPU repack")
    if settings.get("cpu_mask") or settings.get("batch_mask"):
        extra.append("performance cores " + "/".join(label for key, label in
                     (("cpu_mask", "D"), ("batch_mask", "H")) if settings.get(key)))
    if settings.get("draft"):
        extra.append(f"MTP {settings['draft']}")
    if settings.get("image_batch"):
        extra.append(f"image batch {settings['image_batch']}")
    return text + (" | " + " | ".join(extra) if extra else "")


def chart(rows, width=680, height=154):
    drawing = Drawing(width, height)
    graph_w, graph_h = width - 94, height - 61
    left, bottom = 52, 33
    maxima = [max(sample[i] for sample in rows) * 1.08 for i in (0, 1)]
    for step in range(6):
        x, y = left + graph_w * step / 5, bottom + graph_h * step / 5
        drawing.add(Line(x, bottom, x, bottom + graph_h, strokeColor=LINE))
        drawing.add(Line(left, y, left + graph_w, y, strokeColor=LINE))
        drawing.add(String(x - 9, bottom - 12, f"{maxima[0] * step / 5:.0f}", fontSize=8, fillColor=MUTED))
        drawing.add(String(12, y - 2, f"{maxima[1] * step / 5:.1f}", fontSize=8, fillColor=MUTED))
    for prefill, decode, kind in sorted(rows, key=lambda row: row[2]):
        x = left + graph_w * prefill / maxima[0]
        y = bottom + graph_h * decode / maxima[1]
        drawing.add(Circle(x, y, 4.5 if kind else 2.5, strokeColor=colors.white, strokeWidth=.45,
                           fillColor=(colors.HexColor("#8da4bd"), colors.HexColor("#a6680f"), ACCENT)[kind]))
    drawing.add(String(left + graph_w / 2 - 45, 4, "Prefill (tokens/s)", fontSize=9, fillColor=INK))
    drawing.add(String(13, height - 13, "Decode (tokens/s)", fontSize=9, fillColor=INK))
    return drawing


def create_report(path, data):
    ranked, final, attempts = data["ranked"], data["final"], data["attempts"]
    hardware = data["hardware"]
    linux = "linux" in hardware
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle("TitleDark", fontName="Helvetica-Bold", fontSize=25, leading=29, textColor=INK, spaceAfter=7))
    styles.add(ParagraphStyle("SectionDark", fontName="Helvetica-Bold", fontSize=14, leading=18, textColor=INK,
                              spaceBefore=12, spaceAfter=7, keepWithNext=True))
    styles.add(ParagraphStyle("BodyDark", fontSize=9.5, leading=13, textColor=INK, spaceAfter=6))
    styles.add(ParagraphStyle("TableDark", fontSize=8, leading=10.4, textColor=INK))
    styles.add(ParagraphStyle("TableHead", fontName="Helvetica-Bold", fontSize=8, leading=10, textColor=colors.white))
    styles.add(ParagraphStyle("Command", fontName="Courier", fontSize=7.6, leading=10, wordWrap="CJK",
                              textColor=INK, backColor=PALE, borderPadding=7, spaceAfter=10, spaceBefore=2))
    story = []

    def paragraph(value, style="BodyDark"):
        story.append(Paragraph(escape(str(value)), styles[style]))

    def table(headers, values, widths):
        content = [[Paragraph(escape(str(item)), styles["TableHead"]) for item in headers]] + [
            [Paragraph(escape(str(item)), styles["TableDark"]) for item in row] for row in values]
        target = Table(content, colWidths=widths, repeatRows=1, hAlign="LEFT", splitByRow=True)
        target.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), INK), ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, PALE]),
            ("VALIGN", (0, 0), (-1, -1), "TOP"), ("TOPPADDING", (0, 0), (-1, -1), 5),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 5), ("LINEBELOW", (0, 0), (-1, -1), .25, LINE),
        ]))
        story.append(target)
        story.append(Spacer(1, 7))

    paragraph("Qwen4 llama.cpp configurator", "TitleDark")
    paragraph(f"{data['quant']} / {'Vision enabled' if data['vision'] else 'Text only'} / 131,072-token context")
    if ranked:
        paragraph("Winning launch command", "SectionDark")
        pointer = ranked[0]["args"]
        paragraph(shlex.join(pointer) if linux else powershell(pointer), "Command")
        rows = []
        for i, row in enumerate(ranked, 1):
            metric, score = row["summary"], row["quality"]
            marks = (" P" if row["prefill_leader"] else "") + (" D" if row["decode_leader"] else "")
            rows.append([f"{i}{marks}", configs(row["effective"]), f"{metric['prefill']:.1f}", f"{metric['decode']:.1f}",
                         f"{metric['ram']/GIB:.2f}", f"{metric['vram']/GIB:.2f}", f"{row['score']:.2f}",
                         f"{score['tests']}/{score['total']}"])
        table(["Rank", "Effective settings", "Prefill", "Decode", "RAM GiB", "VRAM GiB", "Score", "Checks"], rows,
              [39, 361, 58, 55, 55, 57, 55, 52])
        paragraph("Rates are tokens/s. P marks the fastest prefill and D marks the fastest decode. "
                  "Peak RAM is the sampled server working set. Ranked VRAM uses sampled device-wide dedicated memory.")
    else:
        paragraph("No configuration was eligible for launch", "SectionDark")
        closest = data.get("closest")
        if closest:
            paragraph(configs(closest["profile"]))
            memory = closest.get("memory", {})
            paragraph(f"Closest attempt ended during {closest.get('phase', 'load')} with {closest['outcome']}. "
                      f"Observed RAM {memory.get('ram', 0)/GIB:.2f} GiB and device VRAM {memory.get('vram', 0)/GIB:.2f} GiB.")
            paragraph(str(closest.get("error", ""))[:900])
    if len(ranked) < 10:
        paragraph(f"{len(ranked)} of 10 rank positions filled. Eligibility requires three near-full timing repeats, "
                  "the required coding and vision checks, and verified CUDA placement.")
    for note in data["notes"]:
        paragraph(note)

    story.append(PageBreak())
    paragraph("Measurements and validation", "TitleDark")
    paragraph(f"{hardware['gpu']} | driver {hardware['driver']} | "
              f"{hardware['vram']/GIB:.2f} GiB dedicated VRAM | {hardware['ram']/GIB:.2f} GiB physical RAM")
    if linux:
        paragraph(hardware["linux"])
    paragraph(f"CPU {hardware['cpu']} | {hardware['physical']} physical and {hardware['logical']} logical cores available")
    paragraph(f"Runtime {data['runtime']} | model commit {data['revision']} | policy v{data['policy']} | fixture v{data['fixture']}")
    paragraph(f"Experiment {data['experiment']}")
    idle, reserve = data["idle"], data["reserve"]
    headroom = "allocation headroom" if linux else "commit headroom"
    paragraph(f"Ten-second idle median {idle['used_vram']/GIB:.2f} GiB dedicated VRAM, "
              f"{idle['free_ram']/GIB:.2f} GiB available RAM and {idle['free_commit']/GIB:.2f} GiB {headroom}. "
              f"Reserves were {reserve['vram']/GIB:.2f} GiB for VRAM and {reserve['ram']/GIB:.2f} GiB for RAM and {headroom}.")
    outcomes = Counter((item["recipe"]["stage"], item["outcome"]) for item in attempts)
    paragraph("Trials by stage and outcome", "SectionDark")
    if outcomes:
        table(["Stage", "Outcome", "Count"], [(stage, outcome, count) for (stage, outcome), count in sorted(outcomes.items())],
              [230, 250, 90])
    paragraph("Timing lengths were 2,048 / 128 for screening, 16,384 / 256 for refinement, and 130,816 / 256 for "
              "near-full validation. The first number is evaluated input and the second is emitted output. "
              "Scored prompts were generated with the pinned chat template and tokenizer, and reused zero cached tokens.")
    if any(item["metrics"].get("boundary_stop") for row in final for item in row["performance"]):
        paragraph("The runtime reported a capacity stop on the last requested token in some full-slot trials. "
                  "Those trials evaluated all input, emitted all 256 tokens, and preserved the token history.")
    paragraph("Prefill and decode rates use the server's timing fields. Memory was sampled every 100 ms using psutil "
              "and NVML. Device-wide peaks include other activity.")
    if linux:
        paragraph("Allocation headroom uses available RAM under normal overcommit and the remaining commit budget under "
                  "strict overcommit. Paging uses system swap-in counters. Per-process VRAM uses NVML process accounting.")
    else:
        paragraph("Windows commit counters provide allocation headroom. Per-process dedicated memory uses Windows GPU "
                  "counters when available or NVML process accounting.")
    ref = data.get("reference")
    if ref:
        paragraph(f"High-precision reference context {data['reference_context']:,} tokens. " +
                  ", ".join(f"{key} {count}/3" for key, count in sorted(ref["passed"].items())) + ".")
    else:
        paragraph("No completed F16 reference. Quality comparisons are inconclusive. Absolute fixture scores are retained.")
    paragraph("Coding checks ran with natural stopping and three matched seeds. Each designated fixture required at "
              "least two passes. The summary records the count of successful seeds across fixtures.")
    points = [(item["metrics"]["prefill"], item["metrics"]["decode"], 0) for item in attempts
              if item["outcome"] == "ok" and item["recipe"]["stage"] == "refine"]
    points.extend((row["summary"]["prefill"], row["summary"]["decode"], 2 if row["eligible"] else 1) for row in final)
    if points:
        story.append(KeepTogether([
            Paragraph("Prefill versus decode", styles["SectionDark"]),
            Paragraph("Gray = 16K screening, amber = near-full timing with failed eligibility, blue = fully validated.",
                      styles["BodyDark"]),
            chart(points),
        ]))

    if final:
        paragraph("Near-full results", "TitleDark")
        rows = []
        for row in final:
            metric, quality = row["summary"], row["quality"]
            ranges = [f"{metric[key]:.2f} [{span[0]:.2f}, {span[1]:.2f}]"
                      for key in ("prefill", "decode") for span in (metric[f"{key}_range"],)]
            process = [result["memory"]["process_vram"] for result in row["performance"]
                       if result["memory"]["process_vram"] is not None]
            idle_peak = max(result["memory"]["vram_idle"] for result in row["performance"])
            delta = max(result["memory"]["vram_delta"] for result in row["performance"])
            image = [item for item in row["vision"] if item]
            image_times = [item["encoding_ms"] for item in image if item.get("encoding_ms") is not None]
            notes = [
                f"{'Eligible' if row['eligible'] else 'Excluded'}, {metric['repeats']} repeats, "
                f"{quality['tests']}/{quality['total']} quality checks",
                f"Idle device {idle_peak/GIB:.2f} GiB, peak rise {delta/GIB:.2f} GiB",
            ]
            if process:
                notes.append(f"Process dedicated peak {max(process)/GIB:.2f} GiB")
            if row["effective"].get("draft"):
                draft = [result["metrics"].get("timings", {}) for result in row["performance"]]
                proposed = sum(item.get("draft_n", 0) for item in draft)
                accepted = sum(item.get("draft_n_accepted", 0) for item in draft)
                notes.append(f"MTP accepted {accepted} / {proposed} proposed tokens")
            if image:
                notes.append(f"Image encoding {min(image_times):.1f}-{max(image_times):.1f} ms" if image_times else
                             "Image encoding time unavailable in runtime diagnostics")
                image_peaks = [item["peak_vram"] for item in image if item.get("peak_vram") is not None]
                if image_peaks:
                    notes.append(f"Image request peak VRAM {max(image_peaks)/GIB:.2f} GiB")
            if quality["regressions"]:
                notes.append("Regressions " + ", ".join(quality["regressions"]))
            if quality["inconclusive"]:
                notes.append("Inconclusive reference " + ", ".join(quality["inconclusive"]))
            if row.get("replay_error"):
                notes.append("Replay failed " + row["replay_error"])
            rows.append([configs(row["effective"]), *ranges, " | ".join(notes)])
        table(["Effective settings", "Prefill median [range]", "Decode median [range]", "Validation and memory"], rows,
              [230, 112, 112, 278])

    if data.get("boundaries"):
        paragraph("Measured fit boundaries", "SectionDark")
        table(["Context", "K/V", "Batch / microbatch", "First fit N", "Lower failing N"],
              [(f"{row['context']:,}", f"{row['key']}/{row['value']}", f"{row['batch']} / {row['ubatch']}",
                row["first_fit"], row["lower_failure"] if row["lower_failure"] is not None else "Unobserved")
               for row in data["boundaries"]], [118, 110, 150, 100, 145])

    if data["effects"]:
        paragraph("Matched parameter effects", "TitleDark")
        paragraph("Matched trials use a common 16,384-token prompt. Deltas compare medians for rates "
                  "and sampled peaks for memory. Brackets show the repeated rate range.")
        rows = []
        for item in data["effects"]:
            before, after = item.get("baseline"), item.get("changed")
            label = item["parameter"].replace("_", " ")
            if "before" in item:
                changed = [key for key, value in item["before"].items() if item["after"][key] != value]
                label += " | " + ", ".join(f"{key} {item['before'][key]} to {item['after'][key]}" for key in changed)
                label += " | " + configs(item["before"])
            fields = []
            if before and after:
                for key in ("prefill", "decode"):
                    l, r = before[f"{key}_range"], after[f"{key}_range"]
                    fields.append(f"{before[key]:.1f} to {after[key]:.1f} ({(after[key]/before[key]-1)*100:+.1f}%) "
                                  f"[{l[0]:.1f}-{l[1]:.1f}] to [{r[0]:.1f}-{r[1]:.1f}]")
                for key in ("ram", "vram"):
                    fields.append(f"{before[key]/GIB:.2f} to {after[key]/GIB:.2f} ({(after[key]-before[key])/GIB:+.2f})")
            else:
                fields = ["infeasible" if item["status"] in ("oom", "host-memory") else item["status"], "", "", ""]
            rows.append([label, *fields])
        table(["Change and baseline", "Prefill tokens/s", "Decode tokens/s", "RAM GiB", "VRAM GiB"], rows,
              [268, 134, 134, 98, 98])

    if ranked:
        first = ranked[0]["performance"][0]
        story.append(PageBreak())
        paragraph("Winning profile telemetry", "TitleDark")
        paragraph("Runtime storage and workspace", "SectionDark")
        table(["Device or host", "Buffer", "MiB"], [(row["device"], row["buffer"], f"{row['mib']:.2f}")
              for row in first["evidence"]["allocations"]], [156, 335, 106])
        for line in first["evidence"]["cache_details"]:
            paragraph(line)
        paragraph("First-use observations", "SectionDark")
        first_mem = first["first_use_memory"]
        paragraph(f"Process startup {first['startup_seconds']:.2f} s and first request {first['first_use']['wall']:.2f} s. "
                  f"Observed process reads {first_mem['read_bytes']/GIB:.2f} GiB and {first_mem['page_faults']:,} "
                  "total process page faults. The OS file cache may already be warm.")
        table(["Phase", "Sampled RAM GiB", "Sampled device VRAM GiB"], [
            (phase, f"{usage['ram']/GIB:.2f}", f"{usage['vram']/GIB:.2f}")
            for phase, usage in first["memory"]["phases"].items()], [210, 170, 190])

    page_size = landscape(A4)

    def footer(canvas, doc):
        canvas.setStrokeColor(LINE)
        canvas.line(48, 30, page_size[0] - 48, 30)
        canvas.setFillColor(MUTED)
        canvas.setFont("Helvetica", 8)
        canvas.drawString(48, 17, "Qwen4 configurator")
        canvas.drawRightString(page_size[0] - 48, 17, f"{doc.page}")

    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        staging = Path(handle.name)
    try:
        document = SimpleDocTemplate(str(staging), pagesize=page_size, leftMargin=48, rightMargin=48,
                                     topMargin=36, bottomMargin=44, title="Qwen4 configurator results")
        document.build(story, onFirstPage=footer, onLaterPages=footer)
        os.replace(staging, path)
    finally:
        staging.unlink(missing_ok=True)
