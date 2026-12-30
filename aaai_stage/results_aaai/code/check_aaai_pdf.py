#!/usr/bin/env python3
"""Check machine-verifiable AAAI 2027 PDF and LaTeX requirements."""

from __future__ import annotations

import argparse
import math
import re
import shutil
import subprocess
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path


MIN_FONT_PT = 8.95  # TeX 9 pt is 8.966 PDF points.
MIN_DPI = 299.5
AAAI_TEXT_BOX = (54.0, 90.0, 558.0, 738.0)  # 7 x 9 in text area on US Letter.
MARGIN_TOLERANCE_PT = 3.5  # Allow normal glyph overhang beyond the text box.


def run(*args: str) -> str:
    return subprocess.run(
        args, check=True, capture_output=True, text=True
    ).stdout


def source_checks(tex: Path) -> tuple[list[str], list[str]]:
    failures: list[str] = []
    warnings: list[str] = []
    seen: set[Path] = set()

    def visit(path: Path) -> None:
        path = path.resolve()
        if path in seen or not path.is_file():
            return
        seen.add(path)
        raw = path.read_text(errors="replace")
        text = re.sub(r"(?<!\\)%.*", "", raw)

        def location(position: int) -> str:
            return f"{path.name}:{text.count(chr(10), 0, position) + 1}"

        for match in re.finditer(r"\\(?:resizebox|scalebox)\b", text):
            failures.append(
                f"{location(match.start())} scales an entire object"
            )
        for match in re.finditer(
            r"\\includegraphics\s*\[([^\]]*)\]", text, re.DOTALL
        ):
            options = match.group(1)
            if re.search(r"(?:^|,)\s*(?:trim\s*=|clip(?:\s*=|,|$))", options):
                warnings.append(
                    f"{location(match.start())} uses trim/clip; inspect cropping"
                )

        float_pattern = re.compile(
            r"\\begin\{(figure\*?|table\*?|longtable)\}(.*?)"
            r"\\end\{\1\}",
            re.DOTALL,
        )
        for match in float_pattern.finditer(text):
            kind, body = match.group(1), match.group(2)
            where = location(match.start())
            caption = re.search(r"\\caption(?:\[[^\]]*\])?\s*\{", body)
            label = re.search(r"\\label\s*\{", body)
            if caption is None:
                failures.append(f"{where} {kind} is missing a caption")
            if label is None:
                failures.append(f"{where} {kind} is missing a label")

            if kind.startswith("figure") and caption:
                content = [
                    item.start()
                    for item in re.finditer(
                        r"\\includegraphics|\\begin\{tikzpicture\}|"
                        r"\\begin\{axis\}",
                        body,
                    )
                ]
                if content and caption.start() < max(content):
                    failures.append(
                        f"{where} figure caption appears above its content"
                    )

            if kind.startswith("table") or kind == "longtable":
                content = re.search(
                    r"\\begin\{(?:tabular\*?|longtable)\}|"
                    r"\\input\s*\{|\\toprule\b",
                    body,
                )
                if caption and content and caption.start() < content.start():
                    failures.append(
                        f"{where} table caption appears above its content"
                    )
                if re.search(
                    r"\\(?:rowcolor|cellcolor|columncolor|textcolor|color)\b",
                    body,
                ):
                    failures.append(f"{where} table uses color")
                if re.search(r"\\(?:tiny|scriptsize|footnotesize)\b", body):
                    failures.append(f"{where} table text is below 9 pt")
                elif re.search(r"\\small\b", body):
                    warnings.append(
                        f"{where} table uses 9 pt text; 10 pt is preferred"
                    )

            if not kind.endswith("*") and re.search(r"\\textwidth\b", body):
                failures.append(
                    f"{where} one-column {kind} uses \\textwidth"
                )

        for include in re.finditer(
            r"\\(?:input|include)\s*\{([^}]+)\}", text
        ):
            child = Path(include.group(1))
            if child.suffix == "":
                child = child.with_suffix(".tex")
            if not child.is_absolute():
                child = path.parent / child
            visit(child)

    visit(tex)
    if not seen:
        failures.append(f"LaTeX source not found: {tex}")
    else:
        warnings.append(f"checked {len(seen)} LaTeX source file(s)")
    return failures, warnings


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Check font, raster, and page-level AAAI PDF requirements."
    )
    parser.add_argument("pdf", type=Path)
    parser.add_argument(
        "--paper",
        action="store_true",
        help="also require the AAAI 2027 US Letter text area",
    )
    parser.add_argument(
        "--tex",
        type=Path,
        help="main LaTeX source for caption, table, and scaling checks",
    )
    parser.add_argument(
        "--log",
        type=Path,
        help="LaTeX build log for overfull-box checks",
    )
    args = parser.parse_args()
    pdf = args.pdf.expanduser().resolve()
    if not pdf.is_file():
        parser.error(f"not a file: {pdf}")
    for command in ("qpdf", "gs"):
        if shutil.which(command) is None:
            parser.error(f"{command} is required")

    failures: list[str] = []
    warnings: list[str] = []
    passes: list[str] = []

    try:
        run("qpdf", "--check", str(pdf))
        passes.append("PDF structure is valid")
    except subprocess.CalledProcessError as error:
        failures.append(f"qpdf validation failed: {error.stderr.strip()}")

    with tempfile.TemporaryDirectory() as directory:
        qdf = Path(directory) / "audit.qdf.pdf"
        run("qpdf", "--qdf", "--object-streams=disable", str(pdf), str(qdf))
        data = qdf.read_bytes()

        type3 = len(re.findall(rb"/Subtype\s*/Type3\b", data))
        if type3:
            failures.append(f"{type3} Type 3 font object(s)")
        else:
            passes.append("no Type 3 fonts")

        objects = data.split(b"endobj")
        descriptors = [
            obj for obj in objects if b"/Type /FontDescriptor" in obj
        ]
        missing = [
            obj
            for obj in descriptors
            if not re.search(rb"/FontFile(?:2|3)?\b", obj)
        ]
        bare_fonts = [
            obj
            for obj in objects
            if re.search(rb"/Type\s*/Font\b", obj)
            and re.search(rb"/Subtype\s*/(?:Type1|TrueType)\b", obj)
            and b"/FontDescriptor" not in obj
        ]
        if missing or bare_fonts:
            failures.append(
                f"{len(missing) + len(bare_fonts)} unembedded font object(s)"
            )
        else:
            passes.append(f"all {len(descriptors)} font descriptor(s) embedded")

        text_blocks = re.findall(rb"\bBT\b(.*?)\bET\b", data, re.DOTALL)
        undersized = []
        for block in text_blocks:
            sizes = [
                float(value)
                for value in re.findall(
                    rb"(?<![\d.])(\d+(?:\.\d+)?)\s+Tf\b", block
                )
            ]
            # Smaller sizes inside a block containing >=9 pt text are math scripts.
            if sizes and max(sizes) < MIN_FONT_PT:
                undersized.append(max(sizes))
        if undersized:
            message = (
                f"{len(undersized)} standalone text block(s) below 9 pt "
                f"(minimum {min(undersized):.2f} pt)"
            )
            (warnings if args.paper else failures).append(message)
        elif text_blocks:
            passes.append("standalone text labels are at least 9 pt")
        else:
            warnings.append("no text operators found")

        text_xml = Path(directory) / "text.xml"
        subprocess.run(
            [
                "gs",
                "-q",
                "-dSAFER",
                "-dBATCH",
                "-dNOPAUSE",
                "-sDEVICE=txtwrite",
                "-dTextFormat=1",
                f"-sOutputFile={text_xml}",
                str(pdf),
            ],
            check=True,
            capture_output=True,
        )
        effective_lines = []
        xml = re.sub(
            r"&#xD[89A-F][0-9A-F]{2};",
            "?",
            text_xml.read_text(errors="replace"),
            flags=re.IGNORECASE,
        )
        for line in ET.fromstring(f"<document>{xml}</document>").iter("line"):
            spans = list(line.iter("span"))
            sizes = [float(span.attrib["size"]) for span in spans]
            text = "".join(
                char.attrib.get("c", "") for char in line.iter("char")
            ).strip()
            if not sizes or not text:
                continue
            first = tuple(map(float, spans[0].attrib["bbox"].split()))
            last = tuple(map(float, spans[-1].attrib["bbox"].split()))
            effective_lines.append(
                (max(sizes), text, first[0], first[1], last[2])
            )
        effective_small = []
        for size, text, x0, y, x1 in effective_lines:
            if size >= MIN_FONT_PT:
                continue
            is_math_script = any(
                base_size >= MIN_FONT_PT
                and abs(y - base_y) <= base_size
                and (
                    abs(x0 - base_x1) <= 2.5
                    or abs(x1 - base_x0) <= 2.5
                )
                for base_size, _, base_x0, base_y, base_x1 in effective_lines
            )
            if len(text) >= 3 and not is_math_script:
                effective_small.append((size, text[:40]))
        if effective_small:
            size, text = min(effective_small)
            message = (
                f"{len(effective_small)} effective text line(s) below 9 pt "
                f"(minimum {size:.2f} pt: {text!r})"
            )
            (warnings if args.paper else failures).append(message)
        else:
            passes.append("effective labels remain at least 9 pt after scaling")

        image_listing = run(
            "qpdf", "--show-pages", "--with-images", str(pdf)
        )
        images = [
            (name, int(width), int(height))
            for name, width, height in re.findall(
                r"/(\w+):.*?,\s*(\d+) x (\d+)", image_listing
            )
        ]
        matrices: dict[str, list[tuple[float, float]]] = {}
        pattern = re.compile(
            rb"q\s+([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)"
            rb"\s+[-\d.]+\s+[-\d.]+\s+cm\s+/(\w+)\s+Do\s+Q"
        )
        for a, b, c, d, name in pattern.findall(data):
            width_pt = math.hypot(float(a), float(b))
            height_pt = math.hypot(float(c), float(d))
            matrices.setdefault(name.decode(), []).append(
                (width_pt, height_pt)
            )

        dpis = []
        unmatched = []
        for name, width_px, height_px in images:
            placements = matrices.get(name, [])
            if not placements:
                unmatched.append(name)
                continue
            for width_pt, height_pt in placements:
                if width_pt > 0 and height_pt > 0:
                    dpis.extend(
                        (
                            width_px * 72 / width_pt,
                            height_px * 72 / height_pt,
                        )
                    )
        if unmatched:
            warnings.append(
                "could not determine effective DPI for: "
                + ", ".join(sorted(set(unmatched)))
            )
        if dpis and min(dpis) < MIN_DPI:
            failures.append(
                f"raster content below 300 dpi (minimum {min(dpis):.1f})"
            )
        elif dpis:
            passes.append(
                f"{len(images)} raster image(s), minimum {min(dpis):.1f} dpi"
            )
        else:
            passes.append("vector-only figure")

        media_boxes = re.findall(
            rb"/MediaBox\s*\[\s*([-\d.]+)\s+([-\d.]+)\s+"
            rb"([-\d.]+)\s+([-\d.]+)\s*\]",
            data,
        )
        sizes = [
            (
                (float(x1) - float(x0)) / 72,
                (float(y1) - float(y0)) / 72,
            )
            for x0, y0, x1, y1 in media_boxes
        ]
        if args.paper and any(
            abs(width - 8.5) > 0.02 or abs(height - 11) > 0.02
            for width, height in sizes
        ):
            failures.append("one or more pages are not US Letter")
        elif args.paper and sizes:
            passes.append("all pages are US Letter")

        bbox_result = subprocess.run(
            [
                "gs",
                "-q",
                "-dSAFER",
                "-dBATCH",
                "-dNOPAUSE",
                "-sDEVICE=bbox",
                str(pdf),
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        ink_boxes = [
            tuple(map(float, values))
            for values in re.findall(
                r"%%HiResBoundingBox:\s+([-\d.]+)\s+([-\d.]+)\s+"
                r"([-\d.]+)\s+([-\d.]+)",
                bbox_result.stderr,
            )
        ]
        if ink_boxes and sizes:
            page_sizes = sizes if len(sizes) == len(ink_boxes) else sizes[:1] * len(ink_boxes)
            edge_risks = []
            whitespace = []
            margin_failures = []
            left, bottom, right, top = AAAI_TEXT_BOX
            for page, ((x0, y0, x1, y1), (width, height)) in enumerate(
                zip(ink_boxes, page_sizes), start=1
            ):
                width_pt, height_pt = width * 72, height * 72
                if x0 < -0.5 or y0 < -0.5 or x1 > width_pt + 0.5 or y1 > height_pt + 0.5:
                    failures.append(f"page {page} has content outside its page box")
                if min(x0, y0, width_pt - x1, height_pt - y1) < 1:
                    edge_risks.append(page)
                occupied = max(0, x1 - x0) * max(0, y1 - y0) / (width_pt * height_pt)
                if occupied < 0.35:
                    whitespace.append((page, occupied))
                if args.paper:
                    violations = (
                        x0 < left - MARGIN_TOLERANCE_PT,
                        x1 > right + MARGIN_TOLERANCE_PT,
                        y0 < bottom - MARGIN_TOLERANCE_PT and page != 1,
                        y1 > top + MARGIN_TOLERANCE_PT,
                    )
                    if any(violations):
                        margin_failures.append(page)
            if margin_failures:
                failures.append(
                    "content exceeds the AAAI 7 x 9 in text area on page(s) "
                    + ", ".join(map(str, margin_failures))
                )
            elif args.paper:
                passes.append("content stays inside the AAAI printable area")
            if edge_risks and not args.paper:
                warnings.append(
                    "content is within 1 pt of a page edge on page(s) "
                    + ", ".join(map(str, edge_risks))
                    + "; inspect for cropping"
                )
            if whitespace:
                warnings.append(
                    "possible excessive whitespace on page(s) "
                    + ", ".join(
                        f"{page} ({occupied:.0%} occupied)"
                        for page, occupied in whitespace
                    )
                )
            else:
                passes.append("no excessive page-level whitespace")
        else:
            warnings.append("could not determine painted-content bounds")

    if args.tex:
        tex_failures, tex_warnings = source_checks(args.tex.expanduser())
        failures.extend(tex_failures)
        warnings.extend(tex_warnings)
        log = (
            args.log.expanduser()
            if args.log
            else args.tex.expanduser().with_suffix(".log")
        )
        if log.is_file():
            overfull = re.findall(
                r"Overfull \\[hv]box", log.read_text(errors="replace")
            )
            if overfull:
                failures.append(
                    f"{len(overfull)} overfull box warning(s) in {log.name}"
                )
            else:
                passes.append("LaTeX log contains no overfull boxes")
        elif args.paper:
            warnings.append(
                "LaTeX log not found; pass --log to check overfull boxes"
            )
        if not tex_failures:
            passes.append("LaTeX float and table source checks passed")
    elif args.paper:
        warnings.append(
            "source-only checks skipped; pass --tex to check resizebox, "
            "captions, labels, table color, and trim/clip"
        )

    if args.paper:
        warnings.extend(
            (
                "manual review: adjacent-column overlap and table width",
                "manual review: figure grayscale interpretability",
                "manual review: float proximity to its first reference",
            )
        )

    print(f"AAAI PDF check: {pdf}")
    for message in passes:
        print(f"PASS  {message}")
    for message in warnings:
        print(f"WARN  {message}")
    for message in failures:
        print(f"FAIL  {message}")
    print(
        "NOTE  visual overlap and readability after LaTeX scaling require "
        "manual inspection"
    )
    print("RESULT", "FAIL" if failures else "PASS")
    return bool(failures)


if __name__ == "__main__":
    raise SystemExit(main())
