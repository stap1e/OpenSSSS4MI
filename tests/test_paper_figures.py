"""Small offline checks for the second Draw.io book and its rendered figures."""
import base64
import re
from pathlib import Path
from urllib.parse import unquote
from xml.etree import ElementTree as ET
import zlib

ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT / "docs" / "figures" / "paper"
KEYS = ("01-fixmatch", "02-gradpath", "03-moe", "04-scd", "05-loopunet", "06-selection", "07-cigg")


def test_paper_figures():
    pages = ET.parse(FOLDER / "paper-figures.drawio").findall("diagram")
    assert tuple(page.get("id") for page in pages) == KEYS
    for page in pages:
        graph = page.find("mxGraphModel")
        if graph is None:  # diagrams.net may compress a hand-edited file
            stream = zlib.decompress(base64.b64decode(page.text), -15)
            graph = ET.fromstring(unquote(stream.decode("utf-8")))
        cells = list(graph.iter("mxCell"))
        ids = [cell.get("id") for cell in cells]
        assert len(ids) == len(set(ids))
        assert len([cell for cell in cells if cell.get("value")]) > 10
        assert any(cell.get("edge") == "1" for cell in cells)
        for cell in cells:
            if cell.get("edge") == "1":
                for side in ("source", "target"):
                    assert cell.get(side) in ids or cell.find(f"./mxGeometry/mxPoint[@as='{side}Point']") is not None
        image = ET.parse(FOLDER / (page.get("id") + ".svg")).getroot()
        assert image.tag.endswith("svg") and image.get("viewBox")
        for item in image.iter():
            if item.tag.endswith("image"):
                ref = item.get("{http://www.w3.org/1999/xlink}href", item.get("href", ""))
                assert ref.startswith("data:image/"), (page.get("id"), ref[:60])


def test_index():
    viewer = (ROOT / "docs/index.html").read_text(encoding="utf8")
    for key in KEYS:
        assert key in viewer
        for path in ("README.md", "docs/paper_atlas_zh.md"):
            assert f"figures/paper/{key}.svg" in (ROOT / path).read_text(encoding="utf8")


def viewer_pages(html):
    """(series, quoted fields) of every page the offline viewer lists, in order; field 0 is the page key."""
    pages = []
    for name in ("papers", "flows"):
        start = html.index(f"const {name}=[")
        # The paper list closes at the end of its last row, the workflow list on the next line.
        end = html.index("\nconst flows=[", start) if name == "papers" else html.index("\n].map", start)
        for line in html[start:end].splitlines()[1:]:
            fields = re.findall(r"'((?:[^'\\]|\\.)*)'", line)
            if fields:
                pages.append((name, fields))
    return pages


def test_viewer_pages():
    """Every page of the offline viewer resolves its SVG, its Draw.io book, its links and its twin page."""
    html = (ROOT / "docs/index.html").read_text(encoding="utf8")
    pages = viewer_pages(html)
    assert [fields[0] for name, fields in pages if name == "papers"] == list(KEYS)
    series = {fields[0]: name for name, fields in pages}
    assert len(series) == len(pages)  # page keys double as URL hashes: no duplicates across the two series
    for name, ident in (("papers", "paper"), ("flows", "flow")):
        shown = re.search(rf'id="{ident}">[^<]*<b>(\d+)</b>', html)
        assert shown and int(shown.group(1)) == sum(1 for other, _ in pages if other == name), ident
    twin = dict(re.findall(r"'([0-9a-z-]+)':'([0-9a-z-]+)'", html.split("const TWIN={", 1)[1].split("};", 1)[0]))
    for key, target in twin.items():
        assert key in series and target in series and series[target] != series[key], (key, target)
    heads = {"scd-head", "moe-head", "cigg"}
    for name, fields in pages:
        key, links = fields[0], fields[5:] if len(fields) > 5 else fields[4:5]
        paper = name == "papers"
        svg = ROOT / "docs/figures" / "paper" / f"{key}.svg" if paper else ROOT / "docs/figures" / f"{key}.svg"
        assert svg.is_file(), key
        book = "paper/paper-figures.drawio" if paper else "classification_heads.drawio" if key in heads else "research.drawio"
        assert (ROOT / "docs/figures" / book).is_file(), book
        for link in links:
            assert (ROOT / link).exists(), (key, link)


def test_single_file_atlas(tmp_path):
    """The export embeds every page, book and guide; nothing is left to relative paths."""
    from scripts.paper_figures.export_atlas import export, pages
    out = tmp_path / "atlas.html"
    embedded = export(out)
    text = out.read_text(encoding="utf8")
    viewer = (ROOT / "docs/index.html").read_text(encoding="utf8")
    assert embedded == len(pages(viewer, "papers")) + len(pages(viewer, "flows")) + 3
    assert text.count("data:image/svg+xml;base64,") + text.count("data:application/octet-stream;base64,") == embedded
    assert text.count("data:text/markdown;base64,") == 3 and "assets={};" not in text
    assert 'href="paper_atlas_zh.md"' not in text
    assert "src=\"figures/" not in text and "$(s).href=repo" not in text
    for key in KEYS:
        assert f"figures/paper/{key}.svg\":" in text


if __name__ == "__main__":
    import tempfile
    test_paper_figures()
    test_index()
    test_viewer_pages()
    test_single_file_atlas(Path(tempfile.mkdtemp()) / "atlas.html")
    print("All seven paper pages, SVGs, figure indexes, viewer pages and the single-file export passed.")
