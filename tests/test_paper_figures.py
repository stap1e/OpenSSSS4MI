"""Small offline checks for the second Draw.io book and its rendered figures."""
import base64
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
    test_single_file_atlas(Path(tempfile.mkdtemp()) / "atlas.html")
    print("All seven paper pages, SVGs, figure indexes and the single-file export passed.")
