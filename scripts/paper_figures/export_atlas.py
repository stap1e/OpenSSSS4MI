"""Write the single-file atlas: docs/index.html with every figure, Draw.io book and Chinese guide embedded.
usage: python scripts/paper_figures/export_atlas.py [OUT_HTML]   (default: build/OpenSSSS4MI-atlas.html)"""
from pathlib import Path
import argparse
import base64
import json
import re

ROOT=Path(__file__).resolve().parents[2]
DOCS=ROOT/'docs'
BOOKS=('paper/paper-figures.drawio','research.drawio','classification_heads.drawio')


def pages(html,name):
    start=html.index(f'const {name}=[')+len(f'const {name}=[')
    # The paper list closes at the end of its last row, the workflow list on the next line.
    end=html.index('\nconst flows=[',start) if name=='papers' else html.index('\n].map',start)
    return re.findall(r"\['([0-9a-z-]+)','",html[start:end])


def replace_once(text,old,new):
    if text.count(old)!=1:
        raise ValueError(f'docs/index.html must contain this line exactly once: {old[:60]}')
    return text.replace(old,new,1)


def export(out):
    """Write the single-file atlas to `out`; returns the number of embedded assets."""
    html=(DOCS/'index.html').read_text(encoding='utf8')
    files={f'figures/paper/{key}.svg':DOCS/'figures'/'paper'/f'{key}.svg' for key in pages(html,'papers')}
    files.update({f'figures/{key}.svg':DOCS/'figures'/f'{key}.svg' for key in pages(html,'flows')})
    for book in BOOKS:
        files[f'figures/{book}']=DOCS/'figures'/book
    assets={path:'data:%s;base64,%s'%('application/octet-stream' if path.endswith('.drawio') else 'image/svg+xml',
             base64.b64encode(file.read_bytes()).decode('ascii')) for path,file in files.items()}
    text=replace_once(html,'assets={};','assets='+json.dumps(assets,ensure_ascii=False)+';')
    for ident,name in (('guide','research_guide_zh.md'),('setup','setup_zh.md')):
        data=base64.b64encode((DOCS/name).read_bytes()).decode('ascii')
        text=replace_once(text,f'<a id="{ident}" href="{name}">',
                          f'<a id="{ident}" download="{name}" href="data:text/markdown;base64,{data}">')
    # The no-JavaScript fallback points at the figure guide; it travels inside the file as well.
    data=base64.b64encode((DOCS/'paper_atlas_zh.md').read_bytes()).decode('ascii')
    text=replace_once(text,'<a href="paper_atlas_zh.md">',
                      f'<a download="paper_atlas_zh.md" href="data:text/markdown;base64,{data}">')
    # With assets present, this line would send the two guides back to GitHub.
    text=replace_once(text,"\nif(Object.keys(assets).length)for(const s of ['#guide','#setup'])"
                           "$(s).href=repo+'docs/'+$(s).getAttribute('href');",'')
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(text,encoding='utf8')
    return len(assets)


def main():
    ap=argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('out',nargs='?',type=Path,default=ROOT/'build'/'OpenSSSS4MI-atlas.html')
    args=ap.parse_args()
    print(f'Embedded {export(args.out)} assets into {args.out}')


if __name__=='__main__':
    main()
