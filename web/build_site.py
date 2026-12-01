"""Build the static demo site from web/data/data.json and web/template.html.

    python web/build_site.py            # public build  -> docs/index.html   (no X-ray pixels)
    python web/build_site.py --private  # full build    -> web/private/index.html (keep local!)
"""
import json, sys, pathlib
root = pathlib.Path(__file__).resolve().parent
private = '--private' in sys.argv
D = json.loads((root / 'data' / ('data.full.json' if private else 'data.json')).read_text())
if private:
    foot = 'Built from the verified cached-feature run. This copy contains CheXpert X-ray crops: do not publish it.'
else:
    D['public'] = True
    for c in D['cases']:
        c['img'] = ''
    foot = ('Built from the verified cached-feature run. Research prototype for a course project, not for clinical use. '
            'Data: CheXpert (Stanford ML Group); X-ray pixels are not redistributed here.')
html = (root / 'template.html').read_text().replace('__FOOT__', foot).replace(
    '__DATA__', json.dumps(D, separators=(',', ':')).replace('</', '<\\/'))
out = root / 'private' / 'index.html' if private else root.parent / 'docs' / 'index.html'
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(html)
print('wrote', out, len(html) // 1024, 'KB')
