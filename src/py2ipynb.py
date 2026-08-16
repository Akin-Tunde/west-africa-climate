"""Convert the .py analysis notebooks into runnable .ipynb notebooks.

Markdown cells come from the comment block at the top of each file and from
lines matching section markers (`# ----`, `# ====`, `# ~~~~`). Everything else
is grouped into code cells.
"""
import io
import json
import os
import re
import sys

import nbformat

SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'notebooks')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

SECTION_RE = re.compile(r'^# ?[-=~]{3,}')


def convert(path):
    with open(path) as fh:
        raw = fh.read().rstrip('\n').split('\n')

    cells = []
    md_buf = []
    code_buf = []

    def flush_md():
        nonlocal md_buf
        if md_buf:
            cells.append(nbformat.v4.new_markdown_cell('\n'.join(md_buf).strip()))
            md_buf = []

    def flush_code():
        nonlocal code_buf
        if code_buf:
            cells.append(nbformat.v4.new_code_cell('\n'.join(code_buf).rstrip() + '\n'))
            code_buf = []

    lines = raw

    # leading docstring comment block -> markdown intro
    i = 0
    for line in lines:
        if line.startswith('#'):
            md_buf.append(line[1:].lstrip(' ') if line[1:].startswith(' ') or line == '#' else line[1:])
        else:
            break
        i += 1
    flush_md()
    code_buf = [l for l in lines[i:]]
    flush_code()

    # split code cells at section markers
    final = []
    for c in cells:
        if c.cell_type == 'code':
            src_lines = c.source.rstrip('\n').split('\n')
            buf = []
            for ln in src_lines:
                if SECTION_RE.match(ln):
                    if buf:
                        final.append(nbformat.v4.new_code_cell('\n'.join(buf).rstrip() + '\n'))
                        buf = []
                    title = ln.lstrip('# ').strip().strip('-=~ ').strip()
                    if title and title.upper() != '--------':
                        final.append(nbformat.v4.new_markdown_cell(f'### {title}'))
                else:
                    buf.append(ln)
            if buf:
                final.append(nbformat.v4.new_code_cell('\n'.join(buf).rstrip() + '\n'))
        else:
            final.append(c)

    nb = nbformat.v4.new_notebook(cells=final,
                                  metadata={'kernelspec': {
                                      'display_name': 'Python 3',
                                      'language': 'python',
                                      'name': 'python3'}})
    out = path.replace('.py', '.ipynb')
    with open(out, 'w') as fh:
        nbformat.write(nb, fh)
    print('wrote', out)


if __name__ == '__main__':
    for name in sorted(os.listdir(SRC)):
        if name.endswith('.py'):
            convert(os.path.join(SRC, name))
