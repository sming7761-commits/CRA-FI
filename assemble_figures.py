"""Vector PDF/SVG assembly. Run with bundled Python (pypdf)."""
from pathlib import Path
import json,xml.etree.ElementTree as ET
from pypdf import PdfReader,PdfWriter,PageObject,Transformation
R=Path(__file__).resolve().parent/'figures';mm=72/25.4
ET.register_namespace('','http://www.w3.org/2000/svg')
for name,spec in json.loads((R/'assembly.json').read_text()).items():
    if name=='Figure1':continue  # Drawn directly by draw_figure1.py.
    w,h=spec['width'],spec['height'];page=PageObject.create_blank_page(width=w*mm,height=h*mm)
    svg=ET.Element('{http://www.w3.org/2000/svg}svg',width=f'{w}mm',height=f'{h}mm',viewBox=f'0 0 {w*mm} {h*mm}')
    for base,x,y,pw,ph in spec['panels']:
        p=PdfReader(R/'panels'/f'{base}.pdf').pages[0]
        sx=pw*mm/float(p.mediabox.width);sy=ph*mm/float(p.mediabox.height)
        page.merge_transformed_page(p,Transformation().scale(sx,sy).translate(x*mm,(h-y-ph)*mm))
        node=ET.parse(R/'panels'/f'{base}.svg').getroot()
        node.set('x',str(x*mm));node.set('y',str(y*mm));node.set('width',str(pw*mm));node.set('height',str(ph*mm));svg.append(node)
    writer=PdfWriter();writer.add_page(page)
    with (R/f'{name}.pdf').open('wb') as f:writer.write(f)
    ET.ElementTree(svg).write(R/f'{name}.svg',encoding='utf-8',xml_declaration=True)
    print('ASSEMBLED',name,w,h)
