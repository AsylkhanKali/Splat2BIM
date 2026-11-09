"""Author the editable 0929 manuscript from text, figures and saved measurements."""
import csv
import json
import re
from pathlib import Path
from statistics import mean
from docx import Document
from docx.shared import Inches,Pt,RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT,WD_CELL_VERTICAL_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.opc.constants import RELATIONSHIP_TYPE as RT

D=Path(__file__).resolve().parent
R=D.parents[1]/'results'
doc=Document();sec=doc.sections[0]
sec.page_width=Inches(8.27);sec.page_height=Inches(11.69)
sec.top_margin=Inches(.76);sec.bottom_margin=Inches(.77)
sec.left_margin=sec.right_margin=Inches(.85);sec.footer_distance=Inches(.36)
styles=doc.styles
def styled(name,font,size,color,bold=False):
    s=styles[name];s.font.name=font;s.font.size=Pt(size);s.font.color.rgb=RGBColor.from_string(color);s.font.bold=bold
    return s
n=styled('Normal','Cambria',11,'202831');n.paragraph_format.space_after=Pt(6);n.paragraph_format.line_spacing=1.12
t=styled('Title','Cambria',29,'10161A',True);t.paragraph_format.space_after=Pt(4)
# Neutralize the built-in Word Title paragraph border.
pp=t.element.get_or_add_pPr()
for old in pp.findall(qn('w:pBdr')):pp.remove(old)
border=OxmlElement('w:pBdr')
for side in ['top','left','bottom','right','between']:
    edge=OxmlElement('w:'+side);edge.set(qn('w:val'),'nil');border.append(edge)
pp.append(border)
sub=styled('Subtitle','Cambria',18,'182831');sub.paragraph_format.space_after=Pt(11);sub.font.italic=False
h=styled('Heading 1','Cambria',17,'152E37',True);h.paragraph_format.space_before=Pt(2);h.paragraph_format.space_after=Pt(7)
cap=styled('Caption','Calibri',9.3,'3A5360');cap.font.italic=False;cap.paragraph_format.space_before=Pt(2);cap.paragraph_format.space_after=Pt(9)
footer=sec.footer.paragraphs[0];footer.alignment=WD_ALIGN_PARAGRAPH.RIGHT
footer.add_run('Splat2BIM   ·   ').font.size=Pt(9)
field=OxmlElement('w:fldSimple');field.set(qn('w:instr'),'PAGE');footer._p.append(field)
doc.core_properties.title='Splat2BIM: Aligning a construction site reconstruction to LiDAR with PCA and ICP for BIM inspection'
doc.core_properties.subject='Single-capture research manuscript';doc.core_properties.author='';doc.core_properties.keywords='3D Gaussian Splatting, BIM, ICP, semantic segmentation, registration'

def rows(path):
    with path.open() as f:return list(csv.DictReader(f))
def table(header,body,widths):
    tb=doc.add_table(rows=0,cols=len(header));tb.autofit=False;tb.alignment=WD_TABLE_ALIGNMENT.CENTER
    for c,w in zip(tb.columns,widths):c.width=Inches(w)
    for i,record in enumerate([header,*body]):
        rr=tb.add_row()
        for c,w,txt in zip(rr.cells,widths,record):
            c.width=Inches(w);c.vertical_alignment=WD_CELL_VERTICAL_ALIGNMENT.CENTER
            p=c.paragraphs[0];p.paragraph_format.space_before=Pt(2);p.paragraph_format.space_after=Pt(3);p.paragraph_format.line_spacing=1.04
            run=p.add_run(str(txt));run.font.name='Calibri';run.font.size=Pt(9.8);run.bold=not i
            bg=OxmlElement('w:shd');bg.set(qn('w:fill'),'DDECEB' if not i else ('F2F5F6' if i%2 else 'FFFFFF'));c._tc.get_or_add_tcPr().append(bg)
def text(line):
    p=doc.add_paragraph()
    for chunk in re.split(r'(\*\*.*?\*\*)',line):
        r=p.add_run(chunk.strip('*') if chunk.startswith('**') else chunk);r.bold=chunk.startswith('**')
    return p
def ablation():
    a={r['name']:r for r in rows(R/'ablation/aggregate.csv')}
    b=[]
    for label,key in [('PCA alone','pca_only'),('PCA + ICP · cap 30','iteration_budget_030'),('Point-to-point stage · cap 200',None),('PCA + ICP · cap 200','iteration_budget_200'),('PCA + ICP · cap 500','pca_icp'),('PCA + ICP with SegFormer · cap 500','pca_semantic_icp')]:
        if key:
            v=[float(a[key][k]) for k in ('median_mean_m','p90_mean_m','rmse_mean_m')]
        else:
            rr=[json.loads((R/f'ablation/iteration_budget_200/{s}/result.json').read_text())['stages']['point_to_point_icp'] for s in (17,29,43)]
            v=[mean(x[k] for x in rr) for k in ('median_m','p90_m','rmse_m')]
        b.append([label,f'{v[0]:.4f}',f'{v[1]:.3f}',f'{v[2]:.3f}'])
    table(['Method or stage','Median','P90','RMSE'],b,[3.2,1.1,1.1,1.15])
def timing():
    a=json.loads((R/'timing_0929/summary.json').read_text())['means'];c=json.loads((R/'cached_timing_0929/summary.json').read_text())
    b=[]
    for l,v in [('Ready labels · ICP',c['icp_s']),('Ready labels · complete registration',c['total_s']),('Fresh labels · complete registration',{k:a[k]['total_s'] for k in ('geometry','semantic')})]:
        b.append([l,f"{v['geometry']:.2f}",f"{v['semantic']:.2f}",f"{v['semantic']-v['geometry']:+.2f}"])
    table(['Experiment','PCA + ICP','With labels','Difference'],b,[3.25,1.05,1.05,1.2])
def bim():
    raw=(R/'0929_bim/BIM_CHECK.md').read_text().split('## BIM → LAS distances')[1].split('##')[0]
    b=[[v.strip() for v in row.strip('|').split('|')] for row in raw.splitlines() if row.startswith('| ')][1:]
    table(['v3 group','Elements','Median (m)','P90 (m)'],b,[2.4,1.1,1.5,1.55])
def matrix():
    lines=(R/'ablation/iteration_budget_200/17/T_final_local.txt').read_text().splitlines()
    p=doc.add_paragraph();p.paragraph_format.line_spacing=1.02
    r=p.add_run('\n'.join('  [ '+'   '.join(f'{float(v):9.4f}' for v in l.split())+' ]' for l in lines));r.font.name='Courier New';r.font.size=Pt(10)
def evidence():
    p=text('Reproduction files relative to the project root')
    p.runs[0].bold=True
    table(['Evidence','Location'],[['Installation and rerun commands','docs/REPRODUCING.md'],['Per-seed fits, ablations and numerical verification','results/ablation/'],['Start selection, semantic controls and landmark tests','results/start_selection_0929/; results/ortho_landmarks_0929/'],['Timing pairs and uncertainty estimates','results/cached_timing_0929/pairs.csv and summary.json'],['IFC inspection and camera estimates','results/0929_bim/; results/camera_localization/']],[2.65,3.9])
def link(p,url):
    h=OxmlElement('w:hyperlink');h.set(qn('r:id'),p.part.relate_to(url,RT.HYPERLINK,is_external=True))
    r=OxmlElement('w:r');pr=OxmlElement('w:rPr');color=OxmlElement('w:color');color.set(qn('w:val'),'09716E');pr.append(color);r.append(pr)
    t=OxmlElement('w:t');t.text='Source';r.append(t);h.append(r);p._p.append(h)
def refs():
    records=[
    ('Kerbl B, Kopanas G, Leimkühler T, Drettakis G. 3D Gaussian Splatting for Real-Time Radiance Field Rendering. ACM Transactions on Graphics, 2023.','https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/'),
    ('Umeyama S. Least-squares estimation of transformation parameters between two point patterns. IEEE TPAMI, 1991.','https://doi.org/10.1109/34.88573'),
    ('Besl PJ, McKay ND. A method for registration of 3-D shapes. IEEE TPAMI, 1992.','https://doi.org/10.1109/34.121791'),
    ('Xie E, Wang W, Yu Z, Anandkumar A, Alvarez JM, Luo P. SegFormer: Simple and Efficient Design for Semantic Segmentation with Transformers. NeurIPS, 2021.','https://arxiv.org/abs/2105.15203'),
    ('Dubé R, Cramariuc A, Dugas D, Nieto J, Siegwart R, Cadena C. SegMap: 3D Segment Mapping using Data-Driven Descriptors. Robotics: Science and Systems, 2018.','https://roboticsproceedings.org/rss14/p03.pdf'),
    ('Arandjelović R, Zisserman A. Three things everyone should know to improve object retrieval. CVPR, 2012.','https://www.robots.ox.ac.uk/~vgg/publications/2012/Arandjelovic12/arandjelovic12.pdf'),
    ('Lepetit V, Moreno-Noguer F, Fua P. EPnP: An Accurate O(n) Solution to the PnP Problem. International Journal of Computer Vision, 2009.','https://www.epfl.ch/labs/cvlab/software/multi-view-stereo/epnp/'),
    ('Fischler MA, Bolles RC. Random Sample Consensus: A Paradigm for Model Fitting with Applications to Image Analysis and Automated Cartography. Communications of the ACM, 1981.','https://doi.org/10.1145/358669.358692'),
    ('Schönberger JL, Frahm JM. Structure-from-Motion Revisited. CVPR, 2016.','https://openaccess.thecvf.com/content_cvpr_2016/html/Schonberger_Structure-From-Motion_Revisited_CVPR_2016_paper.html')]
    for i,(name,url) in enumerate(records,1):
        p=doc.add_paragraph();p.paragraph_format.space_after=Pt(3);p.paragraph_format.line_spacing=1.04
        r=p.add_run(f'[{i}] {name}  ');r.font.size=Pt(9.6);link(p,url)
actions={'[[ABLATION]]':ablation,'[[TIMING]]':timing,'[[BIM]]':bim,'[[EVIDENCE]]':evidence,'[[MATRIX]]':matrix,'[[REFERENCES]]':refs}
for line in (D/'manuscript.md').read_text().splitlines():
    if not line:continue
    if line=='[[PAGE]]':doc.add_page_break();continue
    if line in actions:actions[line]();continue
    if line.startswith('### '):doc.add_heading(line[4:],1);continue
    if line.startswith('## '):doc.add_paragraph(line[3:],'Subtitle');continue
    if line.startswith('# '):doc.add_paragraph(line[2:],'Title');continue
    if line.startswith('!['):
        alt,filename=re.fullmatch(r'!\[(.*?)\]\((.*?)\)',line).groups()
        p=doc.add_paragraph();p.alignment=WD_ALIGN_PARAGRAPH.CENTER;p.paragraph_format.space_after=Pt(0)
        image=p.add_run().add_picture(str(D/filename),width=Inches(6.52));image._inline.docPr.set('descr',alt);continue
    if line.startswith('*') and not line.startswith('**'):doc.add_paragraph(line.strip('*'),'Caption');continue
    text(line)
doc.save(D/'Splat2BIM_research_paper.docx')
