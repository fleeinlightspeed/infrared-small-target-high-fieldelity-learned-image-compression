import html,math,json,os,re,sys
from pathlib import Path
base=Path(__file__).resolve().parents[1]
esc=html.escape
css="""
@page{size:A4;margin:0}
*{box-sizing:border-box}html,body{margin:0;padding:0;background:#dfe7ea;color:#173349;font-family:'Noto Sans CJK SC',sans-serif;line-height:1.63;font-size:10.5pt;-webkit-print-color-adjust:exact;print-color-adjust:exact}
.page{width:210mm;height:297mm;position:relative;background:white;padding:13mm 16mm 17mm;margin:0 auto 5mm;break-after:page}
.page:last-child{break-after:auto}
.top,.foot{display:flex;justify-content:space-between;align-items:center;letter-spacing:1px;font-size:8pt;font-weight:600;color:#356376}
.top{border-bottom:1px solid #b2c9cc;padding-bottom:3mm}.top span:first-child{color:#007565}
.foot{position:absolute;bottom:9mm;left:16mm;right:16mm;border-top:1px solid #d1dfe0;padding-top:2mm;color:#607b86;letter-spacing:.3px;font-weight:400}
h1{font-size:21pt;letter-spacing:-.4px;line-height:1.34;margin:6mm 0 3mm}h2{font-size:13pt;margin:4.5mm 0 1.8mm;color:#11364e}h3{font-size:11pt;margin:2mm 0}
p{margin:0 0 2.5mm}a{text-decoration:none;color:#006f66}b,strong{color:#053f4c}
.note,small{font-size:8.7pt;color:#526c7a;line-height:1.55}.lead{font-size:11.25pt;color:#244960;margin-bottom:4mm}.tag{color:#00796d;font-weight:700}
.box{margin:3.5mm 0;padding:3mm 4mm;background:#e9f6f3;border-left:3px solid #097c70}
.warn{background:#fff4e7;border-color:#c77638}.box p:last-child{margin-bottom:0}
table{font-size:9.25pt;width:100%;border-spacing:0;border-collapse:collapse;margin:2mm 0 3mm;font-variant-numeric:tabular-nums;line-height:1.48}
th,td{padding:1.7mm 1.45mm;border-bottom:1px solid #e0e8e9;text-align:right;white-space:nowrap}
th{background:#16384e;color:#fff;font-weight:500}td:first-child,th:first-child{text-align:left}tr:nth-child(even){background:#f3f7f7}
tr.hl td{background:#e6f5f0;font-weight:700;color:#05634f}
.left td,.left th{text-align:left;white-space:normal;vertical-align:top}.tight td,.tight th{padding:1.04mm 1.1mm;font-size:8.65pt}
.formula{font-family:'DejaVu Sans','Noto Sans CJK SC',sans-serif;font-size:10pt;color:#00584c;padding:2mm 3mm;background:#eff6f6;margin:1.5mm 0 3mm;line-height:1.6}
.cards{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:3mm;margin:4mm 0}
.card{background:#edf4f5;padding:3mm 3.4mm;border-top:2px solid #147e73}
.card b{display:block;font-size:17pt;line-height:1.5;color:#006d61}.card small{display:block;font-size:8.15pt}
.paper{border-top:1px solid #cddcde;padding:3.1mm 0 2.6mm;font-size:10.3pt;line-height:1.55}
.paper .title{font-size:10.7pt;line-height:1.42;font-weight:700}.paper .id{font-size:8.7pt;color:#617884;margin:1.4mm 0}.paper i{font-style:normal;font-weight:600;color:#007062}
svg{display:block;width:100%;font-family:'Noto Sans CJK SC',sans-serif}
@media print{html,body{background:#fff}.page{margin:0}}
"""
def page(title,sub,body):
 return title,sub,body
def table(header,rows,style='',mark=()):
 return '<table class="'+style+'"><thead><tr>'+''.join('<th>'+str(t)+'</th>' for t in header)+'</tr></thead><tbody>'+''.join('<tr'+(' class="hl"' if i in mark else '')+'>'+''.join('<td>'+str(x)+'</td>' for x in r)+'</tr>' for i,r in enumerate(rows))+'</tbody></table>'
def cards(rows):
 return '<div class="cards">'+''.join(f'<div class="card"><small>{t}</small><b>{v}</b><small>{n}</small></div>' for t,v,n in rows)+'</div>'
def export(name,title,pages):
 sections=[]
 for i,(heading,topic,content) in enumerate(pages,1):
    sections.append(f'<section class="page"><div class="top"><span>FTIC &nbsp; / &nbsp; {title}</span><span>{topic}</span></div><main><h1>{heading}</h1>{content}</main><div class="foot"><span>红外小目标保真压缩　·　实际码流测评</span><span>{i:02}　/　{len(pages):02}</span></div></section>')
 text='<!doctype html><html lang="zh-CN"><meta charset="UTF-8"><title>'+title+'</title><style>'+css+'</style><body>'+''.join(sections)+'</body></html>'
 (base/(name+'.html')).write_text(text)
def render(name):
 from playwright.sync_api import sync_playwright
 import fitz
 with sync_playwright() as pw:
    b=pw.chromium.launch(executable_path='/usr/bin/chromium',args=['--disable-dev-shm-usage','--no-sandbox'],headless=True)
    p=b.new_page(viewport={'width':810,'height':1140})
    p.set_content((base/(name+'.html')).read_text());p.emulate_media(media='print');p.evaluate('document.fonts.ready')
    margins=p.evaluate("""Array.from(document.querySelectorAll('.page'),s=>[Math.round(s.querySelector('.foot').getBoundingClientRect().top-s.querySelector('main').getBoundingClientRect().bottom),Math.round(s.clientWidth-s.scrollWidth)])""")
    print(name, 'clearances',margins)
    p.pdf(path=str(base/(name+'.pdf')),print_background=True,prefer_css_page_size=True)
    b.close()
 doc=fitz.open(base/(name+'.pdf'))
 assert len(doc)==len(margins) and all('FTIC' in p.get_text() for p in doc)
 print('pages',len(doc),'links',sum(len(p.get_links()) for p in doc))
 for i,p in enumerate(doc):
    p.get_pixmap(matrix=fitz.Matrix(.74,.74)).save(base/'checks'/f'{name}-{i+1}.png')
 assert all(a>5 and b>=0 for a,b in margins)
if __name__=='__main__': render(sys.argv[1])
