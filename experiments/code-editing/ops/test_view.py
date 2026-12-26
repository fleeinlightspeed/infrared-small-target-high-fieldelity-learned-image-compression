"""Interaction, numerical and layout checks for the offline viewer."""
from playwright.sync_api import sync_playwright
import json,sys
from pathlib import Path
root=Path(__file__).resolve().parents[1]
def check(name):
    file=root/name
    with sync_playwright()as pw:
        browser=pw.chromium.launch(executable_path='/usr/bin/chromium',headless=True,args=['--disable-dev-shm-usage','--no-sandbox'])
        page=browser.new_page(viewport={'width':1270,'height':960})
        logs=[]
        page.on('pageerror',lambda e:logs.append(str(e)))
        page.on('request',lambda r:logs.append(r.url) if r.url.startswith(('https://','http://')) else None)
        page.set_content(file.read_text(encoding='utf-8'),wait_until='load',timeout=90000)
        assert not logs,logs
        page.evaluate('document.fonts.ready')
        n=page.locator('#image option').count()
        nrows=page.locator('#summary tr').count()
        assert n>0 and nrows>=5
        assert page.locator('#tiles canvas').count()==nrows+1
        assert page.locator('svg circle').count()==n
        true_first=page.locator('#read').inner_text()
        assert page.evaluate('document.body.scrollWidth<=innerWidth')
        page.screenshot(path=str(root/'checks'/'viewer-desktop.png'),full_page=True)
        if page.evaluate('db.anchor'):
            assert page.locator('#ref').input_value()=='A'
            assert 'A 原版'in page.locator('#summary tr').first.inner_text()
            assert page.evaluate("db.rows.every(q=>!q.relative||q.relative.bytes===q.bytes)")
        page.locator('#summary button[data-k=L100_gao_raw]').click()
        assert page.locator('#method').input_value()=='L100_gao_raw'
        page.locator('#cap').click()
        assert page.locator('#method').input_value()=='L100_gao_cap'
        assert page.evaluate('valid().every(row=>row.longer==0)')
        if page.evaluate('db.anchor'):
            page.locator('#ref').select_option('A')
            assert page.evaluate('point(curr)[0]===db.pictures[names[curr]].options[selected].packet-db.pictures[names[curr]].options.A.packet')
            assert 'A 原版'in page.locator('#tiles').inner_text()
            assert '相对 A' in page.locator('#read').inner_text()
            page.locator('#ref').select_option('L')
        page.locator('#next').click()
        page.locator('#prev').click()
        assert page.locator('#image').input_value()=='0'
        page.locator('#image').select_option(str(n-1))
        page.locator('#object').select_option(str(page.locator('#object option').count()-1))
        for flag in ['gt','pred','box']:page.locator('#'+flag).check()
        for kind in ['error','stretch','native']:page.locator('#display').select_option(kind)
        page.locator('#raw').click()
        page.locator('#method').select_option('Zlocal_raw')
        page.locator('#scatter circle.pick').dispatch_event('click')
        assert page.locator('#image').input_value()==str(n-1)
        if page.evaluate('!!db.pictures[names[0]].options[base].obj'):
            assert page.evaluate('allTargets.length===db.rows[0].objects')
            assert page.evaluate("Object.values(db.pictures).every(p=>Object.values(p.options).every(q=>q.obj.length===p.cuts.length))")
            assert '此目标' in page.locator('#tiles').inner_text()
            if page.locator('#tiny').is_enabled():
                page.locator('#tiny').click()
                assert page.evaluate('db.pictures[names[curr]].cuts[ob].area<=16')
            if page.locator('#lost').is_enabled():
                page.locator('#lost').click()
                assert page.evaluate('!db.pictures[names[curr]].cuts[ob].hit')
            page.locator('#method').select_option('L100_gao_raw')
            if page.locator('#lower').is_enabled():
                page.locator('#lower').click()
                assert page.evaluate('db.pictures[names[curr]].options[selected].obj[ob]<db.pictures[names[curr]].options[base].obj[ob]')
        for i in range(0,n,max(1,n//6)):
            page.locator('#image').select_option(str(i))
            assert page.evaluate("db.pictures[names[curr]].cuts.every(x=>bytes(x.ref).length===1024)")
            assert page.evaluate("Object.values(db.pictures[names[curr]].options).every(x=>x.pixel.every(b=>bytes(b).length===4096))")
        if page.evaluate("db.labels.includes('TPair16_raw')"):
            page.locator('#method').select_option('TPair16_raw')
            page.locator('#ref').select_option('Zlocal_raw')
            assert page.locator('#read').inner_text().find('相对 Z')>=0
            assert page.evaluate("point(curr)[0]===db.pictures[names[curr]].options[selected].packet-db.pictures[names[curr]].options.Zlocal_raw.packet")
            page.locator('#cap').click()
            assert page.locator('#method').input_value()=='TPair16_raw'
            if page.locator('#lower').is_enabled():
                page.locator('#lower').click()
                assert page.evaluate("db.pictures[names[curr]].options[selected].obj[ob]<db.pictures[names[curr]].options.Zlocal_raw.obj[ob]")
            page.locator('#ref').select_option('L')
        page.set_viewport_size({'width':390,'height':846})
        assert page.evaluate('document.body.scrollWidth<=innerWidth')
        page.screenshot(path=str(root/'checks'/'viewer-mobile.png'),full_page=True)
        assert logs==[],logs
        print('check OK',file.name,n,nrows,true_first)
        browser.close()
if __name__=='__main__':check(sys.argv[1])
