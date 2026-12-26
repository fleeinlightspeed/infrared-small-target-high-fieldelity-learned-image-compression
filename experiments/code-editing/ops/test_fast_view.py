"""Ensure the offline per-target viewer works without data or network requests."""
from pathlib import Path
from playwright.sync_api import sync_playwright
import sys
root=Path(__file__).resolve().parents[1]
def check(name):
    file=root/name;errors=[]
    with sync_playwright()as pw:
        b=pw.chromium.launch(executable_path='/usr/bin/chromium',headless=True,args=['--disable-dev-shm-usage','--no-sandbox'])
        p=b.new_page(viewport={'width':1270,'height':960})
        p.on('pageerror',lambda e:errors.append(str(e)))
        p.on('request',lambda r:errors.append(r.url)if r.url.startswith(('https://','http://'))else None)
        p.set_content(file.read_text(encoding="utf-8"),wait_until='load',timeout=120000)
        assert errors==[],errors
        n=p.locator('#image option').count();k=p.locator('#summary tr').count()
        assert n in (32,664) and k>=5
        assert p.locator('#tiles canvas').count()==k+1 and p.locator('svg circle').count()==n
        assert p.locator('#ref').input_value()=='A' and p.locator('#raw').is_hidden()
        assert p.evaluate('db.fast && allTargets.length===db.rows[0].objects')
        assert p.evaluate('!document.body.innerText.includes("NaN") && !document.body.innerText.includes("undefined")')
        assert p.evaluate('document.body.scrollWidth<=innerWidth')
        p.locator('#summary button[data-k=Three]').click()
        assert p.locator('#method').input_value()=='Three'
        for flag in ('gt','pred','correction'):p.locator('#'+flag).check()
        if p.evaluate("db.labels.includes('Fold')"):
            p.locator('#method').select_option('BudgetFold')
            p.locator('#ref').select_option('BudgetCenter')
            assert p.evaluate('db.pictures[names[curr]].options.BudgetFold.sha===db.pictures[names[curr]].options.BudgetCenter.sha')
            assert p.evaluate('db.pictures[names[curr]].options.Fold.mark[ob].every(i=>i>=0&&i<1024)')
            p.locator('#ref').select_option('A')
            p.locator('#method').select_option('Three')
        p.locator('#display').select_option('error')
        assert p.evaluate("db.pictures[names[curr]].options.Three.mark[ob].every(i=>i>=0&&i<1024)")
        p.screenshot(path=str(root/'checks'/'decoder-desktop.png'),full_page=True)
        p.locator('#ref').select_option('Blind')
        assert '相对 仅解码卷积' in p.locator('#read').inner_text()
        p.locator('#next').click();p.locator('#prev').click()
        assert p.locator('#image').input_value()=='0'
        p.locator('#image').select_option(str(n-1))
        p.locator('#scatter circle.pick').dispatch_event('click')
        assert p.locator('#image').input_value()==str(n-1)
        for kind in ('stretch','native'):p.locator('#display').select_option(kind)
        p.locator('#ref').select_option('A');p.locator('#method').select_option('Blind')
        p.locator('#tiny').click()
        assert p.evaluate('db.pictures[names[curr]].cuts[ob].area<=16')
        if p.locator('#lost').is_enabled():
            p.locator('#lost').click()
            assert p.evaluate('!db.pictures[names[curr]].cuts[ob].hit')
        if p.locator('#lower').is_enabled():
            p.locator('#lower').click()
            assert p.evaluate('db.pictures[names[curr]].options.Blind.obj[ob]<db.pictures[names[curr]].options.A.obj[ob]')
        assert p.evaluate("Object.values(db.pictures[names[curr]].options).every(x=>x.pixel.every(b=>bytes(b).length===4096))")
        p.set_viewport_size({'width':390,'height':846})
        assert p.evaluate('document.body.scrollWidth<=innerWidth')
        p.screenshot(path=str(root/'checks'/'decoder-mobile.png'),full_page=True)
        assert not errors,errors
        print('verified offline decoder viewer',n,'images',k,'methods')
        b.close()
if __name__=='__main__':check(sys.argv[1])
