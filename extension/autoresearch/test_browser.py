"""Optional headless local browser test, run directly with Playwright and Chromium."""
from pathlib import Path
if __name__=='__main__':
 from playwright.sync_api import sync_playwright
 with sync_playwright() as pw:
    browser=pw.chromium.launch(executable_path='/usr/bin/chromium',headless=True)
    p=browser.new_page(viewport={'width':1250,'height':780})
    p.on('pageerror',lambda err:print(err))
    p.set_content(Path('explorer.html').read_text())
    assert p.locator('#body tr').count()==67
    p.locator('#subset').select_option('pass')
    assert p.locator('#body tr').count()==10
    p.locator('#body button').first.click()
    assert p.locator('td.detail').count()==1
    p.locator('#body button').first.click()
    p.locator('#subset').select_option('examples')
    assert p.locator('#body tr').count()==22
    p.locator('#subset').select_option('')
    p.locator('#query').fill('36')
    assert p.locator('#body tr').count()==1
    p.locator('#body button').first.click()
    p.screenshot(path='/tmp/ae-browser.png')
    for k,sel,n in [(1,'packs',3),(2,'trials',16),(3,'logrows',80)]:
        p.locator('nav button').nth(k).click()
        assert p.locator('#'+sel+' tr').count()==n
    p.locator('#memory').select_option('0')
    p.locator('#problem').select_option('61')
    assert p.locator('#logrows tr').count()==80
    browser.close()
    print('All four panels passed.')
