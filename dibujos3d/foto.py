import sys,base64,time,os
from playwright.sync_api import sync_playwright
C='/home/claude/cab3/'
open('/home/claude/cavg/p.html','w').write('<body>'+''.join(f'<script src="{s}"></script>' for s in [C+x for x in('three.min.js','base.js','gente.js','mundos.js','cab.js','cosas.js')]+['dinos.js','tierra.js'] if os.path.exists(s)))
with sync_playwright() as p:
    b=p.chromium.launch(executable_path='/usr/bin/google-chrome',args=['--no-sandbox','--use-angle=swiftshader','--enable-unsafe-swiftshader','--ignore-gpu-blocklist','--allow-file-access-from-files']);g=b.new_page();g.set_default_timeout(900000)
    g.on('console',lambda m:'Driver' in m.text or print(m.text[:400]));g.on('pageerror',lambda e:print('ERR',e));g.goto('file:///home/claude/cavg/p.html')
    for k in sys.argv[1:]:
        t=time.time();n=k.strip('_=+')
        try:u=g.evaluate(f"(window.VIEJO={{mundo:0,barro:0,k:.7}},window.LUZ={'true' if k[0]=='+' else 'false'},window.PROF={'true' if k[0]=='_' else 'false'},window.MASC={'true' if k[0]=='=' else 'false'},HOJAS['{n}']())")
        except Exception as e:print(k,str(e)[:400]);continue
        open(f'img/{k}.png','wb').write(base64.b64decode(u.split(',')[1]));print(k,round(time.time()-t,1))
