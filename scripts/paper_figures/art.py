"""A shared coordinate system for native diagrams.net cells and print-friendly SVG."""
from xml.etree import ElementTree as ET
from xml.sax.saxutils import escape
from base64 import b64encode
from phantom import bitmap

INK='#172A43'
MUTED='#455C73'
BLUE='#235FA9'
TEAL='#08796F'
RED='#B9433D'
GOLD='#A45020'
VIOLET='#694AA2'
WHITE='#FFFFFF'
LINE='#C6D4E2'
GROUPS=[
    ('#EDF4FE','#AFC8E9',BLUE), ('#FFF3EA','#E9C8AA',GOLD),
    ('#EAF8F3','#AAD8CB',TEAL), ('#F4F0FC','#CFC3E7',VIOLET),
    ('#F3F6FA','#C6D4E2',MUTED)]
W=1500
SERIF='Times New Roman'
SANS='Arial'


def num(v):
    return str(round(v,3)).removesuffix('.0')


class Page:
    def __init__(self,book,key,name,height=670):
        self.key,self.h=key,height
        d=ET.SubElement(book,'diagram',id=key,name=name)
        model=ET.SubElement(d,'mxGraphModel',dx='0',dy='0',grid='0',gridSize='10',guides='1',
                            connect='1',arrows='1',fold='1',page='1',pageScale='1',
                            pageWidth=str(W),pageHeight=str(height),background=WHITE,math='0',shadow='0')
        self.root=ET.SubElement(model,'root')
        ET.SubElement(self.root,'mxCell',id='0')
        ET.SubElement(self.root,'mxCell',id='1',parent='0')
        self.s=[f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" width="{W}" height="{height}" viewBox="0 0 {W} {height}" role="img"><title>{escape(name)}</title>',
                f'<rect width="100%" height="100%" fill="{WHITE}"/>']
        self.pos={}
        self.img={}
        self.serial=1
        self.dots={}

    def obj(self,x,y,w,h,style,label=''):
        self.serial+=1
        uid='n'+str(self.serial)
        c=ET.SubElement(self.root,'mxCell',id=uid,parent='1',style=style+'html=0;shadow=0;',value=label,vertex='1')
        ET.SubElement(c,'mxGeometry',{'x':num(x),'y':num(y),'width':num(w),'height':num(h),'as':'geometry'})
        self.pos[uid]=(x,y,w,h)
        return uid

    def text(self,x,y,label,size=22,c=INK,bold=False,font=SANS,align='middle',w=None,italic=False):
        label=str(label)
        w=w or max(20,min(2*min(x,W-x) if align=='middle' else W-x if align=='start' else x, len(label)*size*.73+18))
        xx=x-w*{'middle':.5,'start':0,'end':1}[align]
        a={'middle':'center','start':'left','end':'right'}[align]
        h=size*1.36
        css=f'font-family="{font}, {"serif" if font==SERIF else "sans-serif"}" font-size="{size}" font-weight="{700 if bold else 400}" font-style="{"italic" if italic else "normal"}"'
        self.s.append(f'<text x="{x}" y="{num(y+.34*size)}" text-anchor="{align}" {css} fill="{c}">{escape(label)}</text>')
        return self.obj(xx,y-h/2,w,h,f'text;strokeColor=none;fillColor=none;align={a};verticalAlign=middle;whiteSpace=nowrap;spacing=0;spacingLeft=0;spacingRight=0;fontFamily={font};fontSize={size};fontStyle={int(bold)+2*int(italic)};fontColor={c};resizable=1;',label)

    def box(self,x,y,w,h,fill=WHITE,stroke=LINE,r=12,lw=1.6,dash=False,ellipse=False):
        st=f'fillColor={fill};strokeColor={stroke};strokeWidth={lw};rounded={int(bool(r))};absoluteArcSize=1;arcSize={2*r};'
        if dash: st+='dashed=1;dashPattern=4 4;'
        css=f'fill="{fill}" stroke="{stroke}" stroke-width="{lw}"'
        if dash:css+=' stroke-dasharray="6 6"'
        if ellipse:
            st='ellipse;'+st
            self.s.append(f'<ellipse cx="{x+w/2}" cy="{y+h/2}" rx="{w/2}" ry="{h/2}" {css}/>')
        else:
            self.s.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{min(r,w/2,h/2)}" {css}/>')
        return self.obj(x,y,w,h,st)

    def circ(self,x,y,r,color,stroke='none',lw=2):
        return self.box(x-r,y-r,2*r,2*r,color,stroke,0,lw,ellipse=True)

    def panel(self,x,y,w,h,letter,title,tone=0,sz=30):
        fill,line,c=GROUPS[tone]
        self.box(x,y,w,h,fill,line,22)
        self.text(x+34,y+35,letter,38,c,True,SERIF)
        self.box(x+64,y+21,2,29,line,'none',0)
        self.text(x+83,y+35,title,sz,INK,True,SERIF,'start',w-94)

    def chip(self,x,y,w,h,label,tone=0,size=22):
        fill,line,c=GROUPS[tone]
        uid=self.box(x,y,w,h,WHITE,line,min(h/3,12),1.7)
        if label:
            self.text(x+w/2,y+h/2,label,size,c,True)
            self.root.remove(self.root[-1])
            cell=self.root[-1]
            cell.set('value',label)
            cell.set('style',cell.get('style')+f'fontFamily={SANS};fontStyle=1;fontSize={size};fontColor={c};align=center;verticalAlign=middle;whiteSpace=nowrap;spacing=0;')
        return uid

    def image(self,x,y,w,h,data,kind='png'):
        if data not in self.img:
            uid='img'+str(len(self.img)+1)
            self.img[data]=uid
            self.s.append(f'<defs><image id="{uid}" width="1" height="1" preserveAspectRatio="none" xlink:href="data:image/{kind};base64,{data}"/></defs>')
        self.s.append(f'<use xlink:href="#{self.img[data]}" transform="translate({x},{y}) scale({w},{h})"/>')
        return self.obj(x,y,w,h,f'shape=image;aspect=fixed;imageAspect=0;image=data:image/{kind},{data};')

    def scan(self,x,y,w,kind='ct',stack=False):
        if stack:
            for i in (2,1):
                self.box(x-i*9-1,y-i*8-1,w+2,w+2,WHITE,WHITE,1,1)
                self.image(x-i*9,y-i*8,w,w,bitmap('ct' if kind in ('ct','strong','gt') else kind,96))
            self.box(x-1,y-1,w+2,w+2,WHITE,WHITE,1,1)
        return self.image(x,y,w,w,bitmap(kind,256 if w>=146 else 160))

    def plane(self,x,y,w,h,tone=0):
        pal=[('#5B92DA','#B7D5FB','#32669E'),('#E9975A','#FDCCA0','#B56830'),
             ('#39AC9E','#A3E6D5','#187E78'),('#9883CD','#D4C9F6','#674B9A'),
             ('#879EB5','#D5E1EB','#496B8B')][tone]
        d=min(9,w*.32)
        svg=f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">'
        for pts,c in [(f'0,{d} {d},0 {w},0 {w-d},{d}',pal[1]),
                      (f'{w-d},{d} {w},0 {w},{h-d} {w-d},{h}',pal[2]),
                      (f'0,{d} {w-d},{d} {w-d},{h} 0,{h}',pal[0])]:
            svg+=f'<polygon points="{pts}" fill="{c}"/>'
        return self.image(x,y,w,h,b64encode((svg+'</svg>').encode()).decode(),'svg+xml')

    def endpoint(self,t):
        if isinstance(t[0],str):
            uid,rx,ry=t
            x,y,w,h=self.pos[uid]
            return uid,rx,ry,(x+w*rx,y+h*ry)
        # Attach endpoints on object faces to the real cell where possible.
        for uid,(x,y,w,h) in reversed(self.pos.items()):
            if min(w,h) < 8 or not (x<=t[0]<=x+w and y<=t[1]<=y+h):
                continue
            if t[0] in (x,x+w) or t[1] in (y,y+h):
                cell=self.root.find(f"mxCell[@id='{uid}']")
                if cell is not None and not cell.get('style').startswith('text;'):
                    return uid,(t[0]-x)/w,(t[1]-y)/h,t
        if t not in self.dots:
            self.dots[t]=self.obj(t[0]-.5,t[1]-.5,1,1,'strokeColor=none;fillColor=none;opacity=0;resizable=0;')
        return self.dots[t],.5,.5,t

    def link(self,a,b,via=(),c=INK,lw=2.6,dash=False,head=True):
        src,sx,sy,start=self.endpoint(a)
        tgt,tx,ty,end=self.endpoint(b)
        pts=[start,*via,end]
        arrow='block' if head else 'none'
        style=(f'edgeStyle=none;rounded=0;strokeColor={c};strokeWidth={lw};endArrow={arrow};endFill=1;endSize=8;'
               f'exitX={sx};exitY={sy};exitPerimeter=0;entryX={tx};entryY={ty};entryPerimeter=0;')
        if dash:style+='dashed=1;dashPattern=3 3;'
        self.serial+=1
        cell=ET.SubElement(self.root,'mxCell',id='e'+str(self.serial),edge='1',source=src,target=tgt,parent='1',style=style)
        g=ET.SubElement(cell,'mxGeometry',{'relative':'1','as':'geometry'})
        if via:
            points=ET.SubElement(g,'Array',{'as':'points'})
            for x,y in via:ET.SubElement(points,'mxPoint',x=num(x),y=num(y))
        import math
        if head:
            x,y=pts[-1]
            dx=x-pts[-2][0]
            dy=y-pts[-2][1]
            length=math.hypot(dx,dy)
            dx,dy=dx/length,dy/length
            r=7+1.6*lw
            bx,by=x-dx*r,y-dy*r
            self.s.append(f'<polygon points="{x},{y} {num(bx-dy*r*.45)},{num(by+dx*r*.45)} {num(bx+dy*r*.45)},{num(by-dx*r*.45)}" fill="{c}"/>')
            pts[-1]=((x+bx)/2,(y+by)/2)
        attr=' stroke-dasharray="8 7"' if dash else ''
        self.s.append('<polyline points="'+' '.join(f'{num(x)},{num(y)}' for x,y in pts)+f'" fill="none" stroke="{c}" stroke-linejoin="round" stroke-width="{lw}"{attr}/>')

    def unet(self,x,y,w=340,h=145,tone=0,numbers=False):
        # Five spatial scales. y measures the top of the first feature volume.
        step=w/9
        a=[]
        color=GROUPS[tone][2]
        for i in range(9):
            j=min(i,8-i)
            a.append((round(x+(i+.5)*step),round(y+j*h*.18),round(step*(.47+.082*j)),round(h*(.49-.056*j))))
        for i in range(4):
            u,v,d,k=a[i]
            self.link((u+d*.38,v+k*.23),(a[8-i][0]-d*.44,v+k*.23),c=color,lw=1.85,dash=True)
        for i,(u,v,d,k) in enumerate(a):
            self.plane(round(u-d/2),v,d,k,tone if i!=4 else 3)
            if i<8:
                b,e,f,g=a[i+1]
                self.link((u+d*.4,v+k*.7),(b-f*.45,e+g*.7),c=color,lw=2.1)
            if numbers:self.text(u,v+k+17,[16,32,64,128,256,128,64,32,16][i],19,INK,True)

    def note(self,x,y,w,s,tone=0,size=21):
        self.text(x+w/2,y,s,size,GROUPS[tone][2],True)

    def save(self,folder):
        (folder/(self.key+'.svg')).write_text('\n'.join(self.s+['</svg>'])+'\n',encoding='utf8')
