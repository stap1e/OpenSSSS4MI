"""Build the six independent paper figures. Defaults to a separate build directory."""
from pathlib import Path
import argparse
from xml.etree import ElementTree as ET
from math import cos, sin
from art import Page, INK, MUTED, BLUE, TEAL, RED, GOLD, VIOLET, WHITE, LINE, SANS, SERIF

ROOT=Path(__file__).resolve().parents[2]


def framework(book):
    p=Page(book,'01-fixmatch','01  FixMatch • Teacher and student',710)
    T,L=p.text,p.link
    p.panel(12,12,341,635,'A','Paired inputs',0)
    p.panel(369,12,539,635,'B','3D U-Net and EMA teacher',1)
    p.panel(924,12,564,635,'C','Voxel supervision',2)
    T(182,112,'Labeled volume',26,BLUE,True,SERIF)
    p.scan(209,162,110,'ct',True)
    p.scan(50,162,110,'gt',True)
    T(264,300,'Image',23); T(105,300,'Label y',23)
    T(182,362,'Unlabeled volume',26,BLUE,True,SERIF)
    p.scan(50,439,116,'ct',True)
    L((166,497),(217,429),[(190,497),(190,429)])
    L((190,497),(217,568),[(190,568)])
    p.circ(190,497,4,INK)
    p.scan(219,388,82,'strong')
    p.scan(219,527,82,'ct')
    T(260,490,'Strong',20,BLUE,True)
    T(260,628,'Weak',20,GOLD,True)
    T(101,585,'Same crop',21,MUTED)
    p.box(403,98,472,242,WHITE,'#A9C5E8',15,1.8)
    p.box(403,413,472,209,WHITE,'#E8BD98',15,1.8)
    T(639,128,'Student   ·   trainable',26,BLUE,True,SERIF)
    T(639,443,'Teacher   ·   no gradient',26,GOLD,True,SERIF)
    p.unet(441,163,398,138,0,True)
    p.unet(441,467,398,135,1)
    L((319,212),(403,212),c=BLUE)
    L((301,429),(403,308),[(366,429),(366,308)],BLUE)
    L((301,568),(403,568),c=GOLD)
    L((463,340),(463,413),c=VIOLET,dash=True,lw=3)
    T(665,376,'EMA after the optimizer step',23,VIOLET,True)
    T(954,110,'Labeled prediction',22,TEAL,True,align='start')
    p.scan(963,140,96,'pseudo')
    T(1120,187,'+  y',30,INK,True,SERIF)
    ls=p.chip(1212,146,244,78,'',0)
    T(1334,168,'Labeled loss',22,BLUE,True)
    T(1334,201,'(CE + Dice loss) / 2',21)
    L((875,190),(963,190),c=BLUE)
    L((1157,187),(1212,187))
    L((875,301),(963,301),c=BLUE)
    strong=p.chip(963,266,208,70,'Strong logits',0)
    lu=p.chip(1212,265,244,96,'',2)
    T(1334,292,'Unlabeled loss',22,TEAL,True)
    T(1334,330,'Masked CE',23)
    L((strong,1,.5),(lu,0,.375),c=TEAL)
    p.scan(963,460,110,'pseudo')
    p.scan(1126,460,110,'confidence')
    p.scan(1346,460,110,'hard')
    T(1018,596,'Argmax',22); T(1181,596,'Confidence',22); T(1401,596,'Keep mask',22)
    L((875,516),(963,516),c=GOLD)
    L((1236,515),(1346,515),c=TEAL)
    T(1291,491,'≥ τ',25,TEAL,True,SERIF)
    L((1018,460),(1274,361),[(1018,406),(1274,406)],TEAL)
    T(1141,384,'Pseudo-label',21,TEAL,True)
    L((1401,460),(1401,361),c=TEAL)
    L((943,516),(1181,460),[(943,435),(1181,435)],GOLD)
    p.circ(943,516,4,GOLD)
    T(174,678,'Synthetic slices',20,MUTED)
    T(639,678,'Dashed skip links join equal resolutions.',20,MUTED)
    T(1206,678,'Total loss  =  Labeled loss  +  λ × Unlabeled loss',22,INK,True,SERIF)
    return p


def routes(book):
    p=Page(book,'02-gradpath','02  GradPath • Gradient routing',694)
    T,L=p.text,p.link
    p.panel(12,12,1476,278,'A','Shared student forward pass',4)
    p.scan(69,114,105,'strong',True)
    T(118,253,'Strong view',22)
    p.unet(243,94,382,131,0,True)
    L((174,168),(245,168))
    L((626,168),(701,168))
    for j in range(4):p.plane(704+j*13,122-j*8,61,108,2)
    T(753,258,'Feature f',23,TEAL,True)
    L((808,168),(883,168))
    for j in range(4):
        for k in range(4):
            p.box(892+j*25,119+k*25,21,21,['#835AA8','#B1A3DF','#664296','#957FCA'][(j*3+k*k+1)%4],'none',3)
    T(940,254,'Head W, b',23,VIOLET,True)
    L((993,168),(1076,168))
    p.scan(1076,110,114,'pseudo')
    T(1133,252,'Prediction',22)
    lu=p.chip(1285,133,162,70,'U loss',2,25)
    L((1190,168),(lu,0,.5))
    T(1366,93,'Teacher target',20,MUTED)
    L((1366,109),(1366,133),c=GOLD,lw=2)
    T(1448,49,'Labeled loss updates both parameter sets.',22,MUTED,False,align='end')
    for j,(title,sub,ft,hd,tone) in enumerate([
        ('R0   Both paths','Ordinary backward pass',1,1,2),
        ('R1   Feature only','Detach W and b on U',1,0,0),
        ('R2   Head only','Detach f on U',0,1,3)]):
        x=12+j*497
        p.panel(x,306,482,328,'BCD'[j],title,tone)
        T(x+241,399,sub,23,INK)
        # The local Jacobian and the parameter gradients are separate branches.
        a=p.chip(x+23,447,117,59,'Feature',0,22)
        b=p.chip(x+191,447,114,59,'Head op',3,21)
        d=p.chip(x+359,447,99,59,'U loss',2,21)
        L((d,0,.5),(b,1,.5),c=TEAL,lw=3.5)
        if ft:L((b,0,.5),(a,1,.5),c=TEAL,lw=3.5)
        else:
            L((b,0,.5),(x+164,476.5),c=RED,head=False,lw=3)
            L((x+164,461),(x+164,492),c=RED,head=False,lw=4)
        if hd:L((b,.5,1),(x+248,551),c=TEAL,lw=3.5)
        else:
            L((b,.5,1),(x+248,530),c=RED,head=False,lw=3)
            L((x+232,530),(x+264,530),c=RED,head=False,lw=4)
        if ft:L((a,.5,1),(x+81.5,551),c=TEAL,lw=3.5)
        for k,pos,enabled in [('θ',81.5,ft),('W, b',248,hd)]:
            T(x+pos,571,k,24,INK,True,SERIF)
            T(x+pos,605,'L + U' if enabled else 'L only',21,TEAL if enabled else RED,True)
    L((194,666),(255,666),c=TEAL,lw=3.4)
    T(272,666,'Unlabeled gradient',22,INK,align='start')
    L((591,666),(642,666),c=RED,head=False,lw=3)
    L((591,654),(591,678),c=RED,head=False,lw=4)
    T(657,666,'Stop gradient',22,INK,align='start')
    T(1134,666,'θ covers the encoder and decoder.',22,MUTED)
    return p


def experts(book):
    p=Page(book,'03-moe','03  MoE • Voxel-wise expert fusion',672)
    T,L=p.text,p.link
    p.panel(12,12,350,606,'A','Voxel features',0)
    p.panel(378,12,712,606,'B','Four experts and a parallel gate',3)
    p.panel(1106,12,382,606,'C','Class prediction',2)
    T(187,109,'Decoder output',25,BLUE,True,SERIF)
    p.scan(79,161,214,'gt',True)
    p.box(127,223,31,31,'none',WHITE,1,3)
    L((127,254),(61,440),c=BLUE,lw=1.9,dash=True,head=False)
    L((158,254),(315,440),c=BLUE,lw=1.9,dash=True,head=False)
    p.box(45,436,282,73,WHITE,'#ABC6E5',10)
    for j in range(16):
        p.box(57+j*16.3,451,13,43,['#548BD0','#194E9C','#9ABDE8','#376FB0','#75A6DE'][(j*j+3*j+j//2)%5],'none',2)
    T(186,546,'One voxel  ·  f ∈ ℝ¹⁶',26,BLUE,True,SERIF)
    T(186,584,'Full feature to each head',21,MUTED)
    colors=['#245FA9','#AD5524','#08796F','#694AA2']
    T(548,111,'Linear heads',24,INK,True,SERIF)
    T(774,111,'14 logits each',24,INK,True,SERIF)
    L((327,472),(421,472),c=BLUE,head=False)
    L((421,169),(421,530),c=BLUE,head=False)
    for j in range(4):
        y=169+j*78
        uid=p.chip(462,y-28,172,56,['W₁ f + b₁','W₂ f + b₂','W₃ f + b₃','W₄ f + b₄'][j],j,24)
        L((421,y),(uid,0,.5),c=BLUE)
        p.circ(421,y,4,BLUE)
        L((uid,1,.5),(679,y),c=colors[j])
        for k in range(14):
            p.box(684+k*13,y-16,9.8,32,colors[j],'none',1.5)
        T(885,y,['z₁','z₂','z₃','z₄'][j],24,colors[j],True,SERIF)
        L((907,y),(942,y),c=colors[j],lw=2.3,head=False)
    L((942,169),(942,403),c=INK,lw=2.3,head=False)
    L((942,286),(970,286),c=INK)
    p.circ(1008,286,38,WHITE,VIOLET,2.5)
    T(1008,286,'Σ',39,VIOLET,True,SERIF)
    T(1008,217,'Weighted',20,VIOLET,True)
    T(1008,240,'sum',20,VIOLET,True)
    p.circ(421,472,4,BLUE)
    L((421,530),(466,530),c=BLUE)
    p.box(466,477,363,106,WHITE,'#B8A7DE',15)
    T(648,507,'Voxel gate',24,VIOLET,True)
    T(648,549,'α = softmax((Uf + c) / T)',25,INK,False,SERIF)
    L((829,530),(869,530),c=VIOLET)
    for j,col in enumerate(colors):
        p.box(871+j*25,513,23,34,col,'none',2)
    T(920,489,'α₁ … α₄',23,VIOLET,True,SERIF)
    T(919,572,'Σ α = 1',22,INK,True,SERIF)
    L((971,530),(1008,324),[(1008,530)],VIOLET,3)
    T(1298,111,'H4  ·  adaptive fusion',25,TEAL,True,SERIF)
    T(1298,165,'z = 2 × Σₖ αₖ zₖ',32,INK,True,SERIF)
    T(1298,210,'K = 4, scale = √K',22,MUTED)
    L((1046,286),(1142,286),c=TEAL,lw=3)
    soft=p.chip(1142,257,309,58,'Softmax over classes',2,22)
    L((soft,.5,1),(1296.5,350),c=TEAL)
    p.scan(1213,350,167,'pseudo')
    T(1297,550,'FLARE10  ·  14 classes',22,TEAL,True)
    T(1297,584,'13 organs + background',21,MUTED)
    T(750,646,'H1 averages logits with fixed weights. H4 learns input-dependent weights. Both use the same scale of 2.',23,MUTED)
    return p


def cosine(book):
    p=Page(book,'04-scd','04  SCD • Direction, scale and acceptance',650)
    T,L=p.text,p.link
    p.panel(12,12,480,578,'A','Feature geometry',0)
    p.panel(508,12,448,578,'B','Logit definitions',3)
    p.panel(972,12,516,578,'C','Early acceptance',1)
    T(252,110,'Cosine head  ·  A2 and A3',24,BLUE,True,SERIF)
    cx,cy,r=210,331,135
    p.circ(cx,cy,r,WHITE,'#8CADD3',2)
    for a,b in [((43,cy),(454,cy)),((cx,478),(cx,153))]:
        L(a,b,c='#93A8BD',lw=1.8)
    def vec(r,theta):
        return (round(cx+r*cos(theta)),round(cy-r*sin(theta)))
    L((cx,cy),vec(211,.46),c=BLUE,lw=3.5)
    p.circ(*vec(r,.46),6,BLUE)
    T(414,222,'f',29,BLUE,True,SERIF,italic=True)
    T(348,295,'f̂',27,BLUE,True,SERIF)
    L((cx,cy),vec(r,1.19),c=VIOLET,lw=3.5)
    T(269,181,'ŵ',25,VIOLET,True,SERIF)
    L(vec(51,.46),vec(51,1.19),[vec(51,.46+j*.073) for j in range(1,10)],c=GOLD,lw=2.2,head=False)
    T(262,277,'θ',24,GOLD,True,SERIF)
    p.circ(cx,cy,4,INK)
    T(251,505,'z = s cos θ',30,BLUE,True,SERIF)
    T(251,552,'Scaling f alone leaves z unchanged.',21,MUTED)
    for j,(arm,title,equation) in enumerate([('A0','Linear','wᵀ f + b'),('A1','Unit weights','ŵᵀ f + b'),
                ('A2','Fixed scale','8 × cos θ'),('A3','Learned scale','s × cos θ')]):
        y=103+110*j
        p.box(532,y,400,92,WHITE,'#D6C9EA',13)
        p.circ(583,y+46,29,'#EBE4FB')
        T(583,y+46,arm,23,VIOLET,True)
        T(757,y+25,title,22,INK,True)
        T(757,y+64,equation,26,VIOLET,False,SERIF)
    T(732,558,'A3 starts at s = 8 and keeps s > 0.',21,MUTED)
    T(1230,107,'A3 scale probe  ·  FLARE10',25,GOLD,True,SERIF)
    for x,c,label in [(1034,'#7B8DA4','At initialization'),(1267,'#B95E26','First 25 steps')]:
        p.box(x,144,23,16,c,'none',3)
        T(x+33,152,label,20,INK,align='start')
    for t in range(0,101,25):
        y=467-t*2.52
        T(1056,y,f'{t}%',19,MUTED,align='end')
        L((1071,y),(1464,y),c='#D9C9B9',lw=1.4,head=False)
    for i,(s,a,b) in enumerate([(4,0,0),(8,0,66),(16,15,72),(30,42,78)]):
        x=1119+98*i
        for xx,v,c in [(x-18,a,'#7B8DA4'),(x+18,b,'#B95E26')]:
            h=max(2,v*2.52)
            p.box(xx-15,467-h,30,h,c,'none',2)
            T(xx,449-h,v,20,INK,True)
        T(x,494,s,22,INK,True)
    T(1268,533,'Initial scale s',22,GOLD,True)
    T(1230,568,'Seed 2026   ·   τ = 0.95',20,MUTED)
    T(750,621,'With s initialized at 8, 66% of voxels were accepted over the first 25 steps. The foreground share was 0%.',23,INK)
    return p


def loop(book):
    p=Page(book,'05-loopunet','05  LoopUNet • Supervised depth',690)
    T,L=p.text,p.link
    p.panel(12,12,1476,301,'A','Two complete encoder–decoder passes',0)
    T(1450,48,'R2   /   shared weights',23,BLUE,True,align='end')
    p.scan(53,135,104,'ct',True)
    T(105,273,'Image',22)
    stem=p.chip(201,152,100,63,'Stem',0)
    L((157,183.5),(stem,0,.5))
    L((stem,1,.5),(392,183.5))
    T(344,158,'h₀',26,BLUE,True,SERIF)
    T(251,240,'1 × 1 × 1',21,MUTED)
    p.unet(394,133,310,128,0)
    p.unet(825,133,310,128,0)
    L((704,183),(825,183),c=TEAL,lw=3)
    T(765,157,'h₁',27,TEAL,True,SERIF)
    T(548,279,'Pass 1',22,BLUE,True)
    T(980,279,'Pass 2',22,BLUE,True)
    L((549,130),(981,130),[(549,96),(981,96)],VIOLET,2.5,True,False)
    p.circ(549,129,4,VIOLET); p.circ(981,129,4,VIOLET)
    p.box(651,79,226,35,'#EDF4FE','none',0)
    T(764,96,'Same parameters',21,VIOLET,True)
    head=p.chip(1211,152,100,63,'Head',3)
    L((1135,183.5),(head,0,.5))
    T(1171,157,'h₂',26,TEAL,True,SERIF)
    L((head,1,.5),(1354,183.5))
    p.scan(1354,133,104,'mask')
    T(1406,273,'Final mask',22)
    T(765,230,'16 channels',19,TEAL,True)
    p.panel(12,329,577,300,'B','What crosses a pass?',3)
    for j,(key,label,name,tone) in enumerate([
        ('R0','Standard U-Net','One pass',4),('R2','Recurrent','Shared body',0),('R2U','Stacked','Separate bodies',2)]):
        y=427+55*j
        p.chip(39,y-21,94,43,key,tone,22)
        T(164,y,label,22,INK,True,align='start')
        T(552,y,name,22,MUTED,align='end')
    T(300,594,'Only decoder features move to the next pass.',22,VIOLET,True,SERIF)
    p.panel(605,329,883,300,'C','FLARE10 validation at epoch 75',2)
    T(1453,365,'mDice (%)',22,TEAL,True,align='end')
    for t in [74,75,76,77]:
        x=770+(t-73.5)*188
        L((x,407),(x,573),c='#BCD8D0',lw=1.6,head=False,dash=True)
        T(x,598,t,21,MUTED)
    for j,(arm,v,c) in enumerate([('R0',74.035,MUTED),('R2',76.319,BLUE),('R2U',75.794,TEAL)]):
        y=431+j*57
        T(651,y,arm,23,c,True,align='start')
        L((770,y),(1434,y),c='#C9DFD9',lw=1.5,head=False)
        xx=770+(v-73.5)*188
        p.circ(xx,y,10,c,WHITE,2)
        p.box(xx+13,y-17,102,34,'#EAF8F3','none',0)
        T(xx+20,y-1,'%.3f'%v,23,c,True,align='start')
    T(750,660,'Supervised training only   ·   10 labeled cases   ·   20 validation cases   ·   Seed 2026   ·   Three selected runs',22,MUTED)
    return p


def gates(book):
    p=Page(book,'06-selection','06  Voxel selection • Three alternatives',685)
    T,L=p.text,p.link
    p.panel(12,12,405,612,'A','Teacher signal',0)
    p.panel(433,12,524,612,'B','Hard or graded weights',2)
    p.panel(973,12,515,612,'C','Class calibration',1)
    T(214,110,'Same weak crop',24,BLUE,True,SERIF)
    p.scan(52,157,140,'ct',True);p.scan(236,157,140,'pseudo')
    L((192,225),(236,225),c=BLUE)
    T(122,323,'Input',22);T(306,323,'Argmax',22)
    p.scan(89,366,210,'confidence')
    for i,cc in enumerate(['#FFE178','#87D278','#04A6B4','#4558B5','#402672']):
        p.box(315,366+i*42,16,42,cc,'none',0)
    T(343,378,'1.0',19,MUTED,align='start');T(343,564,'0.5',19,MUTED,align='start')
    T(215,601,'Confidence q = max p',23,BLUE,True,SERIF)
    for j,(title,sub,im,c) in enumerate([('FixMatch','q ≥ 0.95','hard',BLUE),('Voxel Detox','0.75 to 0.95','soft',TEAL)]):
        x=465+j*247
        T(x+97,112,title,25,c,True,SERIF)
        p.scan(x,144,194,im)
        T(x+97,367,sub,21,MUTED)
    # Gate functions evaluated on the same synthetic confidence field.
    for i in range(3):
        y=550-57*i
        L((507,y),(914,y),c='#A9CFC4',lw=1.4,head=False)
        T(495,y,['0','0.5','1'][i],18,MUTED,align='end')
    for x,s in [(507,'0.70'),(574,'0.75'),(710,'0.85'),(846,'0.95'),(914,'1.0')]:
        T(x,573,s,18,MUTED)
    L((507,550),(914,436),[(846,550),(846,436)],c=BLUE,lw=4,head=False)
    L((507,550),(914,436),[(574,550),(846,436)],c=TEAL,lw=4,dash=True,head=False)
    T(713,408,'Weight',21,INK,True)
    T(713,600,'Teacher confidence',20,MUTED)
    T(1230,110,'ThreshGuide  ·  one class',25,GOLD,True,SERIF)
    T(1230,158,'Labeled teacher predictions',22,INK)
    for i,(q,b) in enumerate([(.98,1),(.94,1),(.89,0),(.82,1),(.71,0)]):
        x=1055+i*88
        p.box(x-37,190,74,59,'#D1EFE6' if b else '#FFE0DA',TEAL if b else RED,9,1.5)
        T(x,219,f'{q:.2f}',22,TEAL if b else RED,True)
        T(x,273,'TP' if b else 'FP',20,TEAL if b else RED,True)
    T(1230,319,'Example  ·  3 ground-truth voxels',21,MUTED)
    T(1230,365,'Dice(k) = 2 TP(k) / (k + 3)',26,INK,True,SERIF)
    for i,v in enumerate(['0.50','0.80','0.67','0.86','0.75']):
        x=1055+i*88
        if i==3:p.box(x-38,391,76,41,'#FADEBE',GOLD,9)
        T(x,411,v,23,GOLD if i==3 else INK,i==3)
    L((1319,435),(1319,476),c=GOLD)
    p.chip(1025,476,410,56,'Best candidate  ·  τ = 0.82',1,23)
    T(1230,563,'Smooth valid class thresholds.',21,INK)
    T(1230,596,'Use them on the next step.',22,GOLD,True)
    T(750,654,'Synthetic illustration   ·   B compares two gates. C shows a separate threshold search on labeled data.',22,MUTED)
    return p




def cigg(book):
    p=Page(book,'07-cigg','07  CIGG • Unlabeled gradient geometry',766)
    T,L=p.text,p.link
    p.panel(12,12,1476,352,'A','Where the unlabeled feature gradient comes from',0)
    # Forward pass of the student's strong-view branch, read left to right.
    p.scan(56,88,105,'strong',True)
    T(108,228,'Strong view',22)
    p.unet(236,72,382,124,0)
    L((161,140),(236,140))
    L((618,140),(650,140))
    for j in range(4):p.plane(654+j*13,96-j*8,61,108,2)
    T(703,228,'Feature f',23,TEAL,True)
    L((758,140),(836,140))
    for j in range(4):
        for k in range(4):
            p.box(845+j*25,91+k*25,21,21,['#835AA8','#B1A3DF','#664296','#957FCA'][(j*3+k*k+1)%4],'none',3)
    T(893,228,'Head W, b',23,VIOLET,True)
    L((946,140),(1020,140))
    p.scan(1020,85,110,'pseudo')
    T(1075,228,'Strong logits',22)
    ul=p.chip(1196,105,150,70,'U loss',2,25)
    L((1130,140),(ul,0,.5))
    T(1271,55,'Teacher target',20,MUTED)
    L((1271,63),(1271,105),c=GOLD,lw=2)
    # The same path backwards: e at the logits, through Wᵀ, into the decoder features.
    e=p.chip(990,296,60,46,'e',2,24)
    L((1271,175),(e,.5,0),[(1271,272),(1020,272)],TEAL,3)
    T(1062,319,'error at the strong-view logits',19,MUTED,align='start')
    w=p.chip(838,296,100,46,'Wᵀ',3,24)
    g=p.chip(600,296,200,46,'g_f = Wᵀ e',2,23)
    L((990,319),(938,319),c=TEAL,lw=3.5)
    L((838,319),(800,319),c=TEAL,lw=3.5)
    L((600,319),(470,206),[(470,319)],TEAL,3.5)
    T(440,262,'θ',24,INK,True,SERIF,align='end')
    T(440,292,'L + U',20,TEAL,True,align='end')
    # The four arms differ only in the arrow that reaches θ.
    p.panel(12,384,800,334,'B','Four treatments of that one gradient',3)
    for j,(arm,formula,note) in enumerate([
        ('B0','Wᵀ e','FixMatch, unchanged'),
        ('B1','Wᵀ e / ‖Wᵀ e‖','norm only, direction kept'),
        ('B2','Ŵᵀ A e,   A = (Ŵ Ŵᵀ + εI)^(−1/2)','preconditioned in class space'),
        ('B3','‖Wᵀ e‖ / ‖Ŵᵀ A e‖  ·  Ŵᵀ A e','B2 at the norm of B0, per voxel')]):
        y=452+64*j
        p.box(32,y,470,54,WHITE,'#CFC3E7',13)
        p.circ(62,y+27,23,'#EBE4FB')
        T(62,y+27,arm,20,VIOLET,True)
        T(100,y+27,formula,23,VIOLET,False,SERIF,'start',390)
        T(792,y+27,note,19,MUTED,False,SANS,'end',260)
    # Forward predictions and every other gradient are those of FixMatch.
    p.panel(824,384,664,334,'C','What stays the same, and what to read first',1)
    for j,(label,replaced) in enumerate([
        ('Strong-view prediction',False),('Supervised gradient  (θ, W, b)',False),
        ('Classifier gradient from L_U',False),('Unlabeled gradient into θ',True)]):
        y=446+43*j
        T(852,y+19,label,21,INK,False,SANS,'start',430)
        p.chip(1290,y,170,38,'replaced' if replaced else 'unchanged',2 if replaced else 4,19)
    T(1156,642,'Read B0 first   ·   first 25 steps on FLARE10',20,GOLD,True)
    for x,value,label in [(905,'0.99','cos(Wᵀ e, Ŵᵀ e)'),(1071,'0.80','cos(Wᵀ e, Ŵᵀ A e)'),
                          (1237,'0.24','‖Ŵᵀ A e‖ / ‖Wᵀ e‖'),(1403,'0.007 – 8.2','eigenvalues of ŴŴᵀ')]:
        T(x,674,value,26,GOLD,True,SERIF,align='middle',w=164)
        T(x,701,label,16,MUTED,align='middle',w=164)
    T(750,748,'Teal arrows carry the unlabeled gradient; θ covers the encoder and decoder. Between B0 and B3 only the arrow into θ changes.',22,MUTED)
    return p


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out',type=Path,default=ROOT/'build'/'paper')
    ap.add_argument('--force',action='store_true',help='Replace an existing diagram set in the chosen output directory')
    args=ap.parse_args()
    out=args.out
    if out.exists() and any(out.iterdir()) and not args.force:
        ap.error('Output directory contains files. Choose a new directory or use --force.')
    out.mkdir(parents=True,exist_ok=True)
    book=ET.Element('mxfile',host='app.diagrams.net',compressed='false',type='device')
    for draw in (framework,routes,experts,cosine,loop,gates,cigg):
        p=draw(book)
        p.save(out)
    ET.indent(book)
    ET.ElementTree(book).write(out/'paper-figures.drawio',encoding='utf-8',xml_declaration=True)
    print(f'Created {len(book)} figures in {out}')


if __name__=='__main__':
    main()
