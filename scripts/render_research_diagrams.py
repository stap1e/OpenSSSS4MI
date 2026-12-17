#!/usr/bin/env python3
"""Render matching editable diagrams.net pages and self-contained README SVGs.
Run from any directory: python scripts/render_research_diagrams.py
No third-party dependencies. All coordinates and edges are explicit.

Two books come out of this one file: research.drawio (the atlas pages, PAGES) and
classification_heads.drawio (the classification-head studies, HEAD_PAGES). Both use the
same renderer, so every SVG shares one layout and palette.
"""
from pathlib import Path
from xml.etree import ElementTree as ET
from html import escape

OUT = Path(__file__).resolve().parents[1] / 'docs' / 'figures'
W, H = 1280, 580
INK, MUTED = '#172B45', '#526780'
PALETTE = {
    'data': ('#F1F5F9','#64748B'), 'student': ('#E8F2FF','#2563EB'),
    'teacher': ('#FFF3E5','#B85A10'), 'mechanism': ('#E7F7F3','#087F70'),
    'metric': ('#F3EDFF','#7453B8'), 'neutral': ('#FFFFFF','#A4B3C5'),
}
# Rows: (lane label, [(role, title, subtitle), ...]). Edges are explicit (row,col).
# Cross-lane connections are only shown for actual dependencies, not comparisons.
PAGES = [
('overview','Research atlas','One shared foundation · ten independent research directions',[
 ('FOUNDATION',[('data','3D CT + HDF5','AMOS / FLARE22 / Synapse'),('student','Shared 3D U-Net','Encoder · decoder · classifier'),('teacher','FixMatch / CPS / NoTS','Reference and fast protocols'),('metric','Common evaluation','Dice · HD95 · checkpoints')]),
 ('MECHANISM',[('mechanism','GradPath','Where should U gradients flow?'),('mechanism','U-Gain','What makes U supervision useful?'),('mechanism','SGDyna','Which update statistics matter?'),('mechanism','Foreground Erosion','When does foreground drift?')]),
 ('METHODS',[('mechanism','ThreshGuide','Organ-wise threshold calibration'),('mechanism','Voxel Detox','Voxel-wise gradient weighting'),('student','LoopUNet','Shared vs independent depth'),('metric','Evidence & reporting','Paired comparisons · diagnostics')]),
 ('CLASSIFIER',[('mechanism','SCD-Head','Confidence decoupled from norms'),('mechanism','MoE-Head','Input-dependent head fusion'),('mechanism','CIGG','Geometry of the U gradient'),('metric','Acceptance-rate check','Dose control for every head')])],
 [((0,0),(0,1)),((0,1),(0,2)),((0,2),(0,3))],
 'Research tracks are independent; the atlas is a navigation map, not a sequential algorithm.'),
('fixmatch','FixMatch','Shared EMA-teacher training protocol',[
 ('LABELED',[('data','Labeled CT + GT','Spatially aligned crop'),('student','Student U-Net','Labeled forward'),('student','Segmentation logits','Per-voxel classes'),('metric','Supervised loss','Mean of CE and Dice')]),
 ('WEAK VIEW',[('data','Unlabeled weak view','Same spatial crop'),('teacher','EMA teacher','No gradient'),('teacher','Pseudo-label + confidence','Argmax and max probability'),('mechanism','Confidence gate','Valid voxel and confidence ≥ τ')]),
 ('STRONG VIEW',[('data','Unlabeled strong view','Aligned with weak view'),('student','Same student','Strong-view forward'),('student','Segmentation logits','Per-voxel CE input'),('metric','Unsupervised loss','Divide by all valid voxels')])],
 [((r,c),(r,c+1)) for r in range(3) for c in range(3)]+[((1,3),(2,3))],
 'Combine Ls + λLu → AdamW updates student → EMA teacher update. Reference: separate forwards; fast: merged forward.'),
('gradpath','FixMatch GradPath','Controlled gradient routing through feature network and classifier',[
 ('R0 · FULL',[('data','Same L / U inputs','Matched batch and teacher'),('student','Encoder + decoder','gL + gU'),('student','Classifier head','gL + gU'),('metric','R0 control','Both parameter groups receive U')]),
 ('R1 · U-FEATURE',[('data','Same L / U inputs','Matched batch and teacher'),('student','Encoder + decoder','gL + gU'),('mechanism','Detached head weights','Head parameters: gL only'),('metric','R1 intervention','U updates features only')]),
 ('R2 · U-HEAD',[('data','Same L / U inputs','Matched batch and teacher'),('mechanism','Detached U features','Feature parameters: gL only'),('student','Classifier head','gL + gU'),('metric','R2 intervention','U updates classifier only')])],
 [((r,c),(r,c+1)) for r in range(3) for c in range(3)],
 'Rows are independent runs. Detach affects the U branch only; L still trains both groups. Use matched fast-protocol R0.'),
('u-gain','U-Gain','Disentangling target semantics and gradient direction',[
 ('CONTROL',[('data','Matched starting state','Weights · RNG · batches'),('student','Labeled supervision','CE + Dice'),('student','Supervised gradient','Reference direction'),('metric','Paired control','Keep labeled component fixed')]),
 ('TARGET',[('data','Same U views','Weak + strong'),('teacher','Teacher targets','Labels · confidence · mask'),('mechanism','Target intervention','Controlled corruption / weighting'),('metric','U loss','Record actual target changes')]),
 ('GRADIENT',[('data','Matched U gradient','Separate intervention arm'),('mechanism','Decompose direction','Aligned · conflicting · orthogonal'),('mechanism','Select / rescale','Track norm and coverage'),('metric','Student update','Measure actual optimizer step')])],
 [((r,c),(r,c+1)) for r in range(3) for c in range(3)],
 'Separate target and gradient interventions. Report target quality, update norms and final EMA Dice.'),
('sgdyna','SGDyna','Gradient statistics and counterfactual AdamW updates',[
 ('CONSTRUCT',[('data','Same model state','Student · teacher · AdamW'),('teacher','Group of U batches','Matched pseudo-label pipeline'),('student','Per-batch gradients','Mean + centered residuals'),('mechanism','Candidate gradients','D0 / D1 / D2 / D3')]),
 ('TRAIN',[('data','Independent runs','Matched supervised stream'),('mechanism','Select one candidate','Single / mean / noisy mean'),('student','Optimizer update','Measure actual compute'),('metric','Training endpoint','Final EMA Dice')]),
 ('OFFLINE',[('data','Same checkpoint','Fixed validation batch'),('mechanism','Copy AdamW state','Independent candidate states'),('student','Virtual update','Actual parameter displacement'),('metric','Local utility','Validation loss / prediction shift')])],
 [((r,c),(r,c+1)) for r in range(3) for c in range(3)],
 'D0 single · D1 mean · D2 isotropic noise · D3 structured low-rank noise. Local utility is not long-run performance.'),
('erosion','Foreground Erosion','Longitudinal diagnosis of foreground and background drift',[
 ('EARLIER',[('data','Fixed case / coordinates','Same preprocessing'),('teacher','Earlier checkpoint','Prediction + confidence'),('mechanism','Encode four states','FG/BG × high/low confidence'),('mechanism','Old state','Transition matrix row')]),
 ('LATER',[('data','Same case / coordinates','Later epoch'),('teacher','Later checkpoint','Prediction + confidence'),('mechanism','Encode four states','Same confidence threshold'),('mechanism','New state','Transition matrix column')]),
 ('ANALYZE',[('data','Aligned old + new states','Optional ground truth'),('mechanism','4 × 4 transitions','FG→BG and BG→FG'),('mechanism','GT-aware diagnosis','Correction vs forgetting'),('metric','Organ-wise report','Drift · volume · recall if GT')])],
 [((r,c),(r,c+1)) for r in range(2) for c in range(3)]+[((2,0),(2,1)),((2,1),(2,2)),((2,2),(2,3)),((0,3),(1,3))],
 'Without ground truth, report prediction drift rather than true forgetting. No model update during diagnosis.'),
('threshguide','ThreshGuide','Organ-specific pseudo-label threshold calibration',[
 ('CALIBRATE',[('data','Labeled CT + GT','Per predicted class'),('teacher','Teacher confidence','Sort descending'),('mechanism','Prefix true positives','Evaluate at tied-score group ends'),('mechanism','Best candidate','Maximize 2TP / (k + GT)')]),
 ('STATE',[('data','Previous threshold vector','Used for this training step'),('mechanism','Check valid candidates','Keep old value if invalid'),('mechanism','Smooth and clip','Class-wise threshold update'),('metric','Next-step thresholds','Persist updated vector')]),
 ('TRAIN',[('data','Unlabeled weak view','No ground truth'),('teacher','Teacher pseudo-label','Class + confidence'),('mechanism','Gate with OLD τ','Valid and above class threshold'),('metric','Strong-view CE','Combine with supervised loss')])],
 [((r,c),(r,c+1)) for r in range(3) for c in range(3)]+[((0,3),(1,3))],
 'Use previous thresholds for the current step; use calibrated thresholds next step. Track precision and coverage.'),
('detox','Voxel Detox','Controlled voxel-level weighting of unsupervised loss',[
 ('GATE',[('data','Weak view + valid mask','Exclude padding'),('teacher','Teacher probabilities','Class and confidence'),('mechanism','Confidence gate','Hard or soft transition'),('mechanism','Spatial candidates','Boundary / near FG / far BG')]),
 ('WEIGHT',[('data','Optional reference view','Student / shifted teacher'),('mechanism','Probability disagreement','JS divergence'),('mechanism','Disagreement weight','Fixed or fitted β'),('mechanism','Combined voxel weight','Clip / adjust far background')]),
 ('LOSS',[('data','Strong view','Spatially aligned'),('student','Student logits','Per-voxel class scores'),('student','Cross-entropy map','Keep voxel coordinates'),('metric','Weighted U loss','All-valid voxel denominator')])],
 [((r,c),(r,c+1)) for r in range(3) for c in range(3)]+[((0,3),(1,3)),((1,3),(2,3))],
 'Disable all interventions to recover the hard gate. Track effective weight mass as well as Dice.'),
('loopunet','LoopUNet','Separate recurrence depth from parameter capacity',[
 ('PASS 1',[('data','Input CT','Initial state'),('student','Encoder','Multiscale features'),('student','Decoder','Within-pass skip connections'),('mechanism','Feature feedback','Input to next pass')]),
 ('PASS 2…T',[('data','Previous decoded features','Shared recurrent state'),('student','Shared encoder','Reuse parameters'),('student','Shared decoder','Within-pass skip connections'),('mechanism','Depth control','Repeat until T passes')]),
 ('COMPARE',[('data','Matched training budget','Independent model runs'),('mechanism','Single / shared / stacked','Separate depth and capacity'),('student','Segmentation readout','Last or per-pass predictions'),('metric','Paired evaluation','Dice · latency · VRAM')])],
 [((r,c),(r,c+1)) for r in range(3) for c in range(3)],
 'Feature feedback connects passes; shared parameters do not remove recurrent compute. Keep supervised and SSL results separate.'),
('workflow','Reproduction workflow','From local configuration to auditable experiment evidence',[
 ('PREPARE',[('data','Select dataset preset','Copy example to local YAML'),('data','Prepare HDF5 + splits','Check spacing and case IDs'),('mechanism','Install matched torch','Verify imports and CUDA'),('metric','Inspect / smoke-test','Help, tests, short config')]),
 ('EXECUTE',[('data','Choose baseline / arm','Explicit protocol and seed'),('mechanism','Plan launcher','Review GPU / NUMA / paths'),('student','Train independently','Unique experiment name'),('teacher','Save checkpoint + EMA','Log / summary / code snapshot')]),
 ('EVIDENCE',[('data','Fixed validation cases','Sliding-window inference'),('metric','Dice and HD95','Record endpoint and best'),('mechanism','Paired analysis','Match budget and splits'),('metric','Archive provenance','Commit · config · seed · logs')])],
 [((r,c),(r,c+1)) for r in range(3) for c in range(3)],
 'Examples are smoke configurations, not published recipes. Preserve private configs and use unique run names.'),
]
# Classification-head studies (README section of the same name): the classifier of the
# shared U-Net is the only thing that changes. Docs: SCD_HEAD_STAGE1_EXPERIMENTS.md,
# MOE_HEAD_EXPERIMENT_DESIGN.md and CIGG_EXPERIMENTS.md.
HEAD_PAGES = [
 ('scd-head','SCD-Head','Confidence decoupled from feature and class-weight norms',[
  ('SHARED PIPELINE',[('student','Decoder features f','16 channels per voxel'),('mechanism','Classification head','A0–A3: four functional forms'),('teacher','EMA teacher, same head','Weak-view confidence ≥ τ'),('metric','FixMatch losses','Labeled CE + Dice · masked U CE')]),
  ('WHAT ENTERS THE LOGIT',[('student','A0 · linear','w^Tf + b: both norms enter'),('mechanism','A1 · weight-normalised','Class-weight norm removed'),('mechanism','A2 · cosine, fixed s','Feature norm and bias removed'),('metric','A3 · cosine, learned s','Scale adapts, stays positive')]),
  ('DOSE CHECK',[('data','Fixed τ = 0.95','Stage 1: paired arms'),('metric','Acceptance rate','select_rate per epoch'),('mechanism','Threshold sweep','Match the reference rate'),('metric','Dice at equal dose','Separate count from direction')])],
  [((r,c),(r,c+1)) for r in range(3) for c in range(3)],
  'z = s · cos(w_c, f) is bounded by s: norms can no longer inflate confidence. Read scale s and acceptance rate before Dice.'),
 ('moe-head','MoE-Head','Four linear heads and input-dependent fusion on the FixMatch classifier',[
  ('HEAD FORWARD',[('student','Decoder features f','16 channels per voxel'),('mechanism','K = 4 linear heads','z_k = W_k f + b_k'),('mechanism','Fusion','Mean · concat · split · gated'),('student','Fused logits z','Softmax → class probabilities')]),
  ('FUSION ARMS',[('student','H0 · single','One conv: FixMatch head'),('mechanism','H1 · avg','(1/√K) Σ z_k'),('mechanism','H2 · concat','Linear combiner on [z_1 … z_K]'),('mechanism','H3 · split','4 channel groups, summed')]),
  ('GATING AND CHECKS',[('mechanism','H4 · adaptive','α = softmax((Uf + c)/τ), per voxel'),('metric','H5 · aux losses','Weight diversity · load balance'),('metric','Routing probe','Shuffle voxels: does α move?'),('metric','Read before Dice','α entropy · expert agreement')])],
  [((r,c),(r,c+1)) for r in range(3) for c in range(3)],
  'H4 and H1 share experts and start as the same function (α ≡ 1/K): H4 − H1 isolates input-dependent gating. Head roles are emergent, not assigned.'),
 ('cigg','CIGG','Gradient geometry that the classifier induces on the unlabeled loss',[
  ('WHERE g_U COMES FROM',[('teacher','Pseudo-labels + gate','Confidence ≥ τ on weak view'),('student','Strong-view student','Error e at the logits'),('mechanism','Head maps e to features','g_f = W^T e'),('student','Encoder + decoder','Receive g_L + g_U')]),
  ('TREATMENT OF g_U',[('student','B0 · original','W^T e'),('metric','B1 · norm','W^T e / ‖W^T e‖, unit norm'),('mechanism','B2 · precond','Ŵ^T A e, A = (ŴŴ^T + εI)^(−1/2)'),('mechanism','B3 · precond_match','B2 at the B0 norm, per voxel')]),
  ('UNCHANGED, AND WHAT TO READ',[('student','Forward predictions','Logits are bit-identical'),('student','Head and g_L gradients','Only g_U into features changes'),('metric','Read B0 first','cos(W^Te, Ŵ^TAe) · ‖g_U‖ / ‖g_L‖'),('metric','Then compare B1–B3','Direction vs effective step size')])],
  [((r,c),(r,c+1)) for r in range(2) for c in range(3)],
  'A is a candidate preconditioner, not a natural gradient. If it barely turns g_U along the baseline, there is no geometry to fix.')]
# (file stem, kicker above the title, pages)
BOOKS = [('research','RESEARCH ATLAS',PAGES), ('classification_heads','CLASSIFICATION HEADS',HEAD_PAGES)]


def render(book, index, page, kicker='RESEARCH ATLAS'):
    slug,title,subtitle,rows,edges,note=page
    diagram=ET.SubElement(book,'diagram',id=slug,name=f'{index:02d} · {title}')
    model=ET.SubElement(diagram,'mxGraphModel',dx='1280',dy='580',grid='1',gridSize='10',guides='1',tooltips='1',connect='1',arrows='1',fold='1',page='1',pageScale='1',pageWidth=str(W),pageHeight=str(H),background='#FFFFFF')
    root=ET.SubElement(model,'root'); ET.SubElement(root,'mxCell',id='0'); ET.SubElement(root,'mxCell',id='1',parent='0')
    svg=ET.Element('svg',xmlns='http://www.w3.org/2000/svg',viewBox=f'0 0 {W} {H}',width=str(W),height=str(H),role='img',**{'aria-label':title+' — '+subtitle})
    ET.SubElement(svg,'title').text=title+' — '+subtitle
    defs=ET.SubElement(svg,'defs'); marker=ET.SubElement(defs,'marker',id='arrow',markerWidth='8',markerHeight='8',refX='7',refY='4',orient='auto'); ET.SubElement(marker,'path',d='M0 0 L8 4 L0 8 Z',fill='#75869B')
    def rect(x,y,w,h,fill,stroke='none',rx=12):
        ET.SubElement(svg,'rect',x=str(x),y=str(y),width=str(w),height=str(h),rx=str(rx),fill=fill,stroke=stroke,**{'stroke-width':'1.4'})
    def txt(x,y,value,size=16,color=INK,weight=400,anchor='start'):
        ET.SubElement(svg,'text',x=str(x),y=str(y),fill=color,**{'font-family':'Arial, Helvetica, sans-serif','font-size':str(size),'font-weight':str(weight),'text-anchor':anchor}).text=value
    def cell(key,x,y,w,h,value,style):
        el=ET.SubElement(root,'mxCell',id=key,value=value,style=style,vertex='1',parent='1'); ET.SubElement(el,'mxGeometry',x=str(x),y=str(y),width=str(w),height=str(h),**{'as':'geometry'})
    def plain(key,x,y,w,h,value,color,size=16,bold=False):
        cell(key,x,y,w,h,escape(value),f'text;html=1;strokeColor=none;fillColor=none;align=left;verticalAlign=middle;fontFamily=Arial;fontSize={size};fontColor={color};fontStyle={1 if bold else 0};whiteSpace=wrap;')
    rect(1,1,W-2,H-2,'#FFFFFF','#D6E1EB',18)
    rect(16,16,W-32,95,'#142B47',rx=14)
    txt(40,42,f'OPENSSSS4MI  /  {kicker}  /  {index:02d}',12,'#9FC9F6',700)
    txt(40,76,title,31,'#FFFFFF',700); txt(40,98,subtitle,15,'#D0E0F0')
    cell('header',16,16,W-32,95,'','rounded=1;arcSize=15;fillColor=#142B47;strokeColor=none;')
    plain('kicker',40,26,950,24,f'OPENSSSS4MI  /  {kicker}  /  {index:02d}','#9FC9F6',12,True)
    plain('title',40,49,950,34,title,'#FFFFFF',31,True); plain('subtitle',40,83,1150,20,subtitle,'#D0E0F0',15)
    # Three lanes fill the page; a page with four lanes (the overview) uses a denser pitch.
    # pitch, lane height, lane-label baseline, card offset and height, accent-bar inset, title and subtitle baselines
    pitch,lane_h,label_dy,card_dy,card_h,bar,title_dy,sub_dy = (
        (123,113,25,36,66,10,26,47) if len(rows)<=3 else (93,85,20,29,50,8,21,40))
    coords={}; nodes=[]
    for r,(lane,items) in enumerate(rows):
        y=126+r*pitch
        rect(16,y,W-32,lane_h,'#F8FAFC','#E2E8F0',12)
        cell(f'lane{r}',16,y,W-32,lane_h,'','rounded=1;fillColor=#F8FAFC;strokeColor=#E2E8F0;arcSize=12;')
        txt(34,y+label_dy,lane,13,MUTED,700); plain(f'label{r}',34,y+label_dy-18,900,24,lane,MUTED,13,True)
        for c,(role,a,b) in enumerate(items):
            x=34+c*309; yy=y+card_dy; w=282; h=card_h
            coords[(r,c)]=(x,yy,w,h); nodes.append((r,c,role,a,b))
    # Lines are rendered behind cards. Orthogonal paths use row gaps for cross-lane dependencies.
    for i,(a,b) in enumerate(edges):
        x,y,w,h=coords[a]; X,Y,Wn,Hn=coords[b]
        if a[0]==b[0]:
            d=f'M{x+w+2} {y+h/2} H{X-4}'; port='exitX=1;exitY=0.5;entryX=0;entryY=0.5;'
        elif a[1]==b[1]:
            d=f'M{x+w/2} {y+h+2} V{Y-4}'; port='exitX=0.5;exitY=1;entryX=0.5;entryY=0;'
        else: raise ValueError('Use aligned edges')
        ET.SubElement(svg,'path',d=d,fill='none',stroke='#75869B',**{'stroke-width':'2','marker-end':'url(#arrow)'})
        el=ET.SubElement(root,'mxCell',id=f'e{i}',edge='1',parent='1',source=f'n{a[0]}{a[1]}',target=f'n{b[0]}{b[1]}',style='edgeStyle=orthogonalEdgeStyle;rounded=1;strokeColor=#75869B;strokeWidth=2;endArrow=block;endFill=1;'+port); ET.SubElement(el,'mxGeometry',relative='1',**{'as':'geometry'})
    for r,c,role,a,b in nodes:
        x,y,w,h=coords[(r,c)]; fill,accent=PALETTE[role]
        rect(x,y,w,h,fill,accent,10); rect(x+9,y+bar,4,h-2*bar,accent,rx=2)
        txt(x+23,y+title_dy,a,16,INK,700); txt(x+23,y+sub_dy,b,13,MUTED)
        value=f'<b>{escape(a)}</b><br><font color="{MUTED}" style="font-size:13px">{escape(b)}</font>'
        cell(f'n{r}{c}',x,y,w,h,value,f'rounded=1;arcSize=14;html=1;whiteSpace=wrap;fillColor={fill};strokeColor={accent};strokeWidth=1.4;fontColor={INK};fontFamily=Arial;fontSize=16;align=left;verticalAlign=middle;spacingLeft=15;')
    rect(16,500,W-32,64,'#EAF1F7',rx=12); txt(36,522,'READING NOTE',12,'#3A6485',700); txt(36,546,note,14,INK)
    cell('footer',16,500,W-32,64,'','rounded=1;fillColor=#EAF1F7;strokeColor=none;'); plain('footer-label',36,508,1100,20,'READING NOTE','#3A6485',12,True); plain('footer-text',36,529,1200,26,note,INK,14)
    ET.indent(svg); ET.ElementTree(svg).write(OUT/f'{slug}.svg',encoding='utf-8',xml_declaration=True)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    for stem,kicker,pages in BOOKS:
        book=ET.Element('mxfile',host='app.diagrams.net',type='device',compressed='false',pages=str(len(pages)))
        for i,page in enumerate(pages): render(book,i,page,kicker)
        ET.indent(book); ET.ElementTree(book).write(OUT/f'{stem}.drawio',encoding='utf-8',xml_declaration=True)
        print(f'Rendered {len(pages)} pages and SVGs of {stem}.drawio into {OUT}')

if __name__=='__main__': main()
