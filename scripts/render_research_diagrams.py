"""Generate README SVGs and an editable diagrams.net page for each algorithm."""
from pathlib import Path
import xml.etree.ElementTree as ET

OUT = Path(__file__).resolve().parents[1] / "docs" / "figures"
COLORS = dict(i=("#E5E5E5", "#9099A2"), s=("#D6E8F7", "#1A73E8"),
              t=("#FDE8D0", "#E8710A"), a=("#D5F5E3", "#27AE60"),
              l=("#FFCCCC", "#CC0000"))
INK = "#152C47"
# Each row is an independent lane. Vertical links express dependencies
# between lanes, e.g. a teacher target feeding the student criterion.
PAGES = [
("fixmatch", "FixMatch", "统一训练协议", [
"i标注批次|图像 x 与标签 y;s学生前向|保留原始训练模式;s标注预测|多类别 logits;l监督损失|平均 CE 与 Dice",
"i弱增强图像|无标注批次;tEMA 教师|关闭梯度与 Dropout;t伪标签与置信度|类别取最大概率位置;a筛选有效体素|置信度 ≥ τ 且有效",
"i强增强图像|与弱增强空间对齐;s同一学生|独立第二次前向;s强增强预测|逐体素交叉熵输入;l无监督损失|除以全部有效体素数"
], [(7,11)], "总损失 Ls + λ Lu   →   AdamW 更新学生   →   调整下一步学习率   →   更新 EMA 教师"),
("u-gain", "U-Gain", "拆解无标签收益", [
"i固定起点|权重、种子、样本顺序;s标注批次|CE 与 Dice;s监督梯度|作为分解参考方向;a配对对照|保持监督分量不变",
"i无标签批次|同一弱强视图;t教师目标|类别、置信度、掩码;a语义干预|平移或结构化扰动;l加权无监督损失|记录实际改变率",
"i梯度实验|另起独立分支;a分解无监督梯度|同向、冲突、正交;a选择与缩放|比较方向和范数;s合成学生更新|监督梯度加干预分量"
], [(7,11)], "分开运行语义与梯度实验   ·   对齐样本预算   ·   比较真实更新范数、伪标签质量和最终 EMA Dice"),
("sgdyna", "SGDyna", "梯度分布与反事实更新", [
"i共同起点|学生、教师、AdamW;t多批真实伪标签|共享模型状态;s逐批计算梯度|保留均值与中心化残差;a构造候选|保持监督梯度固定",
"i训练分支|D0 至 D3 独立运行;a选择一种统计量|单批、均值或扰动均值;s更新学生|共用监督梯度与优化预算;l完整训练终点|对比 EMA Dice",
"i离线分支|固定验证批次;a复制优化器状态|候选之间互不继承;s虚拟 AdamW 步|测量真实参数位移;l单步效用|验证 CE 与预测变化"
], [], "训练比较长期效应   ·   离线比较同一状态下的局部效用   ·   单步收益不能直接外推到训练终点"),
("erosion", "Foreground Erosion", "前景漂移的时序诊断", [
"i同一病例|固定空间坐标与分支;t较早检查点|类别与置信度;a编码旧状态|前景或背景 × 高低置信;a迁移矩阵的行|旧状态",
"i同一预处理|按 epoch 递增;t较晚检查点|类别与置信度;a编码新状态|使用同一阈值 τ;a四乘四迁移矩阵|列为新状态",
"i条件分析|检查是否有真实标签;a全部病例|记录双向转移与体积比;a有真值时额外检查|核对纠错、遗忘与召回;l诊断结果|按器官和时间汇总"
], [(3,7),(7,11)], "重点对照高置信前景 → 背景和反向迁移   ·   无真值只能观测变化   ·   离线分析不更新模型"),
("threshguide", "ThreshGuide", "按器官校准伪标签阈值", [
"i标注图像与真值|每个器官单独统计;t教师预测|置信度降序排列;a前缀累计 TP|仅在同分组末尾评价;a最优候选阈值|最大化 2 TP / (k + GT)",
"i历史阈值向量|每类保留独立状态;a检查各类候选|无效时保留旧值;a仅对有效类更新|动量平滑并限制上下界;a保存下一步阈值|按预测类别索引",
"i无标注弱增强|不读取真值;t教师伪标签|类别与置信度;a本步体素选择|有效且达到历史阈值;l强视图交叉熵|与监督损失联合更新"
], [(3,7)], "校准集上的最优 Dice 用于选择阈值   ·   独立验证集评估泛化   ·   同时追踪覆盖率与精度"),
("detox", "Voxel Detox", "逐体素抑制有害更新", [
"i弱增强与有效区|排除填充体素;t教师概率|类别与置信度;a置信门控|硬阈值或线性过渡;a局部候选区域|边界、前景邻域与远背景",
"i可选参考视图|学生或平移教师;t概率分歧|计算 JS 散度;a分歧权重|固定或局部拟合 β;a组合体素权重|裁剪后调节远背景",
"i无标注强增强|对齐弱视图坐标;s学生预测|逐体素 logits;s交叉熵图|保留空间位置;l加权无监督损失|分母为全部有效体素数"
], [(3,7),(7,11)], "关闭所有干预可回到硬阈值基线   ·   依次比较门控、分歧、裁剪、远背景   ·   同步记录有效权重总量"),
("loopunet", "LoopUNet", "共享参数的完整网络循环", [
"i输入 CT|初始化状态 h₀;s第 1 轮编码|生成多尺度特征;s第 1 轮解码|使用本轮跳跃连接;a传递解码特征|作为下一轮输入",
"i共享网络参数|每轮复用同一组权重;s后续编码|重新提取多尺度特征;s后续解码|本轮跳跃连接独立;a检查循环深度|不足 T 轮则继续",
"i结构对照|相同数据与训练步数;a单次、共享、非共享|分别统计参数与计算量;s分割读出|最后一轮或逐轮评估;l评价结果|配对 Dice、耗时和显存"
], [(7,11)], "图示为直接特征循环   ·   概率反馈和瓶颈循环另作对照   ·   共享权重仍需执行每一轮计算")
]

def render(book, number, page):
    slug, name, desc, rows, vertical, summary = page
    model = ET.SubElement(ET.SubElement(book, "diagram", name=name, id=slug),
                          "mxGraphModel", pageWidth="1240", pageHeight="560", grid="1")
    cells = ET.SubElement(model, "root")
    ET.SubElement(cells, "mxCell", id="0")
    ET.SubElement(cells, "mxCell", id="1", parent="0")
    svg = ET.Element("svg", xmlns="http://www.w3.org/2000/svg", viewBox="0 0 1240 560",
                     width="1240", height="560", role="img")
    ET.SubElement(svg, "title").text = name + " · " + desc
    marker = ET.SubElement(ET.SubElement(svg, "defs"), "marker", id="arr",
                           markerWidth="7", markerHeight="7", refX="6", refY="3", orient="auto")
    ET.SubElement(marker, "path", d="M0 0 L6 3 L0 6 Z", fill="#536C84")

    def box(key, x, y, w, h, label, fill, border, size=18, ink=INK):
        ET.SubElement(svg, "rect", x=str(x), y=str(y), width=str(w), height=str(h),
                      rx="12", fill=fill, stroke=border, **{"stroke-width": "2"})
        parts = label.split("|")
        for i, line in enumerate(parts):
            pos = y + h/2 + (i - (len(parts)-1)/2)*29 + 6
            ET.SubElement(svg, "text", x=str(x+w/2), y=str(pos), fill=ink,
                          style=f"text-anchor:middle;font:{600 if i==0 else 400} {size-i*2}px Arial,Microsoft YaHei,sans-serif").text = line
        style = (f"rounded=1;html=1;whiteSpace=wrap;fillColor={fill};strokeColor={border};"
                 f"fontColor={ink};fontSize={size};strokeWidth=2;")
        cell = ET.SubElement(cells, "mxCell", id=key, parent="1", vertex="1", style=style,
                             value="<b>"+parts[0]+"</b>"+("<br>"+parts[1] if len(parts)>1 else ""))
        ET.SubElement(cell, "mxGeometry", x=str(x), y=str(y), width=str(w), height=str(h),
                      **{"as": "geometry"})

    box("canvas", 1, 1, 1238, 558, "", "#FFFFFF", "#DCE5EC")
    box("title", 25, 16, 660, 53, f"{number:02d}   {name}   /   {desc}", INK, INK, 22, "#FFFFFF")
    for k, (role, text) in enumerate(zip("istal", ("输入", "学生", "教师", "机制", "目标"))):
        box("legend"+role, 724+k*100, 22, 87, 41, text, *COLORS[role], 16)
    coords = []
    for r, row in enumerate(rows):
        for c, field in enumerate(row.split(";")):
            x, y = 26+c*305, 98+r*134
            box("n"+str(len(coords)), x, y, 272, 90, field[1:], *COLORS[field[0]], 19)
            coords.append((x, y))

    def edge(a, b, via=()):
        x, y = coords[a]
        u, v = coords[b]
        if via:
            pts = [(x+136, y+90), *via, (u+136, v)]
        elif y == v:
            pts = [(x+272, y+45), (u-4, v+45)]
        else:
            pts = [(x+136, y+90), (u+136, v-4)]
        ET.SubElement(svg, "polyline", points=" ".join(f"{i},{j}" for i,j in pts),
                      fill="none", stroke="#536C84", style="stroke-width:2;marker-end:url(#arr)")
        style = "edgeStyle=orthogonalEdgeStyle;rounded=1;strokeWidth=2;strokeColor=#536C84;endArrow=block;"
        if via:
            style += "exitX=0.5;exitY=1;entryX=0.5;entryY=0;"
        cell = ET.SubElement(cells, "mxCell", id=f"e{a}-{b}", parent="1", edge="1",
                             source=f"n{a}", target=f"n{b}", style=style)
        geo = ET.SubElement(cell, "mxGeometry", relative="1", **{"as": "geometry"})
        if via:
            path = ET.SubElement(geo, "Array", **{"as": "points"})
            for i,j in via:
                ET.SubElement(path, "mxPoint", x=str(i), y=str(j))

    for a in (0,1,2,4,5,6,8,9,10):
        edge(a, a+1)
    for a,b in vertical:
        edge(a,b)
    if slug == "loopunet":
        edge(3,5,[(1077,207),(467,207)])
    if slug == "threshguide":
        edge(4,10,[(162,343),(772,343)])
    box("summary", 26, 484, 1187, 53, summary, "#F0F5FA", "#DCE5EC", 18)
    ET.indent(svg)
    ET.ElementTree(svg).write(OUT / (slug+".svg"), encoding="utf-8")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True, parents=True)
    book = ET.Element("mxfile", host="app.diagrams.net")
    for index, page in enumerate(PAGES):
        render(book, index, page)
    ET.indent(book)
    ET.ElementTree(book).write(OUT / "research.drawio", encoding="utf-8")
