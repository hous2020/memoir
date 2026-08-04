# -*- coding: utf-8 -*-
"""
Reconstruction éditable de presentation.tex (Beamer/Metropolis, thème vert)
en PowerPoint via python-pptx.
"""
import os
from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE, MSO_CONNECTOR
from pptx.oxml.ns import qn

HERE = os.path.dirname(os.path.abspath(__file__))
A = os.path.join(HERE, "pptx_assets")

# ---------- Palette (identique au .tex) ----------
ACCENT     = RGBColor(46, 139, 87)
ACCENT_SOFT= RGBColor(226, 242, 233)
ACCENT_MID = RGBColor(198, 228, 208)
GRIS_TEXTE = RGBColor(55, 55, 55)
GRIS_CLAIR = RGBColor(150, 150, 150)
TBL_HEAD   = RGBColor(235, 235, 235)
TBL_ZEBRA  = RGBColor(247, 247, 247)
WHITE      = RGBColor(255, 255, 255)
BLACK      = RGBColor(0, 0, 0)

FONT = "Calibri"

prs = Presentation()
prs.slide_width  = Inches(13.333)
prs.slide_height = Inches(7.5)
SW, SH = prs.slide_width, prs.slide_height
BLANK = prs.slide_layouts[6]

# ---------------------------------------------------------------- helpers
def slide():
    return prs.slides.add_slide(BLANK)

def _set_fill(shape, color):
    if color is None:
        shape.fill.background()
    else:
        shape.fill.solid()
        shape.fill.fore_color.rgb = color

def _set_line(shape, color, width=None):
    if color is None:
        shape.line.fill.background()
    else:
        shape.line.color.rgb = color
        if width:
            shape.line.width = Pt(width)

def _no_shadow(shape):
    # désactive l'ombre par défaut de python-pptx
    sp = shape._element.spPr
    existing = sp.find(qn('a:effectLst'))
    if existing is None:
        sp.append(sp.makeelement(qn('a:effectLst'), {}))

def notes(sld, text):
    """Ajoute des notes du présentateur (visibles en mode Présentateur)."""
    tf = sld.notes_slide.notes_text_frame
    tf.text = text.strip()
    for p in tf.paragraphs:
        for r in p.runs:
            r.font.size = Pt(12); r.font.name = FONT
    return sld

def rect(sld, x, y, w, h, fill=WHITE, line=ACCENT, line_w=0.75, rounded=True):
    shp = sld.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE,
        x, y, w, h)
    _set_fill(shp, fill)
    _set_line(shp, line, line_w)
    _no_shadow(shp)
    if rounded:
        try:
            shp.adjustments[0] = 0.06
        except Exception:
            pass
    return shp

def _add_runs(p, text, base_size, base_color, base_bold=False, font=FONT):
    """Découpe **gras** et ajoute les runs."""
    parts = text.split("**")
    for i, seg in enumerate(parts):
        if seg == "":
            continue
        r = p.add_run()
        r.text = seg
        r.font.size = Pt(base_size)
        r.font.name = font
        r.font.color.rgb = base_color
        r.font.bold = base_bold or (i % 2 == 1)

def textbox(sld, x, y, w, h, lines, size=16, color=GRIS_TEXTE, bold=False,
            align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP, font=FONT,
            space_after=8, line_spacing=1.0):
    tb = sld.shapes.add_textbox(x, y, w, h)
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    if isinstance(lines, str):
        lines = [lines]
    for i, ln in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        p.space_after = Pt(space_after)
        p.space_before = Pt(0)
        if line_spacing:
            p.line_spacing = line_spacing
        _add_runs(p, ln, size, color, bold, font)
    return tb

def bullets(sld, x, y, w, h, items, size=16, color=GRIS_TEXTE,
            dash_color=ACCENT, space_after=10, line_spacing=1.05):
    """Liste à tirets, façon Metropolis."""
    tb = sld.shapes.add_textbox(x, y, w, h)
    tf = tb.text_frame
    tf.word_wrap = True
    for i, it in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(space_after)
        p.line_spacing = line_spacing
        d = p.add_run(); d.text = "–  "
        d.font.size = Pt(size); d.font.name = FONT; d.font.bold = True
        d.font.color.rgb = dash_color
        _add_runs(p, it, size, color)
    return tb

def title_bar(sld, title):
    """Bandeau de titre accent + filet clair en dessous."""
    bar = sld.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, SW, Inches(0.9))
    _set_fill(bar, ACCENT); _set_line(bar, None); _no_shadow(bar)
    tf = bar.text_frame
    tf.margin_left = Inches(0.5); tf.margin_top = Inches(0.05)
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]; p.alignment = PP_ALIGN.LEFT
    r = p.add_run(); r.text = title
    r.font.size = Pt(24); r.font.bold = True; r.font.name = FONT
    r.font.color.rgb = WHITE
    line = sld.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, Inches(0.9), SW, Pt(3))
    _set_fill(line, ACCENT_MID); _set_line(line, None); _no_shadow(line)

def footer_num(sld, n, total=15):
    tb = sld.shapes.add_textbox(SW - Inches(1.3), SH - Inches(0.5),
                                Inches(1.1), Inches(0.35))
    p = tb.text_frame.paragraphs[0]; p.alignment = PP_ALIGN.RIGHT
    r = p.add_run(); r.text = f"{n}/{total}"
    r.font.size = Pt(11); r.font.name = FONT; r.font.color.rgb = GRIS_CLAIR

def cadretitre(sld, x, y, w, h, title, body_items=None, body_text=None,
               item_size=17):
    """Encadré blanc à bord accent, filet gauche épais, bandeau-titre accent."""
    box = rect(sld, x, y, w, h, fill=WHITE, line=ACCENT, line_w=0.9)
    # filet gauche épais
    lb = sld.shapes.add_shape(MSO_SHAPE.RECTANGLE, x, y, Pt(3.2), h)
    _set_fill(lb, ACCENT); _set_line(lb, None); _no_shadow(lb)
    # bandeau titre chevauchant le bord haut
    tw = Inches(0.25) + Pt(len(title) * item_size * 0.62)
    th = Inches(0.42)
    tbar = sld.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE,
                                x + Inches(0.22), y - th/2, tw, th)
    _set_fill(tbar, ACCENT); _set_line(tbar, None); _no_shadow(tbar)
    try: tbar.adjustments[0] = 0.18
    except Exception: pass
    tp = tbar.text_frame.paragraphs[0]; tp.alignment = PP_ALIGN.CENTER
    tbar.text_frame.vertical_anchor = MSO_ANCHOR.MIDDLE
    tbar.text_frame.margin_top = 0; tbar.text_frame.margin_bottom = 0
    tr = tp.add_run(); tr.text = title
    tr.font.size = Pt(15); tr.font.bold = True; tr.font.name = FONT
    tr.font.color.rgb = WHITE
    # corps
    inner_y = y + Inches(0.45)
    if body_items:
        bullets(sld, x + Inches(0.35), inner_y, w - Inches(0.7),
                h - Inches(0.6), body_items, size=item_size)
    elif body_text:
        textbox(sld, x + Inches(0.35), inner_y, w - Inches(0.7),
                h - Inches(0.6), body_text, size=item_size,
                anchor=MSO_ANCHOR.MIDDLE)
    return box

def add_image_fit(sld, path, cx, cy, max_w, max_h):
    from PIL import Image
    iw, ih = Image.open(path).size
    r = min(max_w / iw, max_h / ih)
    w = int(iw * r); h = int(ih * r)
    sld.shapes.add_picture(path, int(cx - w/2), int(cy - h/2),
                           width=w, height=h)

def img(name):
    return os.path.join(A, name)

# ================================================================ SLIDE 1
s = slide()
sld_bg = s.background
add_image_fit(s, img("titlepage-1.png"), SW//2, SH//2, SW, SH)
notes(s, """
Bonjour à toutes et à tous. Membres du jury, je vous remercie de votre présence.
Je m'appelle HOUESSOU Gbenankpon Eros et je présente aujourd'hui mon mémoire de Master
intitulé « Conception et développement d'une application web de synthèse automatique
d'articles de presse en français », réalisé sous la direction de M. N'TAKPE Tchimou et
l'encadrement de M. MAMBE Moïse, à l'Université Nangui Abrogoua.
Je vais vous présenter le contexte, la démarche, puis les résultats obtenus.
""")

# ================================================================ SLIDE 2 — Plan
s = slide(); title_bar(s, "Plan de la présentation")
box = rect(s, Inches(1.4), Inches(1.7), Inches(10.5), Inches(4.2),
           fill=WHITE, line=ACCENT, line_w=0.9)
lb = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(1.4), Inches(1.7),
                        Pt(3.2), Inches(4.2))
_set_fill(lb, ACCENT); _set_line(lb, None); _no_shadow(lb)
plan = ["Introduction",
        "Fondements du traitement du langage",
        "État de l'art et choix de BARThez",
        "Conception et développement",
        "Résultats et évaluation",
        "Conclusion et perspectives"]
tb = s.shapes.add_textbox(Inches(1.9), Inches(1.95), Inches(9.6), Inches(3.7))
tf = tb.text_frame; tf.word_wrap = True; tf.vertical_anchor = MSO_ANCHOR.MIDDLE
for i, it in enumerate(plan):
    p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
    p.space_after = Pt(12)
    n = p.add_run(); n.text = f"{i+1}.  "
    n.font.size = Pt(20); n.font.bold = True; n.font.name = FONT
    n.font.color.rgb = ACCENT
    r = p.add_run(); r.text = it
    r.font.size = Pt(20); r.font.name = FONT; r.font.color.rgb = GRIS_TEXTE
footer_num(s, 1)
notes(s, """
Voici le plan de mon exposé. Je commencerai par l'introduction, qui pose le contexte et
la problématique. J'aborderai ensuite les fondements du traitement automatique du langage,
puis l'état de l'art du résumé automatique, qui justifie le choix du modèle BARThez.
Je présenterai la conception et le développement de l'application, avant d'exposer les
résultats de l'évaluation. Je terminerai par une conclusion et quelques perspectives.
""")

# ================================================================ SLIDE 3 — Contexte
s = slide(); title_bar(s, "Contexte et problématique")
# statcard
card = rect(s, Inches(0.7), Inches(1.35), Inches(3.4), Inches(2.5),
            fill=WHITE, line=ACCENT, line_w=0.9)
tf = card.text_frame; tf.word_wrap = True; tf.vertical_anchor = MSO_ANCHOR.MIDDLE
p = tf.paragraphs[0]; p.alignment = PP_ALIGN.CENTER
r = p.add_run(); r.text = "175"
r.font.size = Pt(46); r.font.bold = True; r.font.name = FONT; r.font.color.rgb = ACCENT
p2 = tf.add_paragraph(); p2.alignment = PP_ALIGN.CENTER
r2 = p2.add_run(); r2.text = "zettaoctets de données\nmondiales attendus"
r2.font.size = Pt(13); r2.font.name = FONT; r2.font.color.rgb = GRIS_TEXTE
bullets(s, Inches(4.5), Inches(1.45), Inches(8.2), Inches(2.4), [
    "La presse en ligne diffuse plus d'articles qu'un lecteur ne peut traiter.",
    "Les modèles les plus performants concernent surtout l'anglais.",
    "Pour le français : produire des résumés fidèles, concis et accessibles.",
], size=17)
# alertblock
ab_t = rect(s, Inches(0.7), Inches(4.35), Inches(12), Inches(0.55),
            fill=ACCENT, line=None, rounded=False)
tp = ab_t.text_frame.paragraphs[0]; ab_t.text_frame.vertical_anchor = MSO_ANCHOR.MIDDLE
ab_t.text_frame.margin_left = Inches(0.2)
tr = tp.add_run(); tr.text = "Problématique"
tr.font.size = Pt(16); tr.font.bold = True; tr.font.name = FONT; tr.font.color.rgb = WHITE
ab_b = rect(s, Inches(0.7), Inches(4.9), Inches(12), Inches(1.5),
            fill=RGBColor(245,250,247), line=ACCENT, line_w=0.8, rounded=False)
textbox(s, Inches(0.95), Inches(5.0), Inches(11.5), Inches(1.3),
        "Comment concevoir une application web accessible permettant à un "
        "utilisateur non technique de générer des résumés fidèles et concis "
        "d'articles de presse en français, à l'aide d'un modèle Transformer "
        "pré-entraîné ?", size=16, anchor=MSO_ANCHOR.MIDDLE)
footer_num(s, 2)
notes(s, """
Nous vivons une explosion du volume d'information : on attend environ 175 zettaoctets de
données mondiales. La presse en ligne publie chaque jour bien plus d'articles qu'un lecteur
ne peut en traiter. Or les modèles de résumé les plus performants concernent surtout l'anglais ;
le français reste moins bien outillé.
D'où notre problématique : comment concevoir une application web accessible permettant à un
utilisateur non technique de générer des résumés fidèles et concis d'articles de presse en
français, à l'aide d'un modèle Transformer pré-entraîné ?
""")

# ================================================================ SLIDE 4 — Objectifs
s = slide(); title_bar(s, "Objectifs et méthodologie")
cadretitre(s, Inches(1.1), Inches(2.0), Inches(11.1), Inches(3.8),
           "Quatre objectifs", body_items=[
    "**Régler finement** BARThez sur la partition française du corpus MLSUM.",
    "**Exposer le modèle** via une API REST développée avec FastAPI.",
    "**Développer** une interface web simple.",
    "**Évaluer** la qualité des résumés.",
], item_size=18)
footer_num(s, 3)
notes(s, """
Pour répondre à cette problématique, nous nous sommes fixé quatre objectifs.
Premièrement, régler finement le modèle BARThez sur la partition française du corpus MLSUM.
Deuxièmement, exposer ce modèle via une API REST développée avec FastAPI.
Troisièmement, développer une interface web simple, utilisable sans compétence technique.
Et quatrièmement, évaluer objectivement la qualité des résumés produits, à l'aide de
métriques reconnues.
""")

# ================================================================ SLIDE 5 — ML->Transformer
s = slide(); title_bar(s, "Du machine learning au Transformer")
boxes = [
    ("Machine Learning", "Apprend à partir d'exemples", WHITE, GRIS_TEXTE),
    ("Deep Learning", "Repère seul l'important", ACCENT_SOFT, GRIS_TEXTE),
    ("RNN", "Mots traités un à un", ACCENT_MID, GRIS_TEXTE),
    ("LSTM", "Mémoire longue conservée", ACCENT_MID, GRIS_TEXTE),
    ("Transformer", "Lit toute la phrase d'un coup", ACCENT, WHITE),
]
n = len(boxes); bw = Inches(2.15); bh = Inches(1.9)
gap = (SW - Inches(1.0)*2 - bw*n) / (n-1)
x = Inches(1.0); y = Inches(1.5)
centers = []
for (t, sub, fill, fg) in boxes:
    b = rect(s, x, y, bw, bh, fill=fill, line=ACCENT, line_w=0.8)
    tf = b.text_frame; tf.word_wrap = True; tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf.margin_left = Inches(0.08); tf.margin_right = Inches(0.08)
    p = tf.paragraphs[0]; p.alignment = PP_ALIGN.CENTER
    r = p.add_run(); r.text = t
    r.font.size = Pt(15); r.font.bold = True; r.font.name = FONT; r.font.color.rgb = fg
    p2 = tf.add_paragraph(); p2.alignment = PP_ALIGN.CENTER; p2.space_before = Pt(4)
    r2 = p2.add_run(); r2.text = sub
    r2.font.size = Pt(11); r2.font.name = FONT; r2.font.color.rgb = fg
    centers.append((x + bw, y + bh//2, x))
    x = int(x + bw + gap)
# flèches
for i in range(n-1):
    x_end_prev = centers[i][0]; ymid = centers[i][1]; x_start_next = centers[i+1][2]
    cn = s.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, x_end_prev,
                                ymid, x_start_next, ymid)
    cn.line.color.rgb = ACCENT; cn.line.width = Pt(1.5)
    lnEl = cn.line._get_or_add_ln()
    tail = lnEl.makeelement(qn('a:tailEnd'), {'type':'triangle','w':'med','len':'med'})
    lnEl.append(tail)
bullets(s, Inches(1.0), Inches(4.2), Inches(11.3), Inches(2.6), [
    "Les **RNN** traitent les mots un à un, mais perdent la mémoire des mots éloignés.",
    "Les **LSTM** conservent mieux cette mémoire longue, au prix d'un entraînement plus lent.",
    "Le **Transformer** lit tout d'un bloc via l'attention (base de BARThez).",
], size=17)
footer_num(s, 4)
notes(s, """
Pour situer le modèle utilisé, voici l'évolution des approches. On part du machine learning,
qui apprend à partir d'exemples, puis du deep learning, qui repère seul les caractéristiques
importantes.
Sont ensuite apparus les réseaux récurrents, les RNN, qui traitent les mots un à un mais
perdent la mémoire des mots éloignés. Les LSTM ont amélioré cette mémoire longue, mais
restent lents à entraîner car ils traitent le texte séquentiellement.
Le Transformer, lui, lit toute la phrase d'un seul bloc grâce au mécanisme d'attention.
C'est cette architecture qui est à la base de BARThez, le modèle que nous utilisons.
""")

# ================================================================ SLIDE 6 — Deux stratégies
s = slide(); title_bar(s, "Résumé automatique : deux stratégies")
cadretitre(s, Inches(0.7), Inches(1.75), Inches(5.85), Inches(2.9),
           "Extractif", body_items=[
    "Sélectionne et assemble les phrases importantes.",
    "Toujours fidèle au texte source.",
    "Lecture parfois peu fluide.",
], item_size=15)
cadretitre(s, Inches(6.8), Inches(1.75), Inches(5.85), Inches(2.9),
           "Abstractif", body_items=[
    "Reformule l'information avec ses propres mots.",
    "Résumé clair et agréable à lire.",
    "Risque d'hallucinations.",
], item_size=15)
# block Choix retenu
bt = rect(s, Inches(0.7), Inches(5.0), Inches(11.95), Inches(0.5),
          fill=ACCENT, line=None, rounded=False)
bt.text_frame.vertical_anchor = MSO_ANCHOR.MIDDLE; bt.text_frame.margin_left = Inches(0.2)
p = bt.text_frame.paragraphs[0]; r = p.add_run(); r.text = "Choix retenu"
r.font.size = Pt(15); r.font.bold = True; r.font.name = FONT; r.font.color.rgb = WHITE
bb = rect(s, Inches(0.7), Inches(5.5), Inches(11.95), Inches(1.0),
          fill=RGBColor(245,250,247), line=ACCENT, line_w=0.8, rounded=False)
tb = bb.text_frame; tb.vertical_anchor = MSO_ANCHOR.MIDDLE; tb.margin_left = Inches(0.25)
tb.word_wrap = True
p = tb.paragraphs[0]
r = p.add_run(); r.text = "L'approche "
r.font.size = Pt(15); r.font.name = FONT; r.font.color.rgb = GRIS_TEXTE
r = p.add_run(); r.text = "abstractive"
r.font.size = Pt(15); r.font.name = FONT; r.font.bold = True; r.font.color.rgb = ACCENT
r = p.add_run(); r.text = ", pour reformuler l'information de façon naturelle."
r.font.size = Pt(15); r.font.name = FONT; r.font.color.rgb = GRIS_TEXTE
footer_num(s, 5)
notes(s, """
Il existe deux grandes stratégies de résumé automatique.
L'approche extractive sélectionne et assemble les phrases les plus importantes du texte
d'origine : elle reste toujours fidèle à la source, mais la lecture peut être peu fluide,
car les phrases sont juxtaposées.
L'approche abstractive, elle, reformule l'information avec ses propres mots, comme le ferait
un humain : le résumé est plus clair et agréable, mais il existe un risque d'hallucination,
c'est-à-dire d'informations inventées.
Nous avons retenu l'approche abstractive, plus naturelle, tout en restant vigilants sur la
fidélité.
""")

# ================================================================ table helper
def _cell_borders(cell, color="000000", width_pt=0.75):
    """Trace les 4 bordures d'une cellule (python-pptx ne le fait pas nativement)."""
    tc = cell._tc
    tcPr = tc.get_or_add_tcPr()
    w_emu = str(int(width_pt * 12700))  # pt -> EMU
    # ordre imposé par le schéma : L, R, T, B
    for tag in ("a:lnL", "a:lnR", "a:lnT", "a:lnB"):
        # supprime un éventuel existant
        for old in tcPr.findall(qn(tag)):
            tcPr.remove(old)
    for tag in ("a:lnL", "a:lnR", "a:lnT", "a:lnB"):
        ln = tcPr.makeelement(qn(tag),
                              {'w': w_emu, 'cap': 'flat', 'cmpd': 'sng', 'algn': 'ctr'})
        fill = ln.makeelement(qn('a:solidFill'), {})
        clr = fill.makeelement(qn('a:srgbClr'), {'val': color})
        fill.append(clr); ln.append(fill)
        ln.append(ln.makeelement(qn('a:prstDash'), {'val': 'solid'}))
        tcPr.append(ln)

def make_table(sld, x, y, w, rows, col_w, header_bold_row=None,
               font_size=14, bold_last=False):
    nr = len(rows); nc = len(rows[0])
    h = Inches(0.42) * nr
    gtbl = sld.shapes.add_table(nr, nc, x, y, w, h).table
    gtbl.first_row = False; gtbl.horz_banding = False
    for ci, cw in enumerate(col_w):
        gtbl.columns[ci].width = cw
    for ri in range(nr):
        for ci in range(nc):
            cell = gtbl.cell(ri, ci)
            cell.margin_top = Pt(2); cell.margin_bottom = Pt(2)
            cell.margin_left = Pt(8); cell.margin_right = Pt(8)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            if ri == 0:
                cell.fill.solid(); cell.fill.fore_color.rgb = TBL_HEAD
            elif ri % 2 == 1:
                cell.fill.solid(); cell.fill.fore_color.rgb = WHITE
            else:
                cell.fill.solid(); cell.fill.fore_color.rgb = TBL_ZEBRA
            tf = cell.text_frame; tf.word_wrap = True
            p = tf.paragraphs[0]; p.alignment = PP_ALIGN.CENTER if ci>0 or ri==0 else PP_ALIGN.LEFT
            r = p.add_run(); r.text = rows[ri][ci]
            r.font.size = Pt(font_size); r.font.name = FONT
            r.font.color.rgb = BLACK
            r.font.bold = (ri == 0) or (bold_last and ri == nr-1)
            # grille noire nette autour de chaque cellule
            _cell_borders(cell, color="000000", width_pt=0.9)
    return gtbl

# ================================================================ SLIDE 7 — BARThez
s = slide(); title_bar(s, "Pourquoi choisir BARThez ?")
bullets(s, Inches(0.9), Inches(1.3), Inches(11.5), Inches(1.4), [
    "**Adéquation linguistique** — pré-entraîné sur ~101 Go de textes français.",
    "**Architecture adaptée** — encodeur-décodeur, conçu pour la génération.",
], size=17)
make_table(s, Inches(1.6), Inches(3.2),
           Inches(10.1),
           [["Modèle","Architecture","Langue","Tâche cible"],
            ["BART","Encodeur-Décodeur","Anglais","Génération / résumé"],
            ["CamemBERT","Encodeur","Français","Compréhension"],
            ["BARThez","Encodeur-Décodeur","Français","Génération / résumé"]],
           col_w=[Inches(2.3),Inches(3.2),Inches(2.0),Inches(2.6)],
           font_size=14, bold_last=True)
footer_num(s, 6)
notes(s, """
Pourquoi BARThez plutôt qu'un autre modèle ? Pour deux raisons principales.
D'abord l'adéquation linguistique : BARThez est pré-entraîné sur environ 101 gigaoctets de
textes français, il maîtrise donc bien notre langue.
Ensuite l'architecture : c'est un modèle encodeur-décodeur, spécialement conçu pour la
génération de texte, donc parfaitement adapté au résumé abstractif.
Le tableau le compare à BART, qui est anglophone, et à CamemBERT, qui est un encodeur
orienté compréhension et non génération. BARThez combine les deux avantages : français et
génération.
""")

# ================================================================ SLIDE 8 — UML intro
s = slide(); title_bar(s, "Conception : modélisation UML")
textbox(s, Inches(0.9), Inches(1.4), Inches(11.5), Inches(0.8),
        "La modélisation UML structure l'analyse avant l'implémentation.",
        size=18)
bullets(s, Inches(0.9), Inches(2.6), Inches(11.5), Inches(2.5), [
    "**Cas d'utilisation** — interactions entre l'utilisateur et le système.",
    "**Classes** — organisation interne du backend.",
], size=18)
footer_num(s, 7)
notes(s, """
Avant de coder, nous avons structuré l'analyse du système avec la modélisation UML.
Deux diagrammes sont essentiels ici : le diagramme de cas d'utilisation, qui décrit les
interactions entre l'utilisateur et le système, et le diagramme de classes, qui montre
l'organisation interne du backend.
Je vais vous présenter ces deux diagrammes dans les diapositives suivantes.
""")

# ================================================================ SLIDE 9 — UC diagram
s = slide(); title_bar(s, "Diagramme de cas d'utilisation")
add_image_fit(s, img("uc-1.png"), SW//2, Inches(4.2), Inches(11.5), Inches(5.2))
footer_num(s, 8)
notes(s, """
Voici le diagramme de cas d'utilisation. Il présente l'acteur principal — l'utilisateur — et
les actions qu'il peut réaliser avec l'application : soumettre un article, que ce soit par
texte collé, par URL ou par fichier, puis obtenir le résumé généré.
Ce diagramme montre que l'application reste volontairement simple du point de vue de
l'utilisateur : quelques actions claires, sans complexité technique apparente.
""")

# ================================================================ SLIDE 10 — Class diagram
s = slide(); title_bar(s, "Diagramme de classes")
add_image_fit(s, img("class-1.png"), SW//2, Inches(4.2), Inches(11.8), Inches(5.2))
footer_num(s, 9)
notes(s, """
Le diagramme de classes détaille l'organisation interne du backend.
La classe centrale « app : FastAPI » expose les points d'entrée de l'API : summarize, health,
extract_url et extract_file. Les modèles Pydantic, RequeteArticle et UrlRequest, valident les
données reçues.
Le service ServiceDeResume orchestre la génération, et s'appuie sur la classe ModeleBARThez
qui encapsule le tokenizer, le modèle et la configuration de génération.
Cette séparation des responsabilités rend le code plus clair et plus facile à maintenir.
""")

# ================================================================ SLIDE 11 — Technologies
s = slide(); title_bar(s, "Technologies utilisées")
textbox(s, Inches(0.9), Inches(1.15), Inches(11.5), Inches(0.9),
        "L'application repose sur une architecture client-serveur associant un "
        "backend d'intelligence artificielle et une interface web moderne.",
        size=16)
def logo_group(sld, cx, top, title, logos):
    textbox(sld, cx-Inches(3.0), top, Inches(6.0), Inches(0.5), title,
            size=17, color=ACCENT, bold=True, align=PP_ALIGN.CENTER)
    n = len(logos); cell = Inches(1.55); gap = Inches(0.55)
    total = cell*n + gap*(n-1); x = cx - total//2; y = top + Inches(0.6)
    for (file, label) in logos:
        add_image_fit(sld, img(file), x + cell//2, y + Inches(0.6),
                      Inches(1.3), Inches(1.2))
        textbox(sld, x, y+Inches(1.25), cell, Inches(0.4), label,
                size=12, align=PP_ALIGN.CENTER, color=GRIS_TEXTE)
        x = int(x + cell + gap)
logo_group(s, SW//4, Inches(2.5), "Backend — IA & API",
           [("logo_python-1.png","Python"),
            ("logo_pytorch-1.png","PyTorch"),
            ("logo_fastapi-1.png","FastAPI")])
logo_group(s, 3*SW//4, Inches(2.5), "Frontend — Interface web",
           [("logo_nextjs-1.png","Next.js"),
            ("logo_typescript-1.png","TypeScript"),
            ("logo_tailwindcss-1.png","Tailwind")])
footer_num(s, 10)
notes(s, """
L'application repose sur une architecture client-serveur, avec deux grandes parties.
Côté backend, l'intelligence artificielle : le langage Python, le framework PyTorch pour
faire tourner le modèle, et FastAPI pour exposer le tout via une API REST.
Côté frontend, l'interface web : Next.js et TypeScript pour construire une interface robuste
et typée, et Tailwind CSS pour la mise en forme.
Cette séparation permet de faire évoluer indépendamment le modèle et l'interface.
""")

# ================================================================ SLIDE 12 — Corpus MLSUM
s = slide(); title_bar(s, "Corpus MLSUM et réglage fin")
textbox(s, Inches(0.9), Inches(1.15), Inches(11.5), Inches(0.8),
        "Pour adapter BARThez au domaine de la presse française, nous avons "
        "utilisé la partie française du corpus MLSUM.", size=16)
make_table(s, Inches(0.9), Inches(2.4), Inches(4.8),
           [["Articles","Partition"],
            ["392 902","Entraînement"],
            ["16 059","Validation"],
            ["15 828","Test"]],
           col_w=[Inches(2.2),Inches(2.6)], font_size=14)
textbox(s, Inches(0.9), Inches(4.75), Inches(4.9), Inches(1.3),
        "Réglage fin sur 5 époques, réalisé sur la plateforme Google Colab "
        "avec une carte graphique T4.", size=13, color=GRIS_TEXTE)
# flow vertical
flow = [("BARThez pré-entraîné","Modèle de base francophone", WHITE, GRIS_TEXTE),
        ("Réglage fin — MLSUM","5 époques · Google Colab · GPU T4", ACCENT_SOFT, GRIS_TEXTE),
        ("Modèle spécialisé","Résumé d'articles de presse", ACCENT, WHITE)]
fx = Inches(7.2); fw = Inches(4.8); fh = Inches(1.15); fy = Inches(2.1)
prev = None
for (t, sub, fill, fg) in flow:
    b = rect(s, fx, fy, fw, fh, fill=fill, line=ACCENT, line_w=0.9)
    tf = b.text_frame; tf.vertical_anchor = MSO_ANCHOR.MIDDLE; tf.word_wrap = True
    p = tf.paragraphs[0]; p.alignment = PP_ALIGN.CENTER
    r = p.add_run(); r.text = t
    r.font.size = Pt(15); r.font.bold = True; r.font.name = FONT; r.font.color.rgb = fg
    p2 = tf.add_paragraph(); p2.alignment = PP_ALIGN.CENTER
    r2 = p2.add_run(); r2.text = sub
    r2.font.size = Pt(11); r2.font.name = FONT; r2.font.color.rgb = fg
    if prev is not None:
        cn = s.shapes.add_connector(MSO_CONNECTOR.STRAIGHT,
                                    fx+fw//2, prev, fx+fw//2, fy)
        cn.line.color.rgb = ACCENT; cn.line.width = Pt(1.6)
        lnEl = cn.line._get_or_add_ln()
        lnEl.append(lnEl.makeelement(qn('a:tailEnd'),
                    {'type':'triangle','w':'med','len':'med'}))
    prev = fy + fh
    fy = int(fy + fh + Inches(0.5))
footer_num(s, 11)
notes(s, """
Pour spécialiser BARThez sur la presse française, nous avons utilisé la partition française
du corpus MLSUM, un grand jeu de données d'articles associés à leurs résumés.
Il compte près de 393 000 articles pour l'entraînement, environ 16 000 pour la validation et
près de 16 000 pour le test.
Le réglage fin a été mené sur 5 époques, sur la plateforme Google Colab avec une carte
graphique T4. Le schéma de droite résume la démarche : on part du BARThez pré-entraîné, on
applique le réglage fin sur MLSUM, et on obtient un modèle spécialisé dans le résumé
d'articles de presse.
""")

# ================================================================ SLIDE 13 — Démo
s = slide(); title_bar(s, "Démonstration")
tb = s.shapes.add_textbox(Inches(0.5), Inches(3.0), SW-Inches(1.0), Inches(1.6))
tf = tb.text_frame; tf.vertical_anchor = MSO_ANCHOR.MIDDLE
p = tf.paragraphs[0]; p.alignment = PP_ALIGN.CENTER
r = p.add_run(); r.text = "DÉMO DE L'APPLICATION"
r.font.size = Pt(48); r.font.bold = True; r.font.name = FONT; r.font.color.rgb = ACCENT
footer_num(s, 12)
notes(s, """
Je vous propose maintenant une démonstration en direct de l'application.
[Basculer vers le navigateur — http://localhost:3000]
Je vais coller un article de presse, lancer la génération du résumé, puis montrer le résultat.
Je peux aussi illustrer l'extraction depuis une URL.
Points à souligner pendant la démo : la simplicité de l'interface, le temps de réponse, et la
qualité du résumé obtenu. [Prévoir une capture d'écran de secours au cas où la connexion pose
problème.]
""")

# ================================================================ SLIDE 14 — Résultats
s = slide(); title_bar(s, "Résultats : avant / après réglage fin")
textbox(s, Inches(0.9), Inches(1.05), Inches(11.5), Inches(0.7),
        "Pour mesurer l'impact du réglage fin, nous avons comparé le modèle "
        "BARThez de base avec le modèle obtenu après entraînement.", size=15)
bullets(s, Inches(0.9), Inches(1.95), Inches(11.6), Inches(1.5), [
    "ROUGE-1 F1 : mesure la proportion de mots communs entre le résumé généré et le résumé de référence.",
    "BERTScore F1 : évalue la similarité sémantique entre le résumé généré et la référence via des embeddings contextuels.",
], size=14, space_after=8)
make_table(s, Inches(1.9), Inches(4.15), Inches(9.5),
           [["Métrique","Base","Réglé finement","Écart"],
            ["ROUGE-1 (F1)","0,18","0,28","+0,11"],
            ["BERTScore (F1)","0,67","0,71","+0,05"]],
           col_w=[Inches(3.0),Inches(2.0),Inches(2.6),Inches(1.9)], font_size=14)
textbox(s, Inches(1.9), Inches(5.9), Inches(9.5), Inches(0.5),
        "Évaluation sur un échantillon de 100 exemples du jeu de test.",
        size=12, color=GRIS_CLAIR)
footer_num(s, 13)
notes(s, """
Passons à l'évaluation. Nous avons comparé le modèle BARThez de base au modèle après réglage
fin, sur un échantillon de 100 exemples du jeu de test.
Deux métriques : ROUGE-1 F1 mesure la proportion de mots communs entre le résumé généré et le
résumé de référence ; BERTScore F1 évalue la similarité de sens grâce à des embeddings
contextuels.
Les résultats montrent un gain net : ROUGE-1 passe de 0,18 à 0,28, soit plus 0,11 ; et
BERTScore de 0,67 à 0,71, soit plus 0,05. Le réglage fin apporte donc une amélioration
mesurable, aussi bien sur les mots que sur le sens.
""")

# ================================================================ SLIDE 15 — Conclusion
s = slide(); title_bar(s, "Conclusion")
cadretitre(s, Inches(1.0), Inches(1.85), Inches(11.3), Inches(1.7),
           "Bilan", body_text=
    "Une chaîne complète, du réglage fin de BARThez à l'application web, permet "
    "à un utilisateur non technique de résumer un article de presse français.",
    item_size=16)
bullets(s, Inches(1.2), Inches(4.1), Inches(10.8), Inches(2.0), [
    "Un modèle d'IA complexe rendu accessible à l'utilisateur final.",
    "Des performances améliorées grâce au réglage fin.",
], size=17)
footer_num(s, 14)
notes(s, """
En conclusion, nous avons mis en place une chaîne complète, depuis le réglage fin de BARThez
jusqu'à une application web utilisable par une personne non technique.
Deux points à retenir : nous avons rendu un modèle d'intelligence artificielle complexe
réellement accessible à l'utilisateur final ; et nous avons amélioré ses performances grâce
au réglage fin, comme l'ont montré les métriques.
Le travail répond donc à la problématique posée en introduction.
""")

# ================================================================ SLIDE 16 — Perspectives
s = slide(); title_bar(s, "Perspectives")
cadretitre(s, Inches(1.0), Inches(2.0), Inches(11.3), Inches(3.9),
           "Perspectives", body_items=[
    "Étendre l'évaluation à tout le jeu de test.",
    "Renforcer la vérification factuelle.",
    "Comparer BARThez à des variantes récentes.",
    "Enrichir le corpus en presse africaine.",
], item_size=18)
footer_num(s, 15)

# ================================================================ SLIDE 17 — Merci
s = slide()
bg = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, SW, SH)
_set_fill(bg, ACCENT); _set_line(bg, None); _no_shadow(bg)
tb = s.shapes.add_textbox(Inches(0.5), Inches(3.0), SW-Inches(1.0), Inches(1.6))
tf = tb.text_frame; tf.vertical_anchor = MSO_ANCHOR.MIDDLE
p = tf.paragraphs[0]; p.alignment = PP_ALIGN.CENTER
r = p.add_run(); r.text = "Merci de votre attention."
r.font.size = Pt(40); r.font.bold = True; r.font.name = FONT; r.font.color.rgb = WHITE

out = os.path.join(HERE, "presentation.pptx")
prs.save(out)
print("SAVED", out, os.path.getsize(out), "bytes,", len(prs.slides.__iter__.__self__._sldIdLst), "slides")
