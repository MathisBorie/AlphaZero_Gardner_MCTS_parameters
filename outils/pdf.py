"""Éléments communs des rapports PDF intermédiaires (2_campagne_cpu/rapport_pdf.py, 3_versions_gpu/rapport_versions.py) :
palette, style matplotlib, styles reportlab, tableau, figure, pied de page."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                                   # noqa: E402
from reportlab.lib import colors                                                  # noqa: E402
from reportlab.lib.enums import TA_JUSTIFY                                        # noqa: E402
from reportlab.lib.pagesizes import A4                                            # noqa: E402
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet              # noqa: E402
from reportlab.lib.units import cm                                                # noqa: E402
from reportlab.pdfbase import pdfmetrics                                          # noqa: E402
from reportlab.pdfbase.ttfonts import TTFont                                      # noqa: E402
from reportlab.platypus import Image, Paragraph, Table, TableStyle               # noqa: E402

# palette catégorielle (ordre fixe) : un apprenant / principal + aides / population
BLEU, ORANGE, AQUA, JAUNE, MAGENTA, VERT, VIOLET, ROUGE = ("#257de0", "#f47230", "#00b894", "#f2a600",
                                                          "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")
GRIS, GRIS_CLAIR, TEXTE, TEXTE2 = "#9c9c9c", "#d9d9d9", "#191919", "#666666"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8.5, "axes.edgecolor": GRIS, "axes.labelcolor": TEXTE2,
    "xtick.color": TEXTE2, "ytick.color": TEXTE2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#ececec", "grid.linewidth": 0.6, "axes.axisbelow": True,
    "legend.frameon": False, "axes.titlesize": 9, "figure.dpi": 100,
})


def styles():
    pdfmetrics.registerFont(TTFont("DV", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"))
    pdfmetrics.registerFont(TTFont("DVB", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"))
    from reportlab.pdfbase.pdfmetrics import registerFontFamily
    registerFontFamily("DV", normal="DV", bold="DVB", italic="DV", boldItalic="DVB")
    s = getSampleStyleSheet()
    base = ParagraphStyle("b", parent=s["Normal"], fontName="DV", fontSize=9, leading=12.5, alignment=TA_JUSTIFY,
                          textColor=colors.HexColor(TEXTE), spaceAfter=5)
    return dict(
        titre=ParagraphStyle("t", parent=base, fontName="DVB", fontSize=18, leading=22, alignment=0, spaceAfter=4),
        sous=ParagraphStyle("st", parent=base, fontSize=10, textColor=colors.HexColor(TEXTE2), alignment=0, spaceAfter=10),
        h1=ParagraphStyle("h1", parent=base, fontName="DVB", fontSize=13, leading=16, spaceBefore=10, spaceAfter=6, alignment=0),
        h2=ParagraphStyle("h2", parent=base, fontName="DVB", fontSize=10.5, leading=13, spaceBefore=6, spaceAfter=4, alignment=0),
        p=base,
        note=ParagraphStyle("n", parent=base, fontSize=7.5, leading=9.5, textColor=colors.HexColor(TEXTE2)),
        cell=ParagraphStyle("c", parent=base, fontSize=7.5, leading=9.2, alignment=0, spaceAfter=0),
        cellb=ParagraphStyle("cb", parent=base, fontName="DVB", fontSize=7.5, leading=9.2, alignment=0, spaceAfter=0),
    )


def tableau(entetes, lignes, S, largeurs, num_cols=()):
    data = [[Paragraph(h, S["cellb"]) for h in entetes]]
    for l in lignes:
        data.append([Paragraph(str(x), S["cell"]) for x in l])
    t = Table(data, colWidths=largeurs, repeatRows=1)
    st = [("LINEBELOW", (0, 0), (-1, 0), 0.8, colors.HexColor(TEXTE2)),
          ("LINEBELOW", (0, 1), (-1, -1), 0.3, colors.HexColor("#e2e2e2")),
          ("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("TOPPADDING", (0, 0), (-1, -1), 2.5),
          ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5)]
    for c in num_cols:
        st.append(("ALIGN", (c, 0), (c, -1), "RIGHT"))
    t.setStyle(TableStyle(st))
    return t


def figure(f, largeur=17.2):
    from reportlab.lib.utils import ImageReader
    w, h = ImageReader(f).getSize()
    return Image(f, width=largeur * cm, height=largeur * cm * h / w)




def pied_de_page(titre):
    """Fonction de pied de page (titre à gauche, numéro de page à droite) pour SimpleDocTemplate.build."""
    def pied(canvas, doc):
        canvas.saveState()
        canvas.setFont("DV", 7)
        canvas.setFillColor(colors.HexColor(TEXTE2))
        canvas.drawString(1.8 * cm, 1.1 * cm, titre)
        canvas.drawRightString(A4[0] - 1.8 * cm, 1.1 * cm, str(doc.page))
        canvas.restoreState()
    return pied
