# -*- coding: utf-8 -*-
"""
Dinâmica Fluvial do Rio Madeira – Humaitá/AM
Streamlit (geoprocessamento em Python) + Three.js (visualização 3D)

Arquivos na mesma pasta:
    relevo_humaita.tiff, predios_humaita.geojson, ruas_humaita.geojson
Baixados automaticamente na 1ª execução (guardados em dados_baixados/):
    bairros e setores urbanos do IBGE (Censo 2022) e imagem de satélite (Esri World Imagery)
Opcionais (têm prioridade sobre o download):
    limite_urbano.geojson, bairros_humaita.geojson (campo "nome"), imagem_humaita.tif (RGB),
    areas_verdes.geojson, rio_humaita.geojson, pontos_humaita.geojson (campo "nome")

Rodar:  python3 -m streamlit run app.py
"""

import base64
import io
import json
import math
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
import requests
import streamlit as st
import streamlit.components.v1 as components
from PIL import Image
from rasterio.features import rasterize
from rasterio.transform import from_bounds, from_origin
from rasterio.warp import Resampling, reproject, transform_bounds
from rasterio.vrt import WarpedVRT
from scipy import ndimage
from shapely.geometry import Point, box
from shapely.ops import unary_union

PASTA = Path(__file__).resolve().parent
CRS_ALVO = "EPSG:31980"
ARQ_DEM = PASTA / "relevo_humaita.tiff"
ARQ_PREDIOS = PASTA / "predios_humaita.geojson"
ARQ_RUAS = PASTA / "ruas_humaita.geojson"
ARQ_VERDE = PASTA / "areas_verdes.geojson"
ARQ_RIO = PASTA / "rio_humaita.geojson"
ARQ_PONTOS = PASTA / "pontos_humaita.geojson"
ARQ_LIMITE = PASTA / "limite_urbano.geojson"
ARQ_BAIRROS = PASTA / "bairros_humaita.geojson"
ARQ_IMAGEM = PASTA / "imagem_humaita.tif"
BAIXADOS = PASTA / "dados_baixados"
COD_MUN = "1301704"  # Humaitá (AM)
# Altitude do zero da régua no MDE (10,0 m na régua = 42,0 m no terreno); ajustável na barra lateral
OFFSET_REGUA_MDE = 32.0
# Nível tomado como "normal": água e edificações já abaixo dele não contam como impacto da cheia
COTA_REFERENCIA = 15.0
# Faixas do indicador, na escala da régua (m). Definidas pelo projeto; confira com a Defesa Civil.
LIMITE_ESTIAGEM = 12.0
LIMITE_ATENCAO = 19.0
LIMITE_ALTA = 22.0
# Marcos do rio na escala da régua (m)
CENARIOS = {
    "Estiagem (~10,2 m)": 10.2,
    "Cheia 2025 (~23,1 m)": 23.1,
    "Recorde 2014 (~25,5 m)": 25.5,
}
IBGE = (
    "https://geoftp.ibge.gov.br/organizacao_do_territorio/malhas_territoriais/"
    "malhas_de_setores_censitarios__divisoes_intramunicipais/censo_2022/"
)
AGENTE = {"User-Agent": "dinamica-fluvial-humaita/2.0 (projeto academico)"}
# Lista de conferência (nomes vindos de base de CEP, não oficial)
BAIRROS_REFERENCIA = [
    "Andaraí",
    "Centro",
    "Divino Pranto",
    "Nossa Senhora do Carmo",
    "Nova Esperança",
    "Nova Humaitá",
    "Novo Centenário",
    "Santo Antônio",
    "São Cristóvão",
    "São Domingos Sávio",
    "São Francisco",
    "São José",
    "São Pedro",
    "São Sebastião",
]

st.set_page_config(
    page_title="Dinâmica Fluvial do Rio Madeira – Humaitá/AM",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
<style>
.stApp {background: #0b1120; color: #e2e8f0;}
section[data-testid="stSidebar"] {background: #111a2e;}
section[data-testid="stSidebar"] * {color: #e2e8f0;}
section[data-testid="stSidebar"] input {color: #0f172a;}
section[data-testid="stSidebar"] [data-testid="stBaseButton-secondary"] {background: #1e293b;
    border: 1px solid #334155;}
header[data-testid="stHeader"] {background: transparent;}
[data-testid="stSidebarCollapsedControl"] *, [data-testid="collapsedControl"] *,
[data-testid="stExpandSidebarButton"] * {color: #e2e8f0;}
.block-container {padding-top: 2.2rem; padding-bottom: 1rem;}
[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p {color: #94a3b8; opacity: 1;}
[data-testid="stTabs"] [role="tab"] p {color: #e2e8f0;}
[data-testid="stExpander"] summary, [data-testid="stExpander"] summary * {color: #e2e8f0;}
[data-testid="stExpander"] summary:hover {background: #111a2e;}
.aviso-controles {background:#111a2e; border:1px solid #1e293b; border-radius:8px;
    padding:6px 10px; margin-bottom:8px; font-size:.82rem; color:#cbd5e1;}
.kpis {display:grid; grid-template-columns:repeat(4,minmax(0,1fr)); gap:12px; margin:6px 0 12px;}
.kpi {background:#111a2e; border:1px solid #1e293b; border-radius:12px; padding:12px 16px;
    overflow-wrap:anywhere;}
.kpi small {color:#94a3b8; display:block; font-size:.78rem;}
.kpi b {font-size:1.55rem; color:#f8fafc;}
[data-testid="stDataFrame"] {max-width:100%; overflow-x:auto;}
[data-testid="stDataFrame"] .dvn-scroller {-webkit-overflow-scrolling:touch;
    scroll-behavior:smooth; overscroll-behavior-x:contain;}
@media (max-width:900px){.kpis{grid-template-columns:repeat(2,minmax(0,1fr));}}

@media (max-width: 768px) {
    /* cabeçalho opaco: o texto não passa por trás do botão >> ao rolar */
    header[data-testid="stHeader"] {background: #0b1120;}
    .block-container {padding: 3.5rem .6rem 1rem !important;}
    .stApp h3 {font-size:1.15rem;}
    .stApp h4 {font-size:1.02rem;}
    .kpis {gap:8px;}
    .kpi {padding:8px 10px;}
    .kpi b {font-size:1.15rem;}
    .kpi small {font-size:.72rem;}
    /* altura do mapa 3D (vale no lugar do controle "Altura da visualização") */
    [data-testid="stElementContainer"]:has(iframe), .element-container:has(iframe) {
        height:auto !important; flex-basis:auto !important;}
    .block-container iframe {
        width:100% !important; height:55vh !important; min-height:420px !important;}
}
</style>
""",
    unsafe_allow_html=True,
)


# ----------------------------------------------------------------------------
# Leitura dos dados
# ----------------------------------------------------------------------------
def assinatura(*arquivos):
    """Muda quando um arquivo é reexportado, invalidando o cache."""
    return tuple(a.stat().st_mtime if a.exists() else 0 for a in arquivos)


def ler_vetor(caminho, tipos):
    return _ler_vetor_cache(str(caminho), tuple(tipos), assinatura(caminho))


@st.cache_data(show_spinner=False, max_entries=16)
def _ler_vetor_cache(caminho, tipos, versao):
    """'versao' (data do arquivo) entra na chave: reexportar no QGIS recarrega."""
    caminho = Path(caminho)
    if not caminho.exists():
        return gpd.GeoDataFrame(geometry=[], crs=CRS_ALVO)
    gdf = gpd.read_file(caminho)
    if gdf.crs is None:
        gdf = gdf.set_crs(CRS_ALVO)
    elif gdf.crs.to_epsg() != 31980:
        # GeoJSON sem "crs" é lido como WGS84. Se os números já forem UTM, só corrige o rótulo.
        if gdf.crs.is_geographic and len(gdf) and abs(gdf.total_bounds[0]) > 1000:
            gdf = gdf.set_crs(CRS_ALVO, allow_override=True)
        else:
            gdf = gdf.to_crs(CRS_ALVO)
    gdf = gdf[gdf.geometry.notna() & ~gdf.geometry.is_empty]
    gdf = gdf[gdf.geom_type.isin(tipos)]
    return gdf.explode(index_parts=False).reset_index(drop=True)


def ler_dem():
    return _ler_dem_cache(assinatura(ARQ_DEM))


@st.cache_data(show_spinner=False, max_entries=1)
def _ler_dem_cache(versao):
    with rasterio.open(ARQ_DEM) as src:
        if src.crs is None:
            raise ValueError(
                "O relevo_humaita.tiff está sem CRS. Reexporte com EPSG:31980."
            )
        with WarpedVRT(
            src, crs=CRS_ALVO, resampling=rasterio.enums.Resampling.bilinear
        ) as vrt:
            z = vrt.read(1, masked=True).astype("float64")
            t = vrt.transform
    z = np.ma.masked_invalid(z)
    z = np.ma.masked_where((z < -100) | (z > 1000), z)
    invalido = np.ma.getmaskarray(z)
    if invalido.all():
        raise ValueError("O MDE não tem nenhum pixel válido.")
    dados = z.filled(0)
    if invalido.any():
        idx = ndimage.distance_transform_edt(
            invalido, return_distances=False, return_indices=True
        )
        dados = dados[tuple(idx)]
    return dados, t, invalido


def amostrar(grade, x0, y1, passo, xs, ys):
    """Amostragem bilinear na grade regular (linha 0 = norte)."""
    col = (np.asarray(xs) - x0) / passo
    lin = (y1 - np.asarray(ys)) / passo
    return ndimage.map_coordinates(grade, [lin, col], order=1, mode="nearest")


def largura_via(tipo):
    return {
        "trunk": 16,
        "primary": 14,
        "secondary": 12,
        "tertiary": 10,
        "residential": 7,
        "unclassified": 7,
        "service": 4.5,
        "living_street": 6,
        "footway": 2.2,
        "path": 2.2,
        "cycleway": 2.5,
        "pedestrian": 6,
        "track": 4,
    }.get(str(tipo).replace("_link", ""), 6)


def eh_br230(gdf):
    mascara = np.zeros(len(gdf), dtype=bool)
    for col in ("ref", "name", "nat_ref", "alt_name"):
        if col in gdf.columns:
            texto = gdf[col].fillna("").astype(str)
            mascara |= texto.str.contains(
                r"BR[\s\-]?230|Transamaz", case=False, regex=True
            ).to_numpy()
    return mascara


# ----------------------------------------------------------------------------
# Fontes externas: IBGE (bairros e limite urbano), OSM e imagem de satélite
# ----------------------------------------------------------------------------
def baixar_ibge(tipo):
    nome = f"AM_{tipo}_CD2022.zip"
    destino = BAIXADOS / nome
    if (PASTA / nome).exists():  # download manual colocado na pasta
        return PASTA / nome
    if not destino.exists():
        BAIXADOS.mkdir(exist_ok=True)
        parcial = destino.with_suffix(".part")
        with requests.get(
            f"{IBGE}{tipo}/shp/UF/{nome}", stream=True, timeout=120, headers=AGENTE
        ) as r:
            r.raise_for_status()
            with open(parcial, "wb") as f:
                for pedaco in r.iter_content(1 << 20):
                    f.write(pedaco)
        parcial.replace(destino)
    return destino


@st.cache_data(show_spinner=False)
def ler_ibge(tipo):
    """Só Humaitá; guarda um recorte pequeno para não reler o estado inteiro."""
    recorte = BAIXADOS / f"humaita_{tipo}.geojson"
    if recorte.exists():
        return gpd.read_file(recorte).to_crs(CRS_ALVO)
    gdf = gpd.read_file(f"zip://{baixar_ibge(tipo)}")
    gdf = gdf[gdf["CD_MUN"].astype(str) == COD_MUN].to_crs(CRS_ALVO)
    if len(gdf):
        BAIXADOS.mkdir(exist_ok=True)
        gdf.to_file(recorte, driver="GeoJSON")
    return gdf


def limite_da_cidade(predios, ruas, avisos):
    if ARQ_LIMITE.exists():
        g = ler_vetor(ARQ_LIMITE, ["Polygon", "MultiPolygon"])
        if len(g):
            return unary_union(list(g.geometry)), "limite_urbano.geojson"
    try:
        setores = ler_ibge("setores")
        urbanos = setores[
            setores["SITUACAO"].astype(str).str.lower().str.startswith("urban")
        ]
        uniao = unary_union(list(urbanos.geometry.buffer(1))).buffer(-1)
        partes = list(getattr(uniao, "geoms", [uniao]))
        sede = max(partes, key=lambda a: a.area)  # descarta vilas distantes
        uniao = unary_union([a for a in partes if a.distance(sede) < 1500])
        if not uniao.is_empty:
            return uniao, "setores urbanos do IBGE 2022"
    except Exception as erro:
        avisos.append(f"Setores do IBGE indisponíveis: {erro}")
    geoms = list(predios.geometry) + list(ruas.geometry)
    if not geoms:
        raise ValueError("Sem limite urbano: adicione limite_urbano.geojson.")
    avisos.append("Limite urbano APROXIMADO pelo entorno das edificações e ruas.")
    return unary_union([g.buffer(90) for g in geoms]).buffer(-40), "aproximação"


@st.cache_data(show_spinner=False, ttl=86400)
def consultar_bairros_osm(oeste, sul, leste, norte):
    """Bairros como pontos no OpenStreetMap (usado só se o IBGE falhar)."""
    consulta = (
        f'[out:json][timeout:60];nwr["place"~"suburb|neighbourhood|quarter"]'
        f"({sul},{oeste},{norte},{leste});out center;"
    )
    r = requests.post(
        "https://overpass-api.de/api/interpreter",
        data={"data": consulta},
        timeout=90,
        headers=AGENTE,
    )
    r.raise_for_status()
    return [
        (
            e["tags"]["name"],
            Point(e.get("center", e)["lon"], e.get("center", e)["lat"]),
        )
        for e in r.json()["elements"]
        if "name" in e.get("tags", {})
    ]


def bairros_da_cidade(limite, avisos):
    """Retorna (GeoDataFrame com 'nome', fonte). Geometria pode ser polígono ou ponto."""
    if ARQ_BAIRROS.exists():
        g = ler_vetor(ARQ_BAIRROS, ["Polygon", "MultiPolygon", "Point"])
        col = next((c for c in ("nome", "name", "NM_BAIRRO") if c in g.columns), None)
        if len(g) and col:
            return g.rename(columns={col: "nome"})[
                ["nome", "geometry"]
            ], "bairros_humaita.geojson"
    for tipo in ("bairros", "setores"):
        try:
            g = ler_ibge(tipo)
            g = g[
                g["NM_BAIRRO"].notna()
                & (g["NM_BAIRRO"].astype(str).str.strip().str.len() > 1)
            ]
            if len(g):
                g = (
                    g.dissolve(by="NM_BAIRRO")
                    .reset_index()
                    .rename(columns={"NM_BAIRRO": "nome"})
                )
                return g[["nome", "geometry"]], "IBGE Censo 2022"
        except Exception as erro:
            avisos.append(f"Bairros do IBGE ({tipo}) indisponíveis: {erro}")
    try:
        oeste, sul, leste, norte = transform_bounds(
            CRS_ALVO, "EPSG:4326", *limite.bounds
        )
        itens = consultar_bairros_osm(oeste, sul, leste, norte)
        if itens:
            g = gpd.GeoDataFrame(
                {"nome": [i[0] for i in itens]},
                geometry=[i[1] for i in itens],
                crs="EPSG:4326",
            ).to_crs(CRS_ALVO)
            return g, "OpenStreetMap (só pontos, sem divisas)"
    except Exception as erro:
        avisos.append(f"Bairros do OpenStreetMap indisponíveis: {erro}")
    return gpd.GeoDataFrame({"nome": []}, geometry=[], crs=CRS_ALVO), "nenhuma"


def bloco_tiles(limites3857, zoom):
    mundo = 20037508.342789244
    lado = 2 * mundo / 2**zoom
    xa, ya, xb, yb = limites3857
    tx = range(int((xa + mundo) // lado), int((xb + mundo) // lado) + 1)
    ty = range(int((mundo - yb) // lado), int((mundo - ya) // lado) + 1)
    origem = (tx[0] * lado - mundo, mundo - ty[0] * lado)
    return tx, ty, lado, origem


@st.cache_data(show_spinner="Baixando imagem de satélite...")
def imagem_satelite(x0, y0, x1, y1, zoom, mtime_local, lado_max=4096):
    """Imagem RGB alinhada à maquete (UTM), devolvida como JPEG em base64."""
    largura = min(lado_max, int((x1 - x0) / 1.2))
    altura = max(1, int(largura * (y1 - y0) / (x1 - x0)))
    destino_tr = from_bounds(x0, y0, x1, y1, largura, altura)
    saida = np.zeros((3, altura, largura), dtype="uint8")

    if mtime_local:
        with rasterio.open(ARQ_IMAGEM) as src:
            for b in range(3):
                reproject(
                    rasterio.band(src, b + 1),
                    saida[b],
                    dst_transform=destino_tr,
                    dst_crs=CRS_ALVO,
                    resampling=Resampling.bilinear,
                )
    else:
        lim = transform_bounds(CRS_ALVO, "EPSG:3857", x0, y0, x1, y1)
        while len(bloco_tiles(lim, zoom)[0]) * len(bloco_tiles(lim, zoom)[1]) > 500:
            zoom -= 1
        tx, ty, lado, (ox, oy) = bloco_tiles(lim, zoom)
        mosaico = Image.new("RGB", (len(tx) * 256, len(ty) * 256))

        def tile(par):
            url = (
                "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/"
                f"MapServer/tile/{zoom}/{par[1]}/{par[0]}?blankTile=false"
            )
            r = requests.get(url, timeout=30, headers=AGENTE)
            r.raise_for_status()
            return par, Image.open(io.BytesIO(r.content)).convert("RGB")

        with ThreadPoolExecutor(8) as pool:
            for (i, j), im in pool.map(tile, [(i, j) for i in tx for j in ty]):
                mosaico.paste(im, ((i - tx[0]) * 256, (j - ty[0]) * 256))
        px = lado / 256
        origem = np.moveaxis(np.asarray(mosaico), 2, 0)
        for b in range(3):
            reproject(
                origem[b],
                saida[b],
                src_transform=from_origin(ox, oy, px, px),
                src_crs="EPSG:3857",
                dst_transform=destino_tr,
                dst_crs=CRS_ALVO,
                resampling=Resampling.bilinear,
            )

    buf = io.BytesIO()
    Image.fromarray(np.moveaxis(saida, 0, 2)).save(buf, "JPEG", quality=86)
    return base64.b64encode(buf.getvalue()).decode("ascii")


# ----------------------------------------------------------------------------
# Geoprocessamento (cacheado)
# ----------------------------------------------------------------------------
@st.cache_resource(show_spinner="Processando relevo, edificações e ruas...", max_entries=3)
def preparar(chave, faixa_rio, sigma, limiar_area):
    dem, transf, invalido = ler_dem()
    predios = ler_vetor(ARQ_PREDIOS, ["Polygon", "MultiPolygon"])
    ruas = ler_vetor(ARQ_RUAS, ["LineString", "MultiLineString"])
    verdes = ler_vetor(ARQ_VERDE, ["Polygon", "MultiPolygon"])
    rio_vet = ler_vetor(ARQ_RIO, ["Polygon", "MultiPolygon"])
    avisos = []
    if not len(ruas):
        avisos.append(
            "O ruas_humaita.geojson não tem nenhuma LINHA: reexporte a camada de linhas do QuickOSM."
        )
    limite, fonte_limite = limite_da_cidade(predios, ruas, avisos)
    bairros, fonte_bairros = bairros_da_cidade(limite, avisos)

    alt, larg = dem.shape
    rx0, ry1 = transf * (0, 0)
    rx1, ry0 = transf * (larg, alt)

    # Recorte: limite urbano (+ faixa do rio para aparecer a orla)
    bx0, by0, bx1, by1 = limite.bounds
    x0, x1 = max(bx0 - faixa_rio, rx0), min(bx1 + faixa_rio, rx1)
    y0, y1 = max(by0 - faixa_rio, ry0), min(by1 + faixa_rio, ry1)
    if x0 >= x1 or y0 >= y1:
        raise ValueError(
            "O limite urbano não se sobrepõe ao MDE. Confira o CRS dos arquivos."
        )
    fora = 1 - limite.intersection(box(rx0, ry0, rx1, ry1)).area / limite.area
    if fora > 0.01:
        avisos.append(
            f"{fora:.0%} do limite urbano está FORA do MDE. Exporte um relevo maior."
        )

    # Grade regular de renderização
    passo = max(6.0, max(x1 - x0, y1 - y0) / 600.0)
    nx, ny = int((x1 - x0) // passo) + 1, int((y1 - y0) // passo) + 1
    x1, y0 = x0 + (nx - 1) * passo, y1 - (ny - 1) * passo
    gx, gy = np.meshgrid(x0 + np.arange(nx) * passo, y1 - np.arange(ny) * passo)

    # Suavização no próprio MDE: a mediana remove picos isolados (copas e telhados)
    liso = ndimage.median_filter(dem, size=3)
    liso = ndimage.gaussian_filter(liso, sigma=sigma)
    inv = ~transf
    cols, lins = inv * (gx, gy)
    z = ndimage.map_coordinates(liso, [lins - 0.5, cols - 0.5], order=1, mode="nearest")

    # Espelho d'água permanente do rio
    grade_tr = from_origin(x0 - passo / 2, y1 + passo / 2, passo, passo)
    if len(rio_vet):
        rio = rasterize(
            rio_vet.geometry, out_shape=(ny, nx), transform=grade_tr
        ).astype(bool)
    else:
        # Sem vetor: o Copernicus DEM achata corpos d'água, então procura áreas planas e baixas
        amplitude = ndimage.maximum_filter(dem, 3) - ndimage.minimum_filter(dem, 3)
        cand = (amplitude < 0.2) & (dem <= np.percentile(dem, 20) + 0.5) & ~invalido
        rotulos, n = ndimage.label(cand)
        rio30 = np.zeros_like(cand)
        if n:
            tam = np.bincount(rotulos.ravel())
            tam[0] = 0
            if tam.max() * abs(transf.a * transf.e) > 150_000:  # > 15 ha
                rio30 = rotulos == tam.argmax()
        rio = (
            ndimage.map_coordinates(
                rio30.astype(float), [lins - 0.5, cols - 0.5], order=1
            )
            > 0.5
        )
    nivel_rio = float(np.median(z[rio])) if rio.any() else None

    cidade = rasterize([limite], out_shape=(ny, nx), transform=grade_tr).astype(bool)
    perto = ndimage.distance_transform_edt(~cidade) * passo <= faixa_rio
    dentro = cidade | (rio & perto)

    # Bairros: divisas e ponto do rótulo
    lista_bairros = []
    for nome, geom in zip(bairros["nome"], bairros.geometry):
        rec = geom.intersection(limite.buffer(30))
        if rec.is_empty or not box(x0, y0, x1, y1).intersects(rec):
            continue
        rotulo = rec.representative_point()
        if not (x0 < rotulo.x < x1 and y0 < rotulo.y < y1):
            continue
        linhas, mascara = [], None
        if rec.geom_type != "Point":
            mascara = rasterize([rec], out_shape=(ny, nx), transform=grade_tr).astype(
                bool
            )
            borda_b = rec.boundary.intersection(box(x0, y0, x1, y1))
            for parte in getattr(borda_b, "geoms", [borda_b]):
                if parte.length > 5:
                    n = int(np.ceil(parte.length / passo)) + 1
                    pts = [
                        parte.interpolate(t) for t in np.linspace(0, parte.length, n)
                    ]
                    linhas.append(
                        [[round(q.x - x0, 1), round(y1 - q.y, 1)] for q in pts]
                    )
        lista_bairros.append(
            {
                "nome": str(nome),
                "u": round(rotulo.x - x0, 1),
                "v": round(y1 - rotulo.y, 1),
                "l": linhas,
                "_m": mascara,
            }
        )

    janela = box(x0, y0, x1, y1).intersection(limite)

    # Ruas
    lista_ruas, geoms_ruas = [], []
    if len(ruas):
        br = eh_br230(ruas)
        tipos = (
            ruas["highway"]
            if "highway" in ruas.columns
            else ["residential"] * len(ruas)
        )
        for geom, tipo, e_br in zip(ruas.geometry, tipos, br):
            rec = geom.intersection(janela)
            for parte in getattr(rec, "geoms", [rec]):
                if parte.geom_type != "LineString" or parte.length < 2:
                    continue
                n = int(np.ceil(parte.length / passo)) + 1
                pts = [parte.interpolate(d) for d in np.linspace(0, parte.length, n)]
                lista_ruas.append(
                    {
                        "p": [[round(p.x - x0, 1), round(y1 - p.y, 1)] for p in pts],
                        "w": largura_via(tipo),
                        "br": bool(e_br),
                    }
                )
                geoms_ruas.append(parte)

    # Edificações
    lista_predios, amostras, geoms_predios = [], [], []
    for i, linha in predios.iterrows():
        g = linha.geometry
        if not g.is_valid:
            g = g.buffer(0)
        if g.geom_type == "MultiPolygon":
            g = max(g.geoms, key=lambda a: a.area)
        if g.is_empty or g.area < 8 or not janela.contains(g.representative_point()):
            continue
        area = g.area
        s = g.simplify(0.8)
        anel = np.array(s.exterior.coords)[:-1]
        if len(anel) < 3:
            continue
        grande = area >= limiar_area
        h = None
        for col, fator in (("height", 1.0), ("building:levels", 3.0)):
            if col in predios.columns and h is None:
                try:
                    h = (
                        float(str(linha[col]).replace("m", "").replace(",", "."))
                        * fator
                    )
                except ValueError:
                    pass
        if h is None or not np.isfinite(h) or h <= 0:
            h = (6.0 + min(area / 500, 3.0)) if grande else 3.0 + (i * 37 % 10) / 10
        item = {
            "p": [[round(a - x0, 1), round(y1 - b, 1)] for a, b in anel],
            "h": round(min(h, 30), 1),
            "g": bool(grande),
            "r": None,
        }
        mrr = g.minimum_rotated_rectangle
        if not grande and mrr.geom_type == "Polygon" and area / mrr.area > 0.72:
            item["r"] = [
                [round(a - x0, 1), round(y1 - b, 1)]
                for a, b in list(mrr.exterior.coords)[:4]
            ]
        rp = g.representative_point()
        amostras.append(np.vstack([anel, [rp.x, rp.y]]))
        lista_predios.append(item)
        geoms_predios.append(g)

    # Cota do terreno de cada edificação (mesma grade usada no desenho)
    if amostras:
        todos = np.vstack(amostras)
        cotas = amostrar(z, x0, y1, passo, todos[:, 0], todos[:, 1])
        cortes = np.cumsum([len(a) for a in amostras])[:-1]
        for item, am, c in zip(lista_predios, amostras, np.split(cotas, cortes)):
            item["z"] = round(float(np.median(c)), 2)
            item["zmin"] = round(float(c.min()), 2)
            item["_xy"] = am

    # Árvores: nas áreas verdes (se houver) e nos vazios entre casas e ruas
    ocupado = [a.buffer(4) for a in geoms_predios] + [r.buffer(7) for r in geoms_ruas]
    if ocupado:
        ocup = rasterize(
            ocupado, out_shape=(ny, nx), transform=grade_tr, all_touched=True
        ).astype(bool)
    else:
        ocup = np.zeros((ny, nx), dtype=bool)
    dist = ndimage.distance_transform_edt(~ocup) * passo
    rng = np.random.default_rng(42)
    livre = ~ocup & ~rio & cidade
    prob = np.where(dist > 60, 0.09, 0.05) * livre
    if len(verdes):
        area_verde = rasterize(
            verdes.geometry, out_shape=(ny, nx), transform=grade_tr
        ).astype(bool)
        prob = np.where(area_verde & livre, 0.55, prob)
    lins_a, cols_a = np.nonzero(rng.random((ny, nx)) < prob)
    if len(lins_a) > 6000:
        sel = rng.choice(len(lins_a), 6000, replace=False)
        lins_a, cols_a = lins_a[sel], cols_a[sel]
    jit = rng.uniform(-0.4, 0.4, (len(lins_a), 2))
    arvores = [
        [round(float((c + j[0]) * passo), 1), round(float((l + j[1]) * passo), 1)]
        for l, c, j in zip(lins_a, cols_a, jit)
    ]

    return {
        "x0": float(x0),
        "y1": float(y1),
        "passo": float(passo),
        "nx": nx,
        "ny": ny,
        "z": z.astype("float32"),
        "rio": rio,
        "nivel_rio": nivel_rio,
        "cidade": cidade,
        "dentro": dentro,
        "bairros": lista_bairros,
        "avisos": avisos,
        "fonte_limite": fonte_limite,
        "fonte_bairros": fonte_bairros,
        "predios": lista_predios,
        "ruas": lista_ruas,
        "arvores": arvores,
        "pontos_auto": estimar_pontos(
            z, rio, x0, y1, passo, predios, ruas, geoms_predios
        ),
    }


def estimar_pontos(z, rio, x0, y1, passo, predios, ruas, geoms_predios):
    """Posições iniciais dos marcadores. Só são exatas quando o OSM tem o nome/ref."""
    ny, nx = z.shape
    centros = (
        np.array([[g.centroid.x, g.centroid.y] for g in geoms_predios])
        if geoms_predios
        else np.array([[x0 + nx * passo / 2, y1 - ny * passo / 2]])
    )
    meio = np.median(centros, axis=0)
    res = []

    # Orla: edificação próxima do rio mais perto do centro da mancha urbana
    if rio.any():
        d = ndimage.distance_transform_edt(~rio) * passo
        dc = amostrar(d, x0, y1, passo, centros[:, 0], centros[:, 1])
        perto = centros[dc <= np.percentile(dc, 3)]
        p = perto[np.argmin(np.linalg.norm(perto - meio, axis=1))]
        res.append(("Orla do Rio Madeira", p, "estimado"))
    else:
        res.append(("Orla do Rio Madeira", meio + [600, 0], "posição provisória"))

    # Bairro Santo Antônio: procura o nome nos atributos
    achado = None
    for gdf in (predios, ruas):
        if achado is None and len(gdf) and "name" in gdf.columns:
            m = gdf[
                gdf["name"].fillna("").astype(str).str.contains("Santo Ant", case=False)
            ]
            if len(m):
                c = unary_union(list(m.geometry)).centroid
                achado = np.array([c.x, c.y])
    res.append(
        (
            "Bairro Santo Antônio",
            achado if achado is not None else meio + [-700, -700],
            "nome no OSM" if achado is not None else "posição provisória",
        )
    )

    # Trevo da BR-230: cruzamento da rodovia com via principal mais perto da cidade
    trevo, origem = None, "posição provisória"
    if len(ruas) and "highway" in ruas.columns:
        mascara = eh_br230(ruas)
        if mascara.any():
            br = unary_union(list(ruas.geometry[mascara]))
            outras = ruas[
                ~mascara
                & ruas["highway"].isin(["primary", "secondary", "tertiary", "trunk"])
            ]
            if len(outras):
                inter = br.intersection(unary_union(list(outras.geometry)))
                partes = [
                    p.centroid
                    for p in getattr(inter, "geoms", [inter])
                    if not p.is_empty
                ]
                if partes:
                    arr = np.array([[p.x, p.y] for p in partes])
                    trevo = arr[np.argmin(np.linalg.norm(arr - meio, axis=1))]
                    origem = "cruzamento no OSM"
    res.append(
        ("Trevo BR-230", trevo if trevo is not None else meio + [-1200, 0], origem)
    )

    # Igarapé: ponto mais baixo (fora do rio) no entorno urbano
    ix = np.clip(((centros[:, 0] - x0) / passo).astype(int), 0, nx - 1)
    iy = np.clip(((y1 - centros[:, 1]) / passo).astype(int), 0, ny - 1)
    urb = np.zeros((ny, nx), dtype=bool)
    urb[iy, ix] = True
    urb = ndimage.binary_dilation(urb, iterations=8) & ~ndimage.binary_dilation(
        rio, iterations=15
    )
    if urb.any():
        lin, col = np.unravel_index(np.where(urb, z, np.inf).argmin(), z.shape)
        res.append(
            (
                "Igarapés (baixada)",
                np.array([x0 + col * passo, y1 - lin * passo]),
                "estimado",
            )
        )

    return [
        {"nome": n, "E": round(float(p[0])), "N": round(float(p[1])), "origem": o}
        for n, p, o in res
    ]


def classificar(cota_regua):
    """Situação do rio pela leitura da régua (não depende do MDE)."""
    cota = round(cota_regua, 1)  # o slider pode devolver 18,999999...
    if cota < LIMITE_ESTIAGEM:
        return "Estiagem", "#eab308"
    if cota < LIMITE_ATENCAO:
        return "Normal", "#22c55e"
    if cota < LIMITE_ALTA:
        return "Atenção", "#f97316"
    return "Alta", "#ef4444"


def mascara_alagada(d, cota, conectada):
    agua = d["z"] < cota
    if conectada and d["rio"].any():
        rotulos, _ = ndimage.label(agua | d["rio"], structure=np.ones((3, 3)))
        ids = np.unique(rotulos[d["rio"]])
        agua = agua & np.isin(rotulos, ids[ids > 0])
    return agua


@st.cache_data(show_spinner=False, max_entries=200)
def agua_em_cache(chave_dados, cota, conectada, _d):
    """Máscara d'água por cota: voltar a uma cota já vista não recalcula."""
    return mascara_alagada(_d, cota, conectada)


def reduzir(grade, fator):
    """Amostra a grade só para o desenho 3D (os cálculos usam a grade completa)."""
    ny, nx = grade.shape
    lins = np.minimum(np.arange(0, ny - 1 + fator, fator), ny - 1)
    cols = np.minimum(np.arange(0, nx - 1 + fator, fator), nx - 1)
    return grade[np.ix_(lins, cols)]


def b64(arr):
    return base64.b64encode(arr.tobytes()).decode("ascii")


# ----------------------------------------------------------------------------
# Maquete em Three.js
# ----------------------------------------------------------------------------
HTML = r"""<!DOCTYPE html>
<html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<style>
html,body{margin:0;height:100%;overflow:hidden;font-family:system-ui,sans-serif}
body{display:flex;flex-direction:column;background:radial-gradient(ellipse at 50% 30%,#1e293b,#0b1120 70%)}
#ui{display:flex;flex-wrap:wrap;gap:6px;padding:8px;flex:none}
button{background:#1e293bdd;color:#e2e8f0;border:1px solid #334155;border-radius:8px;padding:6px 12px;cursor:pointer}
#cena{flex:1;min-height:0;overflow:hidden}
#cena canvas{display:block}
#erro{display:none;color:#fecaca;padding:20px;text-align:center}
@media (max-width:768px){
  #ui{gap:4px;padding:4px}
  button{flex:1 1 30%;padding:7px 4px;font-size:12px}
}
</style>
<script type="importmap">{"imports":{
"three":"https://cdn.jsdelivr.net/npm/three@0.160.0/build/three.module.js",
"three/addons/":"https://cdn.jsdelivr.net/npm/three@0.160.0/examples/jsm/"}}</script>
</head><body>
<div id="ui"><button id="iso">Perspectiva</button><button id="topo">Vista de topo</button><button id="norte">Vista do sul</button><button id="bBairros">Bairros</button><button id="bMarc">Marcadores</button><button id="bCasas">Casas 3D</button></div>
<div id="erro">Não foi possível carregar a maquete. Verifique a internet (Three.js vem do CDN jsdelivr) e se o WebGL está ativo.</div>
<div id="cena"></div>
<script>window.addEventListener('error',()=>{document.getElementById('erro').style.display='block'},true);</script>
<script type="module">
import * as THREE from 'three';
import {OrbitControls} from 'three/addons/controls/OrbitControls.js';

const D = __DADOS__;
const bytes = s => Uint8Array.from(atob(s), c => c.charCodeAt(0));
const Z = Float32Array.from(new Int16Array(bytes(D.z).buffer), v => v/100), RIO = bytes(D.rio), AGUA = bytes(D.agua), REF = bytes(D.base);
const {nx, ny, passo, cota, ex, ep} = D;
const DENTRO = bytes(D.dentro);
const cel = new Uint8Array((nx-1)*(ny-1));
for (let j=0;j<ny-1;j++) for (let i=0;i<nx-1;i++){ const k=j*nx+i;
  cel[j*(nx-1)+i] = DENTRO[k]+DENTRO[k+1]+DENTRO[k+nx]+DENTRO[k+nx+1] >= 2; }
const temCel = (i,j) => i>=0 && j>=0 && i<nx-1 && j<ny-1 && cel[j*(nx-1)+i];
const grupos = {bairros:new THREE.Group(), marc:new THREE.Group(), casas:new THREE.Group()};
const cena = document.getElementById('cena');
const larguraCena = () => Math.max(cena.clientWidth, 1), alturaCena = () => Math.max(cena.clientHeight, 1);
const MOVEL = innerWidth <= 768;
const W = (nx-1)*passo, H = (ny-1)*passo;
let zmin = Infinity; for (const v of Z) zmin = Math.min(zmin, v);
const Y = e => (e - zmin) * ex;
const BASE = -Math.max(W,H)*0.035;
const X = u => u - W/2, ZZ = v => v - H/2;          // u: leste, v: sul (metros)

// altura do terreno usando os mesmos triângulos da malha
function hTerr(u, v){
  const fx = Math.min(Math.max(u/passo,0), nx-1.001), fy = Math.min(Math.max(v/passo,0), ny-1.001);
  const i = Math.floor(fx), j = Math.floor(fy), a = fx-i, b = fy-j;
  const z00=Z[j*nx+i], z10=Z[j*nx+i+1], z01=Z[(j+1)*nx+i], z11=Z[(j+1)*nx+i+1];
  return Y(a+b<=1 ? z00+(z10-z00)*a+(z01-z00)*b : z11+(z01-z11)*(1-a)+(z10-z11)*(1-b));
}

const renderer = new THREE.WebGLRenderer({antialias:true, alpha:true});
renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
renderer.setSize(larguraCena(), alturaCena());
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFSoftShadowMap;
cena.appendChild(renderer.domElement);
const scene = new THREE.Scene();
for (const g of Object.values(grupos)) scene.add(g);
const R = Math.max(W,H);
const camera = new THREE.PerspectiveCamera(38, larguraCena()/alturaCena(), R/500, R*10);
const controls = new OrbitControls(camera, renderer.domElement);
controls.maxPolarAngle = Math.PI*0.48;

scene.add(new THREE.HemisphereLight(0xe0f2fe, 0x3f3a2e, 1.5));
const sol = new THREE.DirectionalLight(0xfff1dc, 2.2);
sol.position.set(-R*0.6, R*0.8, R*0.45);
sol.castShadow = true;
sol.shadow.mapSize.set(4096,4096);
Object.assign(sol.shadow.camera, {left:-R*0.75, right:R*0.75, top:R*0.75, bottom:-R*0.75, near:1, far:R*3});
sol.shadow.bias = -0.0004; sol.shadow.normalBias = 1.5;
scene.add(sol);

function malha(pos, col, mat, sombra=true){
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.Float32BufferAttribute(pos,3));
  if (col) g.setAttribute('color', new THREE.Float32BufferAttribute(col,3));
  g.computeVertexNormals();
  const m = new THREE.Mesh(g, mat || new THREE.MeshStandardMaterial({vertexColors:true, roughness:0.88, side:THREE.DoubleSide}));
  m.castShadow = sombra; m.receiveShadow = true; scene.add(m); return m;
}
function tri(P, C, a, b, c, cor){ P.push(...a,...b,...c); for(let k=0;k<3;k++) C.push(cor.r,cor.g,cor.b); }
const quad = (P,C,a,b,c,d,cor) => { tri(P,C,a,b,c,cor); tri(P,C,a,c,d,cor); };
const cor = h => new THREE.Color(h);

// ---------- terreno ----------
{
  const pos = new Float32Array(nx*ny*3), col = new Float32Array(nx*ny*3), idx = [];
  const grama = cor('#5f8f45'), mata = cor('#477a39'), varzea = cor('#8a9a5b'), leito = cor('#6b5b45'), c = new THREE.Color();
  for (let j=0;j<ny;j++) for (let i=0;i<nx;i++){
    const k=j*nx+i;
    pos.set([X(i*passo), Y(Z[k]), ZZ(j*passo)], k*3);
    const r = 0.5 + 0.5*Math.sin(i*0.21)*Math.cos(j*0.17) + 0.15*Math.sin((i*13+j*7)*1.7);
    if (RIO[k]) c.copy(leito);
    else c.copy(grama).lerp(mata, Math.min(Math.max(r,0),1)).lerp(varzea, Math.min(Math.max((D.varzea-Z[k])/2.5,0),1));
    col.set([c.r,c.g,c.b], k*3);
  }
  for (let j=0;j<ny-1;j++) for (let i=0;i<nx-1;i++){
    if (!temCel(i,j)) continue;
    const a=j*nx+i; idx.push(a, a+nx, a+1, a+1, a+nx, a+nx+1);
  }
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.BufferAttribute(pos,3));
  g.setAttribute('color', new THREE.BufferAttribute(col,3));
  g.setIndex(idx); g.computeVertexNormals();
  let mat = new THREE.MeshStandardMaterial({vertexColors:true, roughness:1});
  if (D.imagem){
    const uv = new Float32Array(nx*ny*2);
    for (let j=0;j<ny;j++) for (let i=0;i<nx;i++) uv.set([i/(nx-1)*D.ku, 1-j/(ny-1)*D.kv], (j*nx+i)*2);
    g.setAttribute('uv', new THREE.BufferAttribute(uv,2));
    const tex = new THREE.TextureLoader().load('data:image/jpeg;base64,'+D.imagem, ()=>desenhar());
    tex.colorSpace = THREE.SRGBColorSpace; tex.anisotropy = renderer.capabilities.getMaxAnisotropy();
    mat = new THREE.MeshStandardMaterial({map:tex, roughness:1});
  }
  const m = new THREE.Mesh(g, mat);
  m.receiveShadow = true; scene.add(m);
}

// ---------- laterais do bloco, no contorno urbano (e corte da água) ----------
{
  const P=[], C=[], Pa=[], Ca=[];
  const solo = cor('#7c5a3a'), rocha = cor('#4a3628'), azul = cor('#1565a8'), topo = cor('#d6c9a8');
  const ponto = (i,j) => [X(i*passo), Y(Z[j*nx+i]), ZZ(j*passo)];
  for (let j=0;j<ny-1;j++) for (let i=0;i<nx-1;i++){
    if (!temCel(i,j)) continue;
    const lados = [[temCel(i,j-1),[i,j],[i+1,j]], [temCel(i+1,j),[i+1,j],[i+1,j+1]],
                   [temCel(i,j+1),[i+1,j+1],[i,j+1]], [temCel(i-1,j),[i,j+1],[i,j]]];
    for (const [viz,p1,p2] of lados){
      if (viz) continue;
      const a=ponto(...p1), b=ponto(...p2), k=p1[1]*nx+p1[0], l=p2[1]*nx+p2[0];
      const am=[a[0],BASE*0.45,a[2]], bm=[b[0],BASE*0.45,b[2]];
      quad(P,C,a,b,bm,am,solo);
      quad(P,C,am,bm,[b[0],BASE,b[2]],[a[0],BASE,a[2]],rocha);
      quad(P,C,a,b,[b[0],b[1]-ex*0.15,b[2]],[a[0],a[1]-ex*0.15,a[2]],topo);
      if ((AGUA[k]||RIO[k]) && (AGUA[l]||RIO[l])){
        const na = AGUA[k]?cota:D.nivelRio, nb = AGUA[l]?cota:D.nivelRio;
        if (na>Z[k]+0.01 || nb>Z[l]+0.01)
          quad(Pa,Ca,[a[0],Math.max(Y(na),a[1]),a[2]],[b[0],Math.max(Y(nb),b[1]),b[2]],b,a,azul);
      }
    }
  }
  if (P.length) malha(P,C,null,false);
  if (Pa.length) malha(Pa,Ca,new THREE.MeshStandardMaterial({vertexColors:true,transparent:true,opacity:0.85,side:THREE.DoubleSide}),false);
}

// ---------- água ----------
function laminaDagua(mascara, nivel, hex, opac){
  const P=[], C=[], c=cor(hex);
  for (let j=0;j<ny-1;j++) for (let i=0;i<nx-1;i++){
    if (!temCel(i,j)) continue;
    const ids=[j*nx+i, (j+1)*nx+i, j*nx+i+1, (j+1)*nx+i+1];
    for (const t of [[0,1,2],[2,1,3]]){
      if (!t.some(q=>mascara[ids[q]])) continue;
      const v = t.map(q=>{ const k=ids[q], ii=k%nx, jj=Math.floor(k/nx);
        return [X(ii*passo), mascara[k] ? Y(nivel) : Math.min(Y(nivel), Y(Z[k])-ex*0.3), ZZ(jj*passo)]; });
      tri(P,C,v[0],v[1],v[2],c);
    }
  }
  if (P.length) malha(P,C,new THREE.MeshStandardMaterial({vertexColors:true,transparent:true,opacity:opac,
      roughness:0.18,metalness:0.15,depthWrite:false,side:THREE.DoubleSide}),false);
}
if (D.nivelRio !== null) laminaDagua(RIO, D.nivelRio + 0.04, '#0b3f75', 0.95);
laminaDagua(REF, cota, '#2f6f73', 0.6);                    // já baixo no nível de referência
laminaDagua(AGUA.map((v,k)=>v && !REF[k]), cota, '#1668b5', 0.72);   // acréscimo da cheia

// ---------- ruas ----------
{
  const P=[], C=[], asfalto=cor('#343a43'), rodovia=cor('#20242b'), faixa=cor('#facc15');
  function fita(pts, larg, c, alt){
    const L=[], Rr=[];
    for (let n=0;n<pts.length;n++){
      const a=pts[Math.max(n-1,0)], b=pts[Math.min(n+1,pts.length-1)];
      let dx=b[0]-a[0], dz=b[1]-a[1]; const m=Math.hypot(dx,dz)||1; dx/=m; dz/=m;
      for (const [s,arr] of [[1,L],[-1,Rr]]){
        const u=pts[n][0]-dz*s*larg/2, v=pts[n][1]+dx*s*larg/2;
        arr.push([X(u), Math.max(hTerr(u,v), hTerr(pts[n][0],pts[n][1]))+alt, ZZ(v)]);
      }
    }
    for (let n=0;n<pts.length-1;n++) quad(P,C,L[n],L[n+1],Rr[n+1],Rr[n],c);
  }
  for (const r of D.ruas){
    fita(r.p, r.br?18:r.w, r.br?rodovia:asfalto, r.br?1.6:1.2);
    if (r.br) fita(r.p, 1.8, faixa, 2.0);
  }
  if (P.length) malha(P,C,null,false);
}

// ---------- edificações ----------
{
  const P=[], C=[];
  const reboco=['#f1e4cd','#ead9c0','#f4efe4','#e3cfae'].map(cor);
  const telha=['#c85a32','#b84f2b','#d46a3f'].map(cor);
  const branco=cor('#f8fafc'), lajeBranca=cor('#dbe3ec'), molhado=cor('#3b82c4');
  D.predios.forEach((b,n)=>{
    const chao = Y(b.z), pe = Y(b.zmin)-1, topo = chao + b.h*ep;
    const par = b.g?branco.clone():reboco[n%4].clone(), tel = b.g?lajeBranca.clone():telha[n%3].clone();
    if (b.hit){ par.lerp(molhado,0.55); tel.lerp(molhado,0.3); }
    const pts = b.p.map(([u,v])=>[X(u),ZZ(v)]);
    for (let i=0;i<pts.length;i++){
      const a=pts[i], c=pts[(i+1)%pts.length];
      quad(P,C,[a[0],pe,a[1]],[c[0],pe,c[1]],[c[0],topo,c[1]],[a[0],topo,a[1]],par);
    }
    const faces = THREE.ShapeUtils.triangulateShape(pts.map(p=>new THREE.Vector2(p[0],p[1])), []);
    for (const f of faces) tri(P,C,...f.map(i=>[pts[i][0],topo,pts[i][1]]), b.r?par:tel);
    if (b.r){                                   // telhado de duas águas
      let q = b.r.map(([u,v])=>[X(u),ZZ(v)]);
      const d=(a,c)=>Math.hypot(a[0]-c[0],a[1]-c[1]);
      if (d(q[0],q[1]) < d(q[1],q[2])) q=[q[1],q[2],q[3],q[0]];
      const alt = topo + Math.min(d(q[1],q[2])*0.22, 2.8)*ep;
      const m1=[(q[0][0]+q[3][0])/2, alt, (q[0][1]+q[3][1])/2], m2=[(q[1][0]+q[2][0])/2, alt, (q[1][1]+q[2][1])/2];
      const v=q.map(p=>[p[0],topo+0.15,p[1]]);
      quad(P,C,v[0],v[1],m2,m1,tel); quad(P,C,v[2],v[3],m1,m2,tel);
      tri(P,C,v[1],v[2],m2,par); tri(P,C,v[3],v[0],m1,par);
    }
  });
  if (P.length) grupos.casas.add(malha(P,C));
}

// ---------- árvores ----------
if (D.arvores.length){
  const n=D.arvores.length, o=new THREE.Object3D();
  const troncos=new THREE.InstancedMesh(new THREE.CylinderGeometry(0.5,0.8,1,5), new THREE.MeshStandardMaterial({color:'#6b4a2f'}), n);
  const copas=new THREE.InstancedMesh(new THREE.IcosahedronGeometry(1,0), new THREE.MeshStandardMaterial({flatShading:true,roughness:1}), n);
  const tons=['#2f6b34','#3d7f3a','#24572c','#57923f'].map(cor);
  D.arvores.forEach(([u,v],i)=>{
    const y=hTerr(u,v), s=3.5+(i*7%10)*0.25;
    o.position.set(X(u), y+s*ep*0.25, ZZ(v)); o.scale.set(1.3, s*ep*0.5, 1.3); o.updateMatrix(); troncos.setMatrixAt(i,o.matrix);
    o.position.set(X(u), y+s*ep*0.75, ZZ(v)); o.scale.set(s, s*ep*0.45, s); o.updateMatrix(); copas.setMatrixAt(i,o.matrix);
    copas.setColorAt(i, tons[i%4]);
  });
  troncos.castShadow=copas.castShadow=true; copas.receiveShadow=true; scene.add(troncos,copas);
}

// ---------- rótulos: bairros e marcadores ----------
const rotulos = [];                                 // usados no controle de colisão
function placa(titulo, sub, corB, escala){
  const cv=document.createElement('canvas'), g=cv.getContext('2d');
  g.font='bold 40px system-ui';
  const larguraTexto = Math.max(g.measureText(titulo).width, MOVEL?0:200);
  if (sub) g.font='bold 34px system-ui';
  const larguraSub = sub && MOVEL ? g.measureText(sub).width : 0;
  cv.width=Math.ceil(Math.max(larguraTexto, larguraSub))+(MOVEL?20:48);
  cv.height=sub?(MOVEL?96:112):(MOVEL?52:64);
  const base = MOVEL?38:45, baseSub = MOVEL?80:93;
  g.fillStyle='rgba(15,23,42,0.88)'; g.beginPath(); g.roundRect(3,3,cv.width-6,cv.height-6,MOVEL?12:18); g.fill();
  g.strokeStyle=corB; g.lineWidth=MOVEL?3:5; g.stroke();
  g.textAlign='center'; g.fillStyle='#f8fafc'; g.font='bold 40px system-ui'; g.fillText(titulo,cv.width/2,base);
  if (sub){ g.fillStyle=corB; g.font='bold 34px system-ui'; g.fillText(sub,cv.width/2,baseSub); }
  const tex=new THREE.CanvasTexture(cv); tex.colorSpace=THREE.SRGBColorSpace;
  const s=new THREE.Sprite(new THREE.SpriteMaterial({map:tex, sizeAttenuation:false, depthTest:false}));
  s.scale.set(cv.width*escala, cv.height*escala, 1); s.center.set(0.5,0); s.renderOrder=10;
  s.userData={w:cv.width, h:cv.height, escala};
  return s;
}
const linha = (pts, c) => new THREE.Line(new THREE.BufferGeometry().setFromPoints(pts.map(p=>new THREE.Vector3(...p))),
    new THREE.LineBasicMaterial({color:c}));
D.bairros.forEach((b,n)=>{
  for (const l of b.l) grupos.bairros.add(linha(l.map(([u,v])=>[X(u), hTerr(u,v)+4, ZZ(v)]), '#fde047'));
  const y=hTerr(b.u,b.v), alto=y+R*(0.018+0.012*(n%3));
  const s=placa(b.nome, b.pct===null?'':b.pct+'% a mais alagado', b.pct>0?'#60a5fa':'#fde047', 0.00020);
  s.position.set(X(b.u),alto,ZZ(b.v));
  const haste=linha([[X(b.u),y,ZZ(b.v)],[X(b.u),alto,ZZ(b.v)]], '#fde047');
  grupos.bairros.add(haste, s);
  rotulos.push({s, haste, grupo:grupos.bairros, fonte:11, peso:b.pct||0});
});
D.pontos.forEach((m,n)=>{
  const y=hTerr(m.u,m.v), alto=y+R*(0.07+0.022*(n%3)), c={ALAGADO:'#ef4444',BAIXADA:'#eab308',SEGURO:'#22c55e'}[m.situacao];
  const bola=new THREE.Mesh(new THREE.SphereGeometry(R*0.004,16,12), new THREE.MeshBasicMaterial({color:c}));
  bola.position.set(X(m.u),y+R*0.003,ZZ(m.v));
  const s=placa(m.nome, m.situacao, c, 0.00024); s.position.set(X(m.u),alto,ZZ(m.v));
  const haste=linha([[X(m.u),y,ZZ(m.v)],[X(m.u),alto,ZZ(m.v)]], '#e2e8f0');
  grupos.marc.add(haste, bola, s);
  rotulos.push({s, haste, grupo:grupos.marc, fonte:12, peso:1000});   // marcadores têm prioridade
});
rotulos.sort((a,b)=>b.peso-a.peso);

// Só em tela estreita: tamanho fixo em pixels e esconde o que colidir (aproximar o zoom revela)
function organizarRotulos(){
  const w=larguraCena(), h=alturaCena();
  const k = 2*Math.tan(THREE.MathUtils.degToRad(camera.fov/2));
  const ocupadas=[], p=new THREE.Vector3();
  camera.updateMatrixWorld();
  for (const r of rotulos){
    const {s, haste} = r, u=s.userData;
    if (w > 768){                                   // tela larga: aparência original
      s.scale.set(u.w*u.escala, u.h*u.escala, 1); s.center.x=0.5; s.visible=haste.visible=true; continue;
    }
    const esc = r.fonte/40*k/h;
    s.scale.set(u.w*esc, u.h*esc, 1);
    if (!r.grupo.visible) continue;
    p.copy(s.position).project(camera);
    const lw=u.w*r.fonte/40, lh=u.h*r.fonte/40;
    const ax=(p.x+1)/2*w, y=(1-p.y)/2*h - lh;
    const x=(ax>=0 && ax<=w) ? Math.min(Math.max(ax-lw/2,2), w-lw-2) : ax-lw/2;   // não corta na borda
    s.center.x=(ax-x)/lw;
    const cabe = p.z>-1 && p.z<1 && !ocupadas.some(o=>
      x<o[0]+o[2]+3 && x+lw+3>o[0] && y<o[1]+o[3]+3 && y+lh+3>o[1]);
    s.visible=haste.visible=cabe;
    if (cabe) ocupadas.push([x,y,lw,lh]);
  }
}
for (const [id,g] of [['bBairros',grupos.bairros],['bMarc',grupos.marc],['bCasas',grupos.casas]])
  document.getElementById(id).onclick=()=>{ g.visible=!g.visible; renderer.shadowMap.needsUpdate=true; desenhar(); };

// ---------- câmera (mantida entre mudanças do slider) ----------
const desenhar = () => { organizarRotulos(); renderer.render(scene,camera); };
const vistas = {iso:[0.48,0.85,1.08], topo:[0,1.75,0.001], norte:[0,0.55,1.5]};
function vista(nome){
  const v=vistas[nome], f=R*(innerWidth<=768 ? Math.max(1.4, 1.4/camera.aspect) : 1);   // afasta no celular
  controls.target.set(0,0,0); camera.position.set(v[0]*f,v[1]*f,v[2]*f); controls.update(); desenhar();
}
for (const n in vistas) document.getElementById(n).onclick=()=>vista(n);
vista('iso');
try{
  const s=JSON.parse(sessionStorage.getItem('cam_humaita_v2'));
  if (s){ camera.position.fromArray(s.p); controls.target.fromArray(s.t); controls.update(); }
}catch(e){}
controls.addEventListener('change',()=>{ desenhar();
  try{ sessionStorage.setItem('cam_humaita_v2', JSON.stringify({p:camera.position.toArray(), t:controls.target.toArray()})); }catch(e){} });
new ResizeObserver(()=>{ camera.aspect=larguraCena()/alturaCena(); camera.updateProjectionMatrix();
  renderer.setSize(larguraCena(), alturaCena()); desenhar(); }).observe(cena);
desenhar();
</script></body></html>
"""


# ----------------------------------------------------------------------------
# Interface
# ----------------------------------------------------------------------------
def main():
    faltando = [a.name for a in (ARQ_DEM, ARQ_PREDIOS, ARQ_RUAS) if not a.exists()]
    if faltando:
        st.error(f"Arquivos não encontrados em {PASTA}: {', '.join(faltando)}")
        st.stop()

    with st.sidebar:
        st.header("Dinâmica Fluvial do Rio Madeira")
        st.session_state.setdefault("cota_regua", 15.0)
        cota_regua = st.slider(
            "Cota do Rio Madeira (m)",
            min_value=10.0,
            max_value=26.0,
            step=0.1,
            format="%.1f m",
            key="cota_regua",
        )
        for rotulo, valor in CENARIOS.items():
            st.button(
                rotulo,
                on_click=st.session_state.update,
                kwargs={"cota_regua": valor},
                use_container_width=True,
            )
        legenda_mde = st.empty()  # preenchida depois de ler a calibração
        conectada = st.checkbox(
            "Só água conectada ao rio",
            value=True,
            help="Ignora depressões isoladas sem ligação superficial com o rio.",
        )
        altura_view = st.slider(
            "Altura da visualização (px)",
            500,
            1000,
            700,
            50,
            help="No celular, a altura se ajusta sozinha à tela.",
        )
        visual = st.radio(
            "Aparência do terreno", ["Satélite (fiel)", "Maquete ilustrada"]
        )
        satelite = visual.startswith("Satélite")
        ruas_on = (
            st.checkbox("Desenhar ruas por cima", value=False) if satelite else True
        )
        leve = st.checkbox(
            "Mapa 3D leve (mais rápido)",
            value=True,
            help="Reduz a malha e a imagem enviadas ao navegador. Os cálculos não mudam.",
        )
        with st.expander("Aparência e recorte"):
            offset = st.slider(
                "Calibração zero da régua (m)",
                min_value=30.0,
                max_value=35.0,
                value=OFFSET_REGUA_MDE,
                step=0.1,
                help="Altitude no MDE que corresponde a 0 m na régua. Menor valor = menos água.",
            )
            ex = st.slider("Exagero vertical do relevo", 1.0, 10.0, 2.5, 0.5)
            ep = st.slider("Escala de altura de casas e árvores", 1.0, 4.0, 1.25, 0.25)
            faixa_rio = st.slider(
                "Faixa do rio visível junto à orla (m)", 0, 800, 250, 50
            )
            zoom = st.select_slider("Detalhe do satélite (zoom)", [15, 16, 17, 18], 17)
            sigma = st.slider("Suavização do relevo", 0.4, 2.5, 1.0, 0.1)
            limiar = st.slider("Área mínima de prédio/galpão (m²)", 100, 800, 250, 25)
        cota_mde = cota_regua + offset
        legenda_mde.caption(f"Altitude equivalente no terreno (MDE): {cota_mde:.1f} m")

    try:
        chave = assinatura(
            ARQ_DEM, ARQ_PREDIOS, ARQ_RUAS, ARQ_VERDE, ARQ_RIO, ARQ_LIMITE, ARQ_BAIRROS
        )
        d = preparar(chave, faixa_rio, sigma, limiar)
    except Exception as erro:
        st.error(f"Falha ao processar os dados: {erro}")
        st.stop()

    x0, y1, passo = d["x0"], d["y1"], d["passo"]
    nx, ny = d["nx"], d["ny"]
    avisos = list(d["avisos"])  # exibidos juntos em "Detalhes técnicos"

    # Marcadores: arquivo opcional > estimativa automática > edição manual
    base = pd.DataFrame(d["pontos_auto"])
    if ARQ_PONTOS.exists():
        pts = ler_vetor(ARQ_PONTOS, ["Point", "MultiPoint"])
        if len(pts) and "nome" in pts.columns:
            base = pd.DataFrame(
                {
                    "nome": pts["nome"],
                    "E": pts.geometry.x.round(),
                    "N": pts.geometry.y.round(),
                    "origem": "arquivo",
                }
            )
    with st.sidebar.expander("Marcadores (ajuste E/N pelo QGIS)"):
        tabela = st.data_editor(base, num_rows="dynamic", hide_index=True, key="pontos")
    st.sidebar.info(
        "Simulação visual educativa baseada em modelo digital de elevação, complementar "
        "aos boletins oficiais da ANA e da Defesa Civil de Humaitá."
    )

    agua = agua_em_cache((chave, faixa_rio, sigma, limiar), cota_mde, conectada, d)
    agua_ref = agua_em_cache(
        (chave, faixa_rio, sigma, limiar),
        COTA_REFERENCIA + offset,
        conectada,
        d,
    )
    submersa = agua & ~d["rio"] & d["cidade"]  # tudo o que o modelo cobre nesta cota
    base_agua = submersa & agua_ref  # já coberto no nível de referência
    inundada = submersa & ~agua_ref  # acréscimo em relação ao normal
    acima_ref = round(cota_regua, 1) > COTA_REFERENCIA
    ref_txt = f"{COTA_REFERENCIA:g}".replace(".", ",")

    # % alagado por bairro
    bairros, linhas_tabela = [], []
    for b in d["bairros"]:
        m, pct_b = b["_m"], None
        if m is not None:
            terra = m & ~d["rio"]
            if terra.any():
                pct_b = round(
                    100 * float((inundada & terra).sum()) / float(terra.sum())
                )
                linhas_tabela.append(
                    {
                        "Bairro": b["nome"],
                        f"Além de {ref_txt} m (%)": pct_b,
                        f"Além de {ref_txt} m (ha)": round(
                            (inundada & terra).sum() * passo * passo / 1e4, 1
                        ),
                        f"Já baixo aos {ref_txt} m (ha)": round(
                            (agua_ref & terra & d["cidade"]).sum() * passo * passo / 1e4, 1
                        ),
                    }
                )
        item = {k: v for k, v in b.items() if k != "_m"}
        item["pct"] = pct_b
        bairros.append(item)

    imagem, credito = (
        None,
        f"Limite: {d['fonte_limite']} · Bairros: {d['fonte_bairros']}",
    )
    if satelite:
        try:
            local = ARQ_IMAGEM.stat().st_mtime if ARQ_IMAGEM.exists() else 0
            imagem = imagem_satelite(
                x0,
                y1 - (ny - 1) * passo,
                x0 + (nx - 1) * passo,
                y1,
                zoom,
                local,
                lado_max=2048 if leve else 4096,
            )
            credito += " · Imagem: " + (
                "imagem_humaita.tif" if local else "Esri, Maxar, Earthstar Geographics"
            )
        except Exception as erro:
            avisos.append(
                f"Imagem de satélite indisponível ({erro}). Mostrando a maquete ilustrada."
            )
    hectares = inundada.sum() * passo * passo / 10_000
    hectares_base = base_agua.sum() * passo * passo / 10_000

    def teste_molhado(mascara, cota):
        """Devolve uma função que diz se cada ponto fica submerso na cota (MDE)."""
        perto = ndimage.binary_dilation(mascara) if conectada else None

        def molhado(xs, ys):
            col = np.clip(np.rint((np.asarray(xs) - x0) / passo).astype(int), 0, nx - 1)
            lin = np.clip(np.rint((y1 - np.asarray(ys)) / passo).astype(int), 0, ny - 1)
            cotas = amostrar(d["z"], x0, y1, passo, xs, ys)
            return (cotas < cota) & (perto[lin, col] if conectada else True)

        return molhado

    molhado = teste_molhado(agua, cota_mde)
    molhado_ref = teste_molhado(agua_ref, COTA_REFERENCIA + offset)

    predios, atingidos, ja_baixas = [], 0, 0
    if d["predios"]:
        todos = np.vstack([p["_xy"] for p in d["predios"]])
        estado = molhado(todos[:, 0], todos[:, 1])
        estado_ref = molhado_ref(todos[:, 0], todos[:, 1])
        cortes = np.cumsum([len(p["_xy"]) for p in d["predios"]])[:-1]
        for p, e, e_ref in zip(
            d["predios"], np.split(estado, cortes), np.split(estado_ref, cortes)
        ):
            molhada, baixa = bool(e.any()), bool(e_ref.any())
            atingidos += molhada and not baixa
            ja_baixas += molhada and baixa
            # acima da referência, a edificação baixa também está alagada no desenho
            hit = molhada and (acima_ref or not baixa)
            item = {k: v for k, v in p.items() if k != "_xy"}
            item["hit"] = hit
            predios.append(item)

    pontos, fora = [], []
    for _, r in tabela.dropna(subset=["nome", "E", "N"]).iterrows():
        u, v = float(r["E"]) - x0, y1 - float(r["N"])
        if not (0 <= u <= (nx - 1) * passo and 0 <= v <= (ny - 1) * passo):
            fora.append(str(r["nome"]))
            continue
        molhada = bool(molhado([r["E"]], [r["N"]])[0])
        baixa = bool(molhado_ref([r["E"]], [r["N"]])[0])
        # nunca mostra SEGURO para um ponto que o modelo cobre de água
        if not molhada:
            situacao = "SEGURO"
        elif baixa and not acima_ref:
            situacao = "BAIXADA"
        else:
            situacao = "ALAGADO"
        pontos.append(
            {
                "nome": str(r["nome"]),
                "u": u,
                "v": v,
                "situacao": situacao,
            }
        )

    risco, cor_risco = classificar(cota_regua)
    st.markdown("### Dinâmica Fluvial do Rio Madeira – Humaitá/AM")
    pct = 100 * atingidos / len(predios) if predios else 0
    cota_txt = f"{cota_regua:.1f}".replace(".", ",")
    def br(valor):
        return f"{valor:,.1f}".replace(",", "X").replace(".", ",").replace("X", ".")
    st.markdown(
        f"""<div class="kpis">
<div class="kpi"><small>Cota atual</small><b>{cota_txt} m</b></div>
<div class="kpi"><small>Classificação de risco (régua)</small><b style="color:{cor_risco}">{risco}</b></div>
<div class="kpi"><small>Área alagada além do nível de {ref_txt} m</small><b>{br(hectares)} ha</b> <small>Fora da conta: {br(hectares_base)} ha de água/várzea já no nível de referência</small></div>
<div class="kpi"><small>Edificações atingidas além do nível de {ref_txt} m</small><b>{atingidos}</b> <small>{br(pct)}% de {len(predios)} · Fora da conta: {ja_baixas} em terreno já baixo no modelo</small></div>
</div>""",
        unsafe_allow_html=True,
    )

    # Malha do desenho: metade da resolução no modo leve (só em grades grandes)
    fator = 2 if leve and max(nx, ny) > 300 else 1
    relevo = reduzir(d["z"], fator)
    ny3, nx3 = relevo.shape
    dados = {
        "nx": nx3,
        "ny": ny3,
        "passo": passo * fator,
        # mantém a imagem de satélite alinhada quando a malha reduzida passa um pouco da borda
        "ku": (nx3 - 1) * fator / (nx - 1),
        "kv": (ny3 - 1) * fator / (ny - 1),
        "cota": cota_mde,
        "varzea": offset + 13.5,
        "ex": ex,
        "ep": ep,
        "nivelRio": d["nivel_rio"],
        "z": b64(np.rint(relevo * 100).astype("<i2")),  # centímetros
        "rio": b64(reduzir(d["rio"], fator).astype("uint8")),
        "agua": b64(reduzir(submersa, fator).astype("uint8")),
        "base": b64(reduzir(base_agua, fator).astype("uint8")),
        "dentro": b64(reduzir(d["dentro"], fator).astype("uint8")),
        "imagem": imagem,
        "bairros": bairros,
        "predios": predios,
        "ruas": d["ruas"] if ruas_on else [],
        "arvores": [] if imagem else d["arvores"],
        "pontos": pontos,
    }
    conteudo = json.dumps(dados, ensure_ascii=False, separators=(",", ":")).replace(
        "</", "<\\/"
    )
    components.html(HTML.replace("__DADOS__", conteudo), height=altura_view)

    st.caption(
        "Girar: arraste (1 dedo) · Zoom: pinça ou scroll · Mover: 2 dedos ou botão direito. "
        "N ↑ na vista de topo · relevo com exagero vertical."
    )
    st.caption(
        f"Verde-azulado no mapa: água ou terreno já baixo no modelo aos {ref_txt} m. "
        "Azul: acréscimo acima desse nível. As faixas de risco seguem a cota da régua."
    )
    st.caption(credito)
    st.caption(
        f"Lidos: {len(d['ruas'])} trechos de rua e {len(predios)} edificações mapeadas no OSM. "
        "Casas não mapeadas não entram na contagem."
    )
    nomes = {b["nome"].strip().casefold() for b in d["bairros"]}
    faltam = [n for n in BAIRROS_REFERENCIA if n.casefold() not in nomes]
    if linhas_tabela:
        st.markdown("#### Alagamento por bairro")
        st.dataframe(
            pd.DataFrame(linhas_tabela).sort_values(f"Além de {ref_txt} m (%)", ascending=False),
            hide_index=True,
        )

    notas = []
    if faltam:
        notas.append(
            f"{len(nomes)} bairros exibidos ({d['fonte_bairros']}). Conferir se faltam: "
            + ", ".join(faltam)
        )
    if fora:
        avisos.append("Marcadores fora do recorte: " + ", ".join(fora))
    if d["nivel_rio"] is None:
        notas.append(
            "Rio não detectado no MDE. Exporte o polígono do Rio Madeira como rio_humaita.geojson."
        )
    if avisos or notas:
        with st.expander("Detalhes técnicos dos dados"):
            for aviso in avisos:
                st.warning(aviso)
            for nota in notas:
                st.info(nota)

    st.caption(
        "Modelo didático de inundação por cota (sem hidráulica). O Copernicus DEM é um modelo de superfície "
        "(inclui copas e telhados) e suas cotas não equivalem à leitura da régua do rio. "
        "Árvores são ilustrativas quando não há areas_verdes.geojson. Não usar para decisões de Defesa Civil."
    )


def sobre():
    st.markdown(
        """
## Sobre o projeto

Dinâmica Fluvial do Rio Madeira – Humaitá/AM: simulador 3D interativo da área urbana para visualizar cenários de estiagem e de cheia.

### Objetivo geral
Mostrar, de forma visual e acessível, como o nível do Rio Madeira, da estiagem à cheia, se relaciona com a cidade.

### Objetivos específicos
- Representar o relevo, os bairros, as ruas e as edificações da área urbana em 3D.
- Simular a lâmina d'água em cotas de 10 a 26 m na régua (cerca de 42 a 58 m no terreno, com a calibração padrão).
- Estimar a área submersa e as edificações atingidas em cada cenário.
- Apoiar o ensino, a pesquisa e o diálogo sobre áreas de risco no município.

### Dados utilizados
- Relevo: Copernicus DEM (30 m)
- Edificações e ruas: OpenStreetMap
- Bairros e limite urbano: IBGE, Censo 2022
- Imagem de satélite: Esri World Imagery

### Ferramentas
Python, Streamlit, QGIS, GeoPandas, Rasterio e Three.js.

### Limitações
É um modelo didático: considera apenas a cota do terreno, sem cálculo hidráulico.
Não substitui os alertas e mapas oficiais da Defesa Civil.

---
**Feito por Eduardo Batista**, graduando em Engenharia Agronômica (UFAM, Humaitá).
[Meu portfólio](https://eduardobatista-glitch.github.io/portfolio_/)

[Meu GitHub](https://github.com/eduardobatista-glitch)
"""
    )


st.sidebar.markdown(
    "Feito por **Eduardo Batista**  \n[Meu portfólio](https://eduardobatista-glitch.github.io/portfolio_/)"
)
st.markdown(
    '<div class="aviso-controles"> Os controles da cota do rio ficam no menu do canto '
    "superior esquerdo (<b>&gt;&gt;</b>).</div>",
    unsafe_allow_html=True,
)
st.markdown(
    "Este simulador 3D ajuda a visualizar a variação do Rio Madeira, da estiagem à cheia, e seus possíveis "
    "efeitos nas ruas, casas e bairros de Humaitá, transformando números abstratos (como a cota do rio em metros) "
    "em uma imagem clara e fácil de entender."
)
aba_simulador, aba_sobre = st.tabs(["Simulador", "Sobre o projeto"])
with aba_sobre:
    sobre()
with aba_simulador:
    main()
