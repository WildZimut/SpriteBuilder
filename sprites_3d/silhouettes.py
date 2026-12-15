"""Modèle 3D construit directement à partir des dessins, sans IA.

Principe : la silhouette de face est « gonflée » comme un coussin. Chaque point
de son squelette porte une boule dont le rayon est la demi-largeur locale du
dessin : un bras devient un cylindre, une tête une boule, un torse un volume
arrondi. Le dessin de face est ensuite plaqué tel quel sur l'avant, et le dessin
de dos (ou, à défaut, le dessin de face) sur l'arrière.

Tout tourne sur processeur en quelques secondes.

    python silhouettes.py face.png --dos dos.png --sorties sorties_3d

Repère de sortie : personnage face à +Z, y vers le haut, pieds à y = 0.
"""
from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage as ndi

import postraitement as pp

SEUIL_ALPHA = 8


def charger(chemin: Path, nettoyer: bool = True) -> np.ndarray:
    """PNG détouré -> RGBA recadré sur le personnage."""
    rgba = np.array(Image.open(chemin).convert("RGBA"))
    if nettoyer:
        from sprites_vers_3d import nettoyer_sprite
        rgba = nettoyer_sprite(rgba)
    ys, xs = np.nonzero(rgba[..., 3] > SEUIL_ALPHA)
    if len(ys) == 0:
        raise ValueError(f"{chemin} : image entièrement transparente")
    return rgba[ys.min(): ys.max() + 1, xs.min(): xs.max() + 1]


def detourer_fond_blanc(rgb: np.ndarray, seuil: int = 45) -> np.ndarray:
    """Image sur fond blanc -> RGBA ; ombres grises au sol et objets détachés retirés."""
    img = rgb.astype(np.int16)
    ecart = (255 - img).max(axis=2)
    sat = img.max(axis=2) - img.min(axis=2)
    m = ~((ecart < seuil) | ((sat < 25) & (ecart < 100)))
    # ouverture : retire les traits fins détachés (lames, reflets, contours isolés)
    m = ndi.binary_opening(m, structure=np.ones((3, 3), bool), iterations=2)
    etiquettes, n = ndi.label(m)
    if n:
        tailles = ndi.sum(m, etiquettes, range(1, n + 1))
        m = ndi.binary_fill_holes(etiquettes == 1 + int(np.argmax(tailles)))
    return np.dstack([rgb, m.astype(np.uint8) * 255])


def decouper_planche(chemin: Path) -> dict:
    """Planche 2 x 2 sur fond blanc : face | dos / côté (regard à droite) | côté (regard à gauche)."""
    img = np.array(Image.open(chemin).convert("RGBA"))
    H, W = img.shape[:2]
    vues = {}
    for nom, (r, c) in zip(("face", "dos", "cote_g", "cote_d"), ((0, 0), (0, 1), (1, 0), (1, 1))):
        bloc = img[r * H // 2:(r + 1) * H // 2, c * W // 2:(c + 1) * W // 2]
        if (bloc[..., 3] < 250).mean() > 0.05:      # déjà détourée
            rgba = bloc
        else:
            rgba = detourer_fond_blanc(bloc[..., :3])
        vues[nom] = charger_tableau(rgba)
    return vues


def charger_tableau(rgba: np.ndarray) -> np.ndarray:
    """RGBA déjà en mémoire -> recadré sur le personnage."""
    ys, xs = np.nonzero(rgba[..., 3] > SEUIL_ALPHA)
    return rgba[ys.min(): ys.max() + 1, xs.min(): xs.max() + 1]


def masque_propre(rgba: np.ndarray) -> np.ndarray:
    """Pixels opaques : plus grand morceau, trous bouchés."""
    m = rgba[..., 3] > 127
    etiquettes, n = ndi.label(m)
    if n > 1:
        tailles = ndi.sum(m, etiquettes, range(1, n + 1))
        m = etiquettes == (1 + int(np.argmax(tailles)))
    return ndi.binary_fill_holes(m)


def gonfler(masque: np.ndarray) -> np.ndarray:
    """Demi-épaisseur (en pixels) en chaque pixel de la silhouette.

    Union des boules posées sur le squelette : h(p) = max sqrt(r² - |p - q|²).
    """
    from skimage.morphology import medial_axis

    m = np.pad(masque, 1)
    squelette, dist = medial_axis(m, return_distance=True)
    h2 = np.zeros(m.shape, dtype=np.float32)
    ys, xs = np.nonzero(squelette)
    for y, x, r in zip(ys, xs, dist[ys, xs]):
        k = int(np.ceil(r))
        y0, y1 = max(y - k, 0), min(y + k + 1, m.shape[0])
        x0, x1 = max(x - k, 0), min(x + k + 1, m.shape[1])
        yy, xx = np.ogrid[y0 - y: y1 - y, x0 - x: x1 - x]
        np.maximum(h2[y0:y1, x0:x1], r * r - yy * yy - xx * xx, out=h2[y0:y1, x0:x1])
    h = np.sqrt(np.maximum(h2, 0.0)) * m
    return h[1:-1, 1:-1]


def sculpter(masque: np.ndarray, epaisseur: float = 0.8, plafond: float = 0.0,
             lissage: float = 1.0):
    """Silhouette -> (sommets, faces) en pixels de la grille : x droite, y haut, z avant."""
    import mcubes

    h = gonfler(masque) * epaisseur
    if plafond > 0:                       # écrase doucement les parties trop épaisses
        h = plafond * np.tanh(h / plafond)
    dehors = ndi.distance_transform_edt(~masque).astype(np.float32)
    h = np.where(masque, h, -dehors)
    marge = 3
    h = np.pad(h, marge, constant_values=-marge)
    nz = int(np.ceil(h.max())) + marge
    z = np.arange(-nz, nz + 1, dtype=np.float32)
    champ = h[:, :, None] - np.abs(z)[None, None, :]
    if lissage > 0:
        champ = ndi.gaussian_filter(champ, lissage)
    sommets, faces = mcubes.marching_cubes(champ, 0.0)
    haut = masque.shape[0]
    x = sommets[:, 1] - marge
    y = haut - (sommets[:, 0] - marge)
    zz = sommets[:, 2] - nz
    sommets = np.stack([x, y, zz], axis=1).astype(np.float32)
    return sommets, _orienter(sommets, faces.astype(np.int64))


def _remplie(rgba: np.ndarray, marge: int = 6) -> np.ndarray:
    """Couleurs du dessin étendues hors de la silhouette (évite les liserés)."""
    sur = ndi.binary_erosion(rgba[..., 3] > 200, iterations=marge)
    if not sur.any():
        sur = rgba[..., 3] > SEUIL_ALPHA
    idx = ndi.distance_transform_edt(~sur, return_distances=False, return_indices=True)
    return rgba[..., :3][idx[0], idx[1]].astype(np.float32)


@dataclass
class Peintre:
    """Donne la couleur d'un point de la surface à partir des dessins."""
    face: np.ndarray                 # (H, W, 3) dessin de face, couleurs étendues
    dos: np.ndarray                  # (H, W, 3) dessin de dos, déjà remis dans le sens du modèle
    px_par_m: float                  # pixels du dessin par mètre
    x0: float                        # colonne du dessin correspondant à x = 0
    fondu: float = 0.25              # largeur du fondu face/dos sur les flancs

    def peindre(self, pos: np.ndarray, normales: np.ndarray) -> np.ndarray:
        h = self.face.shape[0]
        col = pos[:, 0] * self.px_par_m + self.x0 - 0.5
        lig = h - pos[:, 1] * self.px_par_m - 0.5
        coords = np.stack([lig, col])
        lire = lambda img: np.stack(
            [ndi.map_coordinates(img[..., c], coords, order=1, mode="nearest")
             for c in range(3)], axis=1)
        t = np.clip(normales[:, 2] / self.fondu * 0.5 + 0.5, 0.0, 1.0)[:, None]
        t = t * t * (3 - 2 * t)
        return lire(self.face) * t + lire(self.dos) * (1 - t)


def aligner_dos(dos: np.ndarray, forme) -> np.ndarray:
    """Dessin de dos -> même cadre que la face, retourné gauche-droite."""
    h, w = forme
    img = Image.fromarray(dos).resize((w, h), Image.LANCZOS)
    return np.array(img)[:, ::-1]


def construire(face: np.ndarray, dos: np.ndarray | None, nom: str, dossier: Path,
               opt: pp.Options | None = None, epaisseur: float = 0.8,
               plafond_m: float = 0.18, grille: int = 320) -> pp.Resultat:
    import trimesh
    from trimesh.visual.material import PBRMaterial
    from trimesh.visual.texture import TextureVisuals

    opt = opt or pp.Options()
    nom = pp.nom_sur(nom)
    dossier.mkdir(parents=True, exist_ok=True)
    res = pp.Resultat()

    haut, large = face.shape[:2]
    r = min(1.0, grille / haut)
    petit = np.array(Image.fromarray(face).resize(
        (max(1, round(large * r)), max(1, round(haut * r))), Image.LANCZOS))
    masque = masque_propre(petit)
    m_par_px = opt.hauteur / masque.shape[0]            # mètre par pixel de grille
    sommets, faces = sculpter(masque, epaisseur, plafond_m / m_par_px)
    sommets[:, 0] -= masque.shape[1] / 2
    sommets *= m_par_px

    maillage = trimesh.Trimesh(sommets, faces, process=False)
    pp.lisser(maillage, opt.lissage)
    s2, f2 = pp.decimer(np.asarray(maillage.vertices, dtype=np.float32),
                        np.asarray(maillage.faces), opt.faces)
    s2, f2 = pp.retirer_triangles_plats(s2, f2)
    n2 = pp.normales_sommets(s2, f2)
    vmap, f3, uvs = pp.deplier(s2, f2, opt.texture)
    s3, n3 = s2[vmap], n2[vmap]

    if dos is None:
        res.avertissements.append("pas de dessin de dos : la face est reprise à l'arrière")
        dos_aligne = face
    else:
        dos_aligne = aligner_dos(dos, (haut, large))
    peintre = Peintre(_remplie(face), _remplie(dos_aligne),
                      px_par_m=haut / opt.hauteur, x0=large / 2)
    texture = pp.cuire_texture(s3, f3, uvs, None, None, opt.texture, None, peintre, n3)

    # recalage final : hauteur exacte, pieds au sol
    facteur, decalage = pp.calage_echelle(s3, opt.hauteur)
    s3 = (s3 * facteur + decalage).astype(np.float32)
    res.sommets, res.faces = len(s3), len(f3)

    chemin_tex = dossier / f"{nom}_texture.png"
    texture.save(chemin_tex)
    res.fichiers.append(chemin_tex.name)
    final = trimesh.Trimesh(
        vertices=s3, faces=f3, vertex_normals=n3, process=False,
        visual=TextureVisuals(uv=uvs, material=PBRMaterial(
            baseColorTexture=texture, metallicFactor=0.0, roughnessFactor=1.0)))
    chemin_glb = dossier / f"{nom}.glb"
    final.export(str(chemin_glb))
    res.fichiers.append(chemin_glb.name)
    res.fichiers.append(pp.ecrire_obj_zip(dossier, nom, s3, n3, uvs, f3, texture).name)
    if opt.fbx:
        erreur = pp.ecrire_fbx(chemin_glb, dossier / f"{nom}.fbx", nom)
        if erreur:
            res.avertissements.append(erreur)
        else:
            res.fichiers.append(f"{nom}.fbx")
    return res


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Dessins -> modèle 3D, sans IA.")
    p.add_argument("face", type=Path, nargs="?",
                   help="dessin de face détouré (PNG transparent)")
    p.add_argument("--planche", type=Path,
                   help="planche 2x2 sur fond blanc : face, dos / côté regard à droite, côté regard à gauche")
    p.add_argument("--dos", type=Path, help="dessin de dos détouré, même pose")
    p.add_argument("--cote-g", type=Path, help="vue de côté, personnage regardant vers la droite")
    p.add_argument("--cote-d", type=Path, help="vue de côté, personnage regardant vers la gauche")
    p.add_argument("--sorties", type=Path, default=Path("sorties_3d"))
    p.add_argument("--nom", help="nom du modèle (défaut : nom du fichier)")
    p.add_argument("--epaisseur", type=float, default=0.8,
                   help="sans vue de côté : 1 = aussi épais que large, 0.5 = deux fois plus plat")
    p.add_argument("--plafond", type=float, default=0.18,
                   help="sans vue de côté : demi-épaisseur maximale en mètres (0 = sans limite)")
    p.add_argument("--faces", type=int, default=25000)
    p.add_argument("--texture", type=int, default=2048)
    p.add_argument("--hauteur", type=float, default=1.8)
    p.add_argument("--sans-nettoyage", action="store_true")
    p.add_argument("--sans-fbx", action="store_true")
    a = p.parse_args(argv)
    opt = pp.Options(faces=a.faces, texture=a.texture, hauteur=a.hauteur, fbx=not a.sans_fbx)
    lire = lambda c: charger(c, not a.sans_nettoyage) if c else None
    if a.planche:
        v = decouper_planche(a.planche)
        nom = a.nom or a.planche.stem
    elif a.face:
        v = {"face": lire(a.face), "dos": lire(a.dos), "cote_g": lire(a.cote_g),
             "cote_d": lire(a.cote_d)}
        nom = a.nom or a.face.stem
    else:
        p.error("donne un dessin de face ou --planche")
    dossier = a.sorties / pp.nom_sur(nom)
    if v["cote_g"] is not None or v["cote_d"] is not None:
        if v["cote_g"] is None:                 # une seule vue de côté : on la retourne
            v["cote_g"] = v["cote_d"][:, ::-1].copy()
        res = construire_vues(v["face"], v["dos"], v["cote_g"], v["cote_d"], nom, dossier, opt)
    else:
        res = construire(v["face"], v["dos"], nom, dossier, opt, a.epaisseur, a.plafond)
    print(f"{res.sommets} sommets, {res.faces} faces ; fichiers : {', '.join(res.fichiers)}")
    for av in res.avertissements:
        print(f"  ! {av}")
    return 0




# --------------------------------------------------------------------------
# Version 4 vues : face, dos, côté gauche, côté droit
# --------------------------------------------------------------------------
# cote_g : le personnage regarde vers la droite de l'image (caméra à sa droite, -x)
# cote_d : le personnage regarde vers la gauche de l'image (caméra à sa gauche, +x)

def _orienter(sommets: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Faces tournées vers l'extérieur (volume signé positif)."""
    t = sommets[faces].astype(np.float64)
    vol = np.einsum("ij,ij->i", t[:, 0], np.cross(t[:, 1], t[:, 2])).sum()
    return faces[:, ::-1].copy() if vol < 0 else faces


def _redim(rgba: np.ndarray, haut: int) -> np.ndarray:
    h, w = rgba.shape[:2]
    return np.array(Image.fromarray(rgba).resize((max(1, round(w * haut / h)), haut), Image.LANCZOS))


def _profil(cote: np.ndarray, marge: int = 2) -> np.ndarray:
    """Masque de profil sans le bras tendu (dessiné à plat sur les planches en T-pose).

    Les lignes qui dépassent l'étendue de la tête et des jambes sont considérées
    comme celles du bras : leurs bords sont interpolés entre les lignes voisines.
    """
    m = masque_propre(cote)
    H = m.shape[0]
    lignes = np.nonzero(m.any(1))[0]
    g = np.array([np.nonzero(r)[0].min() if r.any() else -1 for r in m])
    d = np.array([np.nonzero(r)[0].max() if r.any() else -1 for r in m])
    ref = np.zeros(H, bool)
    ref[: int(0.22 * H)] = True
    ref[int(0.55 * H):] = True
    ref &= m.any(1)
    lo, hi = g[ref].min() - marge, d[ref].max() + marge
    bras = m.any(1) & ((g < lo) | (d > hi))
    bons = np.nonzero(m.any(1) & ~bras)[0]
    if len(bons) and bras.any():
        y = np.nonzero(bras)[0]
        gi = np.interp(y, bons, g[bons]) - marge
        di = np.interp(y, bons, d[bons]) + marge
        cols = np.arange(m.shape[1])
        m[y] &= (cols[None, :] >= gi[:, None]) & (cols[None, :] <= di[:, None])
    return m


def sculpter_vues(face_m: np.ndarray, profil_m: np.ndarray, lissage: float = 1.2):
    """Volume = gonflage de la face, centré et limité par le profil.

    face_m : (H, W) silhouette de face ; profil_m : (H, D) silhouette vue depuis -x
    (colonne d -> z croissant vers la droite de l'image, donc vers l'avant).
    Retourne (sommets, faces) en pixels : x droite, y haut, z avant ; et le champ.
    """
    import mcubes

    H, W = face_m.shape
    D = profil_m.shape[1]
    h = gonfler(face_m)
    h = np.where(face_m, h, -ndi.distance_transform_edt(~face_m))
    dp = np.where(profil_m, ndi.distance_transform_edt(profil_m),
                  -ndi.distance_transform_edt(~profil_m)).astype(np.float32)
    # centre du profil par ligne (lissé), pour poser le gonflage au bon endroit
    centre = np.full(H, np.nan)
    for y in range(H):
        zs = np.nonzero(profil_m[y])[0]
        if len(zs):
            centre[y] = (zs.min() + zs.max()) / 2
    ok = ~np.isnan(centre)
    centre = np.interp(np.arange(H), np.nonzero(ok)[0], centre[ok])
    centre = ndi.gaussian_filter1d(centre, 2)
    z = np.arange(D, dtype=np.float32)
    champ = np.minimum(h[:, :, None] - np.abs(z[None, None, :] - centre[:, None, None]),
                       dp[:, None, :]).astype(np.float32)
    marge = 4
    champ = np.pad(champ, marge, constant_values=-marge)
    if lissage > 0:
        champ = ndi.gaussian_filter(champ, lissage)
    sommets, faces = mcubes.marching_cubes(champ, 0.0)
    x = sommets[:, 1] - marge
    y = H - (sommets[:, 0] - marge)
    zz = sommets[:, 2] - marge
    occ = champ[marge:-marge, marge:-marge, marge:-marge] > 0      # (y_img, x, z)
    sommets = np.stack([x, y, zz], axis=1).astype(np.float32)
    return sommets, _orienter(sommets, faces.astype(np.int64)), occ


@dataclass
class Peintre4:
    vues: dict              # nom -> (H, L, 3) couleurs étendues
    occ: np.ndarray         # (H, W, D) occupation, y image vers le bas
    px_par_m: float
    x0: float
    z0: float
    nette: float = 3.0      # exposant : plus grand = transitions plus franches

    def peindre(self, pos, normales):
        H, W, D = self.occ.shape
        gx = pos[:, 0] * self.px_par_m + self.x0
        gy = H - pos[:, 1] * self.px_par_m
        gz = pos[:, 2] * self.px_par_m + self.z0
        iy = np.clip(gy.astype(int), 0, H - 1)
        ix = np.clip(gx.astype(int), 0, W - 1)
        iz = np.clip(gz.astype(int), 0, D - 1)
        tol = 3
        # premières cases occupées depuis chaque caméra
        def premier(axe, inverse):
            o = np.flip(self.occ, axe) if inverse else self.occ
            idx = np.where(o.any(axe), o.argmax(axe), 10 ** 6)
            n = self.occ.shape[axe]
            return np.where(idx < 10 ** 6, n - 1 - idx, -10 ** 6) if inverse else idx
        zmax, zmin = premier(2, True), premier(2, False)       # (H, W)
        xmin, xmax = premier(1, False), premier(1, True)       # (H, D)
        vis = {
            "face": gz >= zmax[iy, ix] - tol,
            "dos": gz <= zmin[iy, ix] + tol,
            "cote_g": gx <= xmin[iy, iz] + tol,
            "cote_d": gx >= xmax[iy, iz] - tol,
        }
        dirs = {"face": normales[:, 2], "dos": -normales[:, 2],
                "cote_g": -normales[:, 0], "cote_d": normales[:, 0]}
        # coordonnées image de chaque vue
        coords = {
            "face": (gy, gx),
            "dos": (gy, W - 1 - gx),
            "cote_g": (gy, gz),
            "cote_d": (gy, D - 1 - gz),
        }
        total = np.zeros((len(pos), 3), np.float32)
        poids_t = np.zeros(len(pos), np.float32)
        secours = np.zeros((len(pos), 3), np.float32)
        poids_s = np.zeros(len(pos), np.float32)
        for nom, img in self.vues.items():
            if img is None:
                continue
            w0 = np.clip(dirs[nom], 0, 1) ** self.nette
            c = np.stack([ndi.map_coordinates(img[..., k], np.stack(coords[nom]) - 0.5,
                                              order=1, mode="nearest") for k in range(3)], 1)
            w = w0 * vis[nom]
            total += c * w[:, None]
            poids_t += w
            secours += c * w0[:, None]
            poids_s += w0
        res = np.where(poids_t[:, None] > 1e-4, total / np.maximum(poids_t, 1e-9)[:, None],
                       secours / np.maximum(poids_s, 1e-9)[:, None])
        return res


def construire_vues(face, dos, cote_g, cote_d, nom, dossier, opt=None, grille=360):
    """4 dessins RGBA recadrés -> modèle texturé (même sorties que construire)."""
    import trimesh
    from trimesh.visual.material import PBRMaterial
    from trimesh.visual.texture import TextureVisuals

    opt = opt or pp.Options()
    nom = pp.nom_sur(nom)
    dossier.mkdir(parents=True, exist_ok=True)
    res = pp.Resultat()
    H = grille
    f = _redim(face, H)
    face_m = masque_propre(f)
    W = face_m.shape[1]
    # vues de côté : cote_d est retourné pour être vu, comme cote_g, depuis -x
    cotes = [_redim(cote_g, H)]
    if cote_d is not None:
        cotes.append(_redim(cote_d, H)[:, ::-1])
    profils = [_profil(c) for c in cotes]
    D = max(p.shape[1] for p in profils) + 8

    def caler(img, prof):
        """Place l'image dans une largeur D, le corps (sans le bras) centré."""
        xs = np.nonzero(prof.any(0))[0]
        dec = D // 2 - (xs.min() + xs.max()) // 2
        out = np.zeros((H, D) + img.shape[2:], img.dtype)
        a0, b0 = max(0, -dec), min(img.shape[1], D - dec)
        out[:, a0 + dec: b0 + dec] = img[:, a0:b0]
        return out

    profil = caler(profils[0], profils[0])
    for p in profils[1:]:
        profil &= caler(p, p)
    sommets, faces, occ = sculpter_vues(face_m, profil)

    vues = {"face": _remplie(f), "dos": None, "cote_g": _remplie(caler(cotes[0], profils[0])),
            "cote_d": None}
    if dos is not None:
        d = np.array(Image.fromarray(_redim(dos, H)).resize((W, H), Image.LANCZOS))
        vues["dos"] = _remplie(d)
    if cote_d is not None:
        vues["cote_d"] = _remplie(caler(cotes[1], profils[1]))[:, ::-1]

    m_par_px = opt.hauteur / H
    peintre = Peintre4(vues, occ, px_par_m=1 / m_par_px, x0=W / 2, z0=D / 2)
    sommets[:, 0] -= W / 2
    sommets[:, 2] -= D / 2
    sommets *= m_par_px

    maillage = trimesh.Trimesh(sommets, faces, process=False)
    pp.lisser(maillage, opt.lissage)
    s2, f2 = pp.decimer(np.asarray(maillage.vertices, dtype=np.float32),
                        np.asarray(maillage.faces), opt.faces)
    s2, f2 = pp.retirer_triangles_plats(s2, f2)
    n2 = pp.normales_sommets(s2, f2)
    vmap, f3, uvs = pp.deplier(s2, f2, opt.texture)
    s3, n3 = s2[vmap], n2[vmap]
    texture = pp.cuire_texture(s3, f3, uvs, None, None, opt.texture, None, peintre, n3)
    facteur, decalage = pp.calage_echelle(s3, opt.hauteur)
    s3 = (s3 * facteur + decalage).astype(np.float32)
    res.sommets, res.faces = len(s3), len(f3)
    chemin_tex = dossier / f"{nom}_texture.png"
    texture.save(chemin_tex)
    res.fichiers.append(chemin_tex.name)
    final = trimesh.Trimesh(vertices=s3, faces=f3, vertex_normals=n3, process=False,
                            visual=TextureVisuals(uv=uvs, material=PBRMaterial(
                                baseColorTexture=texture, metallicFactor=0.0, roughnessFactor=1.0)))
    chemin_glb = dossier / f"{nom}.glb"
    final.export(str(chemin_glb))
    res.fichiers.append(chemin_glb.name)
    res.fichiers.append(pp.ecrire_obj_zip(dossier, nom, s3, n3, uvs, f3, texture).name)
    if opt.fbx:
        erreur = pp.ecrire_fbx(chemin_glb, dossier / f"{nom}.fbx", nom)
        if erreur:
            res.avertissements.append(erreur)
        else:
            res.fichiers.append(f"{nom}.fbx")
    return res


if __name__ == "__main__":
    sys.exit(main())
