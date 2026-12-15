"""Ajoute un squelette humanoïde (noms Mixamo) à un modèle en T-pose, sans Mixamo.

    PYTHON_BLENDER=... python rigger.py Modele.glb --sorties dossier [--pose-test apercu.glb]

Les articulations sont estimées à partir de la forme du maillage (personnage face
à +Z, y vers le haut, bras à l'horizontale), puis les poids sont calculés par
Blender (« poids automatiques », par diffusion de chaleur). Sorties : un GLB pour
Godot (squelette + peau) et un FBX.

Ce script s'exécute avec le module bpy (Blender), comme convertir_fbx_blender.py.
"""
import argparse
import sys
from pathlib import Path

import numpy as np


# ---------------------------------------------------------------- articulations
def estimer_articulations(v: np.ndarray) -> dict:
    """Sommets (N, 3) en repère glTF -> position des articulations (même repère)."""
    x, y, z = v[:, 0], v[:, 1], v[:, 2]
    haut = y.max()
    xmax = np.abs(x).max()

    def tranche(y0, dy=0.03, xlim=None):
        s = v[(y > y0 - dy) & (y < y0 + dy)]
        return s if xlim is None else s[np.abs(s[:, 0]) < xlim]

    # bras : sommets loin de l'axe
    bras = v[np.abs(x) > 0.55 * xmax]
    y_bras = float(np.median(bras[:, 1]))
    avant_bras = v[(np.abs(x) > 0.5 * xmax) & (np.abs(x) < 0.7 * xmax)]
    y_bras = float(np.median(avant_bras[:, 1])) if len(avant_bras) > 20 else y_bras
    z_bras = float(np.median(avant_bras[:, 2])) if len(avant_bras) > 20 else 0.0
    bas_bras = float(np.percentile(bras[:, 1], 5))

    # épaules : demi-largeur du buste juste sous les bras
    buste = tranche(bas_bras - 0.06, xlim=0.45 * xmax)
    demi_buste = float(np.abs(buste[:, 0]).max()) if len(buste) else 0.2 * xmax

    def centre_z(y0):
        s = tranche(y0, 0.04, xlim=0.6 * demi_buste)
        return float((s[:, 2].min() + s[:, 2].max()) / 2) if len(s) else 0.0

    # entrejambe : bas de la surface sur l'axe
    axe = v[np.abs(x) < 0.02 * xmax + 0.01]
    entre = float(axe[:, 1].min()) if len(axe) else 0.45 * haut
    # tête : première hauteur au-dessus des bras où la tête atteint presque sa largeur
    larg = []
    ys = np.linspace(y_bras, haut, 40)
    for yy in ys:
        s = tranche(yy, 0.02, xlim=0.6 * xmax)
        larg.append(np.abs(s[:, 0]).max() if len(s) else 0)
    larg = np.array(larg)
    i = int(np.argmax(larg >= 0.85 * larg.max()))
    base_tete = float(max(ys[i] - 0.04, y_bras + 0.04))
    cou = (y_bras + base_tete) / 2

    # jambes
    bas = v[(y < entre * 0.6) & (x > 0)]
    x_jambe = float(np.median(bas[:, 0])) if len(bas) else 0.1
    z_jambe = float(np.median(bas[:, 2])) if len(bas) else 0.0
    pied = v[(y < 0.06 * haut) & (x > 0)]
    z_orteil = float(pied[:, 2].max()) if len(pied) else z_jambe + 0.1
    y_cheville = 0.35 * entre

    j = {}
    hanche = entre + 0.04
    j["Hips"] = (0.0, hanche, centre_z(hanche))
    pas = (y_bras - 0.02 - hanche) / 3
    for k, nom in enumerate(("Spine", "Spine1", "Spine2")):
        yy = hanche + pas * (k + 0.6)
        j[nom] = (0.0, yy, centre_z(yy))
    j["Neck"] = (0.0, cou, centre_z(cou))
    j["Head"] = (0.0, base_tete, centre_z(base_tete))
    j["HeadTop_End"] = (0.0, float(haut), centre_z(base_tete))
    for cote, s in (("Left", 1.0), ("Right", -1.0)):
        j[f"{cote}Shoulder"] = (s * 0.25 * demi_buste, y_bras, z_bras)
        j[f"{cote}Arm"] = (s * 0.85 * demi_buste, y_bras, z_bras)
        poignet = 0.78 * xmax
        j[f"{cote}ForeArm"] = (s * (0.85 * demi_buste + poignet) / 2, y_bras, z_bras)
        j[f"{cote}Hand"] = (s * poignet, y_bras, z_bras)
        j[f"{cote}Hand_End"] = (s * 0.98 * xmax, y_bras, z_bras)
        j[f"{cote}UpLeg"] = (s * x_jambe, entre - 0.02, z_jambe)
        j[f"{cote}Leg"] = (s * x_jambe, (entre + y_cheville) / 2, z_jambe + 0.01)
        j[f"{cote}Foot"] = (s * x_jambe, y_cheville, z_jambe)
        j[f"{cote}ToeBase"] = (s * x_jambe, 0.03 * haut, (z_jambe + z_orteil) / 2 + 0.02)
        j[f"{cote}Toe_End"] = (s * x_jambe, 0.03 * haut, z_orteil)
    return j


# (os, parent, articulation de fin)
HIERARCHIE = [
    ("Hips", None, "Spine"), ("Spine", "Hips", "Spine1"), ("Spine1", "Spine", "Spine2"),
    ("Spine2", "Spine1", "Neck"), ("Neck", "Spine2", "Head"), ("Head", "Neck", "HeadTop_End"),
]
for _c in ("Left", "Right"):
    HIERARCHIE += [
        (f"{_c}Shoulder", "Spine2", f"{_c}Arm"), (f"{_c}Arm", f"{_c}Shoulder", f"{_c}ForeArm"),
        (f"{_c}ForeArm", f"{_c}Arm", f"{_c}Hand"), (f"{_c}Hand", f"{_c}ForeArm", f"{_c}Hand_End"),
        (f"{_c}UpLeg", "Hips", f"{_c}Leg"), (f"{_c}Leg", f"{_c}UpLeg", f"{_c}Foot"),
        (f"{_c}Foot", f"{_c}Leg", f"{_c}ToeBase"), (f"{_c}ToeBase", f"{_c}Foot", f"{_c}Toe_End"),
    ]


def vers_blender(p):
    """glTF (y haut, z avant) -> Blender (z haut, -y avant)."""
    x, y, z = p
    return (x, -z, y)


# ---------------------------------------------------------------- Blender
def completer_poids(corps) -> int:
    """Sommets laissés sans poids par Blender : poids du sommet pondéré le plus proche."""
    from scipy.spatial import cKDTree

    groupes = {g.index: g.name for g in corps.vertex_groups}
    sommets = corps.data.vertices
    poids = [{g.group: g.weight for g in s.groups if g.weight > 1e-4} for s in sommets]
    pos = np.array([tuple(s.co) for s in sommets])
    avec = np.array([bool(p) for p in poids])
    manquants = np.nonzero(~avec)[0]
    if len(manquants) and avec.any():
        arbre = cKDTree(pos[avec])
        idx_avec = np.nonzero(avec)[0]
        _, voisin = arbre.query(pos[manquants])
        for i, j in zip(manquants, idx_avec[voisin]):
            for g, w in poids[j].items():
                corps.vertex_groups[groupes[g]].add([int(i)], w, "REPLACE")
    return int(len(manquants))


def rigger(entree: Path, dossier: Path, pose_test: Path | None = None) -> list:
    import bpy
    from mathutils import Vector

    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(entree))
    maillages = [o for o in bpy.context.scene.objects if o.type == "MESH"]
    if len(maillages) != 1:
        raise RuntimeError(f"un seul maillage attendu, {len(maillages)} trouvés")
    corps = maillages[0]
    nom = entree.stem
    corps.name = nom
    # les coutures d'UV dupliquent les sommets : on les soude (les UV, stockées par
    # coin de face dans Blender, sont conservées), sinon le calcul des poids échoue
    bpy.context.view_layer.objects.active = corps
    corps.select_set(True)
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.mesh.remove_doubles(threshold=1e-5)
    bpy.ops.object.mode_set(mode="OBJECT")
    bpy.ops.object.shade_smooth()
    bpy.context.view_layer.update()
    mw = corps.matrix_world
    pts = np.array([tuple(mw @ s.co) for s in corps.data.vertices])
    gltf = np.stack([pts[:, 0], pts[:, 2], -pts[:, 1]], axis=1)   # Blender -> glTF
    j = estimer_articulations(gltf)

    donnees = bpy.data.armatures.new("Armature")
    arm = bpy.data.objects.new("Armature", donnees)
    bpy.context.scene.collection.objects.link(arm)
    bpy.context.view_layer.objects.active = arm
    bpy.ops.object.mode_set(mode="EDIT")
    os_ = {}
    for nom_os, parent, fin in HIERARCHIE:
        b = donnees.edit_bones.new(f"mixamorig:{nom_os}")
        b.head = Vector(vers_blender(j[nom_os]))
        b.tail = Vector(vers_blender(j[fin]))
        if parent:
            b.parent = os_[parent]
            b.use_connect = False
        os_[nom_os] = b
    # orientation du roulis cohérente pour les bras et les jambes
    for b in donnees.edit_bones:
        b.align_roll(Vector((0, 0, 1)) if ("Arm" in b.name or "Hand" in b.name
                                           or "Shoulder" in b.name) else Vector((0, -1, 0)))
    bpy.ops.object.mode_set(mode="OBJECT")

    # poids automatiques
    bpy.ops.object.select_all(action="DESELECT")
    corps.select_set(True)
    arm.select_set(True)
    bpy.context.view_layer.objects.active = arm
    bpy.ops.object.parent_set(type="ARMATURE_AUTO")
    sans_poids = completer_poids(corps)

    dossier.mkdir(parents=True, exist_ok=True)
    glb = dossier / f"{nom}_rig.glb"
    fbx = dossier / f"{nom}_rig.fbx"
    bpy.ops.export_scene.gltf(filepath=str(glb), export_format="GLB", export_skins=True,
                              export_animations=False, export_yup=True)
    for img in bpy.data.images:
        if img.size[0]:
            img.name = f"{nom}_texture.png"
    bpy.ops.export_scene.fbx(filepath=str(fbx), path_mode="COPY", embed_textures=True,
                             object_types={"ARMATURE", "MESH"}, add_leaf_bones=False,
                             bake_anim=False, armature_nodetype="NULL")
    fichiers = [glb.name, fbx.name]

    if pose_test:
        # pose de vérification : bras baissés, coude plié, une jambe en avant
        bpy.context.view_layer.objects.active = arm
        bpy.ops.object.mode_set(mode="POSE")
        from math import radians
        pb = arm.pose.bones
        for b in pb:
            b.rotation_mode = "XYZ"
        pb["mixamorig:LeftArm"].rotation_euler = (radians(-55), 0, 0)
        pb["mixamorig:RightArm"].rotation_euler = (radians(-55), 0, 0)
        pb["mixamorig:RightForeArm"].rotation_euler = (0, 0, radians(60))
        pb["mixamorig:LeftUpLeg"].rotation_euler = (radians(-35), 0, 0)
        pb["mixamorig:LeftLeg"].rotation_euler = (radians(45), 0, 0)
        pb["mixamorig:Head"].rotation_euler = (0, 0, radians(20))
        bpy.ops.object.mode_set(mode="OBJECT")
        bpy.context.view_layer.update()
        bpy.ops.object.select_all(action="DESELECT")
        corps.select_set(True)
        bpy.ops.export_scene.gltf(filepath=str(pose_test), export_format="GLB",
                                  use_selection=True, export_skins=False,
                                  export_apply=True, export_animations=False)
    print(f"os : {len(HIERARCHIE)} ; sommets complétés (sans poids automatique) : {sans_poids}")
    return fichiers


def main(argv=None):
    if argv is None:
        argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]
    p = argparse.ArgumentParser(description="Squelette humanoïde automatique (noms Mixamo).")
    p.add_argument("entree", type=Path, help="modèle GLB en T-pose (sortie de silhouettes.py)")
    p.add_argument("--sorties", type=Path, default=None)
    p.add_argument("--pose-test", type=Path, help="écrit aussi un GLB posé pour vérifier")
    a = p.parse_args(argv)
    fichiers = rigger(a.entree, a.sorties or a.entree.parent, a.pose_test)
    print("fichiers :", ", ".join(fichiers))
    return 0


if __name__ == "__main__":
    sys.exit(main())
