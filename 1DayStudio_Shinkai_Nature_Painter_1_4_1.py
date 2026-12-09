bl_info = {
    "name": "1DayStudio Shinkai Anime Nature Painter",
    "author": "1DayStudio",
    "version": (1, 4, 1),
    "blender": (4, 0, 0),
    "location": "View3D > Sidebar > Shinkai",
    "description": "Create and paint anime-style trees, flowers, grass and bushes",
    "category": "3D View",
}

"""
Makoto Shinkai Full Anime Nature Suite (Geometry Nodes + Goo Engine Shaders)
Target: Blender Goo Engine 3.6 / 4.x (with vanilla EEVEE fallback)

Builds SEPARATE Geometry Node Generators (with Leaf, Branch, Wind, Billow & Density controllers)
AND SEPARATE Makoto Shinkai Anime Shader Node Groups:

Geometry Node Generators (Modifier Controllers):
1. `Shinkai_Tree_Generator`    -> Trunk, Primary Branches, Secondary Twigs, Alpha Leaf Cards + Canopy Normals
2. `Shinkai_Bush_Generator`    -> Woody Inner Twigs, Layered Puff Leaf Cards + Canopy Normals
3. `Shinkai_Grass_Generator`   -> Dense Curved Anime Grass Blades, Wind Wave Bend, Wildflowers + Ground
4. `Shinkai_Cloud_Generator`   -> Seamless Points-to-Volume Cumulus Mesh + Cauliflower Billows + Flat Base

Separate Shader Node Groups:
1. `Shinkai_Tree_Bark_Shader`   -> Vertical anime bark grooves, moss base, cel + cavity ink
2. `Shinkai_Anime_Leaf_Shader`  -> Alpha-clipped painted leaf clusters + smooth Canopy Normal shading
3. `Shinkai_Anime_Bush_Shader`  -> Alpha-clipped shrub leaf clusters + root-to-tip + blossom flecks
4. `Shinkai_Anime_Grass_Shader` -> Upward-normal silk shading, 3-band meadow gradient, wind shimmer & cloud shadows
5. `Shinkai_Anime_Cloud_Shader` -> Opaque gouache-edged 4-band cumulus cel + silver rim + horizon haze

Various Tree Variety Materials:
- `Mat_Shinkai_TreeBark`
- `Mat_Shinkai_Tree_SummerOak`
- `Mat_Shinkai_Tree_Sakura`
- `Mat_Shinkai_Tree_AutumnMaple`
- `Mat_Shinkai_Tree_PineCedar`
- `Mat_Shinkai_Bush_Flowering`
- `Mat_Shinkai_Grass_Blades`, `Mat_Shinkai_Meadow_Ground`, `Mat_Shinkai_Wildflower`
- `Mat_Shinkai_Cloud_Cumulus`
"""

import bpy
import bmesh
import math
from mathutils import Vector


# ==============================================================================
# 1. COLOR & VERSION-SAFE NODE HELPERS
# ==============================================================================

def srgb_to_linear(c: float) -> float:
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def hex_rgba(hex_str: str, alpha: float = 1.0) -> tuple:
    h = hex_str.lstrip("#")
    return (
        srgb_to_linear(int(h[0:2], 16) / 255.0),
        srgb_to_linear(int(h[2:4], 16) / 255.0),
        srgb_to_linear(int(h[4:6], 16) / 255.0),
        alpha,
    )


class GroupInterfaceHelper:
    """Version-safe Node Group socket & panel builder (Blender 3.6 and 4.x)."""

    def __init__(self, node_tree):
        self.nt = node_tree
        self.use_iface = hasattr(node_tree, "interface")
        self.current_panel = None

    def clear(self):
        self.nt.nodes.clear()
        if self.use_iface:
            self.nt.interface.clear()
        else:
            self.nt.inputs.clear()
            self.nt.outputs.clear()

    def panel(self, name: str, closed: bool = False):
        if self.use_iface and hasattr(self.nt.interface, "new_panel"):
            self.current_panel = self.nt.interface.new_panel(name=name, default_closed=closed)
        return self.current_panel

    def add_input(self, name: str, sock_type: str, default=None, min_val=None, max_val=None, subtype: str = "NONE"):
        if self.use_iface:
            sock = self.nt.interface.new_socket(
                name=name, in_out="INPUT", socket_type=sock_type, parent=self.current_panel
            )
        else:
            sock = self.nt.inputs.new(sock_type, name)
        if default is not None and hasattr(sock, "default_value"):
            sock.default_value = default
        if min_val is not None and hasattr(sock, "min_value"):
            sock.min_value = min_val
        if max_val is not None and hasattr(sock, "max_value"):
            sock.max_value = max_val
        if subtype != "NONE" and hasattr(sock, "subtype"):
            try:
                sock.subtype = subtype
            except Exception:
                pass
        return sock

    def add_output(self, name: str, sock_type: str):
        if self.use_iface:
            return self.nt.interface.new_socket(name=name, in_out="OUTPUT", socket_type=sock_type)
        return self.nt.outputs.new(sock_type, name)


def _in(node, names):
    if isinstance(names, str):
        names = (names,)
    for n in names:
        if n in node.inputs and node.inputs[n].enabled:
            return node.inputs[n]
    for n in names:
        if n in node.inputs:
            return node.inputs[n]
    return node.inputs[0]


def _out(node, names):
    if isinstance(names, str):
        names = (names,)
    for n in names:
        if n in node.outputs and node.outputs[n].enabled:
            return node.outputs[n]
    for n in names:
        if n in node.outputs:
            return node.outputs[n]
    return node.outputs[0]


def math_node(nodes, links, op: str, a=None, b=None, clamp: bool = False, loc=(0, 0)):
    n = nodes.new("ShaderNodeMath")
    n.operation = op
    n.use_clamp = clamp
    n.location = loc
    if a is not None:
        if isinstance(a, (int, float)):
            n.inputs[0].default_value = a
        else:
            links.new(a, n.inputs[0])
    if b is not None and len(n.inputs) > 1:
        if isinstance(b, (int, float)):
            n.inputs[1].default_value = b
        else:
            links.new(b, n.inputs[1])
    return n.outputs["Value"]


def vec_node(nodes, links, op: str, a=None, b=None, scale: float = None, loc=(0, 0)):
    n = nodes.new("ShaderNodeVectorMath")
    n.operation = op
    n.location = loc
    if a is not None:
        if isinstance(a, (tuple, list)):
            n.inputs[0].default_value = a
        else:
            links.new(a, n.inputs[0])
    if b is not None and len(n.inputs) > 1:
        if isinstance(b, (tuple, list)):
            n.inputs[1].default_value = b
        else:
            links.new(b, n.inputs[1])
    if scale is not None and "Scale" in n.inputs:
        if isinstance(scale, (int, float)):
            n.inputs["Scale"].default_value = scale
        else:
            links.new(scale, n.inputs["Scale"])
    return n


def map_range(
    nodes, links, val, fmin=0.0, fmax=1.0, tmin=0.0, tmax=1.0,
    clamp: bool = True, interp: str = "SMOOTHSTEP", loc=(0, 0)
):
    n = nodes.new("ShaderNodeMapRange")
    n.clamp = clamp
    n.interpolation_type = interp
    n.location = loc
    for sock, v in (
        (n.inputs["Value"], val),
        (n.inputs["From Min"], fmin),
        (n.inputs["From Max"], fmax),
        (n.inputs["To Min"], tmin),
        (n.inputs["To Max"], tmax),
    ):
        if isinstance(v, (int, float)):
            sock.default_value = v
        else:
            links.new(v, sock)
    return n.outputs["Result"]


def mix_color(nodes, links, fac, col_a, col_b, blend: str = "MIX", clamp: bool = True, loc=(0, 0)):
    n = nodes.new("ShaderNodeMix")
    n.data_type = "RGBA"
    n.blend_type = blend
    n.clamp_factor = clamp
    n.clamp_result = clamp
    n.location = loc
    if isinstance(fac, (int, float)):
        n.inputs[0].default_value = fac
    else:
        links.new(fac, n.inputs[0])
    if isinstance(col_a, (tuple, list)):
        n.inputs[6].default_value = col_a
    else:
        links.new(col_a, n.inputs[6])
    if isinstance(col_b, (tuple, list)):
        n.inputs[7].default_value = col_b
    else:
        links.new(col_b, n.inputs[7])
    return n.outputs[2]


def mix_float(nodes, links, fac, a, b, clamp: bool = True, loc=(0, 0)):
    n = nodes.new("ShaderNodeMix")
    n.data_type = "FLOAT"
    n.clamp_factor = clamp
    n.location = loc
    if isinstance(fac, (int, float)):
        n.inputs[0].default_value = fac
    else:
        links.new(fac, n.inputs[0])
    if isinstance(a, (int, float)):
        n.inputs[2].default_value = a
    else:
        links.new(a, n.inputs[2])
    if isinstance(b, (int, float)):
        n.inputs[3].default_value = b
    else:
        links.new(b, n.inputs[3])
    return n.outputs[0]


def gn_random(nodes, links, data_type: str, min_val, max_val, seed=0, id_sock=None, loc=(0, 0)):
    """Safe FunctionNodeRandomValue builder avoiding hidden duplicate socket name bugs."""
    n = nodes.new("FunctionNodeRandomValue")
    n.data_type = data_type
    n.location = loc

    want_type = "VECTOR" if data_type == "FLOAT_VECTOR" else ("INT" if data_type == "INT" else "VALUE")
    min_socks = [s for s in n.inputs if s.name == "Min" and s.type == want_type]
    max_socks = [s for s in n.inputs if s.name == "Max" and s.type == want_type]
    val_outs = [s for s in n.outputs if s.name == "Value" and s.type == want_type]

    ms = min_socks[0] if min_socks else n.inputs[0]
    xs = max_socks[0] if max_socks else n.inputs[1]

    if isinstance(min_val, (int, float, tuple, list)):
        ms.default_value = min_val
    else:
        links.new(min_val, ms)

    if isinstance(max_val, (int, float, tuple, list)):
        xs.default_value = max_val
    else:
        links.new(max_val, xs)

    if isinstance(seed, int):
        n.inputs["Seed"].default_value = seed
    elif seed is not None:
        links.new(seed, n.inputs["Seed"])

    if id_sock is not None:
        links.new(id_sock, n.inputs["ID"])

    return val_outs[0] if val_outs else n.outputs[0]


def gn_store_attr(nodes, links, geom_sock, name: str, data_type: str, domain: str, val_sock, loc=(0, 0)):
    n = nodes.new("GeometryNodeStoreNamedAttribute")
    n.data_type = data_type
    n.domain = domain
    n.location = loc
    links.new(geom_sock, n.inputs["Geometry"])
    n.inputs["Name"].default_value = name

    want_type = "VECTOR" if data_type == "FLOAT_VECTOR" else "VALUE"
    val_socks = [s for s in n.inputs if s.name == "Value" and s.type == want_type]
    target = val_socks[0] if val_socks else n.inputs[3]
    links.new(val_sock, target)
    return n.outputs["Geometry"]


def _combine_xyz(nodes, links, x=0.0, y=0.0, z=0.0, loc=(0, 0)):
    c = nodes.new("ShaderNodeCombineXYZ")
    c.location = loc
    for k, v in (("X", x), ("Y", y), ("Z", z)):
        if isinstance(v, (int, float)):
            c.inputs[k].default_value = v
        else:
            links.new(v, c.inputs[k])
    return c.outputs["Vector"]


# ==============================================================================
# 2. SEPARATE SHADER NODE GROUPS (MAKOTO SHINKAI STYLE)
# ==============================================================================

def _goo_light_with_custom_normal(nodes, links, custom_normal_sock=None, cast_shadow_sock=None, loc=(-1350, 320)):
    """
    Uses custom outward Canopy/Grass Normal via Diffuse BSDF -> ShaderToRGB
    combined with Goo Engine ShaderNodeShaderInfo Cast Shadows for crisp anime shading.
    """
    x, y = loc
    diff = nodes.new("ShaderNodeBsdfDiffuse")
    diff.inputs["Color"].default_value = (1, 1, 1, 1)
    diff.location = (x, y)
    if custom_normal_sock is not None:
        links.new(custom_normal_sock, diff.inputs["Normal"])

    s2rgb = nodes.new("ShaderNodeShaderToRGB")
    s2rgb.location = (x + 190, y)
    links.new(diff.outputs["BSDF"], s2rgb.inputs["Shader"])

    bw = nodes.new("ShaderNodeRGBToBW")
    bw.location = (x + 380, y)
    links.new(s2rgb.outputs["Color"], bw.inputs["Color"])
    val = bw.outputs["Val"]

    # Multiply with Goo Engine ShaderInfo Shadows if available
    try:
        si = nodes.new("ShaderNodeShaderInfo")
        si.location = (x, y - 180)
        if custom_normal_sock is None:
            # When using true mesh normal, blend Half-Lambert for smoother Goo Engine terminator
            hl = _out(si, ("Half-Lambert", "Diffuse", "Light"))
            hbw = nodes.new("ShaderNodeRGBToBW")
            hbw.location = (x + 240, y - 140)
            links.new(hl, hbw.inputs["Color"])
            val = hbw.outputs["Val"]

        if "Shadows" in si.outputs and cast_shadow_sock is not None:
            sbw = nodes.new("ShaderNodeRGBToBW")
            sbw.location = (x + 240, y - 280)
            links.new(si.outputs["Shadows"], sbw.inputs["Color"])
            shd = mix_float(nodes, links, cast_shadow_sock, 1.0, sbw.outputs["Val"], loc=(x + 440, y - 260))
            val = math_node(nodes, links, "MULTIPLY", val, shd, clamp=True, loc=(x + 620, y - 40))
    except RuntimeError:
        pass

    return val


def _add_rim_and_haze(nodes, links, col_sock, lit_mask, rim_col, rim_thresh, rim_str, haze_col, haze_dist, haze_str, loc=(900, 0)):
    x, y = loc
    lw = nodes.new("ShaderNodeLayerWeight")
    lw.inputs["Blend"].default_value = 0.34
    lw.location = (x - 420, y - 240)
    rim_raw = map_range(
        nodes, links, lw.outputs["Facing"],
        fmin=math_node(nodes, links, "SUBTRACT", rim_thresh, 0.035, clamp=True, loc=(x - 240, y - 180)),
        fmax=math_node(nodes, links, "ADD", rim_thresh, 0.035, clamp=True, loc=(x - 240, y - 300)),
        loc=(x - 60, y - 240),
    )
    rim_amt = math_node(
        nodes, links, "MULTIPLY",
        math_node(nodes, links, "MULTIPLY", rim_raw, lit_mask, loc=(x + 100, y - 240)),
        rim_str, clamp=True, loc=(x + 240, y - 240),
    )
    col_sock = mix_color(nodes, links, rim_amt, col_sock, rim_col, blend="ADD", loc=(x + 380, y))

    cam = nodes.new("ShaderNodeCameraData")
    cam.location = (x - 60, y - 460)
    h_norm = math_node(
        nodes, links, "DIVIDE", cam.outputs["View Z Depth"],
        math_node(nodes, links, "MAXIMUM", haze_dist, 0.1, loc=(x - 60, y - 580)),
        clamp=True, loc=(x + 120, y - 460),
    )
    h_fac = math_node(
        nodes, links, "MULTIPLY",
        math_node(nodes, links, "POWER", h_norm, 1.35, clamp=True, loc=(x + 260, y - 460)),
        haze_str, clamp=True, loc=(x + 400, y - 460),
    )
    return mix_color(nodes, links, h_fac, col_sock, haze_col, loc=(x + 560, y))


def create_shinkai_bark_shader() -> bpy.types.ShaderNodeTree:
    name = "Shinkai_Tree_Bark_Shader"
    ng = bpy.data.node_groups.get(name) or bpy.data.node_groups.new(name, "ShaderNodeTree")
    iface = GroupInterfaceHelper(ng)
    iface.clear()
    iface.add_output("Shader", "NodeSocketShader")

    iface.panel("Bark & Moss")
    iface.add_input("Lit Bark Color", "NodeSocketColor", default=hex_rgba("#7D5442"))
    iface.add_input("Shadow Bark Color", "NodeSocketColor", default=hex_rgba("#38273B"))
    iface.add_input("Groove Ink Color", "NodeSocketColor", default=hex_rgba("#1D1324"))
    iface.add_input("Bark Groove Scale", "NodeSocketFloat", default=16.0, min_val=1.0, max_val=80.0)
    iface.add_input("Groove Ink Strength", "NodeSocketFloat", default=0.58, min_val=0.0, max_val=1.0, subtype="FACTOR")
    iface.add_input("Moss Color", "NodeSocketColor", default=hex_rgba("#4E8F4B"))
    iface.add_input("Moss Shadow Color", "NodeSocketColor", default=hex_rgba("#21423C"))
    iface.add_input("Moss Height", "NodeSocketFloat", default=0.85, min_val=0.0, max_val=5.0)
    iface.add_input("Moss Strength", "NodeSocketFloat", default=0.55, min_val=0.0, max_val=1.0, subtype="FACTOR")

    iface.panel("Shinkai Cel & Haze")
    iface.add_input("Shadow Threshold", "NodeSocketFloat", default=0.46, min_val=0.0, max_val=1.0, subtype="FACTOR")
    iface.add_input("Shadow Feather", "NodeSocketFloat", default=0.04, min_val=0.001, max_val=0.35)
    iface.add_input("Cast Shadow Influence", "NodeSocketFloat", default=1.0, min_val=0.0, max_val=1.0, subtype="FACTOR")
    iface.add_input("Rim Color", "NodeSocketColor", default=hex_rgba("#FFE5B8"))
    iface.add_input("Rim Threshold", "NodeSocketFloat", default=0.72, min_val=0.0, max_val=1.0, subtype="FACTOR")
    iface.add_input("Rim Strength", "NodeSocketFloat", default=0.45, min_val=0.0, max_val=2.0)
    iface.add_input("Aerial Haze Color", "NodeSocketColor", default=hex_rgba("#92BCE8"))
    iface.add_input("Haze Distance", "NodeSocketFloat", default=100.0, min_val=1.0, max_val=1000.0)
    iface.add_input("Haze Strength", "NodeSocketFloat", default=0.20, min_val=0.0, max_val=1.0, subtype="FACTOR")
    iface.add_input("Brightness", "NodeSocketFloat", default=1.0, min_val=0.1, max_val=4.0)

    nodes, links = ng.nodes, ng.links
    g_in = nodes.new("NodeGroupInput")
    g_in.location = (-1600, 0)
    g_out = nodes.new("NodeGroupOutput")
    g_out.location = (1550, 0)

    light_val = _goo_light_with_custom_normal(nodes, links, None, g_in.outputs["Cast Shadow Influence"], loc=(-1350, 320))

    tc = nodes.new("ShaderNodeTexCoord")
    tc.location = (-1400, -180)
    mp = nodes.new("ShaderNodeMapping")
    mp.inputs["Scale"].default_value = (1.0, 1.0, 0.14)
    mp.location = (-1200, -180)
    links.new(tc.outputs["Object"], mp.inputs["Vector"])

    bn = nodes.new("ShaderNodeTexNoise")
    bn.inputs["Detail"].default_value = 6.0
    bn.inputs["Roughness"].default_value = 0.7
    bn.inputs["Distortion"].default_value = 0.7
    bn.location = (-980, -180)
    links.new(mp.outputs["Vector"], bn.inputs["Vector"])
    links.new(g_in.outputs["Bark Groove Scale"], bn.inputs["Scale"])

    groove = math_node(
        nodes, links, "MULTIPLY",
        map_range(nodes, links, bn.outputs["Fac"], 0.30, 0.43, 1.0, 0.0, loc=(-760, -180)),
        g_in.outputs["Groove Ink Strength"], clamp=True, loc=(-560, -180),
    )

    shaded = math_node(
        nodes, links, "ADD", light_val,
        math_node(nodes, links, "MULTIPLY", math_node(nodes, links, "SUBTRACT", bn.outputs["Fac"], 0.5, loc=(-760, -20)), 0.14, loc=(-560, -20)),
        clamp=True, loc=(-360, 160),
    )
    hf = math_node(nodes, links, "MULTIPLY", g_in.outputs["Shadow Feather"], 0.5, loc=(-360, 0))
    cel = map_range(
        nodes, links, shaded,
        fmin=math_node(nodes, links, "SUBTRACT", g_in.outputs["Shadow Threshold"], hf, clamp=True, loc=(-180, 60)),
        fmax=math_node(nodes, links, "ADD", g_in.outputs["Shadow Threshold"], hf, clamp=True, loc=(-180, -60)),
        loc=(20, 80),
    )

    col = mix_color(nodes, links, cel, g_in.outputs["Shadow Bark Color"], g_in.outputs["Lit Bark Color"], loc=(220, 80))
    col = mix_color(nodes, links, groove, col, g_in.outputs["Groove Ink Color"], loc=(400, 20))

    sep = nodes.new("ShaderNodeSeparateXYZ")
    sep.location = (-760, -400)
    links.new(tc.outputs["Object"], sep.inputs["Vector"])
    moss_m = math_node(
        nodes, links, "MULTIPLY",
        map_range(nodes, links, sep.outputs["Z"], g_in.outputs["Moss Height"], math_node(nodes, links, "ADD", g_in.outputs["Moss Height"], 0.6, loc=(-560, -480)), 1.0, 0.0, loc=(-360, -400)),
        g_in.outputs["Moss Strength"], clamp=True, loc=(-160, -400),
    )
    moss_col = mix_color(nodes, links, cel, g_in.outputs["Moss Shadow Color"], g_in.outputs["Moss Color"], loc=(220, -220))
    col = mix_color(nodes, links, moss_m, col, moss_col, loc=(600, 0))

    col = _add_rim_and_haze(
        nodes, links, col, cel,
        g_in.outputs["Rim Color"], g_in.outputs["Rim Threshold"], g_in.outputs["Rim Strength"],
        g_in.outputs["Aerial Haze Color"], g_in.outputs["Haze Distance"], g_in.outputs["Haze Strength"],
        loc=(920, 20),
    )

    emis = nodes.new("ShaderNodeEmission")
    emis.location = (1380, 40)
    links.new(col, emis.inputs["Color"])
    links.new(g_in.outputs["Brightness"], emis.inputs["Strength"])
    links.new(emis.outputs["Emission"], g_out.inputs["Shader"])
    return ng


def create_shinkai_leaf_shader(name="Shinkai_Anime_Leaf_Shader", with_flowers: bool = False) -> bpy.types.ShaderNodeTree:
    """
    Authentic Anime Alpha-Cutout Painted Leaf Cluster Shader.
    Uses `Attribute("canopy_normal")` for bold hand-painted Makoto Shinkai canopy blocks
    and UV-mapped painted leaf-cluster alpha cutout silhouettes!
    """
    ng = bpy.data.node_groups.get(name) or bpy.data.node_groups.new(name, "ShaderNodeTree")
    iface = GroupInterfaceHelper(ng)
    iface.clear()
    iface.add_output("Shader", "NodeSocketShader")

    iface.panel("Shinkai Leaf Palette (3-Tier)")
    iface.add_input("Sunlit Tip Color", "NodeSocketColor", default=hex_rgba("#A8EB6E"))
    iface.add_input("Mid Leaf Color", "NodeSocketColor", default=hex_rgba("#469E58"))
    iface.add_input("Shadow Leaf Color", "NodeSocketColor", default=hex_rgba("#1D4C54"))
    iface.add_input("Deep Core Shadow", "NodeSocketColor", default=hex_rgba("#112438"))
    iface.add_input("Per-Card Hue Shift", "NodeSocketFloat", default=0.14, min_val=0.0, max_val=0.5)

    iface.panel("Painted Leaf Cutout Shape")
    iface.add_input("Leaf Card Density", "NodeSocketFloat", default=5.5, min_val=1.5, max_val=14.0)
    iface.add_input("Alpha Cutoff", "NodeSocketFloat", default=0.44, min_val=0.1, max_val=0.85)
    iface.add_input("Edge Outline Strength", "NodeSocketFloat", default=0.35, min_val=0.0, max_val=1.0, subtype="FACTOR")

    if with_flowers:
        iface.panel("Bush Blossoms / Berries")
        iface.add_input("Flower Enable", "NodeSocketFloat", default=0.75, min_val=0.0, max_val=1.0, subtype="FACTOR")
        iface.add_input("Flower Color", "NodeSocketColor", default=hex_rgba("#FFA8C8"))
        iface.add_input("Flower Density", "NodeSocketFloat", default=0.20, min_val=0.0, max_val=0.6)

    iface.panel("Cel, Translucency & Haze")
    iface.add_input("Highlight Threshold", "NodeSocketFloat", default=0.68, min_val=0.0, max_val=1.0, subtype="FACTOR")
    iface.add_input("Shadow Threshold", "NodeSocketFloat", default=0.44, min_val=0.0, max_val=1.0, subtype="FACTOR")
    iface.add_input("Deep Shadow Threshold", "NodeSocketFloat", default=0.22, min_val=0.0, max_val=1.0, subtype="FACTOR")
    iface.add_input("Cel Feather", "NodeSocketFloat", default=0.06, min_val=0.002, max_val=0.35)
    iface.add_input("Cast Shadow Influence", "NodeSocketFloat", default=0.75, min_val=0.0, max_val=1.0, subtype="FACTOR")
    iface.add_input("Translucency Color", "NodeSocketColor", default=hex_rgba("#DBFF88"))
    iface.add_input("Translucency Strength", "NodeSocketFloat", default=0.48, min_val=0.0, max_val=2.0)
    iface.add_input("Rim Color", "NodeSocketColor", default=hex_rgba("#FFF5C8"))
    iface.add_input("Rim Threshold", "NodeSocketFloat", default=0.68, min_val=0.0, max_val=1.0, subtype="FACTOR")
    iface.add_input("Rim Strength", "NodeSocketFloat", default=0.55, min_val=0.0, max_val=2.0)
    iface.add_input("Aerial Haze Color", "NodeSocketColor", default=hex_rgba("#92BCE8"))
    iface.add_input("Haze Distance", "NodeSocketFloat", default=110.0, min_val=1.0, max_val=1000.0)
    iface.add_input("Haze Strength", "NodeSocketFloat", default=0.20, min_val=0.0, max_val=1.0, subtype="FACTOR")
    iface.add_input("Brightness", "NodeSocketFloat", default=1.05, min_val=0.1, max_val=4.0)

    nodes, links = ng.nodes, ng.links
    g_in = nodes.new("NodeGroupInput")
    g_in.location = (-1750, 0)
    g_out = nodes.new("NodeGroupOutput")
    g_out.location = (1700, 0)

    # Read smooth outward canopy normal + depth stored by Geometry Nodes
    attr_norm = nodes.new("ShaderNodeAttribute")
    attr_norm.attribute_name = "canopy_normal"
    attr_norm.location = (-1650, 320)

    attr_depth = nodes.new("ShaderNodeAttribute")
    attr_depth.attribute_name = "canopy_depth"
    attr_depth.location = (-1650, 140)

    light_val = _goo_light_with_custom_normal(
        nodes, links, attr_norm.outputs["Vector"], g_in.outputs["Cast Shadow Influence"], loc=(-1400, 340)
    )

    # Procedural Painted Anime Leaf Silhouette Alpha on `leaf_uv` attribute of each card
    attr_uv = nodes.new("ShaderNodeAttribute")
    attr_uv.attribute_name = "leaf_uv"
    attr_uv.location = (-1650, -340)
    sep_uv = nodes.new("ShaderNodeSeparateXYZ")
    sep_uv.location = (-1450, -340)
    links.new(attr_uv.outputs["Vector"], sep_uv.inputs["Vector"])

    # Radial mask from UV center (0.5, 0.5) so leaf card edges taper cleanly inside quad
    dx = math_node(nodes, links, "SUBTRACT", sep_uv.outputs["X"], 0.5, loc=(-1250, -300))
    dy = math_node(nodes, links, "SUBTRACT", sep_uv.outputs["Y"], 0.5, loc=(-1250, -420))
    dist_uv = math_node(
        nodes, links, "SQRT",
        math_node(
            nodes, links, "ADD",
            math_node(nodes, links, "MULTIPLY", dx, dx, loc=(-1060, -300)),
            math_node(nodes, links, "MULTIPLY", dy, dy, loc=(-1060, -420)),
            loc=(-880, -340),
        ),
        loc=(-700, -340),
    )
    radial_falloff = map_range(nodes, links, dist_uv, 0.10, 0.50, 1.0, 0.0, loc=(-520, -340))

    # Voronoi leaf-lobe clusters inside the card
    vor = nodes.new("ShaderNodeTexVoronoi")
    vor.feature = "F1"
    vor.location = (-1250, -600)
    links.new(attr_uv.outputs["Vector"], vor.inputs["Vector"])
    links.new(g_in.outputs["Leaf Card Density"], vor.inputs["Scale"])

    lobe_shape = map_range(nodes, links, vor.outputs["Distance"], 0.12, 0.62, 1.0, 0.0, loc=(-700, -600))
    leaf_field = math_node(nodes, links, "MULTIPLY", radial_falloff, math_node(nodes, links, "ADD", lobe_shape, 0.25, clamp=True, loc=(-520, -600)), clamp=True, loc=(-320, -460))
    alpha_mask = math_node(nodes, links, "GREATER_THAN", leaf_field, g_in.outputs["Alpha Cutoff"], loc=(-120, -460))

    # Subtle painted anime outline on outer silhouette edge of leaf lobes
    edge_ink_band = math_node(
        nodes, links, "MULTIPLY",
        map_range(
            nodes, links, leaf_field,
            g_in.outputs["Alpha Cutoff"],
            math_node(nodes, links, "ADD", g_in.outputs["Alpha Cutoff"], 0.10, loc=(-120, -620)),
            1.0, 0.0, loc=(80, -540),
        ),
        g_in.outputs["Edge Outline Strength"], clamp=True, loc=(260, -540),
    )

    # Per-card variation + inner canopy depth darkening
    geom = nodes.new("ShaderNodeNewGeometry")
    geom.location = (-1450, 0)
    card_var = math_node(
        nodes, links, "MULTIPLY",
        math_node(nodes, links, "SUBTRACT", geom.outputs["Random Per Island"], 0.5, loc=(-1240, 0)),
        g_in.outputs["Per-Card Hue Shift"], loc=(-1040, 0),
    )
    depth_boost = math_node(nodes, links, "MULTIPLY", math_node(nodes, links, "SUBTRACT", attr_depth.outputs["Fac"], 0.45, loc=(-1240, 120)), 0.35, loc=(-1040, 120))
    shaded = math_node(
        nodes, links, "ADD",
        math_node(nodes, links, "ADD", light_val, depth_boost, loc=(-600, 200)),
        math_node(nodes, links, "ADD", card_var, math_node(nodes, links, "MULTIPLY", math_node(nodes, links, "SUBTRACT", lobe_shape, 0.5, loc=(-600, -140)), 0.16, loc=(-420, -140)), loc=(-420, 40)),
        clamp=True, loc=(-240, 140),
    )

    hf = math_node(nodes, links, "MULTIPLY", g_in.outputs["Cel Feather"], 0.5, loc=(-240, -20))
    m_deep = map_range(nodes, links, shaded, math_node(nodes, links, "SUBTRACT", g_in.outputs["Deep Shadow Threshold"], hf, clamp=True, loc=(-40, -180)), math_node(nodes, links, "ADD", g_in.outputs["Deep Shadow Threshold"], hf, clamp=True, loc=(-40, -280)), loc=(140, -200))
    m_mid = map_range(nodes, links, shaded, math_node(nodes, links, "SUBTRACT", g_in.outputs["Shadow Threshold"], hf, clamp=True, loc=(-40, 20)), math_node(nodes, links, "ADD", g_in.outputs["Shadow Threshold"], hf, clamp=True, loc=(-40, -80)), loc=(140, 0))
    m_hi = map_range(nodes, links, shaded, math_node(nodes, links, "SUBTRACT", g_in.outputs["Highlight Threshold"], hf, clamp=True, loc=(-40, 220)), math_node(nodes, links, "ADD", g_in.outputs["Highlight Threshold"], hf, clamp=True, loc=(-40, 120)), loc=(140, 180))

    col = mix_color(nodes, links, m_deep, g_in.outputs["Deep Core Shadow"], g_in.outputs["Shadow Leaf Color"], loc=(340, -140))
    col = mix_color(nodes, links, m_mid, col, g_in.outputs["Mid Leaf Color"], loc=(520, -20))
    col = mix_color(nodes, links, m_hi, col, g_in.outputs["Sunlit Tip Color"], loc=(700, 100))

    if with_flowers:
        flw_mask = math_node(
            nodes, links, "MULTIPLY",
            math_node(nodes, links, "MULTIPLY", map_range(nodes, links, vor.outputs["Distance"], 0.0, g_in.outputs["Flower Density"], 1.0, 0.0, loc=(340, -380)), m_mid, loc=(520, -380)),
            g_in.outputs["Flower Enable"], clamp=True, loc=(700, -380),
        )
        col = mix_color(nodes, links, flw_mask, col, g_in.outputs["Flower Color"], loc=(860, -120))

    # Leaf translucency + outer edge ink + rim + haze
    trans_amt = math_node(
        nodes, links, "MULTIPLY",
        math_node(nodes, links, "MAXIMUM", geom.outputs["Backfacing"], m_hi, clamp=True, loc=(520, 320)),
        math_node(nodes, links, "MULTIPLY", m_mid, g_in.outputs["Translucency Strength"], loc=(520, 200)),
        clamp=True, loc=(700, 280),
    )
    col = mix_color(nodes, links, trans_amt, col, g_in.outputs["Translucency Color"], blend="ADD", loc=(880, 120))
    col = mix_color(nodes, links, edge_ink_band, col, g_in.outputs["Deep Core Shadow"], loc=(1020, -20))

    col = _add_rim_and_haze(
        nodes, links, col, m_mid,
        g_in.outputs["Rim Color"], g_in.outputs["Rim Threshold"], g_in.outputs["Rim Strength"],
        g_in.outputs["Aerial Haze Color"], g_in.outputs["Haze Distance"], g_in.outputs["Haze Strength"],
        loc=(1120, 40),
    )

    emis = nodes.new("ShaderNodeEmission")
    emis.location = (1380, 120)
    links.new(col, emis.inputs["Color"])
    links.new(g_in.outputs["Brightness"], emis.inputs["Strength"])

    transp = nodes.new("ShaderNodeBsdfTransparent")
    transp.location = (1380, -80)

    mix_shd = nodes.new("ShaderNodeMixShader")
    mix_shd.location = (1550, 40)
    links.new(alpha_mask, mix_shd.inputs["Fac"])
    links.new(transp.outputs["BSDF"], mix_shd.inputs[1])
    links.new(emis.outputs["Emission"], mix_shd.inputs[2])
    links.new(mix_shd.outputs["Shader"], g_out.inputs["Shader"])
    return ng


def create_shinkai_grass_shader() -> bpy.types.ShaderNodeTree:
    name = "Shinkai_Anime_Grass_Shader"
    ng = bpy.data.node_groups.get(name) or bpy.data.node_groups.new(name, "ShaderNodeTree")
    iface = GroupInterfaceHelper(ng)
    iface.clear()
    iface.add_output("Shader", "NodeSocketShader")

    iface.panel("Meadow Gradient")
    iface.add_input("Tip Grass Color", "NodeSocketColor", default=hex_rgba("#B4EC66"))
    iface.add_input("Mid Grass Color", "NodeSocketColor", default=hex_rgba("#4CA84E"))
    iface.add_input("Root Shadow Color", "NodeSocketColor", default=hex_rgba("#18423B"))
    iface.add_input("Normal Up Blend", "NodeSocketFloat", default=0.85, min_val=0.0, max_val=1.0, subtype="FACTOR")

    iface.panel("Wind Shimmer & Cloud Shadows")
    iface.add_input("Wind Shimmer Color", "NodeSocketColor", default=hex_rgba("#E0FFA6"))
    iface.add_input("Wind Shimmer Strength", "NodeSocketFloat", default=0.55, min_val=0.0, max_val=1.5)
    iface.add_input("Cloud Shadow Color", "NodeSocketColor", default=hex_rgba("#27476E"))
    iface.add_input("Cloud Shadow Scale", "NodeSocketFloat", default=0.22, min_val=0.02, max_val=3.0)
    iface.add_input("Cloud Shadow Strength", "NodeSocketFloat", default=0.45, min_val=0.0, max_val=1.0, subtype="FACTOR")

    iface.panel("Cel, Rim & Haze")
    iface.add_input("Shadow Threshold", "NodeSocketFloat", default=0.42, min_val=0.0, max_val=1.0, subtype="FACTOR")
    iface.add_input("Shadow Feather", "NodeSocketFloat", default=0.06, min_val=0.001, max_val=0.35)
    iface.add_input("Cast Shadow Influence", "NodeSocketFloat", default=1.0, min_val=0.0, max_val=1.0, subtype="FACTOR")
    iface.add_input("Rim Color", "NodeSocketColor", default=hex_rgba("#F6FFBA"))
    iface.add_input("Rim Threshold", "NodeSocketFloat", default=0.72, min_val=0.0, max_val=1.0, subtype="FACTOR")
    iface.add_input("Rim Strength", "NodeSocketFloat", default=0.45, min_val=0.0, max_val=2.0)
    iface.add_input("Aerial Haze Color", "NodeSocketColor", default=hex_rgba("#92BCE8"))
    iface.add_input("Haze Distance", "NodeSocketFloat", default=120.0, min_val=1.0, max_val=1000.0)
    iface.add_input("Haze Strength", "NodeSocketFloat", default=0.24, min_val=0.0, max_val=1.0, subtype="FACTOR")
    iface.add_input("Brightness", "NodeSocketFloat", default=1.05, min_val=0.1, max_val=4.0)

    nodes, links = ng.nodes, ng.links
    g_in = nodes.new("NodeGroupInput")
    g_in.location = (-1650, 0)
    g_out = nodes.new("NodeGroupOutput")
    g_out.location = (1550, 0)

    # Blend mesh normal toward Up (0,0,1) so grass blades shade as a lush anime meadow
    geom = nodes.new("ShaderNodeNewGeometry")
    geom.location = (-1600, 320)
    up_norm = nodes.new("ShaderNodeMix")
    up_norm.data_type = "VECTOR"
    up_norm.location = (-1380, 320)
    links.new(g_in.outputs["Normal Up Blend"], up_norm.inputs[0])
    links.new(geom.outputs["Normal"], up_norm.inputs[4])
    up_norm.inputs[5].default_value = (0.0, 0.0, 1.0)

    light_val = _goo_light_with_custom_normal(
        nodes, links, up_norm.outputs[1], g_in.outputs["Cast Shadow Influence"], loc=(-1160, 320)
    )

    attr_t = nodes.new("ShaderNodeAttribute")
    attr_t.attribute_name = "blade_t"
    attr_t.location = (-1380, -140)

    attr_wind = nodes.new("ShaderNodeAttribute")
    attr_wind.attribute_name = "wind_gust"
    attr_wind.location = (-1380, -320)

    hf = math_node(nodes, links, "MULTIPLY", g_in.outputs["Shadow Feather"], 0.5, loc=(-620, 140))
    cel = map_range(
        nodes, links, light_val,
        fmin=math_node(nodes, links, "SUBTRACT", g_in.outputs["Shadow Threshold"], hf, clamp=True, loc=(-420, 180)),
        fmax=math_node(nodes, links, "ADD", g_in.outputs["Shadow Threshold"], hf, clamp=True, loc=(-420, 60)),
        loc=(-220, 120),
    )

    # Root -> Mid -> Tip
    grass_col = mix_color(nodes, links, attr_t.outputs["Fac"], g_in.outputs["Root Shadow Color"], g_in.outputs["Mid Grass Color"], loc=(-420, -140))
    grass_col = mix_color(
        nodes, links, map_range(nodes, links, attr_t.outputs["Fac"], 0.45, 0.95, 0.0, 1.0, loc=(-420, -280)),
        grass_col, g_in.outputs["Tip Grass Color"], loc=(-200, -140),
    )
    col = mix_color(nodes, links, cel, g_in.outputs["Root Shadow Color"], grass_col, loc=(40, 20))

    # Wind shimmer on upper blades
    wind_amt = math_node(
        nodes, links, "MULTIPLY",
        math_node(nodes, links, "MULTIPLY", attr_wind.outputs["Fac"], attr_t.outputs["Fac"], loc=(-200, -380)),
        g_in.outputs["Wind Shimmer Strength"], clamp=True, loc=(40, -260),
    )
    col = mix_color(nodes, links, wind_amt, col, g_in.outputs["Wind Shimmer Color"], loc=(280, 20))

    # Drifting cloud shadow patches
    cld = nodes.new("ShaderNodeTexNoise")
    cld.inputs["Detail"].default_value = 3.0
    cld.location = (-200, -580)
    links.new(geom.outputs["Position"], cld.inputs["Vector"])
    links.new(g_in.outputs["Cloud Shadow Scale"], cld.inputs["Scale"])
    cld_m = math_node(
        nodes, links, "MULTIPLY",
        map_range(nodes, links, cld.outputs["Fac"], 0.46, 0.62, 0.0, 1.0, loc=(40, -580)),
        g_in.outputs["Cloud Shadow Strength"], clamp=True, loc=(240, -580),
    )
    col = mix_color(nodes, links, cld_m, col, mix_color(nodes, links, 0.65, col, g_in.outputs["Cloud Shadow Color"], blend="MULTIPLY", loc=(280, -340)), loc=(520, 20))

    col = _add_rim_and_haze(
        nodes, links, col, cel,
        g_in.outputs["Rim Color"], g_in.outputs["Rim Threshold"], g_in.outputs["Rim Strength"],
        g_in.outputs["Aerial Haze Color"], g_in.outputs["Haze Distance"], g_in.outputs["Haze Strength"],
        loc=(880, 20),
    )

    emis = nodes.new("ShaderNodeEmission")
    emis.location = (1380, 40)
    links.new(col, emis.inputs["Color"])
    links.new(g_in.outputs["Brightness"], emis.inputs["Strength"])
    links.new(emis.outputs["Emission"], g_out.inputs["Shader"])
    return ng


def create_shinkai_cloud_shader() -> bpy.types.ShaderNodeTree:
    """
    Opaque Makoto Shinkai Gouache Cumulus Cloud Shader (no blurry alpha sphere sorting!).
    Uses painted gouache brush perturbation along the cel terminators + silver sun rim + horizon haze.
    """
    name = "Shinkai_Anime_Cloud_Shader"
    ng = bpy.data.node_groups.get(name) or bpy.data.node_groups.new(name, "ShaderNodeTree")
    iface = GroupInterfaceHelper(ng)
    iface.clear()
    iface.add_output("Shader", "NodeSocketShader")

    iface.panel("Cumulus Cloud Palette")
    iface.add_input("Cloud Sunlit Crown", "NodeSocketColor", default=hex_rgba("#FFFDF8"))
    iface.add_input("Cloud Warm Midtone", "NodeSocketColor", default=hex_rgba("#FFE2CA"))
    iface.add_input("Cloud Lavender Shadow", "NodeSocketColor", default=hex_rgba("#6A7CB5"))
    iface.add_input("Cloud Deep Undercut", "NodeSocketColor", default=hex_rgba("#3B457A"))

    iface.panel("Painted Gouache & Cel")
    iface.add_input("Crown Threshold", "NodeSocketFloat", default=0.72, min_val=0.0, max_val=1.0, subtype="FACTOR")
    iface.add_input("Shadow Threshold", "NodeSocketFloat", default=0.48, min_val=0.0, max_val=1.0, subtype="FACTOR")
    iface.add_input("Undercut Threshold", "NodeSocketFloat", default=0.25, min_val=0.0, max_val=1.0, subtype="FACTOR")
    iface.add_input("Cel Feather", "NodeSocketFloat", default=0.055, min_val=0.002, max_val=0.35)
    iface.add_input("Gouache Brush Scale", "NodeSocketFloat", default=3.8, min_val=0.2, max_val=30.0)
    iface.add_input("Gouache Brush Strength", "NodeSocketFloat", default=0.28, min_val=0.0, max_val=1.0, subtype="FACTOR")
    iface.add_input("Cast Shadow Influence", "NodeSocketFloat", default=1.0, min_val=0.0, max_val=1.0, subtype="FACTOR")

    iface.panel("Silver Rim & Horizon Haze")
    iface.add_input("Silver Rim Color", "NodeSocketColor", default=hex_rgba("#FFF5D1"))
    iface.add_input("Rim Threshold", "NodeSocketFloat", default=0.62, min_val=0.0, max_val=1.0, subtype="FACTOR")
    iface.add_input("Rim Strength", "NodeSocketFloat", default=0.85, min_val=0.0, max_val=2.5)
    iface.add_input("Aerial Haze Color", "NodeSocketColor", default=hex_rgba("#9EC5EC"))
    iface.add_input("Haze Distance", "NodeSocketFloat", default=320.0, min_val=5.0, max_val=2000.0)
    iface.add_input("Haze Strength", "NodeSocketFloat", default=0.28, min_val=0.0, max_val=1.0, subtype="FACTOR")
    iface.add_input("Brightness", "NodeSocketFloat", default=1.12, min_val=0.1, max_val=4.0)

    nodes, links = ng.nodes, ng.links
    g_in = nodes.new("NodeGroupInput")
    g_in.location = (-1650, 0)
    g_out = nodes.new("NodeGroupOutput")
    g_out.location = (1550, 0)

    light_val = _goo_light_with_custom_normal(nodes, links, None, g_in.outputs["Cast Shadow Influence"], loc=(-1400, 320))

    tc = nodes.new("ShaderNodeTexCoord")
    tc.location = (-1450, -180)
    brush = nodes.new("ShaderNodeTexNoise")
    brush.inputs["Detail"].default_value = 5.0
    brush.inputs["Roughness"].default_value = 0.65
    brush.location = (-1220, -180)
    links.new(tc.outputs["Object"], brush.inputs["Vector"])
    links.new(g_in.outputs["Gouache Brush Scale"], brush.inputs["Scale"])

    # Normal Z keeps cloud undersides naturally in cool shadow
    sep_n = nodes.new("ShaderNodeSeparateXYZ")
    sep_n.location = (-1220, -400)
    links.new(tc.outputs["Normal"], sep_n.inputs["Vector"])
    z_bias = math_node(nodes, links, "MULTIPLY", sep_n.outputs["Z"], 0.14, loc=(-980, -400))

    b_delta = math_node(
        nodes, links, "MULTIPLY",
        math_node(nodes, links, "SUBTRACT", brush.outputs["Fac"], 0.5, loc=(-980, -180)),
        math_node(nodes, links, "MULTIPLY", g_in.outputs["Gouache Brush Strength"], 0.35, loc=(-980, -280)),
        loc=(-780, -180),
    )

    shaded = math_node(
        nodes, links, "ADD",
        math_node(nodes, links, "ADD", light_val, b_delta, loc=(-560, 140)),
        z_bias, clamp=True, loc=(-380, 140),
    )

    hf = math_node(nodes, links, "MULTIPLY", g_in.outputs["Cel Feather"], 0.5, loc=(-380, -60))
    m_under = map_range(nodes, links, shaded, math_node(nodes, links, "SUBTRACT", g_in.outputs["Undercut Threshold"], hf, clamp=True, loc=(-180, -180)), math_node(nodes, links, "ADD", g_in.outputs["Undercut Threshold"], hf, clamp=True, loc=(-180, -280)), loc=(20, -200))
    m_mid = map_range(nodes, links, shaded, math_node(nodes, links, "SUBTRACT", g_in.outputs["Shadow Threshold"], hf, clamp=True, loc=(-180, 20)), math_node(nodes, links, "ADD", g_in.outputs["Shadow Threshold"], hf, clamp=True, loc=(-180, -80)), loc=(20, 0))
    m_crown = map_range(nodes, links, shaded, math_node(nodes, links, "SUBTRACT", g_in.outputs["Crown Threshold"], hf, clamp=True, loc=(-180, 220)), math_node(nodes, links, "ADD", g_in.outputs["Crown Threshold"], hf, clamp=True, loc=(-180, 120)), loc=(20, 180))

    col = mix_color(nodes, links, m_under, g_in.outputs["Cloud Deep Undercut"], g_in.outputs["Cloud Lavender Shadow"], loc=(220, -140))
    col = mix_color(nodes, links, m_mid, col, g_in.outputs["Cloud Warm Midtone"], loc=(420, -20))
    col = mix_color(nodes, links, m_crown, col, g_in.outputs["Cloud Sunlit Crown"], loc=(620, 100))

    col = _add_rim_and_haze(
        nodes, links, col, m_mid,
        g_in.outputs["Silver Rim Color"], g_in.outputs["Rim Threshold"], g_in.outputs["Rim Strength"],
        g_in.outputs["Aerial Haze Color"], g_in.outputs["Haze Distance"], g_in.outputs["Haze Strength"],
        loc=(920, 40),
    )

    emis = nodes.new("ShaderNodeEmission")
    emis.location = (1380, 60)
    links.new(col, emis.inputs["Color"])
    links.new(g_in.outputs["Brightness"], emis.inputs["Strength"])
    links.new(emis.outputs["Emission"], g_out.inputs["Shader"])
    return ng


# ==============================================================================
# 3. SEPARATE GEOMETRY NODE GENERATORS (TREE, BUSH, GRASS, CLOUD)
# ==============================================================================

def _build_crossed_leaf_card_geo(nodes, links, size_sock, loc=(-400, -400)):
    """Creates a 3-plane intersecting UV-mapped leaf card cluster inside Geometry Nodes."""
    x, y = loc
    grid = nodes.new("GeometryNodeMeshGrid")
    grid.inputs["Vertices X"].default_value = 2
    grid.inputs["Vertices Y"].default_value = 2
    grid.location = (x, y)
    links.new(size_sock, grid.inputs["Size X"])
    links.new(size_sock, grid.inputs["Size Y"])

    # Store clean 0..1 UV on corners (MapGrid position [-s/2..s/2] -> [0..1])
    pos = nodes.new("GeometryNodeInputPosition")
    pos.location = (x, y - 180)
    half_s = math_node(nodes, links, "MULTIPLY", size_sock, 0.5, loc=(x + 180, y - 120))
    neg_hs = math_node(nodes, links, "MULTIPLY", half_s, -1.0, loc=(x + 180, y - 240))
    sep = nodes.new("ShaderNodeSeparateXYZ")
    sep.location = (x + 180, y - 360)
    links.new(pos.outputs["Position"], sep.inputs["Vector"])
    ux = map_range(nodes, links, sep.outputs["X"], neg_hs, half_s, 0.0, 1.0, loc=(x + 360, y - 300))
    uy = map_range(nodes, links, sep.outputs["Y"], neg_hs, half_s, 0.0, 1.0, loc=(x + 360, y - 420))
    uv_vec = _combine_xyz(nodes, links, ux, uy, 0.0, loc=(x + 540, y - 360))
    card_uv = gn_store_attr(nodes, links, grid.outputs["Mesh"], "leaf_uv", "FLOAT_VECTOR", "CORNER", uv_vec, loc=(x + 720, y))

    # Rotate 3 crossed cards (0/90 X, 60 Z, -60 Z) so foliage looks full from every angle
    rots = [(math.radians(90), 0.0, 0.0), (math.radians(55), math.radians(35), math.radians(60)), (math.radians(55), math.radians(-35), math.radians(-60))]
    join = nodes.new("GeometryNodeJoinGeometry")
    join.location = (x + 1080, y)
    for idx, rot in enumerate(rots):
        xf = nodes.new("GeometryNodeTransform")
        xf.location = (x + 900, y - idx * 140)
        xf.inputs["Rotation"].default_value = rot
        links.new(card_uv, xf.inputs["Geometry"])
        links.new(xf.outputs["Geometry"], join.inputs["Geometry"])
    return join.outputs["Geometry"]


def create_shinkai_tree_generator() -> bpy.types.GeometryNodeTree:
    name = "Shinkai_Tree_Generator"
    ng = bpy.data.node_groups.get(name) or bpy.data.node_groups.new(name, "GeometryNodeTree")
    iface = GroupInterfaceHelper(ng)
    iface.clear()
    iface.add_output("Geometry", "NodeSocketGeometry")

    iface.panel("Trunk & Shape")
    iface.add_input("Seed", "NodeSocketInt", default=12, min_val=0, max_val=9999)
    iface.add_input("Trunk Height", "NodeSocketFloat", default=3.2, min_val=0.8, max_val=12.0)
    iface.add_input("Trunk Radius", "NodeSocketFloat", default=0.22, min_val=0.03, max_val=1.5)
    iface.add_input("Trunk Bend", "NodeSocketFloat", default=0.35, min_val=0.0, max_val=2.0)

    iface.panel("Branch Controllers")
    iface.add_input("Branch Count", "NodeSocketInt", default=9, min_val=2, max_val=32)
    iface.add_input("Branch Length", "NodeSocketFloat", default=1.6, min_val=0.3, max_val=6.0)
    iface.add_input("Branch Radius", "NodeSocketFloat", default=0.10, min_val=0.01, max_val=0.6)
    iface.add_input("Branch Angle", "NodeSocketFloat", default=0.65, min_val=0.1, max_val=1.4)
    iface.add_input("Twig Density", "NodeSocketInt", default=3, min_val=0, max_val=8)

    iface.panel("Leaf & Density Controllers")
    iface.add_input("Leaf Density", "NodeSocketInt", default=280, min_val=20, max_val=2500)
    iface.add_input("Leaf Size", "NodeSocketFloat", default=0.78, min_val=0.15, max_val=2.5)
    iface.add_input("Canopy Spread", "NodeSocketFloat", default=0.95, min_val=0.2, max_val=3.5)
    iface.add_input("Canopy Flatness", "NodeSocketFloat", default=0.68, min_val=0.25, max_val=1.6)

    iface.panel("Materials")
    iface.add_input("Bark Material", "NodeSocketMaterial")
    iface.add_input("Leaf Material", "NodeSocketMaterial")

    nodes, links = ng.nodes, ng.links
    g_in = nodes.new("NodeGroupInput")
    g_in.location = (-2100, 0)
    g_out = nodes.new("NodeGroupOutput")
    g_out.location = (2200, 0)

    # 1. Trunk Curve (Quadratic Bezier)
    trunk_curve = nodes.new("GeometryNodeCurveQuadraticBezier")
    trunk_curve.inputs["Resolution"].default_value = 12
    trunk_curve.inputs["Start"].default_value = (0.0, 0.0, 0.0)
    trunk_curve.location = (-1750, 500)
    mid_pt = _combine_xyz(
        nodes, links, g_in.outputs["Trunk Bend"],
        math_node(nodes, links, "MULTIPLY", g_in.outputs["Trunk Bend"], 0.35, loc=(-1900, 380)),
        math_node(nodes, links, "MULTIPLY", g_in.outputs["Trunk Height"], 0.52, loc=(-1900, 260)),
        loc=(-1900, 500),
    )
    top_pt = _combine_xyz(nodes, links, 0.0, 0.0, g_in.outputs["Trunk Height"], loc=(-1900, 620))
    links.new(mid_pt, trunk_curve.inputs["Middle"])
    links.new(top_pt, trunk_curve.inputs["End"])

    sp_t = nodes.new("GeometryNodeSplineParameter")
    sp_t.location = (-1750, 260)
    trunk_rad = math_node(
        nodes, links, "MULTIPLY",
        g_in.outputs["Trunk Radius"],
        map_range(nodes, links, sp_t.outputs["Factor"], 0.0, 1.0, 1.0, 0.28, loc=(-1560, 260)),
        loc=(-1380, 260),
    )
    set_t_rad = nodes.new("GeometryNodeSetCurveRadius")
    set_t_rad.location = (-1200, 460)
    links.new(trunk_curve.outputs["Curve"], _in(set_t_rad, ("Curve", "Geometry")))
    links.new(trunk_rad, set_t_rad.inputs["Radius"])

    prof = nodes.new("GeometryNodeCurvePrimitiveCircle")
    prof.inputs["Resolution"].default_value = 8
    prof.inputs["Radius"].default_value = 1.0
    prof.location = (-1200, 200)

    trunk_mesh = nodes.new("GeometryNodeCurveToMesh")
    trunk_mesh.inputs["Fill Caps"].default_value = True
    trunk_mesh.location = (-980, 440)
    links.new(set_t_rad.outputs[0], trunk_mesh.inputs["Curve"])
    links.new(prof.outputs["Curve"], trunk_mesh.inputs["Profile Curve"])

    # 2. Primary Branches along upper trunk
    # Spawn points along trunk from 45% to 98% height
    br_line = nodes.new("GeometryNodeMeshLine")
    br_line.location = (-1750, -60)
    links.new(g_in.outputs["Branch Count"], br_line.inputs["Count"])
    br_line.inputs["Start Location"].default_value = (0.0, 0.0, 0.48)
    br_line.inputs["Offset"].default_value = (0.0, 0.0, 0.05)

    idx_n = nodes.new("GeometryNodeInputIndex")
    idx_n.location = (-1750, -240)
    # Sample trunk spline at random factor [0.46, 0.98]
    br_fac = gn_random(nodes, links, "FLOAT", 0.46, 0.98, g_in.outputs["Seed"], idx_n.outputs["Index"], loc=(-1550, -200))
    samp_t = nodes.new("GeometryNodeSampleCurve")
    samp_t.mode = "FACTOR"
    samp_t.location = (-1350, -120)
    links.new(trunk_curve.outputs["Curve"], _in(samp_t, ("Curves", "Curve")))
    links.new(br_fac, samp_t.inputs["Factor"])

    set_br_pos = nodes.new("GeometryNodeSetPosition")
    set_br_pos.location = (-1140, -60)
    links.new(br_line.outputs["Mesh"], set_br_pos.inputs["Geometry"])
    links.new(samp_t.outputs["Position"], set_br_pos.inputs["Position"])

    # Branch curve primitive
    br_curve = nodes.new("GeometryNodeCurveQuadraticBezier")
    br_curve.inputs["Resolution"].default_value = 7
    br_curve.inputs["Start"].default_value = (0.0, 0.0, 0.0)
    br_curve.location = (-1350, -380)
    br_mid = _combine_xyz(
        nodes, links,
        math_node(nodes, links, "MULTIPLY", g_in.outputs["Branch Length"], 0.48, loc=(-1550, -380)),
        0.0,
        math_node(nodes, links, "MULTIPLY", g_in.outputs["Branch Length"], 0.36, loc=(-1550, -500)),
        loc=(-1550, -620),
    )
    br_end = _combine_xyz(
        nodes, links,
        g_in.outputs["Branch Length"],
        0.0,
        math_node(nodes, links, "MULTIPLY", g_in.outputs["Branch Length"], g_in.outputs["Branch Angle"], loc=(-1550, -740)),
        loc=(-1550, -860),
    )
    links.new(br_mid, br_curve.inputs["Middle"])
    links.new(br_end, br_curve.inputs["End"])

    sp_b = nodes.new("GeometryNodeSplineParameter")
    sp_b.location = (-1350, -640)
    set_b_rad = nodes.new("GeometryNodeSetCurveRadius")
    set_b_rad.location = (-1140, -380)
    links.new(br_curve.outputs["Curve"], _in(set_b_rad, ("Curve", "Geometry")))
    links.new(
        math_node(nodes, links, "MULTIPLY", g_in.outputs["Branch Radius"], map_range(nodes, links, sp_b.outputs["Factor"], 0.0, 1.0, 1.0, 0.18, loc=(-1140, -640)), loc=(-960, -540)),
        set_b_rad.inputs["Radius"],
    )

    # Instance primary branches radially around trunk
    br_yaw = math_node(nodes, links, "MULTIPLY", idx_n.outputs["Index"], 2.39996, loc=(-1140, -200))  # Golden angle spiral!
    br_jit = gn_random(nodes, links, "FLOAT", -0.25, 0.25, g_in.outputs["Seed"], idx_n.outputs["Index"], loc=(-1140, -800))
    br_rot = _combine_xyz(nodes, links, 0.0, br_jit, br_yaw, loc=(-940, -220))
    br_scl = gn_random(nodes, links, "FLOAT", 0.65, 1.15, g_in.outputs["Seed"], idx_n.outputs["Index"], loc=(-940, -340))

    inst_br = nodes.new("GeometryNodeInstanceOnPoints")
    inst_br.location = (-740, -120)
    links.new(set_br_pos.outputs["Geometry"], inst_br.inputs["Points"])
    links.new(set_b_rad.outputs[0], inst_br.inputs["Instance"])
    links.new(br_rot, _in(inst_br, ("Rotation", "Rotate")))
    links.new(_combine_xyz(nodes, links, br_scl, br_scl, br_scl, loc=(-740, -340)), inst_br.inputs["Scale"])

    real_br = nodes.new("GeometryNodeRealizeInstances")
    real_br.location = (-540, -120)
    links.new(inst_br.outputs["Instances"], real_br.inputs["Geometry"])

    br_mesh = nodes.new("GeometryNodeCurveToMesh")
    br_mesh.inputs["Fill Caps"].default_value = True
    br_mesh.location = (-340, 120)
    links.new(real_br.outputs["Geometry"], br_mesh.inputs["Curve"])
    links.new(prof.outputs["Curve"], br_mesh.inputs["Profile Curve"])

    # Trim branches to outer 55% so twigs & leaves leave inner forks/trunk visible
    trim_br = nodes.new("GeometryNodeTrimCurve")
    trim_br.mode = "FACTOR"
    trim_br.inputs["Start"].default_value = 0.45
    trim_br.inputs["End"].default_value = 1.0
    trim_br.location = (-540, -360)
    links.new(real_br.outputs["Geometry"], _in(trim_br, ("Curve", "Geometry")))

    # Secondary Twigs on outer halves of branches
    c2p_twig = nodes.new("GeometryNodeCurveToPoints")
    c2p_twig.mode = "COUNT"
    c2p_twig.location = (-340, -160)
    links.new(_out(trim_br, ("Curve", "Geometry")), _in(c2p_twig, ("Curve", "Geometry")))
    links.new(math_node(nodes, links, "MAXIMUM", g_in.outputs["Twig Density"], 1, loc=(-540, -280)), c2p_twig.inputs["Count"])

    twig_rot = gn_random(nodes, links, "FLOAT_VECTOR", (-0.6, -0.6, -3.14), (0.6, 0.6, 3.14), g_in.outputs["Seed"], loc=(-340, -360))
    inst_twig = nodes.new("GeometryNodeInstanceOnPoints")
    inst_twig.location = (-120, -160)
    links.new(c2p_twig.outputs["Points"], inst_twig.inputs["Points"])
    links.new(set_b_rad.outputs[0], inst_twig.inputs["Instance"])
    links.new(twig_rot, _in(inst_twig, ("Rotation", "Rotate")))
    inst_twig.inputs["Scale"].default_value = (0.45, 0.45, 0.45)

    real_twig = nodes.new("GeometryNodeRealizeInstances")
    real_twig.location = (80, -160)
    links.new(inst_twig.outputs["Instances"], real_twig.inputs["Geometry"])

    twig_mesh = nodes.new("GeometryNodeCurveToMesh")
    twig_mesh.inputs["Fill Caps"].default_value = True
    twig_mesh.location = (280, -160)
    links.new(real_twig.outputs["Geometry"], twig_mesh.inputs["Curve"])
    links.new(prof.outputs["Curve"], twig_mesh.inputs["Profile Curve"])

    # Join Trunk + Branches + Twigs -> Bark Material
    join_wood = nodes.new("GeometryNodeJoinGeometry")
    join_wood.location = (520, 200)
    links.new(trunk_mesh.outputs["Mesh"], join_wood.inputs["Geometry"])
    links.new(br_mesh.outputs["Mesh"], join_wood.inputs["Geometry"])
    links.new(twig_mesh.outputs["Mesh"], join_wood.inputs["Geometry"])

    wood_smooth = nodes.new("GeometryNodeSetShadeSmooth")
    wood_smooth.location = (720, 200)
    links.new(join_wood.outputs["Geometry"], wood_smooth.inputs["Geometry"])

    set_bark_mat = nodes.new("GeometryNodeSetMaterial")
    set_bark_mat.location = (920, 200)
    links.new(wood_smooth.outputs["Geometry"], set_bark_mat.inputs["Geometry"])
    links.new(g_in.outputs["Bark Material"], set_bark_mat.inputs["Material"])

    # 3. Foliage Leaf Canopy (distributed around branch/twig tips with outward Canopy Normal!)
    canopy_dome = nodes.new("GeometryNodeMeshUVSphere")
    canopy_dome.inputs["Segments"].default_value = 16
    canopy_dome.inputs["Rings"].default_value = 10
    canopy_dome.location = (-340, -680)
    links.new(g_in.outputs["Canopy Spread"], canopy_dome.inputs["Radius"])

    # Instance canopy domes at outer branch tips, then scatter `Leaf Density` cards!
    c2p_tips = nodes.new("GeometryNodeCurveToPoints")
    c2p_tips.mode = "COUNT"
    c2p_tips.inputs["Count"].default_value = 3
    c2p_tips.location = (-340, -520)
    links.new(_out(trim_br, ("Curve", "Geometry")), _in(c2p_tips, ("Curve", "Geometry")))

    tip_scale = _combine_xyz(nodes, links, 1.0, 1.0, g_in.outputs["Canopy Flatness"], loc=(-140, -680))
    inst_domes = nodes.new("GeometryNodeInstanceOnPoints")
    inst_domes.location = (60, -560)
    links.new(c2p_tips.outputs["Points"], inst_domes.inputs["Points"])
    links.new(canopy_dome.outputs["Mesh"], inst_domes.inputs["Instance"])
    links.new(tip_scale, inst_domes.inputs["Scale"])

    real_domes = nodes.new("GeometryNodeRealizeInstances")
    real_domes.location = (260, -560)
    links.new(inst_domes.outputs["Instances"], real_domes.inputs["Geometry"])

    # Convert merged canopy domes into volumetric puff points via Distribute Points on Faces
    dist_leaves = nodes.new("GeometryNodeDistributePointsOnFaces")
    dist_leaves.distribute_method = "RANDOM"
    dist_leaves.location = (460, -560)
    links.new(real_domes.outputs["Geometry"], dist_leaves.inputs["Mesh"])
    # Density scales smoothly from Leaf Density / surface area (~6 m^2)
    leaf_dens_val = math_node(nodes, links, "DIVIDE", g_in.outputs["Leaf Density"], 12.0, loc=(260, -760))
    links.new(leaf_dens_val, dist_leaves.inputs["Density"])
    links.new(g_in.outputs["Seed"], dist_leaves.inputs["Seed"])

    # Push points slightly inward/outward for rich multi-layered leaf thickness
    in_out_off = gn_random(nodes, links, "FLOAT_VECTOR", (-0.35, -0.35, -0.22), (0.35, 0.35, 0.28), g_in.outputs["Seed"], loc=(460, -780))
    leaf_pts = nodes.new("GeometryNodeSetPosition")
    leaf_pts.location = (660, -560)
    links.new(dist_leaves.outputs["Points"], leaf_pts.inputs["Geometry"])
    links.new(in_out_off, leaf_pts.inputs["Offset"])

    # Compute Smooth Outward Canopy Normal from canopy center (0, 0, TrunkHeight * 0.92)
    p_node = nodes.new("GeometryNodeInputPosition")
    p_node.location = (460, -980)
    canopy_ctr = _combine_xyz(
        nodes, links, 0.0, 0.0,
        math_node(nodes, links, "MULTIPLY", g_in.outputs["Trunk Height"], 0.92, loc=(260, -980)),
        loc=(460, -1100),
    )
    rel_vec = vec_node(nodes, links, "SUBTRACT", p_node.outputs["Position"], canopy_ctr, loc=(660, -980)).outputs["Vector"]
    smooth_norm = vec_node(nodes, links, "NORMALIZE", rel_vec, loc=(840, -980)).outputs["Vector"]
    canopy_dist = vec_node(nodes, links, "LENGTH", rel_vec, loc=(840, -1120)).outputs["Value"]
    depth_norm = map_range(nodes, links, canopy_dist, 0.2, math_node(nodes, links, "MULTIPLY", g_in.outputs["Canopy Spread"], 2.2, loc=(660, -1120)), 0.0, 1.0, loc=(1020, -1120))

    # Instance crossed anime leaf cards onto points
    leaf_card = _build_crossed_leaf_card_geo(nodes, links, g_in.outputs["Leaf Size"], loc=(-120, -1200))
    card_rot = gn_random(nodes, links, "FLOAT_VECTOR", (-0.8, -0.8, -3.14), (0.8, 0.8, 3.14), g_in.outputs["Seed"], loc=(660, -780))
    card_scl = gn_random(nodes, links, "FLOAT", 0.72, 1.28, g_in.outputs["Seed"], loc=(860, -780))

    inst_leaves = nodes.new("GeometryNodeInstanceOnPoints")
    inst_leaves.location = (1080, -560)
    links.new(leaf_pts.outputs["Geometry"], inst_leaves.inputs["Points"])
    links.new(leaf_card, inst_leaves.inputs["Instance"])
    links.new(card_rot, _in(inst_leaves, ("Rotation", "Rotate")))
    links.new(_combine_xyz(nodes, links, card_scl, card_scl, card_scl, loc=(1080, -780)), inst_leaves.inputs["Scale"])

    # Store smooth canopy_normal & canopy_depth on instances (then realize!)
    real_leaves = nodes.new("GeometryNodeRealizeInstances")
    real_leaves.location = (1280, -560)
    links.new(inst_leaves.outputs["Instances"], real_leaves.inputs["Geometry"])

    # Recompute outward normal per realized vertex relative to canopy center so every cluster shades smoothly
    leaf_geo = gn_store_attr(nodes, links, real_leaves.outputs["Geometry"], "canopy_normal", "FLOAT_VECTOR", "POINT", smooth_norm, loc=(1480, -560))
    leaf_geo = gn_store_attr(nodes, links, leaf_geo, "canopy_depth", "FLOAT", "POINT", depth_norm, loc=(1680, -560))

    set_leaf_mat = nodes.new("GeometryNodeSetMaterial")
    set_leaf_mat.location = (1880, -560)
    links.new(leaf_geo, set_leaf_mat.inputs["Geometry"])
    links.new(g_in.outputs["Leaf Material"], set_leaf_mat.inputs["Material"])

    # Combine Wood + Foliage
    join_all = nodes.new("GeometryNodeJoinGeometry")
    join_all.location = (2040, 0)
    links.new(set_bark_mat.outputs["Geometry"], join_all.inputs["Geometry"])
    links.new(set_leaf_mat.outputs["Geometry"], join_all.inputs["Geometry"])
    links.new(join_all.outputs["Geometry"], g_out.inputs["Geometry"])
    return ng


def create_shinkai_bush_generator() -> bpy.types.GeometryNodeTree:
    name = "Shinkai_Bush_Generator"
    ng = bpy.data.node_groups.get(name) or bpy.data.node_groups.new(name, "GeometryNodeTree")
    iface = GroupInterfaceHelper(ng)
    iface.clear()
    iface.add_output("Geometry", "NodeSocketGeometry")

    iface.panel("Bush Shape & Stems")
    iface.add_input("Seed", "NodeSocketInt", default=7, min_val=0, max_val=9999)
    iface.add_input("Bush Radius", "NodeSocketFloat", default=0.85, min_val=0.2, max_val=3.5)
    iface.add_input("Bush Height", "NodeSocketFloat", default=0.85, min_val=0.2, max_val=3.0)
    iface.add_input("Branch Count", "NodeSocketInt", default=8, min_val=0, max_val=24)

    iface.panel("Leaf & Density Controllers")
    iface.add_input("Leaf Density", "NodeSocketInt", default=160, min_val=15, max_val=1200)
    iface.add_input("Leaf Size", "NodeSocketFloat", default=0.52, min_val=0.12, max_val=1.5)
    iface.add_input("Puffiness", "NodeSocketFloat", default=0.28, min_val=0.0, max_val=1.0)

    iface.panel("Materials")
    iface.add_input("Bark Material", "NodeSocketMaterial")
    iface.add_input("Leaf Material", "NodeSocketMaterial")

    nodes, links = ng.nodes, ng.links
    g_in = nodes.new("NodeGroupInput")
    g_in.location = (-1600, 0)
    g_out = nodes.new("NodeGroupOutput")
    g_out.location = (1700, 0)

    # Inner woody stems radiating from (0,0,0)
    stem_pts = nodes.new("GeometryNodeMeshLine")
    stem_pts.inputs["Start Location"].default_value = (0, 0, 0)
    stem_pts.inputs["Offset"].default_value = (0, 0, 0)
    stem_pts.location = (-1350, 320)
    links.new(math_node(nodes, links, "MAXIMUM", g_in.outputs["Branch Count"], 1, loc=(-1450, 420)), stem_pts.inputs["Count"])

    stem_c = nodes.new("GeometryNodeCurveQuadraticBezier")
    stem_c.inputs["Resolution"].default_value = 5
    stem_c.inputs["Start"].default_value = (0, 0, 0)
    stem_c.inputs["Middle"].default_value = (0.18, 0.0, 0.25)
    stem_c.location = (-1350, 120)
    links.new(_combine_xyz(nodes, links, math_node(nodes, links, "MULTIPLY", g_in.outputs["Bush Radius"], 0.65, loc=(-1450, 20)), 0.0, math_node(nodes, links, "MULTIPLY", g_in.outputs["Bush Height"], 0.65, loc=(-1450, -80)), loc=(-1450, 120)), stem_c.inputs["End"])

    set_sr = nodes.new("GeometryNodeSetCurveRadius")
    set_sr.inputs["Radius"].default_value = 0.032
    set_sr.location = (-1140, 120)
    links.new(stem_c.outputs["Curve"], _in(set_sr, ("Curve", "Geometry")))

    inst_stems = nodes.new("GeometryNodeInstanceOnPoints")
    inst_stems.location = (-940, 260)
    links.new(stem_pts.outputs["Mesh"], inst_stems.inputs["Points"])
    links.new(set_sr.outputs[0], inst_stems.inputs["Instance"])
    links.new(gn_random(nodes, links, "FLOAT_VECTOR", (-0.3, -0.3, -3.14), (0.3, 0.3, 3.14), g_in.outputs["Seed"], loc=(-1140, 320)), _in(inst_stems, ("Rotation", "Rotate")))

    real_stems = nodes.new("GeometryNodeRealizeInstances")
    real_stems.location = (-740, 260)
    links.new(inst_stems.outputs["Instances"], real_stems.inputs["Geometry"])

    prof = nodes.new("GeometryNodeCurvePrimitiveCircle")
    prof.inputs["Resolution"].default_value = 6
    prof.inputs["Radius"].default_value = 1.0
    prof.location = (-740, 80)

    stem_mesh = nodes.new("GeometryNodeCurveToMesh")
    stem_mesh.inputs["Fill Caps"].default_value = True
    stem_mesh.location = (-520, 240)
    links.new(real_stems.outputs["Geometry"], stem_mesh.inputs["Curve"])
    links.new(prof.outputs["Curve"], stem_mesh.inputs["Profile Curve"])

    set_bark = nodes.new("GeometryNodeSetMaterial")
    set_bark.location = (-280, 240)
    links.new(stem_mesh.outputs["Mesh"], set_bark.inputs["Geometry"])
    links.new(g_in.outputs["Bark Material"], set_bark.inputs["Material"])

    # Outer Bush Dome -> Distribute leaf cards
    dome = nodes.new("GeometryNodeMeshUVSphere")
    dome.inputs["Segments"].default_value = 18
    dome.inputs["Rings"].default_value = 10
    dome.inputs["Radius"].default_value = 1.0
    dome.location = (-1140, -340)

    xf_dome = nodes.new("GeometryNodeTransform")
    xf_dome.location = (-920, -340)
    links.new(dome.outputs["Mesh"], xf_dome.inputs["Geometry"])
    links.new(
        _combine_xyz(
            nodes, links, 0.0, 0.0,
            math_node(nodes, links, "MULTIPLY", g_in.outputs["Bush Height"], 0.48, loc=(-1140, -520)),
            loc=(-1140, -640),
        ),
        xf_dome.inputs["Translation"],
    )
    links.new(_combine_xyz(nodes, links, g_in.outputs["Bush Radius"], g_in.outputs["Bush Radius"], math_node(nodes, links, "MULTIPLY", g_in.outputs["Bush Height"], 0.72, loc=(-1140, -760)), loc=(-920, -580)), xf_dome.inputs["Scale"])

    dist_b = nodes.new("GeometryNodeDistributePointsOnFaces")
    dist_b.location = (-700, -340)
    links.new(xf_dome.outputs["Geometry"], dist_b.inputs["Mesh"])
    links.new(math_node(nodes, links, "DIVIDE", g_in.outputs["Leaf Density"], 4.0, loc=(-920, -740)), dist_b.inputs["Density"])
    links.new(g_in.outputs["Seed"], dist_b.inputs["Seed"])

    puff_off = gn_random(
        nodes, links, "FLOAT_VECTOR",
        _combine_xyz(nodes, links, math_node(nodes, links, "MULTIPLY", g_in.outputs["Puffiness"], -1.0, loc=(-700, -580)), math_node(nodes, links, "MULTIPLY", g_in.outputs["Puffiness"], -1.0, loc=(-700, -680)), math_node(nodes, links, "MULTIPLY", g_in.outputs["Puffiness"], -0.5, loc=(-700, -780)), loc=(-520, -620)),
        _combine_xyz(nodes, links, g_in.outputs["Puffiness"], g_in.outputs["Puffiness"], g_in.outputs["Puffiness"], loc=(-520, -760)),
        g_in.outputs["Seed"], loc=(-340, -620),
    )
    b_pts = nodes.new("GeometryNodeSetPosition")
    b_pts.location = (-160, -340)
    links.new(dist_b.outputs["Points"], b_pts.inputs["Geometry"])
    links.new(puff_off, b_pts.inputs["Offset"])

    leaf_card = _build_crossed_leaf_card_geo(nodes, links, g_in.outputs["Leaf Size"], loc=(-520, -1080))
    inst_l = nodes.new("GeometryNodeInstanceOnPoints")
    inst_l.location = (100, -340)
    links.new(b_pts.outputs["Geometry"], inst_l.inputs["Points"])
    links.new(leaf_card, inst_l.inputs["Instance"])
    links.new(gn_random(nodes, links, "FLOAT_VECTOR", (-0.8, -0.8, -3.14), (0.8, 0.8, 3.14), g_in.outputs["Seed"], loc=(-160, -560)), _in(inst_l, ("Rotation", "Rotate")))
    sc = gn_random(nodes, links, "FLOAT", 0.7, 1.25, g_in.outputs["Seed"], loc=(-160, -720))
    links.new(_combine_xyz(nodes, links, sc, sc, sc, loc=(100, -560)), inst_l.inputs["Scale"])

    real_l = nodes.new("GeometryNodeRealizeInstances")
    real_l.location = (340, -340)
    links.new(inst_l.outputs["Instances"], real_l.inputs["Geometry"])

    # Outward normal from bush center (0, 0, BushHeight * 0.38)
    pos_n = nodes.new("GeometryNodeInputPosition")
    pos_n.location = (100, -820)
    b_ctr = _combine_xyz(nodes, links, 0.0, 0.0, math_node(nodes, links, "MULTIPLY", g_in.outputs["Bush Height"], 0.38, loc=(-160, -880)), loc=(100, -960))
    rel = vec_node(nodes, links, "SUBTRACT", pos_n.outputs["Position"], b_ctr, loc=(340, -820)).outputs["Vector"]
    bnorm = vec_node(nodes, links, "NORMALIZE", rel, loc=(540, -820)).outputs["Vector"]
    bdepth = map_range(nodes, links, vec_node(nodes, links, "LENGTH", rel, loc=(540, -960)).outputs["Value"], 0.1, g_in.outputs["Bush Radius"], 0.0, 1.0, loc=(720, -960))

    l_geo = gn_store_attr(nodes, links, real_l.outputs["Geometry"], "canopy_normal", "FLOAT_VECTOR", "POINT", bnorm, loc=(600, -340))
    l_geo = gn_store_attr(nodes, links, l_geo, "canopy_depth", "FLOAT", "POINT", bdepth, loc=(820, -340))

    set_leaf = nodes.new("GeometryNodeSetMaterial")
    set_leaf.location = (1040, -340)
    links.new(l_geo, set_leaf.inputs["Geometry"])
    links.new(g_in.outputs["Leaf Material"], set_leaf.inputs["Material"])

    join = nodes.new("GeometryNodeJoinGeometry")
    join.location = (1380, 0)
    links.new(set_bark.outputs["Geometry"], join.inputs["Geometry"])
    links.new(set_leaf.outputs["Geometry"], join.inputs["Geometry"])
    links.new(join.outputs["Geometry"], g_out.inputs["Geometry"])
    return ng


def create_shinkai_grass_generator() -> bpy.types.GeometryNodeTree:
    name = "Shinkai_Grass_Generator"
    ng = bpy.data.node_groups.get(name) or bpy.data.node_groups.new(name, "GeometryNodeTree")
    iface = GroupInterfaceHelper(ng)
    iface.clear()
    iface.add_output("Geometry", "NodeSocketGeometry")

    iface.panel("Density & Blade Size")
    iface.add_input("Geometry", "NodeSocketGeometry")
    iface.add_input("Seed", "NodeSocketInt", default=42, min_val=0, max_val=9999)
    iface.add_input("Grass Density", "NodeSocketFloat", default=220.0, min_val=5.0, max_val=1500.0)
    iface.add_input("Blade Height", "NodeSocketFloat", default=0.38, min_val=0.05, max_val=2.0)
    iface.add_input("Blade Width", "NodeSocketFloat", default=0.026, min_val=0.005, max_val=0.15)
    iface.add_input("Wildflower Density", "NodeSocketFloat", default=10.0, min_val=0.0, max_val=150.0)

    iface.panel("Wind Animation Controllers")
    iface.add_input("Wind Strength", "NodeSocketFloat", default=0.16, min_val=0.0, max_val=1.0)
    iface.add_input("Wind Wave Scale", "NodeSocketFloat", default=0.65, min_val=0.05, max_val=5.0)
    iface.add_input("Wind Phase", "NodeSocketFloat", default=0.0, min_val=-100.0, max_val=100.0)

    iface.panel("Materials")
    iface.add_input("Grass Material", "NodeSocketMaterial")
    iface.add_input("Ground Material", "NodeSocketMaterial")
    iface.add_input("Flower Material", "NodeSocketMaterial")

    nodes, links = ng.nodes, ng.links
    g_in = nodes.new("NodeGroupInput")
    g_in.location = (-1850, 0)
    g_out = nodes.new("NodeGroupOutput")
    g_out.location = (1800, 0)

    # 1. Curved Tapered Anime Grass Blade Prototype (4-segment curved spline -> Ribbon Mesh)
    blade_line = nodes.new("GeometryNodeCurveQuadraticBezier")
    blade_line.inputs["Resolution"].default_value = 5
    blade_line.inputs["Start"].default_value = (0.0, 0.0, 0.0)
    blade_line.location = (-1550, -320)
    links.new(_combine_xyz(nodes, links, 0.0, 0.04, math_node(nodes, links, "MULTIPLY", g_in.outputs["Blade Height"], 0.55, loc=(-1720, -380)), loc=(-1720, -240)), blade_line.inputs["Middle"])
    links.new(_combine_xyz(nodes, links, 0.02, 0.12, g_in.outputs["Blade Height"], loc=(-1720, -500)), blade_line.inputs["End"])

    sp = nodes.new("GeometryNodeSplineParameter")
    sp.location = (-1550, -560)
    # Taper from full width at root -> razor point at tip
    blade_rad = math_node(
        nodes, links, "MULTIPLY", g_in.outputs["Blade Width"],
        map_range(nodes, links, sp.outputs["Factor"], 0.0, 1.0, 1.0, 0.02, loc=(-1350, -560)),
        loc=(-1160, -560),
    )
    set_b_rad = nodes.new("GeometryNodeSetCurveRadius")
    set_b_rad.location = (-960, -320)
    links.new(blade_line.outputs["Curve"], _in(set_b_rad, ("Curve", "Geometry")))
    links.new(blade_rad, set_b_rad.inputs["Radius"])

    # Flat ribbon profile (2-vertex line along X)
    prof_line = nodes.new("GeometryNodeCurvePrimitiveLine")
    prof_line.inputs["Start"].default_value = (-1.0, 0.0, 0.0)
    prof_line.inputs["End"].default_value = (1.0, 0.0, 0.0)
    prof_line.location = (-1160, -760)

    blade_mesh = nodes.new("GeometryNodeCurveToMesh")
    blade_mesh.location = (-740, -320)
    links.new(set_b_rad.outputs[0], blade_mesh.inputs["Curve"])
    links.new(prof_line.outputs["Curve"], blade_mesh.inputs["Profile Curve"])

    # Store blade_t (0 root -> 1 tip) based on Z / Blade Height
    b_pos = nodes.new("GeometryNodeInputPosition")
    b_pos.location = (-740, -560)
    sep_bp = nodes.new("ShaderNodeSeparateXYZ")
    sep_bp.location = (-560, -560)
    links.new(b_pos.outputs["Position"], sep_bp.inputs["Vector"])
    b_t_val = map_range(nodes, links, sep_bp.outputs["Z"], 0.0, g_in.outputs["Blade Height"], 0.0, 1.0, loc=(-360, -560))
    blade_mesh_attr = gn_store_attr(nodes, links, blade_mesh.outputs["Mesh"], "blade_t", "FLOAT", "POINT", b_t_val, loc=(-160, -320))

    # 2. Distribute Grass Points across Ground Geometry
    dist_g = nodes.new("GeometryNodeDistributePointsOnFaces")
    dist_g.location = (-740, 160)
    links.new(g_in.outputs["Geometry"], dist_g.inputs["Mesh"])
    links.new(g_in.outputs["Grass Density"], dist_g.inputs["Density"])
    links.new(g_in.outputs["Seed"], dist_g.inputs["Seed"])

    # Use the rotation supplied by Distribute Points on Faces. Blender aligns
    # each point's local +Z axis to the actual face normal, so blades follow
    # slopes, spheres and other curved meshes instead of tilting randomly.
    # Random scale remains, but random pitch/roll is deliberately removed.
    g_scl = gn_random(nodes, links, "FLOAT_VECTOR", (0.82, 0.82, 0.78), (1.22, 1.22, 1.28), g_in.outputs["Seed"], loc=(-520, 140))

    inst_g = nodes.new("GeometryNodeInstanceOnPoints")
    inst_g.location = (60, 0)
    links.new(dist_g.outputs["Points"], inst_g.inputs["Points"])
    links.new(blade_mesh_attr, inst_g.inputs["Instance"])
    links.new(dist_g.outputs["Rotation"], _in(inst_g, ("Rotation", "Rotate")))
    links.new(g_scl, inst_g.inputs["Scale"])

    real_g = nodes.new("GeometryNodeRealizeInstances")
    real_g.location = (280, 0)
    links.new(inst_g.outputs["Instances"], real_g.inputs["Geometry"])

    # 3. World-Space Wind Wave Bend (bends tips & stores `wind_gust` for shimmer highlight!)
    w_pos = nodes.new("GeometryNodeInputPosition")
    w_pos.location = (60, -320)
    wind_wave = nodes.new("ShaderNodeTexWave")
    wind_wave.wave_type = "BANDS"
    wind_wave.bands_direction = "DIAGONAL"
    wind_wave.inputs["Distortion"].default_value = 3.5
    wind_wave.inputs["Detail"].default_value = 2.0
    wind_wave.location = (280, -320)
    links.new(w_pos.outputs["Position"], wind_wave.inputs["Vector"])
    links.new(g_in.outputs["Wind Wave Scale"], wind_wave.inputs["Scale"])
    links.new(g_in.outputs["Wind Phase"], wind_wave.inputs["Phase Offset"])

    attr_bt = nodes.new("GeometryNodeInputNamedAttribute")
    attr_bt.data_type = "FLOAT"
    attr_bt.inputs["Name"].default_value = "blade_t"
    attr_bt.location = (280, -560)

    bend_amt = math_node(
        nodes, links, "MULTIPLY",
        math_node(nodes, links, "MULTIPLY", wind_wave.outputs["Fac"], _out(attr_bt, "Attribute"), loc=(480, -420)),
        g_in.outputs["Wind Strength"], loc=(680, -420),
    )
    bend_vec = _combine_xyz(nodes, links, bend_amt, math_node(nodes, links, "MULTIPLY", bend_amt, 0.45, loc=(680, -560)), 0.0, loc=(880, -420))

    bent_g = nodes.new("GeometryNodeSetPosition")
    bent_g.location = (880, 0)
    links.new(real_g.outputs["Geometry"], bent_g.inputs["Geometry"])
    links.new(bend_vec, bent_g.inputs["Offset"])

    gust_val = map_range(nodes, links, wind_wave.outputs["Fac"], 0.55, 0.85, 0.0, 1.0, loc=(880, -220))
    bent_g = gn_store_attr(nodes, links, bent_g.outputs["Geometry"], "wind_gust", "FLOAT", "POINT", gust_val, loc=(1100, 0))

    set_grass_mat = nodes.new("GeometryNodeSetMaterial")
    set_grass_mat.location = (1320, 0)
    links.new(bent_g, set_grass_mat.inputs["Geometry"])
    links.new(g_in.outputs["Grass Material"], set_grass_mat.inputs["Material"])

    # 4. Wildflowers scattered above meadow
    dist_f = nodes.new("GeometryNodeDistributePointsOnFaces")
    dist_f.location = (-740, 480)
    links.new(g_in.outputs["Geometry"], dist_f.inputs["Mesh"])
    links.new(g_in.outputs["Wildflower Density"], dist_f.inputs["Density"])
    links.new(math_node(nodes, links, "ADD", g_in.outputs["Seed"], 99, loc=(-940, 480)), dist_f.inputs["Seed"])

    flw_disc = nodes.new("GeometryNodeMeshCircle")
    flw_disc.fill_type = "NGON"
    flw_disc.inputs["Vertices"].default_value = 5
    flw_disc.inputs["Radius"].default_value = 0.038
    flw_disc.location = (-520, 660)
    flw_lift = nodes.new("GeometryNodeTransform")
    flw_lift.location = (-320, 660)
    links.new(flw_disc.outputs["Mesh"], flw_lift.inputs["Geometry"])
    links.new(_combine_xyz(nodes, links, 0.0, 0.0, math_node(nodes, links, "MULTIPLY", g_in.outputs["Blade Height"], 0.92, loc=(-520, 780)), loc=(-320, 780)), flw_lift.inputs["Translation"])

    inst_f = nodes.new("GeometryNodeInstanceOnPoints")
    inst_f.location = (60, 480)
    links.new(dist_f.outputs["Points"], inst_f.inputs["Points"])
    links.new(flw_lift.outputs["Geometry"], inst_f.inputs["Instance"])
    # Wildflowers also inherit the surface-normal orientation.
    links.new(dist_f.outputs["Rotation"], _in(inst_f, ("Rotation", "Rotate")))

    set_flw_mat = nodes.new("GeometryNodeSetMaterial")
    set_flw_mat.location = (1320, 480)
    links.new(inst_f.outputs["Instances"], set_flw_mat.inputs["Geometry"])
    links.new(g_in.outputs["Flower Material"], set_flw_mat.inputs["Material"])

    # 5. Base Ground Mesh with Meadow Ground Material
    set_gnd_mat = nodes.new("GeometryNodeSetMaterial")
    set_gnd_mat.location = (1320, 240)
    links.new(g_in.outputs["Geometry"], set_gnd_mat.inputs["Geometry"])
    links.new(g_in.outputs["Ground Material"], set_gnd_mat.inputs["Material"])

    join_all = nodes.new("GeometryNodeJoinGeometry")
    join_all.location = (1580, 120)
    links.new(set_gnd_mat.outputs["Geometry"], join_all.inputs["Geometry"])
    links.new(set_grass_mat.outputs["Geometry"], join_all.inputs["Geometry"])
    links.new(set_flw_mat.outputs["Geometry"], join_all.inputs["Geometry"])
    links.new(join_all.outputs["Geometry"], g_out.inputs["Geometry"])
    return ng


def create_shinkai_cloud_generator() -> bpy.types.GeometryNodeTree:
    """
    Seamless Towering Anime Cumulus Cloud Generator:
    Layered dome points -> Points to Volume -> Volume to Mesh -> Cauliflower Billow Displacement -> Flat Base!
    """
    name = "Shinkai_Cloud_Generator"
    ng = bpy.data.node_groups.get(name) or bpy.data.node_groups.new(name, "GeometryNodeTree")
    iface = GroupInterfaceHelper(ng)
    iface.clear()
    iface.add_output("Geometry", "NodeSocketGeometry")

    iface.panel("Cumulus Silhouette & Density")
    iface.add_input("Seed", "NodeSocketInt", default=5, min_val=0, max_val=9999)
    iface.add_input("Cloud Width", "NodeSocketFloat", default=4.8, min_val=1.0, max_val=20.0)
    iface.add_input("Cloud Height", "NodeSocketFloat", default=2.6, min_val=0.5, max_val=12.0)
    iface.add_input("Puff Density", "NodeSocketInt", default=26, min_val=6, max_val=80)
    iface.add_input("Puff Radius", "NodeSocketFloat", default=1.05, min_val=0.2, max_val=4.0)

    iface.panel("Cauliflower Billows & Resolution")
    iface.add_input("Billow Scale", "NodeSocketFloat", default=1.45, min_val=0.2, max_val=8.0)
    iface.add_input("Billow Strength", "NodeSocketFloat", default=0.45, min_val=0.0, max_val=2.0)
    iface.add_input("Voxel Resolution", "NodeSocketInt", default=64, min_val=24, max_val=128)
    iface.add_input("Cloud Material", "NodeSocketMaterial")

    nodes, links = ng.nodes, ng.links
    g_in = nodes.new("NodeGroupInput")
    g_in.location = (-1650, 0)
    g_out = nodes.new("NodeGroupOutput")
    g_out.location = (1450, 0)

    # Create tapered towering cumulus core from Mesh Line + random pyramid spread
    line = nodes.new("GeometryNodeMeshLine")
    line.inputs["Start Location"].default_value = (0, 0, 0)
    line.inputs["Offset"].default_value = (0, 0, 0)
    line.location = (-1380, 120)
    links.new(g_in.outputs["Puff Density"], line.inputs["Count"])

    idx = nodes.new("GeometryNodeInputIndex")
    idx.location = (-1380, -120)
    t_h = math_node(
        nodes, links, "DIVIDE", idx.outputs["Index"],
        math_node(nodes, links, "MAXIMUM", g_in.outputs["Puff Density"], 1, loc=(-1380, -240)),
        clamp=True, loc=(-1180, -120),
    )
    # Taper width toward top of cumulus tower!
    w_taper = math_node(
        nodes, links, "MULTIPLY",
        math_node(nodes, links, "MULTIPLY", g_in.outputs["Cloud Width"], 0.5, loc=(-1180, 260)),
        map_range(nodes, links, t_h, 0.0, 1.0, 1.0, 0.18, loc=(-980, -120)),
        loc=(-780, 60),
    )
    rx = math_node(nodes, links, "MULTIPLY", gn_random(nodes, links, "FLOAT", -1.0, 1.0, g_in.outputs["Seed"], idx.outputs["Index"], loc=(-980, 260)), w_taper, loc=(-580, 180))
    ry = math_node(nodes, links, "MULTIPLY", gn_random(nodes, links, "FLOAT", -0.45, 0.45, math_node(nodes, links, "ADD", g_in.outputs["Seed"], 33, loc=(-1180, 420)), idx.outputs["Index"], loc=(-980, 400)), w_taper, loc=(-580, 320))
    rz = math_node(nodes, links, "MULTIPLY", t_h, g_in.outputs["Cloud Height"], loc=(-580, -60))

    p_pos = nodes.new("GeometryNodeSetPosition")
    p_pos.location = (-360, 120)
    links.new(line.outputs["Mesh"], p_pos.inputs["Geometry"])
    links.new(_combine_xyz(nodes, links, rx, ry, rz, loc=(-360, -80)), p_pos.inputs["Position"])

    # Fuse puffs seamlessly via Points to Volume -> Volume to Mesh
    p2v = nodes.new("GeometryNodePointsToVolume")
    # Blender's Geometry Nodes API changed across releases. Older versions
    # expose resolution_mode + Voxel Amount; newer builds may expose a
    # different socket/property set. Only touch properties that exist.
    if hasattr(p2v, "resolution_mode"):
        try:
            p2v.resolution_mode = "VOXEL_AMOUNT"
        except (TypeError, ValueError, AttributeError):
            pass
    p2v.inputs["Density"].default_value = 1.0
    p2v.location = (-120, 120)
    links.new(p_pos.outputs["Geometry"], p2v.inputs["Points"])
    if "Voxel Amount" in p2v.inputs:
        links.new(g_in.outputs["Voxel Resolution"], p2v.inputs["Voxel Amount"])
    elif "Voxel Size" in p2v.inputs:
        # Convert requested resolution to an approximate voxel size.
        voxel_size = math_node(nodes, links, "DIVIDE", 1.0, g_in.outputs["Voxel Resolution"], loc=(-360, -360))
        links.new(voxel_size, p2v.inputs["Voxel Size"])
    if "Radius" in p2v.inputs:
        links.new(g_in.outputs["Puff Radius"], p2v.inputs["Radius"])

    v2m = nodes.new("GeometryNodeVolumeToMesh")
    if hasattr(v2m, "resolution_mode"):
        try:
            v2m.resolution_mode = "GRID"
        except (TypeError, ValueError, AttributeError):
            pass
    if "Threshold" in v2m.inputs:
        v2m.inputs["Threshold"].default_value = 0.25
    v2m.inputs["Adaptivity"].default_value = 0.12
    v2m.location = (120, 120)
    links.new(p2v.outputs["Volume"], v2m.inputs["Volume"])

    # Cauliflower Billow Displacement (Inverted Voronoi F1 = round puffy cumulus bumps!)
    pos_n = nodes.new("GeometryNodeInputPosition")
    pos_n.location = (120, -140)
    nrm_n = nodes.new("GeometryNodeInputNormal")
    nrm_n.location = (120, -260)

    vor = nodes.new("ShaderNodeTexVoronoi")
    vor.feature = "F1"
    vor.location = (320, -140)
    links.new(pos_n.outputs["Position"], vor.inputs["Vector"])
    links.new(g_in.outputs["Billow Scale"], vor.inputs["Scale"])

    puff_bump = math_node(
        nodes, links, "MULTIPLY",
        math_node(nodes, links, "SUBTRACT", 0.85, vor.outputs["Distance"], clamp=True, loc=(520, -140)),
        g_in.outputs["Billow Strength"], loc=(700, -140),
    )
    disp_vec = vec_node(nodes, links, "SCALE", nrm_n.outputs["Normal"], scale=puff_bump, loc=(700, -320)).outputs["Vector"]

    disp = nodes.new("GeometryNodeSetPosition")
    disp.location = (880, 120)
    links.new(v2m.outputs["Mesh"], disp.inputs["Geometry"])
    links.new(disp_vec, disp.inputs["Offset"])

    # Flatten bottom base (Z < 0) so cumulus sits cleanly on atmospheric inversion layer
    pos2 = nodes.new("GeometryNodeInputPosition")
    pos2.location = (680, -520)
    sep2 = nodes.new("ShaderNodeSeparateXYZ")
    sep2.location = (860, -520)
    links.new(pos2.outputs["Position"], sep2.inputs["Vector"])
    flat_z = math_node(nodes, links, "MAXIMUM", sep2.outputs["Z"], -0.15, loc=(1020, -520))
    flat_p = _combine_xyz(nodes, links, sep2.outputs["X"], sep2.outputs["Y"], flat_z, loc=(1020, -360))

    base_flat = nodes.new("GeometryNodeSetPosition")
    base_flat.location = (1080, 120)
    links.new(disp.outputs["Geometry"], base_flat.inputs["Geometry"])
    links.new(flat_p, base_flat.inputs["Position"])

    smooth = nodes.new("GeometryNodeSetShadeSmooth")
    smooth.location = (1260, 120)
    links.new(base_flat.outputs["Geometry"], smooth.inputs["Geometry"])

    set_mat = nodes.new("GeometryNodeSetMaterial")
    set_mat.location = (1260, -80)
    links.new(smooth.outputs["Geometry"], set_mat.inputs["Geometry"])
    links.new(g_in.outputs["Cloud Material"], set_mat.inputs["Material"])
    links.new(set_mat.outputs["Geometry"], g_out.inputs["Geometry"])
    return ng


# ==============================================================================
# 4. MATERIAL PRESETS & SHOWCASE BUILDER
# ==============================================================================

def _make_mat(name: str, ng: bpy.types.ShaderNodeTree, params: dict, alpha_clip: bool = False):
    mat = bpy.data.materials.get(name) or bpy.data.materials.new(name=name)
    mat.use_nodes = True
    if alpha_clip:
        if hasattr(mat, "blend_method"):
            mat.blend_method = "CLIP"
        if hasattr(mat, "surface_render_method"):
            mat.surface_render_method = "DITHERED"
        if hasattr(mat, "shadow_method"):
            mat.shadow_method = "CLIP"

    nodes = mat.node_tree.nodes
    links = mat.node_tree.links
    nodes.clear()

    grp = nodes.new("ShaderNodeGroup")
    grp.node_tree = ng
    grp.name = "Shinkai_Controller"
    grp.location = (0, 0)
    for k, v in params.items():
        if k in grp.inputs:
            grp.inputs[k].default_value = v

    out = nodes.new("ShaderNodeOutputMaterial")
    out.location = (320, 0)
    links.new(grp.outputs["Shader"], out.inputs["Surface"])
    return mat


def build_all_shinkai_nature_system():
    # Shader Node Groups
    sh_bark = create_shinkai_bark_shader()
    sh_leaf = create_shinkai_leaf_shader("Shinkai_Anime_Leaf_Shader", with_flowers=False)
    sh_bush = create_shinkai_leaf_shader("Shinkai_Anime_Bush_Shader", with_flowers=True)
    sh_grass = create_shinkai_grass_shader()
    sh_cloud = create_shinkai_cloud_shader()

    # Geometry Node Generators
    gn_tree = create_shinkai_tree_generator()
    gn_bush = create_shinkai_bush_generator()
    gn_grass = create_shinkai_grass_generator()
    gn_cloud = create_shinkai_cloud_generator()

    mats = {
        "bark": _make_mat("Mat_Shinkai_TreeBark", sh_bark, {}),
        "tree_summer": _make_mat("Mat_Shinkai_Tree_SummerOak", sh_leaf, {
            "Sunlit Tip Color": hex_rgba("#A8EC68"),
            "Mid Leaf Color": hex_rgba("#48A458"),
            "Shadow Leaf Color": hex_rgba("#1C4B54"),
            "Deep Core Shadow": hex_rgba("#102438"),
            "Translucency Color": hex_rgba("#DCFF8A"),
        }, alpha_clip=True),
        "tree_sakura": _make_mat("Mat_Shinkai_Tree_Sakura", sh_leaf, {
            "Sunlit Tip Color": hex_rgba("#FFEAF2"),
            "Mid Leaf Color": hex_rgba("#FFACC8"),
            "Shadow Leaf Color": hex_rgba("#995C8A"),
            "Deep Core Shadow": hex_rgba("#4A2857"),
            "Translucency Color": hex_rgba("#FFD6E8"),
            "Rim Color": hex_rgba("#FFF5FA"),
        }, alpha_clip=True),
        "tree_autumn": _make_mat("Mat_Shinkai_Tree_AutumnMaple", sh_leaf, {
            "Sunlit Tip Color": hex_rgba("#FFBA3B"),
            "Mid Leaf Color": hex_rgba("#E04826"),
            "Shadow Leaf Color": hex_rgba("#6E203B"),
            "Deep Core Shadow": hex_rgba("#301026"),
            "Translucency Color": hex_rgba("#FF9E42"),
            "Rim Color": hex_rgba("#FFE694"),
        }, alpha_clip=True),
        "tree_pine": _make_mat("Mat_Shinkai_Tree_PineCedar", sh_leaf, {
            "Sunlit Tip Color": hex_rgba("#6DC274"),
            "Mid Leaf Color": hex_rgba("#2B6B50"),
            "Shadow Leaf Color": hex_rgba("#14333D"),
            "Deep Core Shadow": hex_rgba("#0B1A29"),
            "Leaf Card Density": 7.5,
        }, alpha_clip=True),
        "bush": _make_mat("Mat_Shinkai_Bush_Flowering", sh_bush, {
            "Sunlit Tip Color": hex_rgba("#8AE068"),
            "Mid Leaf Color": hex_rgba("#3B9150"),
            "Shadow Leaf Color": hex_rgba("#183E45"),
            "Deep Core Shadow": hex_rgba("#0E2230"),
            "Flower Enable": 0.85,
            "Flower Color": hex_rgba("#FFAAC8"),
        }, alpha_clip=True),
        "grass": _make_mat("Mat_Shinkai_Grass_Blades", sh_grass, {}),
        "meadow_ground": _make_mat("Mat_Shinkai_Meadow_Ground", sh_grass, {
            "Tip Grass Color": hex_rgba("#3D8A46"),
            "Mid Grass Color": hex_rgba("#2B6E42"),
            "Root Shadow Color": hex_rgba("#276640"),
            "Wind Shimmer Strength": 0.12,
        }),
        "wildflower": _make_mat("Mat_Shinkai_Wildflower", sh_grass, {
            "Tip Grass Color": hex_rgba("#FFF9CF"),
            "Mid Grass Color": hex_rgba("#FFF2A6"),
            "Root Shadow Color": hex_rgba("#FFE588"),
            "Normal Up Blend": 1.0,
            "Wind Shimmer Strength": 0.15,
            "Cloud Shadow Strength": 0.20,
        }),
        "cloud": _make_mat("Mat_Shinkai_Cloud_Cumulus", sh_cloud, {}),
    }

    return mats, {"tree": gn_tree, "bush": gn_bush, "grass": gn_grass, "cloud": gn_cloud}


def _new_col(name: str):
    if name in bpy.data.collections:
        return bpy.data.collections[name]
    col = bpy.data.collections.new(name)
    bpy.context.scene.collection.children.link(col)
    return col


def _create_gn_host(name: str, col, ng, props: dict, loc=(0, 0, 0), base_plane: bool = False, plane_size: float = 6.0):
    mesh = bpy.data.meshes.new(name + "_Mesh")
    bm = bmesh.new()
    if base_plane:
        bmesh.ops.create_grid(bm, x_segments=4, y_segments=4, size=plane_size * 0.5)
    else:
        bm.verts.new((0, 0, 0))
    bm.to_mesh(mesh)
    bm.free()

    obj = bpy.data.objects.new(name, mesh)
    obj.location = loc
    col.objects.link(obj)

    mod = obj.modifiers.new("Shinkai_Generator", "NODES")
    mod.node_group = ng

    # Set modifier inputs by matching NodeTree interface socket identifier
    for item in (ng.interface.items_tree if hasattr(ng, "interface") else ng.inputs):
        if hasattr(item, "in_out") and item.in_out != "INPUT":
            continue
        if item.name in props:
            ident = item.identifier
            try:
                mod[ident] = props[item.name]
            except Exception:
                pass
    return obj


def spawn_shinkai_nature_showcase():
    mats, gns = build_all_shinkai_nature_system()
    col = _new_col("Shinkai_Anime_Nature")

    # 1. Four Tree Varieties (with real Branches, Twigs, Leaf Density & Canopy Normals!)
    _create_gn_host("Shinkai_Tree_SummerOak", col, gns["tree"], {
        "Seed": 12, "Trunk Height": 3.0, "Branch Count": 10, "Twig Density": 3,
        "Leaf Density": 320, "Leaf Size": 0.82, "Canopy Spread": 1.0, "Canopy Flatness": 0.65,
        "Bark Material": mats["bark"], "Leaf Material": mats["tree_summer"],
    }, loc=(-5.2, 2.2, 0.0))

    _create_gn_host("Shinkai_Tree_Sakura", col, gns["tree"], {
        "Seed": 24, "Trunk Height": 2.7, "Trunk Bend": 0.48, "Branch Count": 11, "Twig Density": 4,
        "Leaf Density": 360, "Leaf Size": 0.78, "Canopy Spread": 1.15, "Canopy Flatness": 0.52,
        "Bark Material": mats["bark"], "Leaf Material": mats["tree_sakura"],
    }, loc=(-1.8, 3.2, 0.0))

    _create_gn_host("Shinkai_Tree_AutumnMaple", col, gns["tree"], {
        "Seed": 41, "Trunk Height": 2.9, "Branch Count": 9, "Twig Density": 3,
        "Leaf Density": 300, "Leaf Size": 0.80, "Canopy Spread": 0.95, "Canopy Flatness": 0.70,
        "Bark Material": mats["bark"], "Leaf Material": mats["tree_autumn"],
    }, loc=(1.8, 3.2, 0.0))

    _create_gn_host("Shinkai_Tree_PineCedar", col, gns["tree"], {
        "Seed": 77, "Trunk Height": 3.6, "Trunk Bend": 0.12, "Branch Count": 14, "Branch Angle": 0.25,
        "Twig Density": 2, "Leaf Density": 340, "Leaf Size": 0.70, "Canopy Spread": 0.80, "Canopy Flatness": 0.45,
        "Bark Material": mats["bark"], "Leaf Material": mats["tree_pine"],
    }, loc=(5.2, 2.2, 0.0))

    # 2. Flowering Anime Bush
    _create_gn_host("Shinkai_Bush_Flowering", col, gns["bush"], {
        "Seed": 7, "Bush Radius": 0.90, "Bush Height": 0.85, "Branch Count": 8,
        "Leaf Density": 180, "Leaf Size": 0.55, "Puffiness": 0.26,
        "Bark Material": mats["bark"], "Leaf Material": mats["bush"],
    }, loc=(-2.4, -1.5, 0.0))

    # 3. Dense Wind-Swept Anime Grass Meadow
    _create_gn_host("Shinkai_Grass_Meadow", col, gns["grass"], {
        "Seed": 42, "Grass Density": 240.0, "Blade Height": 0.40, "Blade Width": 0.028,
        "Wildflower Density": 14.0, "Wind Strength": 0.18, "Wind Wave Scale": 0.65,
        "Grass Material": mats["grass"], "Ground Material": mats["meadow_ground"], "Flower Material": mats["wildflower"],
    }, loc=(0.6, -1.2, 0.0), base_plane=True, plane_size=5.5)

    # 4. Towering Seamless 3D Anime Cumulus Cloud
    _create_gn_host("Shinkai_Cumulus_Cloud_3D", col, gns["cloud"], {
        "Seed": 5, "Cloud Width": 5.4, "Cloud Height": 3.0, "Puff Density": 28,
        "Puff Radius": 1.10, "Billow Scale": 1.45, "Billow Strength": 0.48,
        "Voxel Resolution": 64, "Cloud Material": mats["cloud"],
    }, loc=(0.0, 12.0, 6.2))


# ==============================================================================
# =============================================================================
# 5. BLENDER ADD-ON UI + SELECTIVE SPAWNING + VIEWPORT PAINT BRUSH
# =============================================================================

bl_info = {
    "name": "1DayStudio Shinkai Anime Nature Painter",
    "author": "1DayStudio",
    "version": (1, 4, 1),
    "blender": (4, 0, 0),
    "location": "View3D > Sidebar > Shinkai",
    "description": "Create and paint anime-style trees, flowers, grass and bushes",
    "category": "3D View",
}

import random
from mathutils import Quaternion
from bpy.props import EnumProperty, FloatProperty, IntProperty, FloatVectorProperty

# Do not cache Blender ID datablock wrappers here. Undo/reload can invalidate
# Python wrappers even while similarly named datablocks still exist.
def _ensure_shinkai_system():
    material_names = {
        "bark": "Mat_Shinkai_TreeBark",
        "tree_summer": "Mat_Shinkai_Tree_SummerOak",
        "tree_sakura": "Mat_Shinkai_Tree_Sakura",
        "tree_autumn": "Mat_Shinkai_Tree_AutumnMaple",
        "tree_pine": "Mat_Shinkai_Tree_PineCedar",
        "bush": "Mat_Shinkai_Bush_Flowering",
        "grass": "Mat_Shinkai_Grass_Blades",
        "meadow_ground": "Mat_Shinkai_Meadow_Ground",
        "wildflower": "Mat_Shinkai_Wildflower",
        "cloud": "Mat_Shinkai_Cloud_Cumulus",
    }
    node_names = {
        "tree": "Shinkai_Tree_Generator",
        "bush": "Shinkai_Bush_Generator",
        "grass": "Shinkai_Grass_Generator",
        "cloud": "Shinkai_Cloud_Generator",
    }

    # Resolve fresh references from bpy.data on every call. This is important
    # after Undo, file reloads, or when a user removes generated node groups.
    mats = {key: bpy.data.materials.get(name) for key, name in material_names.items()}
    gns = {key: bpy.data.node_groups.get(name) for key, name in node_names.items()}
    if all(mats.values()) and all(gns.values()):
        return mats, gns

    # Rebuild the system if any required datablock is missing.
    build_all_shinkai_nature_system()
    mats = {key: bpy.data.materials.get(name) for key, name in material_names.items()}
    gns = {key: bpy.data.node_groups.get(name) for key, name in node_names.items()}
    missing = [name for key, name in material_names.items() if mats[key] is None]
    missing += [name for key, name in node_names.items() if gns[key] is None]
    if missing:
        raise RuntimeError("Could not rebuild Shinkai datablocks: " + ", ".join(missing))
    return mats, gns


def _new_painter_collection():
    return _new_col("Shinkai_Painted_Nature")


def _make_simple_flower(name, location, scale=1.0, seed=0, petal_count=5, flower_color=(1.0, 0.22, 0.48, 1.0)):
    """Lightweight stylized flower with a user-selectable petal color and form."""
    """Lightweight low-poly flower mesh, with five colored petals and a stem."""
    rng = random.Random(seed)
    verts, faces, material_ids = [], [], []
    # Stem: tapered octagonal tube
    sides = 8
    z0, z1 = 0.0, 0.48
    r0, r1 = 0.018, 0.012
    for z, radius in ((z0, r0), (z1, r1)):
        for i in range(sides):
            a = 2.0 * math.pi * i / sides
            verts.append((math.cos(a) * radius, math.sin(a) * radius, z))
    for i in range(sides):
        j = (i + 1) % sides
        faces.append((i, j, sides + j, sides + i))
        material_ids.append(1)
    faces.append(tuple(range(sides, sides * 2)))
    material_ids.append(1)

    # Five softly pointed oval petals around a small central disk
    for p in range(petal_count):
        angle = 2.0 * math.pi * p / petal_count + rng.uniform(-0.08, 0.08)
        ux, uy = math.cos(angle), math.sin(angle)
        vx, vy = -uy, ux
        base = len(verts)
        # each petal is a flat fan, broad at its outer half
        verts.append((ux * 0.045, uy * 0.045, 0.51))
        ring = []
        for k in range(9):
            t = 2.0 * math.pi * k / 8
            along = 0.13 + 0.105 * math.cos(t)
            across = 0.055 * math.sin(t)
            ring.append(len(verts))
            verts.append((ux * along + vx * across, uy * along + vy * across, 0.51 + 0.012 * math.sin(t)))
        for k in range(8):
            faces.append((base, ring[k], ring[k + 1]))
            material_ids.append(0)

    # Center disk
    center = len(verts)
    verts.append((0.0, 0.0, 0.535))
    ring = []
    for k in range(12):
        a = 2.0 * math.pi * k / 12
        ring.append(len(verts))
        verts.append((math.cos(a) * 0.052, math.sin(a) * 0.052, 0.535))
    for k in range(12):
        faces.append((center, ring[k], ring[(k + 1) % 12]))
        material_ids.append(2)

    mesh = bpy.data.meshes.new(name + "_Mesh")
    mesh.from_pydata(verts, [], faces)
    mesh.materials.clear()
    mats, _ = _ensure_shinkai_system()
    petal_mat = bpy.data.materials.get("Shinkai_Custom_Flower_Petal") or bpy.data.materials.new("Shinkai_Custom_Flower_Petal")
    petal_mat.diffuse_color = flower_color
    petal_mat.use_nodes = True
    bsdf = petal_mat.node_tree.nodes.get("Principled BSDF") if petal_mat.node_tree else None
    if bsdf: bsdf.inputs["Base Color"].default_value = flower_color
    center_mat = bpy.data.materials.get("Shinkai_Custom_Flower_Center") or bpy.data.materials.new("Shinkai_Custom_Flower_Center")
    center_mat.diffuse_color = (1.0, 0.72, 0.12, 1.0)
    mesh.materials.append(petal_mat)
    mesh.materials.append(mats["grass"])
    mesh.materials.append(center_mat)
    for poly, mat_index in zip(mesh.polygons, material_ids):
        poly.material_index = mat_index

    obj = bpy.data.objects.new(name, mesh)
    _new_painter_collection().objects.link(obj)
    obj.location = location
    obj.scale = (scale, scale, scale)
    return obj


def _spawn_painted_asset(context, location, normal=None):
    scene = context.scene
    asset = scene.shinkai_asset_type
    mats, gns = _ensure_shinkai_system()
    col = _new_painter_collection()
    seed = random.randint(0, 999999)

    if asset == "FLOWER":
        obj = _make_simple_flower("Shinkai_Flower_" + scene.shinkai_flower_type, location, scene.shinkai_brush_scale, seed, {"DAISY": 8, "FIVE_PETAL": 5, "STAR": 6, "LOTUS": 10}[scene.shinkai_flower_type], tuple(scene.shinkai_flower_color))
    elif asset == "TREE":
        variant = scene.shinkai_tree_style
        tree_materials = {
            "OAK": mats["tree_summer"],
            "SAKURA": mats["tree_sakura"],
            "AUTUMN": mats["tree_autumn"],
            "PINE": mats["tree_pine"],
        }
        height = {"OAK": 3.0, "SAKURA": 2.7, "AUTUMN": 2.9, "PINE": 3.6}[variant]
        props = {
            "Seed": seed % 10000, "Trunk Height": height,
            "Branch Count": scene.shinkai_tree_branches,
            "Twig Density": 3, "Leaf Density": 320,
            "Leaf Size": 0.78, "Canopy Spread": 1.0,
            "Canopy Flatness": 0.62,
            "Bark Material": mats["bark"], "Leaf Material": tree_materials[variant],
        }
        props["Trunk Height"] = height * scene.shinkai_tree_height
        obj = _create_gn_host("Shinkai_Painted_Tree", col, gns["tree"], props, loc=location)
    elif asset == "BUSH":
        props = {
            "Seed": seed % 10000, "Bush Radius": scene.shinkai_bush_radius,
            "Bush Height": scene.shinkai_bush_height, "Branch Count": scene.shinkai_bush_branches,
            "Leaf Density": 180, "Leaf Size": 0.55,
            "Puffiness": 0.28,
            "Bark Material": mats["bark"], "Leaf Material": mats["bush"],
        }
        obj = _create_gn_host("Shinkai_Painted_Bush", col, gns["bush"], props, loc=location)
    elif asset == "GRASS":
        patch_size = max(0.5, scene.shinkai_brush_scale * 2.2, scene.shinkai_brush_spacing * 2.2)
        props = {
            "Seed": seed % 10000,
            "Grass Density": scene.shinkai_grass_density,
            "Blade Height": 0.40 * scene.shinkai_brush_scale,
            "Blade Width": 0.028,
            "Wildflower Density": 2.0,
            "Wind Strength": scene.shinkai_wind_strength,
            "Wind Wave Scale": scene.shinkai_wind_scale,
            "Wind Phase": scene.shinkai_wind_phase,
            "Grass Material": mats["grass"],
            "Ground Material": mats["meadow_ground"],
            "Flower Material": mats["wildflower"],
        }
        obj = _create_gn_host("Shinkai_Painted_Grass", col, gns["grass"], props,
                              loc=location, base_plane=True, plane_size=patch_size)
    else:
        return None

    # Surface assets align their local +Z axis to the hit normal. Randomness is
    # restricted to yaw around that normal (never random pitch/roll).
    yaw = math.radians(scene.shinkai_paint_rotation)
    if asset in {"GRASS", "BUSH", "FLOWER"} and normal is not None:
        try:
            n = normal.normalized()
            align = Vector((0, 0, 1)).rotation_difference(n)
            spin = Quaternion(n, yaw)
            obj.rotation_mode = "QUATERNION"
            obj.rotation_quaternion = spin @ align
        except Exception:
            obj.rotation_mode = "QUATERNION"
            obj.rotation_quaternion = Quaternion((0, 0, 1), yaw)
    else:
        obj.rotation_mode = "QUATERNION"
        obj.rotation_quaternion = Quaternion((0, 0, 1), yaw + random.uniform(-math.pi, math.pi))
    obj.scale *= scene.shinkai_brush_scale if asset != "GRASS" and asset != "FLOWER" else 1.0
    return obj


class SHINKAI_OT_SpawnSelected(bpy.types.Operator):
    bl_idname = "shinkai.spawn_selected"
    bl_label = "Add Selected Nature"
    bl_description = "Create the selected nature asset at the 3D cursor"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        try:
            loc = context.scene.cursor.location.copy()
            obj = _spawn_painted_asset(context, loc, Vector((0, 0, 1)))
            if obj:
                self.report({"INFO"}, "Created " + obj.name)
                return {"FINISHED"}
            self.report({"ERROR"}, "Unknown asset type")
            return {"CANCELLED"}
        except Exception as exc:
            self.report({"ERROR"}, "Shinkai creation failed: " + str(exc))
            raise


class SHINKAI_OT_PaintNature(bpy.types.Operator):
    bl_idname = "shinkai.paint_nature"
    bl_label = "Paint Nature Stroke"
    bl_description = "Click and drag over a mesh surface to paint the selected nature asset"
    bl_options = {"REGISTER", "UNDO"}

    _last_point = None
    _stroke_count = 0
    _painting = False
    _orbiting = False

    def _surface_hit(self, context, event):
        from bpy_extras import view3d_utils
        # The operator is launched from the N-panel, so explicitly target the
        # 3D View WINDOW region rather than the sidebar region that launched it.
        region = next((r for r in context.area.regions if r.type == "WINDOW"), None)
        space = next((s for s in context.area.spaces if s.type == "VIEW_3D"), None)
        rv3d = space.region_3d if space else None
        if region is None or rv3d is None:
            return None, None
        coord = (event.mouse_x - region.x, event.mouse_y - region.y)
        origin = view3d_utils.region_2d_to_origin_3d(region, rv3d, coord)
        direction = view3d_utils.region_2d_to_vector_3d(region, rv3d, coord)
        depsgraph = context.evaluated_depsgraph_get()
        hit, location, normal, face_index, obj, matrix = context.scene.ray_cast(depsgraph, origin, direction)
        if hit and obj and obj.type == "MESH":
            return location, normal
        return None, None

    def invoke(self, context, event):
        if context.area.type != "VIEW_3D":
            self.report({"WARNING"}, "Start painting in the 3D Viewport")
            return {"CANCELLED"}
        self._last_point = None
        self._stroke_count = 0
        self._painting = False
        context.window_manager.modal_handler_add(self)
        self.report({"INFO"}, "Paint: drag over a mesh. Enter or Esc to finish.")
        return {"RUNNING_MODAL"}

    def modal(self, context, event):
        if event.type in {"ESC", "RIGHTMOUSE", "RET", "NUMPAD_ENTER"} and event.value == "PRESS":
            self.report({"INFO"}, "Painted " + str(self._stroke_count) + " assets")
            return {"FINISHED"}
        if event.type == "MIDDLEMOUSE":
            self._orbiting = (event.value == "PRESS")
            return {"PASS_THROUGH"}
        if event.type in {"NDOF_MOTION", "WHEELUPMOUSE", "WHEELDOWNMOUSE"}:
            if event.type == "WHEELUPMOUSE" and event.value == "PRESS":
                context.scene.shinkai_paint_rotation = (context.scene.shinkai_paint_rotation + 15.0) % 360.0
                self.report({"INFO"}, "Paint rotation: %.0f°" % context.scene.shinkai_paint_rotation)
                return {"RUNNING_MODAL"}
            if event.type == "WHEELDOWNMOUSE" and event.value == "PRESS":
                context.scene.shinkai_paint_rotation = (context.scene.shinkai_paint_rotation - 15.0) % 360.0
                self.report({"INFO"}, "Paint rotation: %.0f°" % context.scene.shinkai_paint_rotation)
                return {"RUNNING_MODAL"}
            return {"PASS_THROUGH"}
        if event.type == "LEFTMOUSE" and event.value == "PRESS":
            self._painting = True
            location, normal = self._surface_hit(context, event)
            if location is not None:
                try:
                    obj = _spawn_painted_asset(context, location, normal)
                    if obj:
                        self._last_point = location.copy()
                        self._stroke_count += 1
                except Exception as exc:
                    self.report({"ERROR"}, "Paint failed: " + str(exc))
                    return {"CANCELLED"}
        elif event.type == "LEFTMOUSE" and event.value == "RELEASE":
            self._painting = False
            self._last_point = None
        elif event.type == "MOUSEMOVE":
            if self._orbiting:
                return {"PASS_THROUGH"}
            if self._painting:
                location, normal = self._surface_hit(context, event)
                if location is not None:
                    spacing = context.scene.shinkai_brush_spacing
                    if self._last_point is None or (location - self._last_point).length >= spacing:
                        try:
                            obj = _spawn_painted_asset(context, location, normal)
                            if obj:
                                self._last_point = location.copy()
                                self._stroke_count += 1
                        except Exception as exc:
                            self.report({"ERROR"}, "Paint failed: " + str(exc))
                            return {"CANCELLED"}
            context.area.tag_redraw()
        return {"RUNNING_MODAL"}


class SHINKAI_OT_ScatterOnSurface(bpy.types.Operator):
    bl_idname = "shinkai.scatter_on_surface"
    bl_label = "One-Click Surface Scatter"
    bl_description = "Scatter the selected nature asset across the active mesh and align it to the mesh surface"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        target = context.active_object
        if not target or target.type != "MESH":
            self.report({"ERROR"}, "Select a target mesh first")
            return {"CANCELLED"}
        depsgraph = context.evaluated_depsgraph_get()
        evaluated = target.evaluated_get(depsgraph)

        # Grass is generated as ONE Geometry Nodes object from the complete
        # evaluated target surface. This avoids the visible rectangular brush
        # chunks created by spawning many independent grass patches.
        if context.scene.shinkai_asset_type == "GRASS":
            try:
                mats, gns = _ensure_shinkai_system()
                surface_mesh = bpy.data.meshes.new_from_object(evaluated, depsgraph=depsgraph)
                if surface_mesh is None or len(surface_mesh.polygons) == 0:
                    if surface_mesh:
                        bpy.data.meshes.remove(surface_mesh)
                    self.report({"ERROR"}, "The selected object has no polygon surface")
                    return {"CANCELLED"}
                # Bake the target's evaluated world transform into the copied
                # mesh so the new GN host can stay at identity transform.
                surface_mesh.transform(evaluated.matrix_world)
                surface_mesh.update()
                col = _new_painter_collection()
                host = bpy.data.objects.new("Shinkai_Continuous_Grass_" + target.name, surface_mesh)
                col.objects.link(host)
                mod = host.modifiers.new("Shinkai_Continuous_Grass", "NODES")
                mod.node_group = gns["grass"]
                props = {
                    "Seed": random.randint(0, 9999),
                    "Grass Density": context.scene.shinkai_grass_density,
                    "Blade Height": 0.40 * context.scene.shinkai_brush_scale,
                    "Blade Width": 0.028,
                    "Wildflower Density": 2.0,
                    "Wind Strength": context.scene.shinkai_wind_strength,
                    "Wind Wave Scale": context.scene.shinkai_wind_scale,
                    "Wind Phase": context.scene.shinkai_wind_phase,
                    "Grass Material": mats["grass"],
                    "Ground Material": mats["meadow_ground"],
                    "Flower Material": mats["wildflower"],
                }
                for item in gns["grass"].interface.items_tree:
                    if getattr(item, "in_out", None) == "INPUT" and item.name in props:
                        try:
                            mod[item.identifier] = props[item.name]
                        except Exception:
                            pass
                self.report({"INFO"}, "Created continuous grass across %s" % target.name)
                return {"FINISHED"}
            except Exception as exc:
                self.report({"ERROR"}, "Continuous grass scatter failed: " + str(exc))
                return {"CANCELLED"}

        mesh = evaluated.to_mesh()
        try:
            mesh.calc_loop_triangles()
            mw = evaluated.matrix_world.copy()
            triangles = []
            total_area = 0.0
            for tri in mesh.loop_triangles:
                a, b, c = (mw @ mesh.vertices[i].co for i in tri.vertices)
                cross = (b - a).cross(c - a)
                area = cross.length * 0.5
                if area > 1e-8:
                    total_area += area
                    triangles.append((a, b, c, cross.normalized(), total_area))
            if not triangles:
                self.report({"ERROR"}, "The selected mesh has no usable surface")
                return {"CANCELLED"}
            count = context.scene.shinkai_scatter_count
            made = 0
            for _ in range(count):
                pick = random.random() * total_area
                tri = next(t for t in triangles if t[4] >= pick)
                a, b, c, normal, _ = tri
                r1, r2 = random.random(), random.random()
                if r1 + r2 > 1.0:
                    r1, r2 = 1.0 - r1, 1.0 - r2
                location = a + (b - a) * r1 + (c - a) * r2
                obj = _spawn_painted_asset(context, location, normal)
                if obj:
                    made += 1
            self.report({"INFO"}, "Scattered %d %s assets on %s" % (made, context.scene.shinkai_asset_type.lower(), target.name))
            return {"FINISHED"}
        except Exception as exc:
            self.report({"ERROR"}, "Surface scatter failed: " + str(exc))
            return {"CANCELLED"}
        finally:
            evaluated.to_mesh_clear()


class SHINKAI_OT_SpawnShowcase(bpy.types.Operator):
    bl_idname = "shinkai.spawn_showcase"
    bl_label = "Create Nature Showcase"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        try:
            spawn_shinkai_nature_showcase()
            self.report({"INFO"}, "Created the full Shinkai nature showcase")
            return {"FINISHED"}
        except Exception as exc:
            self.report({"ERROR"}, "Showcase failed: " + str(exc))
            raise


class SHINKAI_PT_AnimeNaturePanel(bpy.types.Panel):
    bl_label = "Shinkai Nature Painter"
    bl_idname = "SHINKAI_PT_anime_nature_painter"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Shinkai"

    def draw(self, context):
        layout = self.layout
        scene = context.scene
        box = layout.box()
        box.label(text="Choose what to create", icon="OUTLINER_OB_GROUP_INSTANCE")
        box.prop(scene, "shinkai_asset_type", text="Asset")
        if scene.shinkai_asset_type == "TREE":
            box.prop(scene, "shinkai_tree_style", text="Tree style")
            box.prop(scene, "shinkai_tree_height", text="Tree height")
            box.prop(scene, "shinkai_tree_branches", text="Branch count")
        elif scene.shinkai_asset_type == "BUSH":
            box.prop(scene, "shinkai_bush_radius", text="Bush width")
            box.prop(scene, "shinkai_bush_height", text="Bush height")
            box.prop(scene, "shinkai_bush_branches", text="Branch count")
        elif scene.shinkai_asset_type == "FLOWER":
            box.prop(scene, "shinkai_flower_type", text="Flower type")
            box.prop(scene, "shinkai_flower_color", text="Petal color")
        box.prop(scene, "shinkai_brush_scale", text="Size")
        if scene.shinkai_asset_type == "GRASS":
            box.prop(scene, "shinkai_grass_density", text="Grass density")
            box.label(text="Overlapping patches blend into a meadow")
        box.operator("shinkai.spawn_selected", icon="ADD")

        layout.separator()
        paint = layout.box()
        paint.label(text="Viewport Paint Brush", icon="GREASEPENCIL")
        paint.label(text="Drag to paint, or scatter across the selected mesh")
        paint.prop(scene, "shinkai_brush_spacing", text="Stroke spacing")
        paint.prop(scene, "shinkai_scatter_count", text="One-click scatter count")
        paint.prop(scene, "shinkai_paint_rotation", text="Paint rotation")
        paint.label(text="During painting: wheel rotates assets; MMB orbits view")
        if scene.shinkai_asset_type == "GRASS":
            wind = layout.box()
            wind.label(text="Wind Controls", icon="FORCE_WIND")
            wind.prop(scene, "shinkai_wind_strength", text="Strength")
            wind.prop(scene, "shinkai_wind_scale", text="Wave scale")
            wind.prop(scene, "shinkai_wind_phase", text="Phase")
        paint.operator("shinkai.paint_nature", text="Start Painting", icon="BRUSH_DATA")
        paint.operator("shinkai.scatter_on_surface", text="Scatter on Selected Surface", icon="OUTLINER_OB_POINTCLOUD")

        layout.separator()
        layout.operator("shinkai.spawn_showcase", icon="SCENE")

        obj = context.active_object
        if obj and "Shinkai_Generator" in obj.modifiers:
            mod = obj.modifiers["Shinkai_Generator"]
            mbox = layout.box()
            mbox.label(text="Active Generator Controls", icon="GEOMETRY_NODES")
            ng = mod.node_group
            if ng and hasattr(ng, "interface"):
                for item in ng.interface.items_tree:
                    if getattr(item, "item_type", "SOCKET") == "SOCKET" and item.in_out == "INPUT" and item.socket_type != "NodeSocketGeometry":
                        try:
                            mbox.prop(mod, '["' + item.identifier + '"]', text=item.name)
                        except Exception:
                            pass


_CLASSES = (
    SHINKAI_OT_SpawnSelected,
    SHINKAI_OT_PaintNature,
    SHINKAI_OT_ScatterOnSurface,
    SHINKAI_OT_SpawnShowcase,
    SHINKAI_PT_AnimeNaturePanel,
)


def register():
    for cls in _CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.Scene.shinkai_asset_type = EnumProperty(
        name="Nature Asset",
        items=[
            ("TREE", "Tree", "Paint or add a tree"),
            ("FLOWER", "Flower", "Paint or add individual flowers"),
            ("GRASS", "Grass", "Paint patches of anime grass"),
            ("BUSH", "Bush", "Paint flowering bushes"),
        ], default="TREE")
    bpy.types.Scene.shinkai_tree_style = EnumProperty(
        name="Tree Style",
        items=[("OAK", "Summer Oak", "Green broadleaf"), ("SAKURA", "Sakura", "Pink blossom tree"),
               ("AUTUMN", "Autumn Maple", "Orange autumn leaves"), ("PINE", "Pine Cedar", "Tall evergreen")],
        default="OAK")
    bpy.types.Scene.shinkai_brush_scale = FloatProperty(name="Brush Size", default=1.0, min=0.2, max=3.0)
    bpy.types.Scene.shinkai_brush_spacing = FloatProperty(name="Stroke Spacing", default=0.8, min=0.1, max=5.0)
    bpy.types.Scene.shinkai_grass_density = FloatProperty(name="Grass Density", default=240.0, min=20.0, max=1000.0)
    bpy.types.Scene.shinkai_tree_height = FloatProperty(name="Tree Height", default=1.0, min=0.4, max=2.5)
    bpy.types.Scene.shinkai_tree_branches = IntProperty(name="Tree Branches", default=10, min=2, max=32)
    bpy.types.Scene.shinkai_bush_radius = FloatProperty(name="Bush Radius", default=0.85, min=0.2, max=3.5)
    bpy.types.Scene.shinkai_bush_height = FloatProperty(name="Bush Height", default=0.85, min=0.2, max=3.0)
    bpy.types.Scene.shinkai_bush_branches = IntProperty(name="Bush Branches", default=8, min=0, max=24)
    bpy.types.Scene.shinkai_flower_type = EnumProperty(name="Flower Type", items=[("DAISY", "Daisy", "Many rounded petals"), ("FIVE_PETAL", "Five petal", "Classic five-petal flower"), ("STAR", "Star", "Six pointed petals"), ("LOTUS", "Lotus", "Layered-looking lotus silhouette")], default="DAISY")
    bpy.types.Scene.shinkai_flower_color = FloatVectorProperty(name="Flower Color", subtype="COLOR", size=4, min=0.0, max=1.0, default=(1.0, 0.22, 0.48, 1.0))
    bpy.types.Scene.shinkai_paint_rotation = FloatProperty(name="Paint Rotation", default=0.0, min=-360.0, max=360.0)
    bpy.types.Scene.shinkai_scatter_count = IntProperty(name="Scatter Count", default=120, min=1, max=5000)
    bpy.types.Scene.shinkai_wind_strength = FloatProperty(name="Wind Strength", default=0.18, min=0.0, max=1.0)
    bpy.types.Scene.shinkai_wind_scale = FloatProperty(name="Wind Wave Scale", default=0.65, min=0.05, max=5.0)
    bpy.types.Scene.shinkai_wind_phase = FloatProperty(name="Wind Phase", default=0.0, min=-100.0, max=100.0)


def unregister():
    for prop in ("shinkai_asset_type", "shinkai_tree_style", "shinkai_brush_scale", "shinkai_brush_spacing", "shinkai_grass_density", "shinkai_tree_height", "shinkai_tree_branches", "shinkai_bush_radius", "shinkai_bush_height", "shinkai_bush_branches", "shinkai_flower_type", "shinkai_flower_color", "shinkai_paint_rotation", "shinkai_scatter_count", "shinkai_wind_strength", "shinkai_wind_scale", "shinkai_wind_phase"):
        if hasattr(bpy.types.Scene, prop):
            delattr(bpy.types.Scene, prop)
    for cls in reversed(_CLASSES):
        try:
            bpy.utils.unregister_class(cls)
        except Exception:
            pass


if __name__ == "__main__":
    register()
