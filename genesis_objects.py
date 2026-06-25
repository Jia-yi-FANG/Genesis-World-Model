"""Genesis object catalog — 36 objects across 6 categories.

Each object has: name, category, shape, size, color, description.
Used for WM pre-training: render → V-JEPA → z → sym → teach label.
"""

GENESIS_OBJECTS = {
    # ── Fruits (6) ──
    0:  {'name': '红苹果',   'category': 'fruit',  'shape': 'sphere',   'size': (0.05,),       'color': (0.9, 0.1, 0.1), 'desc': '红色球形水果'},
    1:  {'name': '青苹果',   'category': 'fruit',  'shape': 'sphere',   'size': (0.05,),       'color': (0.2, 0.8, 0.2), 'desc': '绿色球形水果'},
    2:  {'name': '香蕉',     'category': 'fruit',  'shape': 'capsule',  'size': (0.03, 0.10),  'color': (0.9, 0.8, 0.1), 'desc': '黄色弯曲水果'},
    3:  {'name': '橙子',     'category': 'fruit',  'shape': 'sphere',   'size': (0.045,),      'color': (1.0, 0.6, 0.0), 'desc': '橙色球形水果'},
    4:  {'name': '柠檬',     'category': 'fruit',  'shape': 'capsule',  'size': (0.03, 0.07),  'color': (0.9, 0.9, 0.1), 'desc': '黄色酸味水果'},
    5:  {'name': '葡萄',     'category': 'fruit',  'shape': 'sphere',   'size': (0.02,),       'color': (0.5, 0.1, 0.7), 'desc': '紫色小粒水果'},
    # ── Containers (6) ──
    6:  {'name': '白瓷杯',   'category': 'container','shape': 'cylinder','size': (0.04, 0.07), 'color': (0.95, 0.95, 0.93), 'desc': '白色陶瓷杯子'},
    7:  {'name': '蓝碗',     'category': 'container','shape': 'bowl',    'size': (0.06, 0.04),  'color': (0.1, 0.3, 0.8), 'desc': '蓝色圆形碗'},
    8:  {'name': '玻璃杯',   'category': 'container','shape': 'cylinder','size': (0.035, 0.09), 'color': (0.8, 0.9, 0.95), 'desc': '透明玻璃杯'},
    9:  {'name': '红酒杯',   'category': 'container','shape': 'goblet',  'size': (0.03, 0.10),  'color': (0.85, 0.9, 0.95), 'desc': '高脚玻璃酒杯'},
    10: {'name': '陶罐',     'category': 'container','shape': 'cylinder','size': (0.05, 0.08),  'color': (0.6, 0.3, 0.15), 'desc': '棕色陶土罐子'},
    11: {'name': '木盒',     'category': 'container','shape': 'box',     'size': (0.07, 0.05, 0.05), 'color': (0.5, 0.3, 0.1), 'desc': '深色木制方盒'},
    # ── Utensils (6) ──
    12: {'name': '银汤匙',   'category': 'utensil', 'shape': 'spoon',   'size': (0.015, 0.10), 'color': (0.7, 0.7, 0.75), 'desc': '银色金属汤匙'},
    13: {'name': '叉子',     'category': 'utensil', 'shape': 'fork',    'size': (0.012, 0.10), 'color': (0.7, 0.7, 0.75), 'desc': '银色金属叉子'},
    14: {'name': '餐刀',     'category': 'utensil', 'shape': 'knife',   'size': (0.01, 0.11),  'color': (0.65, 0.65, 0.7), 'desc': '银色金属餐刀'},
    15: {'name': '筷子',     'category': 'utensil', 'shape': 'stick',   'size': (0.005, 0.15), 'color': (0.5, 0.25, 0.1), 'desc': '木制筷子'},
    16: {'name': '砧板',     'category': 'utensil', 'shape': 'box',     'size': (0.15, 0.015, 0.10), 'color': (0.7, 0.55, 0.3), 'desc': '木制切菜板'},
    17: {'name': '擀面杖',   'category': 'utensil', 'shape': 'cylinder','size': (0.02, 0.20),  'color': (0.65, 0.45, 0.2), 'desc': '木制圆柱擀面杖'},
    # ── Food items (6) ──
    18: {'name': '面包',     'category': 'food',    'shape': 'box',     'size': (0.07, 0.04, 0.05), 'color': (0.8, 0.55, 0.25), 'desc': '棕色烤面包'},
    19: {'name': '奶酪',     'category': 'food',    'shape': 'box',     'size': (0.05, 0.03, 0.05), 'color': (0.9, 0.8, 0.2), 'desc': '黄色三角奶酪'},
    20: {'name': '鸡蛋',     'category': 'food',    'shape': 'capsule', 'size': (0.025, 0.035), 'color': (0.95, 0.9, 0.8), 'desc': '白色鸡蛋'},
    21: {'name': '蛋糕',     'category': 'food',    'shape': 'cylinder','size': (0.05, 0.04),  'color': (0.8, 0.6, 0.4), 'desc': '巧克力蛋糕'},
    22: {'name': '饼干',     'category': 'food',    'shape': 'box',     'size': (0.04, 0.01, 0.04), 'color': (0.75, 0.55, 0.3), 'desc': '圆形饼干'},
    23: {'name': '糖果',     'category': 'food',    'shape': 'sphere',  'size': (0.015,),      'color': (1.0, 0.2, 0.5), 'desc': '粉色球形糖果'},
    # ── Decorations (6) ──
    24: {'name': '花瓶',     'category': 'decor',   'shape': 'cylinder','size': (0.04, 0.12),  'color': (0.15, 0.4, 0.7), 'desc': '蓝色陶瓷花瓶'},
    25: {'name': '蜡烛',     'category': 'decor',   'shape': 'cylinder','size': (0.02, 0.08),  'color': (0.95, 0.9, 0.85), 'desc': '白色圆柱蜡烛'},
    26: {'name': '相框',     'category': 'decor',   'shape': 'box',     'size': (0.06, 0.08, 0.01), 'color': (0.4, 0.25, 0.1), 'desc': '木制相框'},
    27: {'name': '时钟',     'category': 'decor',   'shape': 'cylinder','size': (0.06, 0.02),  'color': (0.95, 0.95, 0.9), 'desc': '圆形挂钟'},
    28: {'name': '书本',     'category': 'decor',   'shape': 'box',     'size': (0.08, 0.015, 0.11), 'color': (0.15, 0.2, 0.6), 'desc': '蓝色封面书本'},
    29: {'name': '台灯',     'category': 'decor',   'shape': 'lamp',    'size': (0.04, 0.15),  'color': (0.5, 0.5, 0.55), 'desc': '金属台灯'},
    # ── Tools (6) ──
    30: {'name': '剪刀',     'category': 'tool',    'shape': 'scissors','size': (0.01, 0.10),  'color': (0.6, 0.6, 0.65), 'desc': '银色剪刀'},
    31: {'name': '钥匙',     'category': 'tool',    'shape': 'key',     'size': (0.01, 0.04),  'color': (0.8, 0.7, 0.1), 'desc': '金色金属钥匙'},
    32: {'name': '锤子',     'category': 'tool',    'shape': 'hammer',  'size': (0.03, 0.15),  'color': (0.4, 0.25, 0.1), 'desc': '木柄铁锤'},
    33: {'name': '螺丝刀',   'category': 'tool',    'shape': 'cylinder','size': (0.012, 0.12), 'color': (1.0, 0.3, 0.1), 'desc': '红色手柄螺丝刀'},
    34: {'name': '铅笔',     'category': 'tool',    'shape': 'cylinder','size': (0.006, 0.12), 'color': (0.9, 0.8, 0.1), 'desc': '黄色木杆铅笔'},
    35: {'name': '尺子',     'category': 'tool',    'shape': 'box',     'size': (0.12, 0.003, 0.02), 'color': (0.85, 0.85, 0.85), 'desc': '透明塑料尺子'},
}

CATEGORIES = ['fruit', 'container', 'utensil', 'food', 'decor', 'tool']
CATEGORY_COLORS = {
    'fruit':     (0.95, 0.3, 0.3),
    'container': (0.3, 0.5, 0.95),
    'utensil':   (0.7, 0.7, 0.7),
    'food':      (0.95, 0.7, 0.3),
    'decor':     (0.4, 0.7, 0.4),
    'tool':      (0.6, 0.5, 0.4),
}

N_OBJECTS = len(GENESIS_OBJECTS)
N_CATEGORIES = len(CATEGORIES)
