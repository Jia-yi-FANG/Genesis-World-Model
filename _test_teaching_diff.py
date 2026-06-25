"""Test teaching-driven differentiation: 泛化 → 冲突 → 分裂 → 区分."""
import sys, os, numpy as np
from collections import defaultdict

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PARENT = os.path.dirname(SCRIPT_DIR)
for p in [
    os.path.join(PARENT, 'demo', 'src'),
    os.path.join(PARENT, '成熟wm', '连续空间', 'scripts'),
    os.path.join(PARENT, '成熟wm', '连续空间'),
]:
    if os.path.isdir(p): sys.path.insert(0, p)

import torch
from run_experiment import VJEPASpatialEncoder, ObjectWM
from genesis_objects import GENESIS_OBJECTS, N_OBJECTS
from PIL import Image
from streaming_cluster import StreamingDPMeans

device = 'mps'
print('Loading...')
ckpt = torch.load(os.path.join(SCRIPT_DIR, 'weights', 'genesis_wm_semantic_s42.pt'),
                  map_location=device, weights_only=False)
enc = VJEPASpatialEncoder(feature_dim=256, device=device).to(device)
wm = ObjectWM(enc, feature_dim=256, latent_dim=32, n_positions=N_OBJECTS).to(device)
wm.load_state_dict(ckpt['wm_state_dict'])
wm.eval()

data_dir = os.path.join(SCRIPT_DIR, 'data', 'genesis_frames')
pngs = sorted([f for f in os.listdir(data_dir) if f.endswith('.png')])
obj_z = {}
for i, png in enumerate(pngs):
    oid = i // 4
    if oid >= N_OBJECTS: break
    img = Image.open(os.path.join(data_dir, png))
    arr = np.array(img.convert('RGB'))
    t = torch.from_numpy(arr).float().to(device).permute(2,0,1).unsqueeze(0)/255.0
    with torch.no_grad():
        patches = enc.get_patch_features(t)
        mu, _ = wm.encode_from_patches(patches)
    if oid not in obj_z: obj_z[oid] = []
    obj_z[oid].append(mu.squeeze(0).cpu().numpy())

avg_z = {oid: np.mean(zs, axis=0) for oid, zs in obj_z.items()}

def get_z(obj_id):
    z = avg_z[obj_id]
    return z / (np.linalg.norm(z) + 1e-8)

# DP-Means base clustering
dpm = StreamingDPMeans(lambda_threshold=0.60, dim=32, metric='cosine')
dpm.batch_fit(avg_z)
o2s = dpm.get_obj_to_sym()

# ── Teaching-driven differentiation (same logic as engine) ──
taught_obj = {}       # {obj_id: (sym, label)}
sub_clusters = {}     # {parent_sym: [{'centroid':z, 'label':str, 'sub_sym':int}, ...]}
next_sub_idx = {}
SUB_THRESHOLD = 0.25
memory = defaultdict(lambda: defaultdict(int))  # {sym: {label: count}}
parent_category = {}  # {parent_sym: '类别名'}

CAT_NAMES_CN = {'fruit': '水果', 'container': '容器', 'utensil': '餐具',
                'decor': '摆件', 'tool': '工具', 'food': '食物'}

def find_nearest_sub(parent_sym, z):
    if parent_sym not in sub_clusters:
        return None
    best_d, best_sub = float('inf'), None
    for sub in sub_clusters[parent_sym]:
        c_n = sub['centroid'] / (np.linalg.norm(sub['centroid']) + 1e-8)
        d = 1.0 - float(np.dot(z, c_n))
        if d < best_d:
            best_d, best_sub = d, sub
    if best_sub is not None and best_d < SUB_THRESHOLD:
        return best_sub
    return None

def create_sub_cluster(parent_sym, z, label):
    if parent_sym not in sub_clusters:
        sub_clusters[parent_sym] = []
        next_sub_idx[parent_sym] = 0
    existing = find_nearest_sub(parent_sym, z)
    if existing is not None and existing['label'] == label:
        n = existing.get('n', 1)
        existing['centroid'] = (existing['centroid'] * n + z) / (n + 1)
        existing['centroid'] /= (np.linalg.norm(existing['centroid']) + 1e-8)
        existing['n'] = n + 1
        return existing['sub_sym']
    idx = next_sub_idx[parent_sym]
    next_sub_idx[parent_sym] += 1
    sub_sym = parent_sym * 1000 + idx
    sub_clusters[parent_sym].append({
        'centroid': z.copy(), 'label': label, 'sub_sym': sub_sym, 'n': 1,
    })
    return sub_sym

def get_active_symbol(obj_id):
    # 1. Locked by teaching
    if obj_id in taught_obj:
        return taught_obj[obj_id][0]
    # 2. Base symbol
    base_sym = o2s.get(obj_id, -1)
    # 3. Check sub-clusters
    if base_sym in sub_clusters and sub_clusters[base_sym]:
        z = get_z(obj_id)
        sub = find_nearest_sub(base_sym, z)
        if sub is not None:
            return sub['sub_sym']
    return base_sym

def teach(obj_id, label):
    base_sym = o2s.get(obj_id, -1)
    z_np = get_z(obj_id)

    # Check for conflict
    existing = dict(memory[base_sym])
    conflict_label = next((k for k in existing if k != label and existing[k] >= 1), None)

    conflict = False
    if conflict_label:
        # Label parent with category
        cat_cn = CAT_NAMES_CN.get(GENESIS_OBJECTS[obj_id]['category'], '')
        if cat_cn:
            parent_category[base_sym] = cat_cn
        # Migrate original label's object to a sub-cluster
        for oid, (s, lbl) in list(taught_obj.items()):
            if s == base_sym and lbl == conflict_label:
                orig_z = get_z(oid)
                orig_sub = create_sub_cluster(base_sym, orig_z, conflict_label)
                taught_obj[oid] = (orig_sub, conflict_label)
                # Move memory
                if conflict_label in memory[base_sym]:
                    memory[orig_sub][conflict_label] = memory[base_sym][conflict_label]
                    del memory[base_sym][conflict_label]
                break

        sym = create_sub_cluster(base_sym, z_np, label)
        conflict = True
    else:
        sym = base_sym

    memory[sym][label] += 1
    taught_obj[obj_id] = (sym, label)
    return sym, conflict, conflict_label

def query(obj_id):
    sym = get_active_symbol(obj_id)
    mem = memory[sym]
    if mem:
        label = max(mem, key=mem.get)
        return sym, label, mem[label]
    # Fallback: if parent has category label, return it
    if sym in parent_category:
        return sym, parent_category[sym], 0
    return sym, None, 0

# ═══════════════════════════════════════════════════════
tool_objs = [o for o in range(N_OBJECTS) if GENESIS_OBJECTS[o]['category'] == 'tool']
o_scissors, o_key, o_hammer = tool_objs[0], tool_objs[1], tool_objs[2]
n_scissors = GENESIS_OBJECTS[o_scissors]['name']
n_key = GENESIS_OBJECTS[o_key]['name']
n_hammer = GENESIS_OBJECTS[o_hammer]['name']

print('═══ 教学驱动区分 ═══\n')

# Step 1: 教剪刀
sym1, c1, _ = teach(o_scissors, n_scissors)
print('Step 1: 教 "{}" (obj{}) → symbol {}'.format(n_scissors, o_scissors, sym1))

# Step 2: 展示钥匙 → 泛化
sym2, label2, _ = query(o_key)
print('Step 2: 展示 "{}" (obj{}) → symbol {}, 记忆: "{}"'.format(n_key, o_key, sym2, label2 or '(无)'))
status2 = '✓ 泛化' if label2 == n_scissors else '✗'
print('  {}: 钥匙识别为剪刀 (基本层次泛化正确)'.format(status2))

# Step 3: 纠正
sym3, c3, conflict_with = teach(o_key, n_key)
print('Step 3: 纠正 — 教 "{}" → symbol {}, 冲突: {}'.format(n_key, sym3, conflict_with))
print('  → 子簇分裂!') if c3 else print('  (无冲突)')

# Step 4: 再展示钥匙
sym4, label4, _ = query(o_key)
print('Step 4: 再展示 "{}" → symbol {}, 记忆: "{}"'.format(n_key, sym4, label4 or '(无)'))
print('  {}'.format('✓ 区分成功!' if label4 == n_key else '✗ 失败'))

# Step 5: 再展示剪刀
sym5, label5, _ = query(o_scissors)
print('Step 5: 再展示 "{}" → symbol {}, 记忆: "{}"'.format(n_scissors, sym5, label5 or '(无)'))
print('  {}'.format('✓ 剪刀不受影响!' if label5 == n_scissors else '✗ 失败'))

# Step 6: 展示锤子 (未教)
sym6, label6, _ = query(o_hammer)
print('Step 6: 展示 "{}" (未教) → symbol {}, 记忆: "{}"'.format(n_hammer, sym6, label6 or '(无)'))

# Report sub-clusters
print('\n═══ 层次化符号表（黑板视角） ═══')
for parent, subs in sub_clusters.items():
    cat_label = parent_category.get(parent, '')
    cat_str = f' → [{cat_label}]' if cat_label else ''
    print(f's{parent:02d}{cat_str}  ({len(subs)}个子簇)')
    for sub in subs:
        locked = [GENESIS_OBJECTS[o]['name'] for o, (s, l) in taught_obj.items() if s == sub['sub_sym']]
        print(f'  └ sub_sym {sub["sub_sym"]}: "{sub["label"]}" ← {",".join(locked)}')
    # Untaught objects still at parent level
    untaught = [GENESIS_OBJECTS[o]['name'] for o in range(N_OBJECTS)
                if o2s.get(o) == parent and o not in taught_obj]
    if untaught:
        print(f'  (未教: {",".join(untaught)})')
