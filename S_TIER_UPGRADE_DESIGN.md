# Genesis S-Tier Upgrade Design

## 从原型到 S 级的三个方向

当前三个最大短板的无监督符号发现（非 position head）、持续增量学习（非一次性 JSON 灌入）、跨物体语义泛化的形式验证——各自如何升级为有科学贡献的 S 级功能。

---

## 1. 无监督符号发现：从 Position Head 到流式聚类

### 现状

```
V-JEPA → z (32-dim) → pos_head (36-way softmax) → sym
                                 ↑
                      监督训练：obj_id 作 label
                      stable_map = {i: i for i in range(36)}
```

问题：系统在见到任何物体之前，已经"知道"世界上有 36 个互斥类别。这不是世界模型——这是分类器。

### 目标架构

```
V-JEPA → z (32-dim) → StreamingClusterer → sym (动态分配)
                           ↑
                    无监督：基于 z-space 密度
                    新物体 = 自动新符号
                    相似物体 = 邻近符号
```

### 技术方案：DP-Means + 质量门控

选择 DP-Means（Dirichlet Process Means）而非 k-means 或 DBSCAN，原因：不需要预设符号数，新物体自动创建新符号，有明确的"新符号阈值"。

```
算法 StreamingDPMeans:

  λ = 0.15          # 新符号创建阈值（z-space 欧氏距离）
  clusters = []     # [(centroid_z, sym_id, n_members, created_at), ...]
  next_sym = 0

  def assign(z_new):
      if clusters is empty:
          return create_new_symbol(z_new)

      # 找最近聚类
      distances = [||z_new - c_z|| for (c_z, ...) in clusters]
      d_min, idx_min = min(distances)

      if d_min > λ:
          # 太远——创建新符号
          return create_new_symbol(z_new)
      else:
          # 归入已有符号，更新质心
          c_z, sym, n, _ = clusters[idx_min]
          new_centroid = (c_z * n + z_new) / (n + 1)
          clusters[idx_min] = (new_centroid, sym, n + 1, ...)
          return sym, d_min  # d_min 可作为「归属置信度」
```

### 涌现属性

| 属性 | 说明 |
|------|------|
| **符号数自适应** | 见 5 个新品种水果 → 自动扩展到 41 个符号，不需要重新训练 |
| **层级聚类** | 随 λ 调节可出不同粒度——λ 小→细粒度(富士苹果 vs 嘎啦苹果)，λ 大→粗粒度(水果) |
| **新异检测** | d_min > 2λ → 触发 curiosity 表情，"这是什么？我从没见过" |
| **符号坍缩检测** | 两个符号质心距离 < λ/2 → 自动合并，避免碎片化 |
| **写保护不变** | clustering 在 FrozenBottleneck 下游，∂cluster/∂θ_V-JEPA = 0 |

### 实现路径

**Phase 1（当前 Demo 可用）**：保留 pos_head 做 baseline，新增 `UnsupervisedSymbolLayer` 并行运行，对比两者符号分配。在 UI 的 Blackboard 区展示两套符号的差异。

**Phase 2（重新预训练）**：去掉 pos_head，纯 DP-Means 分配符号，重新预训练 VAE。生成 `genesis_wm_unsupervised_s42.pt`。

**Phase 3（论文贡献）**：对比监督 vs 无监督符号，证明无监督符号在泛化任务上优于监督符号（监督符号过拟合渲染纹理）。

---

## 2. 持续增量学习：从 JSON 批量灌入到交互式知识积累

### 现状

```
用户点「📖 批量教学」→ ingest_knowledge() → 
  读取 genesis_knowledge.json (900+ 条静态数据) →
  一次性注入 LatentKnowledgeBase + NeuralMemory →
  完成。之后不再有新知识来源。
```

问题：这是"知识下载"不是"学习"——系统不会从对话中学任何新东西。

### 目标架构

```
每次交互 ─→ KnowledgeAccretion ─→ LatentKnowledgeBase
  │                                    ├── 新声明 → add(z, claim, conf=0.3)
  │                                    ├── 重复声明 → reinforce(entry_id, Δconf)
  │                                    ├── 矛盾声明 → flag_conflict(entry_id, new_claim)
  │                                    └── 遗忘 → decay(all_entries, Δt)
  │
  ├── 对话教学："红苹果是富士山种的"
  ├── 纠正："不对，苹果是甜的，不是酸的"
  ├── 观察学习：show_object → "这个形状像球" → auto-extract
  └── 主动提问：new symbol → "这是什么？告诉我它的名字"
```

### 技术方案：增量信念更新

每个知识条目带置信度动力学：

```
KnowledgeEntry:
  z_vector        # 锚定符号的 z
  claim_type      # property | fact | story | use | relation
  content         # 自然语言文本
  confidence      # 0.0 ~ 1.0，贝塔分布参数
  evidence_count  # 被提到的次数
  last_accessed   # 最近被检索的时间
  contradictions  # [(矛盾声明, 时间), ...]
  source          # user_taught | batch_imported | auto_extracted | inferred
```

**置信度更新规则**：

```
def reinforce(entry, boost=0.15):
    """被再次提到——信心上升（边际递减）"""
    entry.confidence += boost * (1 - entry.confidence)
    entry.evidence_count += 1

def decay(entry, hours_since_access):
    """艾宾浩斯遗忘曲线——不用的知识逐渐消退"""
    if hours_since_access < 1: return
    tau = 168  # 7 天半衰期
    entry.confidence *= exp(-hours_since_access / tau)

def contradict(entry, new_claim):
    """发现矛盾——不直接覆盖，记录后等用户裁决"""
    entry.contradictions.append((new_claim, time.time()))
    if len(entry.contradictions) >= 3:
        # 多个矛盾 → 降低信心，触发澄清
        entry.confidence *= 0.5

def infer_from_similar(source_sym, target_sym, property_key):
    """跨符号推理——源符号的知识以衰减信心转移到近邻符号"""
    sim = cosine_similarity(z[source_sym], z[target_sym])
    if sim > 0.7:
        transfer_confidence = source_confidence * (sim - 0.7) / 0.3 * 0.5
        add_entry(target_sym, property_key, confidence=transfer_confidence,
                  source='inferred', inference_from=source_sym)
```

### 交互式学习循环

```
┌──────────────────────────────────────────────────────┐
│                交互式知识增量循环                       │
├──────────────────────────────────────────────────────┤
│                                                      │
│   用户说话 ──→ extract_claims(text)                   │
│       │            │                                 │
│       │            ├── "X是Y" → find_sym(X) →        │
│       │            │     add_or_update(sym, Y, conf)  │
│       │            │                                 │
│       │            ├── "X不是Y" → find_entry(sym,Y) → │
│       │            │     contradict(entry, text)      │
│       │            │                                 │
│       │            └── 无明确声明 → remember(text)     │
│       │                 作为叙事记忆存储              │
│       │                                              │
│   视觉输入 ──→ sym ← DP-Means(z)                      │
│       │            │                                 │
│       │            └── is_new_symbol(sym)?            │
│       │                  ├── Yes → "这是什么？"        │
│       │                  └── No  → auto-infer 属性     │
│       │                     (从 z-space 近邻继承)      │
│       │                                              │
│   定期维护 ──→ 每 50 次交互:                           │
│       │       ├── merge_duplicate_symbols()           │
│       │       ├── decay_unused_knowledge()            │
│       │       └── reinforce_cross_referenced()         │
│                                                      │
└──────────────────────────────────────────────────────┘
```

### S 级指标

| 指标 | 定义 | 目标 |
|------|------|------|
| **增量学习率** | 新声明在 3 次重复后 confidence > 0.8 | > 90% |
| **遗忘合理性** | 7 天未用的知识 confidence < 0.3（但不删除） | 100% |
| **矛盾检测率** | 与已有知识矛盾的声明被正确标记 | > 95% |
| **推理继承率** | z-space 近邻(cos_sim>0.7)的属性被正确继承 | > 70% |

---

## 3. 跨物体语义泛化的形式验证

### 现状

我们有 anecdotal evidence（红苹果→橙子 48% 相似度），但没有：
- 可量化的泛化度量
- 统计显著性检验
- 对照 baseline
- 消融实验

这使 paper 的关键声明——"语义从物理交互中涌现"——缺乏严谨支撑。

### 形式验证框架：Semantic Grounding Score (SGS)

#### 定义

对于属性 P、在物体 A 上教学、在物体 B 上测试：

```
SGS(P, A→B) = 
    confidence(P, B) / confidence(P, A)  如果 B 从未被教过 P
    1.0                                   如果 B 也被教过 P
```

其中 `confidence(P, B)` 是系统对 "B 有属性 P" 的信念强度（从 LatentKnowledgeBase 的近邻推理中获取）。

#### 实验设计：Leave-K-Out 交叉验证

```
36 个物体 → 30 个教学组 + 6 个保留组

For each 保留物体 B:
  1. 在 30 个教学物体上注入完整知识（属性/故事/用途）
  2. 对 B 只注入名称（不给任何属性知识）
  3. 提问 B 的属性（用 LatentKB.ask_property(sym_B)）
  4. 测量：SGS(P, A→B) 对 B 的每个 z-space 近邻 A

期望：如果泛化存在，对于 B 的 z-space 最近邻 A，
SGS 应该显著高于随机 baseline。
```

#### 对照条件

| 条件 | 编码器 | 预期 SGS |
|------|--------|---------|
| **A: V-JEPA (本系统)** | 预训练 ViT-L + VAE | **高**：语义拓扑在 z-space 中自然聚合 |
| **B: Random Encoder** | 随机初始化 ViT，不训练 | 低：z-space 无结构 |
| **C: CLIP ViT** | OpenAI CLIP ViT-L/14 | 中：图像-文本对齐但不专门做细粒度物体判别 |
| **D: ImageNet ViT** | 预训练 ViT (ImageNet-21k) | 中：有类别判别能力但无无监督聚类 |

#### 核心假设

> **H1 (主假设)**: V-JEPA 的 z-space 中，具有相同语义属性的物体自然聚类，其程度显著优于随机编码器 (p < 0.001, paired t-test, n=6 held-out objects)。

> **H2 (泛化强度)**: 物体 B 的 k 个最近邻中，至少有 ⌊k/2⌋ 个的属性可以以 >50% 置信度迁移到 B（即：被 V-JEPA 判定为相似的两个物体共享属性的概率 > 随机水平）。

> **H3 (物理优先)**: V-JEPA z-space 的聚类质量（用 silhouette score 衡量）显著优于纯语言嵌入（如 CLIP text encoder）的聚类质量。

#### 度量指标

```
1. PROPERTY_TRANSFER_ACCURACY@k:
   对于保留物体 B 的 k 个最近邻 {A₁, ..., Aₖ}，
   已知 Aᵢ 有属性 P，且 B 也确实有属性 P（由人工标注确认），
   系统能正确推断 B 也有属性 P 的比例。

2. SILHOUETTE_SCORE(z_space, category_labels):
   z-space 中同一类别物体（水果/容器/工具...）的聚类紧密度。
   越高 → 视觉特征天然编码了语义类别。

3. SYMBOL_PURITY:
   每个 DP-Means 符号中，单一类别物体占比。
   完美 = 1.0（每个符号只包含同一类别的物体）

4. GENERALIZATION_GAP:
   PROPERTY_TRANSFER_ACCURACY(V-JEPA) - PROPERTY_TRANSFER_ACCURACY(Random)
   正值 → V-JEPA 编码了可泛化的语义结构。
```

#### 统计验证

```
Method: 6-fold cross-validation (leave-6-objects-out per category)
        每个 fold 保留 1 个水果 + 1 个容器 + 1 个餐具 + 1 个食物 + 1 个装饰 + 1 个工具
        n = 5 folds（因为 30/6 = 5 folds，实际上用随机 5 次 leave-6-out）

Test:   Paired t-test (V-JEPA vs Random baseline)
        H₀: SGS_VJEPA - SGS_Random ≤ 0
        H₁: SGS_VJEPA - SGS_Random > 0
        α = 0.001 (Bonferroni corrected)

Power:  Effect size d 预估 0.8（从当前粗测红苹果→橙子 48% vs random ~17%）
        n = 6 objects × 5 folds = 30 paired observations
        Power > 0.95 at α = 0.001 for d = 0.8
```

### 实现路径

**Phase 1（Demo 内置）**：在 Demo 中增加「泛化测试」按钮，实时运行 Leave-6-Out 测试，在 Blackboard 中展示 SGS 矩阵。这是 ICLR 投稿的活体验证。

**Phase 2（形式化）**：把上述测试写成可复现脚本 `eval_semantic_generalization.py`，输出 LaTeX 表格。所有 reviewer 可跑。

**Phase 3（投稿用）**：n 扩展到 36 个保留（全 leave-one-out），加入 CLIP 和 ImageNet baseline，完整统计报告。

---

## 4. 三个 S 级功能如何协同

```
                        ┌──────────────────────┐
                        │   无监督符号发现       │
                        │   DP-Means on z       │
                        │   动态符号数，自适应    │
                        └──────┬───────────────┘
                               │ sym (无监督)
                               ▼
  ┌────────────────────────────────────────────────┐
  │              持续增量学习                       │
  │  每条交互 → extract_claims → reinforce/decay   │
  │  z-space 近邻 → infer_from_similar             │
  │  置信度动力学 → 可纠正、可遗忘、可继承          │
  └────────────────────┬───────────────────────────┘
                       │
                       ▼
  ┌────────────────────────────────────────────────┐
  │            语义泛化形式验证                     │
  │  SGS(P, A→B) 度量                               │
  │  Leave-K-Out 交叉验证                           │
  │  Paired t-test vs Random/CLIP/ImageNet          │
  └────────────────────────────────────────────────┘
```

**论证链**：
1. 无监督符号发现 → 符号不是预设的，是从物理交互中涌现的
2. 增量学习 → 知识在符号上累积，置信度随经验增长，可以用新证据修正
3. 泛化验证 → 形式化证明语义结构在 z-space 中存在，且可用于零样本推理

**对 ICLR reviewer 的叙事**：

> "We demonstrate that semantic structure emerges in V-JEPA's latent space without supervision: (1) symbols are discovered via streaming DP-Means, not a supervised classifier; (2) knowledge accumulates incrementally through natural dialogue with confidence dynamics; and (3) cross-object generalization is formally verified through leave-K-out experiments, showing significant transfer (p < 0.001) compared to random, CLIP, and ImageNet baselines."

---

## 5. 优先级与工作量估算

| 功能 | 难度 | 代码量 | 科学价值 | 优先级 |
|------|------|--------|---------|--------|
| 无监督符号发现 | ⭐⭐⭐ 中 | ~300 行 | ⭐⭐⭐⭐⭐ 核心创新 | **P0** |
| 持续增量学习 | ⭐⭐⭐⭐ 较高 | ~500 行 | ⭐⭐⭐⭐ 系统完整性 | **P1** |
| 语义泛化验证 | ⭐⭐ 低 | ~400 行 | ⭐⭐⭐⭐⭐ 所有声明的证据 | **P0** |

**推荐实施顺序**：
1. **泛化验证先做**（最快出结果，直接支撑 paper 核心声明）
2. **无监督符号发现**（架构级改动，影响整个系统）
3. **增量学习**（在 1 和 2 的基础上水到渠成）
