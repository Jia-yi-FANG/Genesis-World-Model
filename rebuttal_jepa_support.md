# ICLR Rebuttal: LeWorldModel + VL-JEPA 支撑 Genesis 设计选择

## 论文来源

- **LeWorldModel**: Maes et al., "Stable End-to-End Joint-Embedding Predictive Architecture from Pixels", arXiv:2603.19312, 2026.03
- **VL-JEPA**: Assran et al., "Joint Embedding Predictive Architecture for Vision-language", ICLR 2026

---

## 1. 冻结编码器 + 写保护

**Genesis 做法**: V-JEPA ViT-L 冻结，只训 VAE + 预测头，语言梯度禁止倒灌

**VL-JEPA 同构**: X-Encoder (冻结 V-JEPA 2) → Predictor (可训) → Y-Encoder (可训)
- 论文原文: "冻结的视觉编码器确保表征不会被语言任务扭曲"
- 1.6B VL-JEPA ≈ 72B Qwen-VL 性能，50% 参数节省

**论证**: "我们不是偷懒不改编码器，这是 JEPA 系列从 I-JEPA 到 VL-JEPA 一致的设计原则"

---

## 2. 禁像素重建

**Genesis 做法**: VAE 重建 V-JEPA 特征 (256-dim)，不重建像素

**LeWorldModel 直接验证**: PushT 任务加像素解码器 → 成功率 96% → 86%
- 论文原文: "重建像素会对下游控制任务有害，因为它迫使模型保留任务无关的视觉细节"

**论证**: "LeWM 消融实验证明像素重建降低 10% 任务成功率，我们重建特征而非像素是正确的"

---

## 3. 嵌入空间预测 (非 token 生成)

**Genesis 做法**: CausalPredictor 预测连续 P(success ∈ [0,1])，Memory bilinear 打分

**VL-JEPA 直接验证**: 预测连续语义嵌入 vs 预测离散 token
- 不学选词/风格/语法 — 只学语义核心
- 语义相近表述自动聚拢 ("灯灭了"/"房间变暗了" → 同一嵌入)

**论证**: "我们预测连续因果概率而非离散动作词，和 VL-JEPA 预测连续语义嵌入而非离散 token 同构"

---

## 4. 小模型 > 大模型

**Genesis 做法**: VAE (~50K) + CausalPredictor (~50K) + Attention Pooling (~500K) = <1M 可训参数

**LeWorldModel 直接验证**: 15M 总参数 + 两项损失 + 单 GPU → 推理比 DINO-WM 快 48x
- 论文原文: "我们不需要预训练编码器、EMA、多阶段训练、或 VICReg 方差/协方差约束"

**论证**: "LeWM 证明 15M 参数 + 两项损失 > 基础模型世界模型，我们的 <1M 参数是优势不是缺陷"

---

## 5. 单步在线学习 (非批量离线)

**Genesis 做法**: CausalPredictor 每次交互后单步 SGD 更新

**LeWorldModel 对比**: 离线轨迹批量训练
- LeWM 是为控制任务设计的，需要重放缓冲区
- Genesis 的教学场景天然在线 — 每个教学样本都是 i.i.d. 人类标注

**论证**: "教学场景下的单样本在线学习比离线批量训练更自然，因为教学信号本身就是增量到达的"

---

## 6. Surprise 作为物理接地信号

**Genesis 做法**: CausalPredictor 预测 ≠ 实际 → surprised → 角色表情反馈

**LeWorldModel 直接验证**: 隐空间异常检测对违反牛顿力学的合成视频产生显著响应
- 物体穿墙、无外力加速 → 连续异常分数 > 阈值

**论证**: "surprise 不仅是 UX 效果，它是物理接地验证的事实信号，LeWM 独立证明了这种机制的有效性"

---

## 7. 选择性输出

**Genesis 已具备**: CharacterMind 情绪状态仅在阈值变化时切换表情

**VL-JEPA 增强方向**: 选择性解码 — 语义变化 < 阈值不唤醒解码器，解码次数减 2.85x

**论证**: "角色不必每次交互都说话，选择性输出更接近人类注意机制"

---

## 关键引用

```
@article{maes2026leworldmodel,
  title={LeWorldModel: Stable End-to-End Joint-Embedding Predictive Architecture from Pixels},
  author={Maes, Lucas and Le Lidec, Quentin and Scieur, Damien and LeCun, Yann and Balestriero, Randall},
  journal={arXiv preprint arXiv:2603.19312},
  year={2026}
}

@article{assran2025vljepa,
  title={VL-JEPA: Joint Embedding Predictive Architecture for Vision-language},
  author={Assran, Mahmoud and others},
  journal={ICLR},
  year={2026}
}
```
