# repiano — Essence of Thought

一套纯 Python 的 **repetition-pitch（重复音高）钢琴引擎**，以及用它写成的同名计算机音乐作品。

- 试听：[RELEASE/EssenceofThought.wav](RELEASE/EssenceofThought.wav)（48 kHz 立体声，约 3 分 55 秒，含混响尾）
- 乐谱：[Doc/EssenceofThought.pdf](Doc/EssenceofThought.pdf)（仅作结构与和声说明，以音频为准）

## 原理：用重复速率造音高

把琴键以速率 $R$（次/秒）反复敲击，听觉会随 $R$ 改变而转变：

| 速率 | 听觉 |
|---|---|
| $R < \sim 8$ Hz | 一个个独立敲击（节奏） |
| $R \approx 10\text{–}30$ Hz | 粗糙、颤动 |
| $R > \sim 30$ Hz | 融合成「虚拟音高」，音高 $\approx R$ |

设单次击键的波形为 $h(t)$（频谱 $H(f)$），周期 $T = 1/R$，第 $k$ 次击键力度 $a_k$，则输出为

$$
x(t) = \sum_{k \ge 0} a_k\, h(t - kT)
$$

在等幅（$a_k = a$）、每次按键持续 $\tau = dT$（$d$ 为占空比，默认 0.38）的理想化情形下，其傅里叶级数给出一串离散谱线：

$$
X(f) = H(f) \sum_{n \in \mathbb{Z}} a\, d\, \operatorname{sinc}(n d)\, \delta(f - n R),
\qquad \operatorname{sinc}(u) = \frac{\sin \pi u}{\pi u}
$$

由此可直接读出三条设计规则：

1. **谱线间距就是 $R$**：所以 $R > 30$ Hz 时融合成基频 $\approx R$ 的虚拟音高；取 $R = f_0 / n$ 便得到击键音高 $f_0$ 的次谐波泛音列（例如敲 A5 = 880 Hz、每秒 440 次 → 虚拟 A4 = 440 Hz），纯律和弦则直接由频率比写出。
2. **占空比 $d$ 决定音色**：系数 $d\operatorname{sinc}(nd)$ 控制各次边带的强弱；$d$ 越小越「点状」、高次边带越亮，$d \to 1$ 时脉冲糊成连续音、虚拟音高消失。因此实际门限取 $\min(\text{gate\_ms},\, d/R)$，必须明显短于周期。
3. **击键键位 $H(f)$ 给音色着色**：同一个虚拟音高，敲不同的键会得到不同的泛音包络。本作并非「一个键弹全曲」，而是把各声部分配到 **69 个击键键位**（C#2–B7，主用 E6 / A5 / A6 一带），共 101 段、674,625 个触键事件，纯律频率全程不取整到十二平均律。

## 作品：Essence of Thought

4/4 拍，写谱时长 231.82 s（3 分 52 秒）。

| 段落 | 结构 | 速度 / 调性 | 力度 |
|---|---|---|---|
| 引子 | 加速跑动 → A/E 纯律叠层 → Ammaj7 → A 小调旋律 → 尾声弱起 | 120 / 108 BPM，A 小 | mf → f（末句略收） |
| A | 主题 Am–Dm–E–Am ×2 → 梦幻 → 变奏 → 再现 | 96 BPM，32 小节，A 小 | part1 mp · part2 p · part3 mp · part4 mf |
| B | 明亮远关系调：A/E → F#m–C#–D–C# → F# 大调 → D#m–A#m–B–E → A 踏板过渡 | 120 BPM，18 段 | f（增益 0 dB，内部相对关系原样保留） |
| A′ | A 的主题移调上行纯四度（×4/3）再现；B 末尾的 A 踏板恰是 D 小属音 | 96 BPM，32 小节，D 小 | 与 A 相同 |
| 小收尾 | 主题余韵 → Fmaj7 → Am→A 大三（皮卡第）→ 880→55 次/秒减速「心跳」→ A2 单击 | 96 BPM，5 小节 | mf → p |

**力度不做自动配平。** `EssenceofThought.py` 用固定增益表 `SECTION_GAIN_DB`（101 段，一段一个 dB 值）把每段整体推到目标层级：`p = −27.9`、`mp = −25.4`、`mf = −22.9`、`f = −20.4 dBFS`（干声组均值，相邻两级 2.5 dB）。增益施加于力度 `vel × 10^(dB/32)`（因合成振幅 ∝ vel^1.6），只做整段缩放，段内句法呼吸与声部平衡原样保留——按段 RMS 硬拉会把密集和弦与过渡段推爆。

## 快速开始

只需 Python 3 与 NumPy（`to_midi` / `to_csv` 零依赖；实时 MIDI 输出另需 `mido`）。

```bash
python EssenceofThought.py            # 生成完整作品 → EssenceofThought.wav
python EssenceofThought.py --b        # 只渲染 B 段 → B_section.wav（快速试听）
python EssenceofThought.py --levels   # 渲染干声并打印各段 RMS（核对力度规划）
```

在代码里使用引擎：

```python
from repiano import Score

m = Score(base="A6")
m.set(2.5, 4, 4)                        # 96 BPM，每小节 2.5 s，4/4
m.note(0, 0.0, 2, 0.70, 440.0, 880.0)   # 敲 A5(880 Hz) 每秒 440 次 → 虚拟 A4
m.note(0, 2.0, 4, 0.65, "A4")           # 普通单音
m.to_midi("piece.mid")
m.to_wav("preview.wav")
```

整块移调可保持写谱代码不变，只包一层上下文或装饰器，脉冲网格与门限会随音高同步重算：

```python
from repiano import transposed

with m.transpose(4 / 3):        # 上行纯四度（A 小 → D 小）
    build_A1_part1(m)

@transposed(pure="P5")          # 装饰器等价写法
def build_part(m): ...
```

完整参数说明（`set` / `note` / `ramp` / `hold` / `strike` / `transpose` 等）见 `repiano.py` 顶部文档。

## 用真实软音源渲染 MIDI 时

1. 把音源振幅 release / 释音包络调到 **1–5 ms**；制音尾巴过长会让相邻脉冲重叠、抹平边带，最后只剩「粗糙的 E6」而听不出虚拟音高。慢速段可放宽。
2. 采样钢琴尽量关掉 round-robin / 随机相位，或固定同一力度层，让周期脉冲保持相干。
3. 挂一个限幅器与低切：高速重复段的能量远高于普通单音。

## 文件导航

| 路径 | 说明 |
|---|---|
| `repiano.py` | repetition-pitch 引擎：事件表、纯律/移调、WAV / MIDI / CSV 导出 |
| `EssenceofThought.py` | 作品写谱脚本：引子–A–B–A′–小收尾与手动力度表 |
| `RELEASE/EssenceofThought.wav` | 已发布的成品音频 |
| `Doc/EssenceofThought.pdf` | 乐谱示意（仅作说明） |
| `LICENSE` | MIT + NO CLAUDE License（MITNC-1.0） |

## 许可

Copyright © 2026 RocketFly28，采用 [MITNC-1.0](LICENSE)：在 MIT 的基础上附加 NO CLAUDE 排除条款，保留对条款中定义的 Excluded Party 的一切权利。详见 `LICENSE`。
