"""EssenceofThought.py — 纯 python 的音乐作品（引子–A–B–A′–小收尾，约 3 分 52 秒）。

@ Author: REPIANO(DeepSeek v4.1-flash 1214)
全曲结构（4/4；A 段 96 BPM，每小节 2.5 s；B 段 120 BPM，每小节 2.0 s）
--------------------------------------------------------------------
  引子 build_intro（14 段，22.8 s）
        1→1760 次/秒加速、5 个压缩跑动小节、A/E 纯律泛音叠层 I/II、过渡 I/II、
        Ammaj7 琶音、A 小调旋律、C 大三和弦、Dm→E 大三、尾声弱起
  A    build_A1_part1..4（32 小节，80 s）
        主题 Am–Dm–E–Am ×2 → 梦幻段 → 变奏（顶点）→ 再现（fancy，末尾带进 B 的弱起）
  B    build_B_part1..4（18 段，36.5 s）
        明亮远关系调段：A/E → F#m–C#–D–C# → F# 大调变奏 → D#m–A#m–B–E → 过渡（A 踏板）
  A′   build_A2_part1..4（= @transposed(A_TO_DM) 包装的 build_A1_part1..4，
        其中 part4 传 to_period=None）（32 小节，80 s）
        主题整体移调到 D 小调（A 小 ×4/3，上行纯四度）再现：
        和声 Am–Dm–E–Am → Dm–Gm–A–Dm，旋律 C–B–A–B–C–E → F–E–D–E–F–A；
        B 末尾的 A 踏板恰是 D 小的属音，A′ 之后接 A 小调小收尾
  小收尾 build_coda（5 小节，12.5 s）
        主题余韵 → Fmaj7 → Am→A 大三（皮卡第）→ 880→55 次/秒的减速“心跳”→ 最后一个 A2 单击

力度（手动增益表，不做自动配平）
--------------------------------
  固定增益表 SECTION_GAIN_DB（101 段，一段一个 dB 值），只把每段整体
  推/压到目标力度层级（相邻两级 2.5 dB：p=-27.9，mp=-25.4，mf=-22.9，f=-20.4 dBFS）：

      引子   mf → f（跑动 mf 起逐节渐强，A/E 叠层到 Ammaj7 一路推高，
                      “A 小调旋律 / C 大三和弦”到 f，末句与尾声弱起略收）
      过渡   mp（B 末尾进入 A′ 的两小节）
      A      part1 mp · part2 p · part3 mp · part4 mf
      B      f（小节之间的相对力度原样保留，整段增益 0 dB）
      A′     与 A 相同（同一套 build_A1_part* 移调，按 D 小调实测重新标定）
      小收尾 mf → p

  段内句法呼吸由写谱力度与 shape_dyn 决定；增益只做整段缩放
  （vel × 10^(dB/32)，因为合成器振幅 ∝ vel^1.6），不改变段内各声部平衡。

装饰
----
  高音玻璃粒子统一用确定性的 glass_sequence（固定节奏网格 + 循环音高 + 固定强弱型 + 渐弱），
  可预期、可重放。

和声 / 音高思路
---------------
  以任意击键音高（默认 A6 = 1760 Hz）反复触发，用速率 R 造虚拟音高（R > 30 Hz 时为
  repetition pitch）；本作按声部映射到 69 个击键键位（C#2–B7），不同键位给同一虚拟音高
  带来不同泛音着色。纯律三和弦直接由频率比得到（如 A3–C4–E4 = 220 : 264 : 330，公共基频 41.25 Hz）。
  纯 WAV 输出：所有频率按原值合成，不做十二平均律取整。

运行：python EssenceofThought.py            → EssenceofThought.wav（完整装配，含引子/A/B/A′/小收尾）
      python EssenceofThought.py --b        → B_section.wav（只渲染 B 段，快速试听润色）
      python EssenceofThought.py --levels   → 渲染干声并打印各段 RMS（核对力度规划）
"""

import math
from pathlib import Path

import numpy as np

from repiano import Event, Score, transposed

OUT = Path(__file__).resolve().parent

# ---- 段落时长（秒）：每小节秒数，由 BPM 换算 ---------------------------------
INTRO_BAR = 240 / 120      # 引子主段 4/4，2.0 s/小节（120 BPM）
PROCESS_BAR = 240 / 108    # 引子 Dm→E 与尾声，2.222 s/小节（108 BPM）
A_BAR = 240 / 96           # A / A′ / 小收尾，2.5 s/小节（96 BPM）
B_BAR = 240 / 120          # B 段，2.0 s/小节（120 BPM）
RUN_BAR = 0.625            # 开头 5 个跑动小节故意压缩为 0.625 s/小节

# ---- 纯律（Just Intonation）频率表，以 A4 = 440 Hz 为基准 --------------------
D2_P = 73.33             # D2 = A2 × 2/3
E2_P = 82.5              # E2 = A2 × 3/4
A2 = 110.0
B2_P = 123.75
C3_P = 132.0             # C4 / 2
D3_P = 146.67            # D3 = A2 × 4/3
E3_P = 165.0             # E3 = A2 × 3/2
F3_P = 176.0
G3_P = 198.0             # C4 × 3/4
A3 = 220.0
B3_P = 247.5
C4_P = 264.0             # A3 × 6/5
D4_P = 293.33            # A4 × 2/3
E4_P = 330.0             # A3 × 3/2
F4_P = 352.0             # A4 × 4/5
G4_P = 396.0             # C4 × 3/2
G4_SHARP_P = 412.5       # E4 × 5/4
A4 = 440.0
B4_P = 495.0             # E4 × 3/2
C5_P = 528.0             # A4 × 6/5
D5_P = 586.67            # A4 × 4/3
E5_P = 660.0             # A4 × 3/2
F5_P = 704.0             # A4 × 8/5
G5_P = 792.0             # C5 × 3/2
G5_SHARP_P = 825.0       # E5 × 5/4
A5 = 880.0
B5_P = 990.0             # A6 × 9/16
C6_P = 1056.0            # A6 × 3/5
D6_P = 1173.33           # A6 × 2/3
E6 = 1318.16             # 十二平均律 E6（仅作音名占位）
E6_P = 1320.0            # A6 × 3/4
F6_P = 1408.0            # A6 × 4/5
G6_P = 1584.0            # A6 × 9/5
G6_SHARP_P = 1650.0      # E6 × 5/4
A6 = 1760.0
B6_P = 1980.0
D7_P = 2346.67
E7_P = 2640.0


# ============================================================================
# 写谱 / 装饰 / 混音助手
# ============================================================================
def layer(m, sec, beat, length, amp, rate, key_hz=None, amp_end=None):
    """叠加一个重复音高层：以 key_hz 为击键频率、每秒 rate 次（amp_end 可做渐变）。"""
    a = amp if amp_end is None else (amp, amp_end)
    m.note(sec, beat, length, a, float(rate), key_hz)


def bump(m, sec, start, time, vel, base):
    """带“敲击”包络的低音：同一时刻叠 4 层略有失谐的击键，听起来更厚。"""
    m.note(sec, start, time, vel, 1.01 * base)
    m.note(sec, start, time, 0.5 * vel, 0.99 * base)
    m.note(sec, start, time, 0.25 * vel, 0.98 * base)
    m.note(sec, start, time, 0.5 * vel, base)


def alternate_bass(m, sec, base, vel=30, vel_end=None):
    """交替低音：主音与上五度（×3/2）逐拍交替，力度从 vel 线性过渡到 vel_end。"""
    if vel_end is None:
        vel_end = vel
    bump(m, sec, 0.0, 8, vel, base)
    bump(m, sec, 1.0, 8, 2 / 3 * vel + 1 / 3 * vel_end, base * 3 / 2)
    bump(m, sec, 2.0, 8, 1 / 3 * vel + 2 / 3 * vel_end, base)
    bump(m, sec, 3.0, 8, vel_end, base * 3 / 2)


def triad_freqs(base, quality="M", inversion=0):
    """纯律三和弦的频率（低→高）。

    quality   : "M" 大三（1 : 5/4 : 3/2）或 "m" 小三（1 : 6/5 : 3/2）
    inversion : 0 原位，1 第一转位（三音为低音），2 第二转位（五音为低音）
    """
    if quality not in ("M", "m"):
        raise ValueError("quality 只能是 'M' 或 'm'")
    ratios = (1.0, 5 / 4, 3 / 2) if quality == "M" else (1.0, 6 / 5, 3 / 2)
    if inversion == 0:
        return (base * ratios[0], base * ratios[1], base * ratios[2])
    if inversion == 1:
        return (base * ratios[1], base * ratios[2], 2 * base)
    if inversion == 2:
        return (base * ratios[2], 2 * base, 2 * base * ratios[1])
    raise ValueError("inversion 只能是 0,1,2")


def major_chord(m, sec, base, start, time, vel, key_hz=None, amp_end=None, inversion=0):
    """大三和弦重复层（key_hz 给定时默认渐弱到 vel/3）。"""
    if amp_end is None and key_hz is not None:
        amp_end = vel / 3
    for r in triad_freqs(base, "M", inversion):
        layer(m, sec, start, time, vel, r, key_hz=key_hz, amp_end=amp_end)


def minor_chord(m, sec, base, start, time, vel, key_hz=None, amp_end=None):
    """小三和弦重复层（key_hz 给定时默认渐弱到 vel/3）。"""
    if amp_end is None and key_hz is not None:
        amp_end = vel / 3
    for r in triad_freqs(base, "m"):
        layer(m, sec, start, time, vel, r, key_hz=key_hz, amp_end=amp_end)


def bump_chord(m, sec, base, start, time, vel, quality="M", inversion=0):
    """用 bump 敲出的三和弦（B 段的节拍化和弦垫）。"""
    for r in triad_freqs(base, quality, inversion):
        bump(m, sec, start, time, vel, r)


def bump_major(m, sec, base, vel=20):
    """大调式节拍化和弦：强-弱-弱-弱-弱-强，2、2.5 拍用第一转位。"""
    bump_chord(m, sec, base, 0.0, 8, 1.5 * vel, "M", 0)
    bump_chord(m, sec, base, 1.0, 16, vel, "M", 0)
    bump_chord(m, sec, base, 1.5, 16, vel, "M", 0)
    bump_chord(m, sec, base, 2.0, 16, vel, "M", 1)
    bump_chord(m, sec, base, 2.5, 16, vel, "M", 1)
    bump_chord(m, sec, base, 3.0, 8, 1.5 * vel, "M", 0)


def bump_minor(m, sec, base, vel=20):
    """小调式节拍化和弦：节奏同 bump_major，三和弦换小三。"""
    bump_chord(m, sec, base, 0.0, 8, 1.5 * vel, "m", 0)
    bump_chord(m, sec, base, 1.0, 16, vel, "m", 0)
    bump_chord(m, sec, base, 1.5, 16, vel, "m", 0)
    bump_chord(m, sec, base, 2.0, 16, vel, "m", 1)
    bump_chord(m, sec, base, 2.5, 16, vel, "m", 1)
    bump_chord(m, sec, base, 3.0, 8, 1.5 * vel, "m", 0)


# ---- 旋律 / 装饰 -----------------------------------------------------------
def tone(m, sec, beat, length, amp, freq, key=None, gate_ms=None):
    """单音（key=None，普通音色）或重复音高层（给 key 时：rate=freq、击键=key）。"""
    if key is None:
        m.note(sec, beat, length, amp, float(freq), gate_ms=gate_ms)
    else:
        m.note(sec, beat, length, amp, float(freq), float(key))


def grace(m, sec, beat, amp, neighbor_freq, key=None, lead=0.125, length=32):
    """倚音：在主音前 lead 拍（默认 1/8 拍 = 78 ms）放一个短促的邻音。"""
    if beat - lead < -1e-9:
        return
    tone(m, sec, beat - lead, length, amp, neighbor_freq, key)


def echo_note(m, sec, beat, length, amp, freq, key=None, delay=0.25, decay=0.3):
    """延迟回声：把主音低 decay 倍音量、延迟 delay 拍再弹一次（可换击键音色）。"""
    tone(m, sec, beat + delay, length, amp * decay, freq, key)


def particle_cluster(m, sec, start_beat, freq, amp=0.16, key=None,
                     groups=((64, 8), (32, 4), (16, 2), (8, 1))):
    """由密到疏的“粒子群”：64 分×8 → 32 分×4 → 16 分×2 → 8 分×1，每组占 0.5 拍。"""
    beat = float(start_beat)
    for length, count in groups:
        step = 4.0 / float(length)
        for k in range(count):
            tone(m, sec, beat + k * step, length, amp, freq, key)
        beat += count * step


def glass_sequence(m, sec, beat0, beat1, freqs, amp=(0.14, 0.05), step=0.25,
                   pattern=(1.0, 0.55, 0.8, 0.45), ring_ms=160):
    """确定性的高音“玻璃粒子”（不用随机）：固定节奏网格 + 循环音高 + 固定强弱型。

    在 [beat0, beat1) 上每 step 拍落一个高音单音（gate_ms=ring_ms 自然余音），
    音高按 freqs 顺序循环，整体力度从 amp[0] 线性渐弱到 amp[1] 再乘 pattern[i % len]，
    形成可预期的珠串/风铃感，而不是散乱的随机点。
    """
    n = max(1, int(round((beat1 - beat0) / step)))
    k = max(1, len(freqs))
    for i in range(n):
        b = beat0 + i * step
        if b >= beat1 - 1e-9:
            break
        u = i / max(1, n - 1)
        a = (amp[0] + (amp[1] - amp[0]) * u) * pattern[i % len(pattern)]
        m.note(sec, b, 32, float(a), float(freqs[i % k]), gate_ms=ring_ms)


def triad_layers(m, sec, root, quality, start=0.0, length=1, amp=30,
                 amp_end=18, key_mult=2.0):
    """把纯律三和弦写成重复音高层；每个和弦音用 key = key_mult × 频率作击键位。"""
    for r in triad_freqs(root, quality):
        layer(m, sec, start, length, amp, r, r * key_mult, amp_end=amp_end)


def decorate_layer(m, sec, freq, ramp_vel=(10, 15), cluster_amp=0.15):
    """A 段 / B 段小节的粒子装饰：前半小节 1 次/秒指数加速到 freq 次/秒（点击→虚拟音高），
    后半小节粒子群由密到疏。加速段固定占 0.5×A_BAR 秒（沿用原稿写法）。"""
    m.ramp(0.5 * A_BAR, rate0=1, rate1=freq, curve="exp", vel=ramp_vel,
           at=(sec, 0.0), overlay=True, base=f"{freq}Hz")  # 数值 base 会被当作 MIDI 编号，须带 Hz 才表示频率
    particle_cluster(m, sec, 2.0, freq, amp=cluster_amp)


def shape_dyn(m, sec, points):
    """段内力度包络：points = [(拍, dB), ...] 线性插值，按秒缩放该段内所有事件的力度。

    sec 可以是 set() 返回的段编号，也可以是 Section 对象。"""
    if isinstance(sec, int):
        sec = m.sections[sec]
    pts = [(float(b), float(db)) for b, db in points]
    for i, ev in enumerate(m.events):
        if not (sec.start - 1e-9 <= ev.t_on < sec.end - 1e-9):
            continue
        beat = (ev.t_on - sec.start) / sec.beat_s
        db = pts[0][1] if beat <= pts[0][0] else pts[-1][1]
        for (b0, d0), (b1, d1) in zip(pts, pts[1:]):
            if b0 <= beat <= b1:
                u = 0.0 if b1 <= b0 else (beat - b0) / (b1 - b0)
                db = d0 + (d1 - d0) * u
                break
        # 合成器振幅 ≈ 力度^1.6，所以 1 dB 对应的力度倍率是 10^(1/(20*1.6))
        f = 10.0 ** (db / 32.0)
        m.events[i] = Event(ev.t_on, ev.t_off, ev.note,
                            int(max(1, min(127, round(ev.vel * f)))))


# ============================================================================
# 引子
# ============================================================================
def build_intro(m: Score):
    """引子（14 段）：1→1760 次/秒加速 → 跑动 → A/E 泛音叠层 → 过渡 → 旋律/C → Dm→E → 尾声弱起。"""
    # ---- 0–1.25 s：A2/E3 铺底 + 1 次/秒 → 1760 次/秒 指数加速（用绝对时间写入，不占段落） ----
    m.add_event(0.0, 2 * RUN_BAR, "A2", vel=48)
    m.add_event(0.0, 2 * RUN_BAR, "E3", vel=34)
    m.ramp(2 * RUN_BAR, rate0=1, rate1=1760.0, curve="exp", vel=(61, 86))

    # ---- 跑动段（5 个压缩小节）：A6 键节奏点阵 32→16→8→4→2 ----
    RUN_GAIN = [1.11, 1.02, 1.14, 1.29, 1.28]   # 每个跑动小节的整体平衡（渐强进入主段）
    for i in range(5):
        sec = m.set(RUN_BAR, 4, 4)
        g = RUN_GAIN[i]
        n = 2 ** (5 - i)                        # 32, 16, 8, 4, 2
        amp = (0.54 + 0.015 * i) * g
        for j in range(n):
            m.note(sec, j * 4.0 / n, n, amp, "A6")
        # 低音踏板：A2 每小节重新起音；后半段逐步加入 E3、A3
        m.note(sec, 0.0, 1, (0.26 + 0.02 * i) * g, A2)
        if i >= 2:
            m.note(sec, 0.0, 1, (0.16 + 0.02 * (i - 2)) * g, E3_P)
        if i >= 3:
            m.note(sec, 0.0, 1, (0.14 + 0.02 * (i - 3)) * g, A3)

    # ---- A/E 纯律泛音叠层 I ----
    sec = m.set(INTRO_BAR, 4, 4)
    m.note(sec, 0.0, 1, 0.36, A2)
    m.note(sec, 0.0, 1, 0.25, E3_P)
    m.note(sec, 0.0, 1, 0.26, A3)                           # 长音托底，填前半小节的谷
    m.note(sec, 0.0, 1, 0.22, E4_P)
    # 前半小节（1 秒）：高频泛音层渐弱，E6 键层渐入
    layer(m, sec, 0.0, 2, 0.40, 1320.0, A6, amp_end=0.13)
    layer(m, sec, 0.0, 2, 0.36, 880.0, A6, amp_end=0.11)
    layer(m, sec, 0.0, 2, 0.34, 660.0, A6, amp_end=0.11)
    layer(m, sec, 0.0, 2, 0.34, 440.0, A6, amp_end=0.11)
    layer(m, sec, 0.0, 2, 0.03, 660.0, E6, amp_end=0.32)
    layer(m, sec, 0.0, 2, 0.03, 1320.0, E6, amp_end=0.32)
    layer(m, sec, 0.0, 2, 0.30, 330.0, A6)                   # 中频 E4 贯穿前半，填谷
    # 后半小节：A6 键 + E6 键双层柱式脉冲
    layer(m, sec, 2.0, 2, 0.36, 660.0, A6)
    layer(m, sec, 2.0, 2, 0.36, 1320.0, A6)
    layer(m, sec, 2.0, 2, 0.34, 660.0, E6)
    layer(m, sec, 2.0, 2, 0.34, 1320.0, E6)

    # ---- A/E 纯律泛音叠层 II ----
    sec = m.set(INTRO_BAR, 4, 4)
    m.note(sec, 0.0, 1, 0.36, A2)
    m.note(sec, 0.0, 1, 0.25, E3_P)
    layer(m, sec, 0.0, 2, 0.40, 660.0, A6, amp_end=0.13)
    layer(m, sec, 0.0, 2, 0.40, 1320.0, A6, amp_end=0.13)
    layer(m, sec, 0.0, 2, 0.38, 660.0, E6, amp_end=0.55)
    layer(m, sec, 0.0, 2, 0.25, 880.0, A6, amp_end=0.46)    # 替换重复层：A5 微光渐强
    layer(m, sec, 2.0, 2, 0.55, 660.0, E6, amp_end=0.17)
    layer(m, sec, 2.0, 2, 0.55, 1320.0, E6, amp_end=0.17)

    # ---- 过渡 I：A3/E4 流泪状脉冲 + 低音 ----
    sec = m.set(INTRO_BAR, 4, 4)
    m.note(sec, 0.0, 1, 0.37, A2)
    m.note(sec, 0.0, 1, 0.26, E3_P)
    layer(m, sec, 0.0, 1, 0.51, 220.0, A4, amp_end=0.33)     # A3
    layer(m, sec, 0.0, 1, 0.35, 330.0, A4, amp_end=0.31)     # E4（新增中频）
    layer(m, sec, 0.0, 1, 0.33, 660.0, E6, amp_end=0.26)
    layer(m, sec, 0.0, 1, 0.31, 1320.0, E6, amp_end=0.24)

    # ---- 过渡 II：C4/E4 渐入 → 纯律 A 小三和弦 ----
    sec = m.set(INTRO_BAR, 4, 4)
    m.note(sec, 0.0, 1, 0.43, A2)
    m.note(sec, 0.0, 1, 0.28, E3_P)
    layer(m, sec, 0.0, 1, 0.48, 220.0, A4, amp_end=0.38)
    layer(m, sec, 0.0, 1, 0.04, 264.0, A4, amp_end=0.38)     # C4 渐入
    layer(m, sec, 0.0, 1, 0.04, 330.0, A4, amp_end=0.40)     # E4 渐入
    layer(m, sec, 0.0, 1, 0.33, 660.0, E6, amp_end=0.28)
    layer(m, sec, 0.0, 1, 0.30, 1320.0, E6, amp_end=0.25)

    # ---- Ammaj7 琶音 ----
    sec = m.set(INTRO_BAR, 4, 4)
    m.note(sec, 0.0, 1, 0.35, A2)
    m.note(sec, 0.0, 1, 0.25, E3_P)
    layer(m, sec, 0.0, 1, 0.18, 220.0, A4, amp_end=0.31)     # A3 渐入托住琶音
    arp = ["A3", "C4", "E4", "G#4", "A4", "C5", "E5", "G#5"]
    for j, name in enumerate(arp):
        # 八分音符起音，但用 gate_ms 让每个音留 1.6 s 自然衰减 → 叠加成一段上升的音簇
        m.note(sec, j * 0.5, 8, 0.54 + 0.015 * j, name, gate_ms=1600)

    # ---- A 小调旋律 + 880 脉冲换键音色 ----
    sec = m.set(INTRO_BAR, 4, 4)
    bump(m, sec, 0.0, 1, 0.5, A2)
    m.note(sec, 0.0, 1, 0.32, A2)
    m.note(sec, 0.0, 1, 0.21, E3_P)
    for r in (A3, C4_P, E4_P):
        layer(m, sec, 0.0, 1, 0.38, r, A4, amp_end=0.11)
    m.note(sec, 0.0, 2, 0.65, "A5")
    m.note(sec, 2.0, 4, 0.61, G5_SHARP_P)
    m.note(sec, 3.0, 4, 0.59, "E5")
    m.note(sec, 0.0, 2, 0.59, A5, A6)
    m.note(sec, 2.0, 1, 0.59, A5, A6)
    m.note(sec, 2.0, 4, 0.59, B5_P, E6_P)
    m.note(sec, 3.0, 4, 0.59, B5_P, E6_P)

    # ---- 纯律 C 大三和弦（C4–E4–G4）+ 旋律 ----
    sec = m.set(INTRO_BAR, 4, 4)
    bump(m, sec, 0.0, 1, 0.5, C3_P)
    m.note(sec, 0.0, 1, 0.37, C3_P)
    m.note(sec, 0.0, 1, 0.24, G3_P)
    for r in (C4_P, E4_P, G4_P):
        layer(m, sec, 0.0, 1, 0.45, r, C5_P, amp_end=0.15)
    m.note(sec, 0.0, 2, 0.71, "G5")
    m.note(sec, 2.0, 4, 0.67, "E5")
    m.note(sec, 3.0, 4, 0.65, "C5")
    m.note(sec, 0.0, 2, 0.67, C6_P, G6_P)
    m.note(sec, 2.0, 4, 0.67, C6_P, E6_P)
    m.note(sec, 3.0, 4, 0.67, A5, C6_P)

    # ---- 纯律 D 小调 → E 大三和弦 + 附点旋律 ----
    sec = m.set(PROCESS_BAR, 4, 4)
    bump(m, sec, 0.0, 1, 0.5, D3_P)
    m.note(sec, 0.0, 2, 0.45, D3_P)
    m.note(sec, 0.0, 1, 0.29, A2)
    bump(m, sec, 2.0, 1, 0.5, E3_P)                          # A2 踏板贯穿全小节
    m.note(sec, 2.0, 2, 0.42, E3_P)
    # 前半：D 小三和弦 D4–F4–A4（纯律 293.3 : 352 : 440）
    for r in (D4_P, F4_P, A4):
        layer(m, sec, 0.0, 2, 0.58, r, D5_P, amp_end=0.24)
    # 后半：E 大三和弦 E4–G#4–B4（纯律 330 : 412.5 : 495）
    for r in (E4_P, G4_SHARP_P, B4_P):
        layer(m, sec, 2.0, 2, 0.58, r, E5_P, amp_end=0.24)
    # 旋律：附点四分 1.5 拍 + 八分 0.5 拍 + 两个四分
    m.note(sec, 0.0, 4 * 2 / 3, 0.76, D6_P, A6)
    m.note(sec, 1.5, 8, 0.73, E6_P, A6)
    m.note(sec, 2.0, 4, 0.76, C6_P, A6)
    m.note(sec, 3.0, 4, 0.76, B5_P, A6)

    # ---- 尾声：A 纯律大三和弦缓缓熄灭 + A 段弱起 ----
    sec = m.set(PROCESS_BAR, 4, 4)
    m.note(sec, 0.0, 1, 0.41, A2)
    m.note(sec, 0.0, 1, 0.27, E3_P)
    m.note(sec, 0.0, 1, 0.36, E4_P)                           # 长音 E4 填充中频
    m.note(sec, 0.0, 1, 0.31, A4)                             # 长音 A4
    layer(m, sec, 0.0, 1, 0.56, 880.0, A6, amp_end=0.12)     # A5 渐弱
    for r in (A4, C5_P, E5_P):                                # A4–C5–E5 纯律大三和弦
        layer(m, sec, 0.0, 1, 0.48, r, A5, amp_end=0.12)

    alternate_bass(m, sec, A2, 10, 40)

    # A1 段落的弱起
    m.note(sec, 2.5, 8, 0.47, E4_P, E5_P)
    m.note(sec, 3.0, 8, 0.50, A4, E5_P)
    m.note(sec, 3.5, 8, 0.53, B4_P, E5_P)
    m.note(sec, 2.5, 8, 0.47, E4_P, A5)
    m.note(sec, 3.0, 8, 0.50, A4, A5)
    m.note(sec, 3.5, 8, 0.53, B4_P, A5)


# ============================================================================
# A 段（A1）与 A′ 再现段（A2 = A1 × 4/3，D 小调）
# ============================================================================
def _theme_block(m: Score, fancy: bool = False, to_period="b"):
    """A 的主题 8 小节（Am–Dm–E–Am ×2）；fancy=True 时加玻璃粒子/粒子群/回声（part4 再现）。"""
    arch = [(0.0, -0.8), (2.0, 0.6), (4.0, -1.6)] if fancy else [(0.0, -0.5), (2.0, 0.5), (4.0, -0.9)]

    # ---------------- 第 1 小节：Am ----------------
    sec = m.set(A_BAR, 4, 4)
    alternate_bass(m, sec, A2, 35, 32)
    minor_chord(m, sec, A2, 0, 1, 35)
    for r in (A3, E3_P):
        layer(m, sec, 2, 2, 35, r, A4, amp_end=35)
    for b, l, a, f in [(0.0, 4, 0.47, C5_P), (1.0, 4, 0.50, B4_P), (2.0, 8, 0.53, A4),
                       (2.5, 8, 0.47, B4_P), (3.0, 8, 0.50, C5_P), (3.5, 8, 0.53, E5_P)]:
        tone(m, sec, b, l, a, f, A5)
    grace(m, sec, 3.0, 0.22, D5_P, A5)
    grace(m, sec, 3.5, 0.22, F5_P, A5)
    if fancy:
        decorate_layer(m, sec, E6_P)
        for i, r in enumerate([A3, E3_P, A4, E5_P, A5, E5_P, A4, E4_P]):
            m.note(sec, 0.5 * i, 8, 0.30, r)
        echo_note(m, sec, 3.5, 16, 0.53, E5_P, A6)
    shape_dyn(m, sec, arch)

    # ---------------- 第 2 小节：Dm ----------------
    sec = m.set(A_BAR, 4, 4)
    alternate_bass(m, sec, D2_P, 35, 32)
    minor_chord(m, sec, D4_P, 0, 1, 35)
    layer(m, sec, 0, 1, 30, B2_P, B3_P, amp_end=35)
    layer(m, sec, 2, 2, 30, F3_P / 2, F3_P, amp_end=35)
    for b, l, a, f in [(0.0, 4, 0.56, G5_P), (1.0, 4, 0.55, F5_P), (2.0, 2, 0.53, B4_P)]:
        tone(m, sec, b, l, a, f, A5)
    grace(m, sec, 1.0, 0.22, G5_P, A5)
    grace(m, sec, 2.0, 0.22, C5_P, A5)
    if fancy:
        decorate_layer(m, sec, D6_P)
        for i, r in enumerate([D4_P, A4, D5_P, A5, D6_P, A5, D5_P, A4]):
            m.note(sec, 0.5 * i, 8, 0.30, r)
        glass_sequence(m, sec, 1.5, 4.0, [D5_P, F5_P, A5, D6_P], amp=(0.12, 0.04))
        echo_note(m, sec, 2.0, 16, 0.53, B4_P, A6)
    shape_dyn(m, sec, arch)

    # ---------------- 第 3 小节：E ----------------
    sec = m.set(A_BAR, 4, 4)
    alternate_bass(m, sec, E2_P, 35, 32)
    major_chord(m, sec, E2_P, 0, 1, 50)
    layer(m, sec, 0, 2, 30, E2_P, E3_P, amp_end=40)
    layer(m, sec, 2, 2, 30, B2_P, E3_P, amp_end=40)
    for b, l, a, f, k in [(0.0, 4, 0.56, F5_P, B5_P), (1.0, 4, 0.55, E5_P, B5_P),
                          (2.0, 8 / 3, 0.54, G4_SHARP_P, B5_P), (3.5, 8, 0.53, C5_P, B5_P)]:
        tone(m, sec, b, l, a, f, k)
    grace(m, sec, 1.0, 0.22, F5_P, B5_P)
    grace(m, sec, 2.0, 0.22, A5, B5_P)
    grace(m, sec, 3.5, 0.22, B4_P, B5_P)
    if fancy:
        decorate_layer(m, sec, E6_P)
        for i, r in enumerate([E3_P, B3_P, E4_P, B5_P, G6_SHARP_P, B5_P, E4_P, B3_P]):
            m.note(sec, 0.5 * i, 8, 0.30, r)
        echo_note(m, sec, 2.0, 16, 0.54, G4_SHARP_P, A6)
    shape_dyn(m, sec, arch)

    # ---------------- 第 4 小节：Am（收束 + 弱起） ----------------
    sec = m.set(A_BAR, 4, 4)
    alternate_bass(m, sec, A2, 35, 32)
    minor_chord(m, sec, A2, 0, 1, 50)
    layer(m, sec, 0, 2, 30, A2, A4, amp_end=40)
    layer(m, sec, 2, 2, 30, E3_P, A4, amp_end=40)
    tone(m, sec, 0.0, 4, 0.56, B4_P, B5_P)
    tone(m, sec, 1.0, 2.7, 0.55, A4, A5)
    grace(m, sec, 1.0, 0.22, B4_P, B5_P)
    grace(m, sec, 3.5, 0.22, C5_P, A5)
    for idx, (b, f) in enumerate([(2.5, E4_P), (3.0, A4), (3.5, B4_P)]):
        a = 0.47 + 0.03 * idx
        tone(m, sec, b, 8, a, f, E5_P)
        tone(m, sec, b, 8, a, f, A5)
    if fancy:
        decorate_layer(m, sec, E6_P)
        for i, r in enumerate([A3, E3_P, A4, E5_P, C6_P, E5_P, A4, E4_P]):
            m.note(sec, 0.5 * i, 8, 0.30, r)
        m.note(sec, 2, 8, 0.30, E6_P)
        echo_note(m, sec, 3.5, 16, 0.53, B4_P, E6_P)
    shape_dyn(m, sec, arch)

    # ---------------- 第 5 小节：Am（主题第二句） ----------------
    sec = m.set(A_BAR, 4, 4)
    alternate_bass(m, sec, A2, 35, 32)
    minor_chord(m, sec, A2, 0, 1, 35)
    for r in (A3, E3_P):
        layer(m, sec, 2, 2, 35, r, A4, amp_end=35)
    for b, l, a, f in [(0.0, 4, 0.47, C5_P), (1.0, 4, 0.50, B4_P), (2.0, 8, 0.53, A4),
                       (2.5, 8, 0.47, B4_P), (3.0, 8, 0.50, C5_P), (3.5, 8, 0.53, E5_P)]:
        tone(m, sec, b, l, a, f, A5)
    grace(m, sec, 3.0, 0.22, D5_P, A5)
    grace(m, sec, 3.5, 0.22, F5_P, A5)
    if fancy:
        decorate_layer(m, sec, A6)
        for i, r in enumerate([E3_P, A3, E4_P, C5_P, A5, E5_P, A4, C4_P]):
            m.note(sec, 0.5 * i, 8, 0.30, r)
        m.note(sec, 2, 8, 0.30, E6_P)
        echo_note(m, sec, 3.5, 16, 0.53, E5_P, A6)
        glass_sequence(m, sec, 1.0, 4.0, [A5, C6_P, E6_P, A6], amp=(0.11, 0.04))
    shape_dyn(m, sec, arch)

    # ---------------- 第 6 小节：Dm ----------------
    sec = m.set(A_BAR, 4, 4)
    alternate_bass(m, sec, D2_P, 35, 32)
    minor_chord(m, sec, D4_P, 0, 1, 35)
    layer(m, sec, 0, 1, 30, B2_P, B3_P, amp_end=35)
    layer(m, sec, 2, 2, 30, F3_P / 2, F3_P, amp_end=35)
    for b, l, a, f in [(0.0, 4, 0.56, G5_P), (1.0, 4, 0.55, F5_P), (2.0, 2, 0.53, B4_P)]:
        tone(m, sec, b, l, a, f, A5)
    grace(m, sec, 1.0, 0.22, G5_P, A5)
    grace(m, sec, 2.0, 0.22, C5_P, A5)
    if fancy:
        decorate_layer(m, sec, A6)
        for i, r in enumerate([D3_P, A3, F4_P, D5_P, A5, D5_P, F4_P, D4_P]):
            m.note(sec, 0.5 * i, 8, 0.30, r)
        echo_note(m, sec, 2.0, 16, 0.53, B4_P, A6)
        glass_sequence(m, sec, 1.5, 4.0, [D5_P, F5_P, A5, D6_P], amp=(0.11, 0.04))
    shape_dyn(m, sec, arch)

    # ---------------- 第 7 小节：E ----------------
    sec = m.set(A_BAR, 4, 4)
    alternate_bass(m, sec, E2_P, 35, 32)
    major_chord(m, sec, E2_P, 0, 1, 50)
    layer(m, sec, 0, 2, 30, E2_P, E3_P, amp_end=40)
    layer(m, sec, 2, 2, 30, B2_P, E3_P, amp_end=40)
    for b, l, a, f, k in [(0.0, 4, 0.56, F5_P, B5_P), (1.0, 4, 0.55, E5_P, B5_P),
                          (2.0, 8 / 3, 0.53, C5_P, A5), (3.5, 8, 0.53, B4_P, B5_P)]:
        tone(m, sec, b, l, a, f, k)
        tone(m, sec, b, l, a, f, B5_P)
    grace(m, sec, 1.0, 0.22, F5_P, B5_P)
    grace(m, sec, 2.0, 0.22, E5_P, B5_P)
    grace(m, sec, 3.5, 0.22, C5_P, A5)
    if fancy:
        decorate_layer(m, sec, B6_P)
        for i, r in enumerate([E4_P, B4_P, G5_SHARP_P, E6_P, B6_P, E6_P, G5_SHARP_P, E4_P]):
            m.note(sec, 0.5 * i, 8, 0.30, r)
        echo_note(m, sec, 2.0, 16, 0.54, C5_P, A6)
        glass_sequence(m, sec, 1.5, 4.0, [E5_P, G5_SHARP_P, B5_P, E6_P], amp=(0.11, 0.04))
    shape_dyn(m, sec, arch)

    # ---------------- 第 8 小节：Am（收束 + 弱起进 part2 / B） ----------------
    sec = m.set(A_BAR, 4, 4)
    alternate_bass(m, sec, A2, 35, 32)
    minor_chord(m, sec, A2, 0, 1, 50)
    layer(m, sec, 0, 2, 40, A2, A4, amp_end=40)
    layer(m, sec, 2, 2, 40, E3_P, A4, amp_end=40)
    tone(m, sec, 0.0, 2, 0.55, A4, A5)
    grace(m, sec, 1.0, 0.22, B4_P, A5)
    if not fancy:
        for idx, (b, f) in enumerate([(3.0, A4), (3.5, B4_P)]):
            a = 0.47 + 0.03 * idx
            tone(m, sec, b, 8, a, f, A5)
    else:
        for i, r in enumerate([A4, E5_P, A5, E6_P, A6]):
            m.note(sec, 0.5 * i, 8, 0.30, r)
        particle_cluster(m, sec, 2.0, A6, amp=0.12)
        echo_note(m, sec, 3.5, 16, 0.53, B4_P, E6_P)

        # 进 B 段的弱起（E 踏板 + D/C#/B 三连音铺垫）
        if to_period == "b":
            tone(m, sec, 2.5, 8.89, 0.2, D4_P, D5_P)
            tone(m, sec, 3.0, 8.89, 0.2, A4 * 5 / 4, A4 * 5 / 4)     # C#4 by A4
            tone(m, sec, 3.0, 8.89, 0.2, B4_P, E5_P)
            m.note(sec, 2.5, 17, (50, 40), E4_P, A5)
            m.note(sec, 3.0, 17, (40, 60), E4_P, A5)
            m.note(sec, 3.5, 17, 50, E4_P, A5)
            m.note(sec, 3.0, 17, (60, 75), E4_P, E5_P)
            m.note(sec, 3.5, 17, 50, E4_P, E5_P)
            m.note(sec, 3.5, 17, 50, E4_P, E6_P)
            bump(m, sec, 2.5, 17, 0.30, E2_P)
            bump(m, sec, 3.0, 17, 0.30, E2_P)
            bump(m, sec, 3.5, 17, 0.30, E2_P)
            bump(m, sec, 2.5, 17, 0.30, B2_P)
            bump(m, sec, 3.0, 17, 0.30, A2)
            bump(m, sec, 3.5, 17, 0.30, B2_P)
            bump(m, sec, 2.5, 17, 0.30, D3_P)
            bump(m, sec, 3.0, 17, 0.30, A2 * 5 / 4)                 # C#2 by A
            bump(m, sec, 3.5, 17, 0.30, B2_P)
    shape_dyn(m, sec, arch)


def build_A1_part1(m: Score):
    """A1 Part 1（第 1–8 小节）：主题 Am–Dm–E–Am ×2，轻倚音装饰。"""
    _theme_block(m, fancy=False)


def build_A1_part2(m: Score):
    """A1 Part 2（第 9–16 小节）：Am–F–Bmaj7–E–C–F–Bmaj7–E，和声全铺 + ramp 粒子。"""
    def decorate_arp(freq, interval="P5", direction="up"):
        """三拍的同键琶音（第 1/2/3 拍），第 2 拍换成纯五度 / 纯四度的移位音。"""
        ratio_map = {
            ("P5", "up"): 3 / 2,
            ("P5", "down"): 2 / 3,
            ("P4", "up"): 4 / 3,
            ("P4", "down"): 3 / 4,
        }
        freq2 = freq * ratio_map[(interval, direction)]
        m.note(sec, 1.0, 4, 0.20, freq, freq * 2)
        m.note(sec, 2.0, 4, 0.20, freq2, freq * 2)
        m.note(sec, 3.0, 4, 0.20, freq, freq * 2)

    # ---------------- 第 9 小节：Am ----------------
    sec = m.set(A_BAR, 4, 4)
    minor_chord(m, sec, A2, 0, 1, 35)
    minor_chord(m, sec, A5, 0, 1, 35, A4)
    minor_chord(m, sec, A4, 0, 1, 35, A5)
    decorate_layer(m, sec, A6)
    for i, r in enumerate([A3, C3_P, E3_P, G4_SHARP_P / 2, A4, C4_P, E4_P]):
        m.note(sec, 0.5 * i, 8, 0.30, r)
    m.note(sec, 0.0, 8 / 3, 0.47, C5_P)
    m.note(sec, 1.5, 4, 0.50, B4_P)
    m.note(sec, 2.0, 8, 0.53, D5_P)
    m.note(sec, 3.5, 8, 0.47, C5_P)
    shape_dyn(m, sec, [(0.0, -1.0), (1.5, 0.2), (2.5, 1.0), (4.0, -1.8)])

    # ---------------- 第 10 小节：F ----------------
    sec = m.set(A_BAR, 4, 4)
    major_chord(m, sec, F3_P, 0, 1, 35)
    major_chord(m, sec, F5_P, 0, 1, 25, F6_P)
    major_chord(m, sec, F6_P, 0, 1, 25, F5_P)
    decorate_layer(m, sec, E6_P)
    for i, r in enumerate([F3_P, A3, C4_P, E4_P, F4_P, A4, C5_P]):
        m.note(sec, 0.5 * i, 8, 0.30, r)
    m.note(sec, 0.0, 4, 0.50, C5_P)
    m.note(sec, 1.0, 4, 0.53, A4)
    m.note(sec, 2.0, 8 / 3, 0.53, F4_P)
    m.note(sec, 3.5, 8, 0.53, E4_P)
    shape_dyn(m, sec, [(0.0, -1.0), (1.5, 0.2), (2.5, 1.0), (4.0, -1.8)])

    # ---------------- 第 11 小节：Bmaj7 ----------------
    sec = m.set(A_BAR, 4, 4)
    major_chord(m, sec, B3_P, 0, 1, 35)
    major_chord(m, sec, B5_P, 0, 1, 25, B6_P)
    major_chord(m, sec, B6_P, 0, 1, 25, B5_P)
    decorate_layer(m, sec, B4_P * 5 / 4)          # D#5
    for i, r in enumerate([B3_P, B3_P * 5 / 4, B3_P * 3 / 2, B3_P * 15 / 8, B4_P, B4_P * 5 / 4, B4_P * 3 / 2]):
        m.note(sec, 0.5 * i, 8, 0.30, r)          # Bmaj7
    m.note(sec, 0.0, 8 / 3, 0.47, B3_P * 5 / 4)
    m.note(sec, 1.5, 8, 0.50, E4_P)
    m.note(sec, 2.0, 4, 0.53, B3_P * 3 / 2)
    m.note(sec, 2.5, 8, 0.47, B3_P * 5 / 4)
    m.note(sec, 3.0, 8, 0.47, B3_P)
    shape_dyn(m, sec, [(0.0, -1.0), (1.5, 0.2), (2.5, 1.0), (4.0, -1.8)])

    # ---------------- 第 12 小节：E ----------------
    sec = m.set(A_BAR, 4, 4)
    major_chord(m, sec, E3_P, 0, 1, 35)
    major_chord(m, sec, E5_P, 0, 1, 30, E6_P)
    major_chord(m, sec, E6_P, 0, 1, 30, E5_P)
    decorate_layer(m, sec, E5_P * 5 / 4)          # G#5
    decorate_arp(E5_P, "P5", "up")
    for i, r in enumerate([E3_P, E3_P * 5 / 4, B3_P, E3_P * 15 / 8, E4_P]):
        m.note(sec, 0.5 * i, 8, 0.30, r)
    m.note(sec, 0.0, 2, 0.47, E4_P * 5 / 4)       # G#4
    m.note(sec, 2.0, 4, 0.47, E4_P)
    m.note(sec, 3.0, 8, 0.47, E4_P)
    m.note(sec, 3.5, 8, 0.47, B3_P * 3 / 2)       # F#4（纯律 371.25）
    shape_dyn(m, sec, [(0.0, -1.0), (1.5, 0.2), (2.5, 1.0), (4.0, -1.8)])

    # ---------------- 第 13 小节：C ----------------
    sec = m.set(A_BAR, 4, 4)
    major_chord(m, sec, C3_P, 0, 1, 35)
    major_chord(m, sec, C5_P, 0, 1, 30, C6_P)
    major_chord(m, sec, C6_P, 0, 1, 30, C5_P)
    decorate_layer(m, sec, E6_P)
    decorate_arp(G5_P, "P4", "up")
    for i, r in enumerate([C3_P, E3_P, G3_P, B3_P, C4_P, E4_P, G4_P]):
        m.note(sec, 0.5 * i, 8, 0.30, r)
    m.note(sec, 0.0, 2, 0.47, G4_P)
    m.note(sec, 2.0, 4, 0.47, E4_P)
    m.note(sec, 3.0, 4, 0.47, C4_P)
    shape_dyn(m, sec, [(0.0, -1.0), (1.5, 0.2), (2.5, 1.0), (4.0, -1.8)])

    # ---------------- 第 14 小节：F ----------------
    sec = m.set(A_BAR, 4, 4)
    major_chord(m, sec, F3_P, 0, 1, 35)
    major_chord(m, sec, F5_P, 0, 1, 25, F6_P)
    major_chord(m, sec, F6_P, 0, 1, 25, F5_P)
    decorate_layer(m, sec, A6)
    decorate_arp(F5_P, "P4", "down")
    for i, r in enumerate([F3_P, A3, C3_P, E3_P, F4_P, A4, C4_P, E4_P]):
        m.note(sec, 0.5 * i, 8, 0.30, r)
    m.note(sec, 0.0, 8 / 3, 0.47, A4)
    m.note(sec, 1.5, 8, 0.47, G4_P)
    m.note(sec, 2.0, 4, 0.47, F4_P)
    m.note(sec, 3.0, 4, 0.47, E4_P)
    shape_dyn(m, sec, [(0.0, -1.0), (1.5, 0.2), (2.5, 1.0), (4.0, -1.8)])

    # ---------------- 第 15 小节：Bmaj7 ----------------
    sec = m.set(A_BAR, 4, 4)
    major_chord(m, sec, B3_P, 0, 1, 35)
    major_chord(m, sec, B5_P, 0, 1, 35, B6_P)
    major_chord(m, sec, B6_P, 0, 1, 35, B5_P)
    decorate_layer(m, sec, B4_P * 5 / 4)          # D#5
    decorate_arp(B4_P * 3 / 2, "P4", "down")
    for i, r in enumerate([B3_P * 5 / 4, B3_P, B2_P * 3 / 2, B2_P * 5 / 4, B2_P, B2_P * 5 / 4, B2_P * 3 / 2, B3_P]):
        m.note(sec, 0.5 * i, 8, 0.30, r)
    m.note(sec, 0.0, 8 / 3, 0.47, B3_P * 5 / 4)
    m.note(sec, 1.5, 8, 0.50, E3_P)
    m.note(sec, 2.0, 4, 0.53, B3_P * 3 / 2)
    m.note(sec, 3.0, 4, 0.56, B4_P)
    shape_dyn(m, sec, [(0.0, -1.0), (1.5, 0.2), (2.5, 1.0), (4.0, -1.8)])

    # ---------------- 第 16 小节：E ----------------
    sec = m.set(A_BAR, 4, 4)
    major_chord(m, sec, E3_P, 0, 1, 35)
    major_chord(m, sec, E5_P, 0, 1, 35, E6_P)
    major_chord(m, sec, E6_P, 0, 1, 35, E5_P)
    decorate_layer(m, sec, E5_P * 5 / 4)          # G#5
    decorate_arp(E5_P, "P4", "down")
    for i, r in enumerate([E3_P, E3_P * 5 / 4, B3_P, E3_P * 15 / 8, E4_P, E4_P * 5 / 4, B4_P]):
        m.note(sec, 0.5 * i, 8, 0.30, r)
    m.note(sec, 0.0, 2, 0.60, B4_P)
    m.note(sec, 2.0, 4, 0.60, G4_SHARP_P)
    m.note(sec, 3.0, 8, 0.60, A4)
    m.note(sec, 3.5, 8, 0.60, B4_P)
    shape_dyn(m, sec, [(0.0, -1.0), (1.5, 0.2), (2.5, 1.0), (4.0, -1.8)])


def build_A1_part3(m: Score):
    """A1 Part 3（第 17–24 小节）：part2 和声走向的变奏。

    主旋律换更亮的击键音色（rate = r, key = 2r），pad 改为纯律三和弦重复层
    （rate 为和弦音、key = 2r）+ 低音长音；每小节加倚音、延迟回声与玻璃粒子。
    """
    DSH5 = B4_P * 5 / 4
    DSH4 = B3_P * 5 / 4       # 309.375  D#4（B 大三度）
    FSH4 = B3_P * 3 / 2       # 371.25   F#4（B 纯五度）
    GSH4 = E4_P * 5 / 4       # 412.5    G#4
    DSH6 = B5_P * 5 / 4       # 1237.5   D#6
    FSH6 = B5_P * 3 / 2       # 1485.0   F#6
    GSH5 = E4_P * 5 / 4       # 825.0    G#5

    bars = [
        # (bass, pad_root, quality, melody[(beat,len,amp,freq)], graces[(beat,amp,neighbor)], sparkle_pitches)
        # 注意 pad_root 用低八度（如 B 小节写 B3_P 而不是 B4_P）：pad 的 rate 本身要和旋律低音
        # 在同一八度凑齐谐波，否则缺一层低谐波发空，且 key=2*rate 会顶到 990 Hz 抢覆盖旋律。
        (A2, A3, "m",
         [(0.0, 8 / 3, 0.46, C5_P), (1.5, 4, 0.44, B4_P), (2.0, 8, 0.47, D5_P), (3.5, 8, 0.45, C5_P)],
         [(1.5, 0.20, C5_P), (2.0, 0.20, E5_P), (3.5, 0.20, D5_P)],
         [A5, C6_P, E6_P, A6]),
        (F3_P, F3_P, "M",
         [(0.0, 4, 0.46, C5_P), (1.0, 4, 0.44, A4), (2.0, 8 / 3, 0.47, F4_P), (3.5, 8, 0.45, E4_P)],
         [(1.0, 0.20, B4_P), (2.0, 0.20, G4_P), (3.5, 0.20, F4_P)],
         [F5_P, A5, C6_P, F6_P]),
        (B2_P, B3_P, "M",
         [(0.0, 8 / 3, 0.46, DSH4), (1.5, 8, 0.44, E4_P), (2.0, 4, 0.47, FSH4),
          (2.5, 8, 0.44, DSH4), (3.0, 8, 0.46, B3_P)],
         [(1.5, 0.20, FSH4), (2.0, 0.20, GSH4), (2.5, 0.20, E4_P), (3.0, 0.20, DSH4)],
         [B5_P, DSH6, FSH6, B6_P]),
        (E3_P, E4_P, "M",
         [(0.0, 4, 0.50, B4_P), (1.0, 4, 0.48, GSH4), (2.0, 4, 0.46, E4_P), (3.0, 8, 0.45, E4_P), (3.5, 8, 0.47, FSH4)],
         [(2.0, 0.20, FSH4), (3.0, 0.20, FSH4), (3.5, 0.20, GSH4)],
         [E5_P, GSH5, B5_P, E6_P]),
        (C3_P, C4_P, "M",
         [(0.0, 2, 0.48, G4_P), (2.0, 4, 0.46, E4_P), (3.0, 4, 0.45, C4_P)],
         [(2.0, 0.20, D4_P), (3.0, 0.20, D4_P)],
         [C6_P, E6_P, G6_P, C6_P * 2]),
        (F3_P, F4_P, "M",
         [(0.0, 8 / 3, 0.46, A4), (1.5, 8, 0.44, G4_P), (2.0, 4, 0.47, F4_P), (3.0, 4, 0.45, E4_P)],
         [(1.5, 0.20, A4), (2.0, 0.20, G4_P), (3.0, 0.20, F4_P)],
         [F5_P, A5, C6_P, F6_P]),
        (B2_P, B3_P, "M",
         [(0.0, 8 / 3, 0.47, DSH4), (1.5, 8, 0.44, E4_P), (2.0, 4, 0.47, FSH4), (3.0, 8, 0.43, DSH4), (3.5, 8, 0.41, B3_P)],
         [(1.5, 0.21, FSH4), (2.0, 0.21, GSH4), (3.0, 0.21, E4_P)],
         [B5_P, DSH6, FSH6, B6_P]),
        (E3_P, E4_P, "M",
         [(0.0, 2, 0.47, E4_P), (2.5, 4, 0.46, E4_P), (3.0, 8, 0.45, A4), (3.5, 8, 0.47, B4_P)],
         [(2.5, 0.20, FSH4), (3.0, 0.20, B4_P), (3.5, 0.20, A4)],
         [E5_P, GSH5, B5_P, E6_P]),
    ]

    # 每小节末尾的金色彩虹式琶音（C 大调 / Fmaj7 / B 大三 / E 大调）
    TAIL_ARPEGGIOS = {
        4: [(0.30, [C3_P, G3_P, C4_P, D4_P, E4_P, G4_P, C5_P])],                 # C：C 大调琶音
        5: [(0.30, [F3_P, A3, C4_P, E4_P, F4_P, A4, C5_P, E5_P])],               # F：Fmaj7 琶音
        6: [(0.10, [DSH5, B4_P, FSH4, DSH4, B4_P, FSH4, DSH4, B3_P])],           # B：下行琶音（较轻）
        7: [(0.30, [DSH4, E4_P, GSH4, A4, B4_P])],                               # E：上行音阶
    }

    for i, (bass, pad_root, quality, melody, graces, sparks) in enumerate(bars):
        sec = m.set(A_BAR, 4, 4)
        alternate_bass(m, sec, bass, 38, 32)
        m.note(sec, 0.0, 1, 0.32, float(bass))              # 低音长音托底（普通单音）
        triad_layers(m, sec, pad_root, quality, 0.0, 1, amp=28, amp_end=17, key_mult=2.0)
        for beat, length, amp, freq in melody:
            tone(m, sec, beat, length, amp, freq, 2.0 * freq)   # 亮音色：key = 2·rate
        for beat, amp, neighbor in graces:
            grace(m, sec, beat, amp, neighbor, 2.0 * neighbor)
        # 乐句尾部加一层轻回声（更亮的键位 4·rate）
        b, l, a, f = melody[-1]
        echo_note(m, sec, b, 16, a, f, 4.0 * f, delay=0.25, decay=0.28)
        shape_dyn(m, sec, [(0.0, -0.3), (1.0, 0.7), (3.0, 0.4), (4.0, -0.9)])
        for amp, pitches in TAIL_ARPEGGIOS.get(i, []):
            for j, r in enumerate(pitches):
                m.note(sec, 0.5 * j, 8, amp, r)


def build_A1_part4(m: Score, to_period="b"):
    """A1 Part 4（第 25–32 小节）：主题再现，加玻璃粒子、粒子群与回声。

    to_period="b" 时第 8 小节末尾带进 B 段的弱起；结尾直接接小收尾时传 None。
    """
    _theme_block(m, fancy=True, to_period=to_period)


# ---- A′ 再现段：整块移调到 D 小调（A 小 ×4/3 = 上行纯四度） -------------------
# 用 repiano.transposed 装饰器包一层，build_A1_part* 本体一行不改：
#   和声 Am–Dm–E–Am → Dm–Gm–A–Dm；主题旋律 C–B–A–B–C–E → F–E–D–E–F–A。
# A′ 紧接在 B 段之后：B 末尾过渡是 A 踏板（A2/E3/A3 + D、E 弱起），
# 在 D 小调里正好是属持续音，落进 D 小调主题毫无缝隙。
A_TO_DM = 4 / 3


@transposed(A_TO_DM)
def build_A2_part1(m: Score):
    build_A1_part1(m)


@transposed(A_TO_DM)
def build_A2_part2(m: Score):
    build_A1_part2(m)


@transposed(A_TO_DM)
def build_A2_part3(m: Score):
    build_A1_part3(m)


@transposed(A_TO_DM)
def build_A2_part4(m: Score):
    build_A1_part4(m, to_period=None)


# ============================================================================
# B 段（同名大调：A/E → F#m–C#–D–C# → F# 大调变奏 → D#m–A#m–B–E → 过渡）
# 各小节里的 *_TMP 是该处纯律语境下的临时音高（如 F# 大调不用十二平均律的 F#=370）
# ============================================================================
def build_B_part1(m: Score):
    """B Part 1：A/E → E → A → E（B 段入口）。"""
    # ---------------- 第 1 小节：A/E ----------------
    sec = m.set(B_BAR, 4, 4)
    bump_major(m, sec, A2)
    # 声部 1
    m.note(sec, 0, 2, 30, A2)
    m.note(sec, 2, 2, 30, E3_P)
    # 声部 2（主）
    major_chord(m, sec, A3, 0, 2, 45, key_hz=A4)
    m.note(sec, 0, 2.11, (60, 55), A4, A5)
    m.note(sec, 2, 4.44, (55, 60), E4_P, A5)
    m.note(sec, 3, 4.44, (60, 65), A4, A5)

    # ---------------- 第 2 小节：E ----------------
    sec = m.set(B_BAR, 4, 4)
    C7_SHARP_TMP = A6 * 5 / 4
    C6_SHARP_TMP = A5 * 5 / 4
    bump_major(m, sec, E3_P)
    bump_major(m, sec, E2_P)
    # 声部 1
    m.note(sec, 0, 2, 30, B2_P)
    m.note(sec, 2, 4, 40, E3_P)
    m.note(sec, 3, 8, 50, E4_P)
    # 声部 2（主）
    major_chord(m, sec, E3_P, 0, 2, 30, key_hz=E5_P, inversion=2)
    m.note(sec, 0, 2.11, (65, 73), B4_P, B5_P)
    m.note(sec, 2, 4.44, (73, 67), E4_P, B5_P)
    m.note(sec, 3, 4.44, (67, 75), B4_P, B5_P)
    # 声部 3
    m.note(sec, 0, 4, (12, 14), E6_P, E7_P)
    m.note(sec, 1, 4, (14, 16), D6_P, D7_P)
    m.note(sec, 2, 4, (16, 20), C6_SHARP_TMP, C7_SHARP_TMP)
    m.note(sec, 0, 4, (20, 18), B5_P, B6_P)

    # ---------------- 第 3 小节：A ----------------
    sec = m.set(B_BAR, 4, 4)
    C5_SHARP_TMP = A4 * 5 / 4
    bump_major(m, sec, A3)
    # 声部 1
    m.note(sec, 0, 2, 50, A2)
    m.note(sec, 2, 2, 50, E2_P)
    # 声部 2（主）
    major_chord(m, sec, E3_P, 0, 2, 30, key_hz=E5_P, inversion=2)
    m.note(sec, 0, 8 / 3, (75, 80), C5_SHARP_TMP, A5)
    m.note(sec, 1.5, 8.89, (80, 90), E5_P, A5)
    m.note(sec, 2, 4.44, (90, 80), D5_P, A5)
    m.note(sec, 3, 4.44, 80, C5_SHARP_TMP, A5)
    # 声部 3
    for i, freq in enumerate([A5, E5_P] * 4):
        m.note(sec, 0.5 * i, 16, 25, freq, 2 * freq)
    m.note(sec, 0, 16, 30, C6_SHARP_TMP, C7_SHARP_TMP)
    m.note(sec, 2, 16, 30, C6_SHARP_TMP, C7_SHARP_TMP)
    # 声部 4
    C4_SHARP_TMP = C5_SHARP_TMP / 2
    for i, freq in enumerate([A4, E4_P] * 4):
        if i == 4:
            freq = C4_SHARP_TMP
        m.note(sec, 0.5 * i, 8.89, 40, freq)

    # ---------------- 第 4 小节：E ----------------
    sec = m.set(B_BAR, 4, 4)
    bump_major(m, sec, E3_P)
    bump_major(m, sec, E2_P)
    # 声部 1
    m.note(sec, 0, 2, 50, B2_P)
    m.note(sec, 2, 2, 50, E2_P)
    # 声部 2（主）
    major_chord(m, sec, E3_P, 0, 2, 30, key_hz=E5_P, inversion=2)
    m.note(sec, -0.25, 16, (70, 75), B4_P, B5_P)
    m.note(sec, -0.125, 16, (75, 80), C5_SHARP_TMP, A5)
    m.note(sec, 0, 8.89, (80, 75), B4_P, B5_P)
    m.note(sec, 0.5, 8.89, (75, 70), A4, A5)
    m.note(sec, 1.0, 8.89, (70, 75), G4_SHARP_P, B5_P)
    m.note(sec, 1.5, 8.89, (75, 80), A4, A5)
    m.note(sec, 2, 4.44, (80, 70), B4_P, B5_P)
    m.note(sec, 3, 4.44, (70, 60), G4_SHARP_P, B5_P)
    # 声部 3
    for i, freq in enumerate([E5_P * 5 / 4, E5_P] * 4):
        if i == 6:
            freq = B4_P
        m.note(sec, 0.5 * i, 16, 25, freq, 2 * freq)

    decorate_layer(m, sec, E7_P)
    glass_sequence(m, sec, 2.0, 4.0, [E5_P, G5_SHARP_P, B5_P, E6_P], amp=(0.10, 0.03))


def build_B_part2(m: Score):
    """B Part 2：F#m → C# → D → C#（流动段）。"""
    F4_SHARP_TMP = A4 * 5 / 6
    F3_SHARP_TMP = F4_SHARP_TMP / 2
    F2_SHARP_TMP = F3_SHARP_TMP / 2
    F5_SHARP_TMP = F4_SHARP_TMP * 2
    C3_SHARP_TMP = F2_SHARP_TMP * 3 / 2
    C4_SHARP_TMP = C3_SHARP_TMP * 2
    C5_SHARP_TMP = C4_SHARP_TMP * 2
    C6_SHARP_TMP = C5_SHARP_TMP * 2
    C7_SHARP_TMP = C6_SHARP_TMP * 2

    # ---------------- 第 1 小节：F#m ----------------
    sec = m.set(B_BAR, 4, 4)
    bump_minor(m, sec, F2_SHARP_TMP)
    bump_minor(m, sec, F3_SHARP_TMP)
    # 声部 1
    m.note(sec, 0, 2, 30, C3_SHARP_TMP)
    m.note(sec, 2, 2, 30, F3_SHARP_TMP)
    # 声部 2（主）
    m.note(sec, 0, 2.11, (60, 55), A4, A5)
    m.note(sec, 2, 4.44, 55, C5_SHARP_TMP, C5_SHARP_TMP)
    m.note(sec, 2, 4.44, 55, F4_SHARP_TMP, C5_SHARP_TMP)
    m.note(sec, 3, 4.44, (55, 50), A4, A5)
    # 声部 3
    m.note(sec, 2, 4, (15, 18), C6_SHARP_TMP, C7_SHARP_TMP)
    m.note(sec, 3, 4, (18, 17), B5_P, B6_P)

    # ---------------- 第 2 小节：C# ----------------
    sec = m.set(B_BAR, 4, 4)
    C2_SHARP_TMP = C3_SHARP_TMP / 2
    bump_minor(m, sec, C3_SHARP_TMP)
    bump(m, sec, 0.0, 8, 12, C2_SHARP_TMP)
    # 声部 1
    m.note(sec, 0, 2, 20, C2_SHARP_TMP)
    m.note(sec, 0, 2, 30, C3_SHARP_TMP)
    m.note(sec, 2, 4, 30, E3_P)
    # 声部 2（主）
    major_chord(m, sec, E3_P, 0, 2, 30, key_hz=E5_P, inversion=2)
    m.note(sec, 0, 2.11, (50, 55), G4_SHARP_P, G5_SHARP_P)
    m.note(sec, 2, 4.44, (55, 50), E4_P, C5_SHARP_TMP)
    m.note(sec, 2, 4.44, (55, 50), C5_SHARP_TMP, G5_SHARP_P)
    m.note(sec, 3, 4.44, (55, 50), G4_SHARP_P, G5_SHARP_P)
    # 声部 3
    m.note(sec, 0, 4, (19, 17), C6_SHARP_TMP, C7_SHARP_TMP)
    m.note(sec, 1, 4, (17, 16), B5_P, B6_P)
    m.note(sec, 2, 4, (16, 15), A5, A6)
    m.note(sec, 3, 4, 15, G5_SHARP_P, G6_SHARP_P)

    # ---------------- 第 3 小节：D ----------------
    sec = m.set(B_BAR, 4, 4)
    C5_SHARP_TMP = A4 * 5 / 4
    bump_major(m, sec, D2_P)
    bump_major(m, sec, D3_P)
    # 声部 1
    m.note(sec, 0, 2, 30, D3_P)
    m.note(sec, 2, 2, 30, F3_SHARP_TMP)
    # 声部 2（主）
    major_chord(m, sec, D3_P, 0, 2, 30, key_hz=E5_P, inversion=2)
    m.note(sec, 0, 2.11, (50, 45), F4_SHARP_TMP, D5_P)
    m.note(sec, 2, 4.44, (45, 50), D4_P, D5_P)
    m.note(sec, 3, 4.44, 50, F4_SHARP_TMP, D5_P)
    # 声部 3
    F6_SHARP_TMP = F5_SHARP_TMP * 2
    m.note(sec, 0, 4, 15, F5_SHARP_TMP, F6_SHARP_TMP)
    m.note(sec, 1, 4, (15, 14), D5_P, D6_P)
    m.note(sec, 2, 4, (14, 12), A5, A6)
    m.note(sec, 0, 4, (12, 15), F5_SHARP_TMP, F6_SHARP_TMP)

    # ---------------- 第 4 小节：C#（E# = 343.75，不是 F 的等音） ----------------
    E4_SHARP_TMP = 343.75
    E3_SHARP_TMP = E4_SHARP_TMP / 2
    E6_SHARP_TMP = E4_SHARP_TMP * 4
    E5_SHARP_TMP = E4_SHARP_TMP * 2
    sec = m.set(B_BAR, 4, 4)
    bump_major(m, sec, C2_SHARP_TMP)
    bump_major(m, sec, C3_SHARP_TMP)
    # 声部 1
    m.note(sec, 0, 2, 50, C3_SHARP_TMP)
    m.note(sec, 2, 2, 50, E3_SHARP_TMP)
    # 声部 2（主）
    major_chord(m, sec, E3_SHARP_TMP, 0, 2, 30, key_hz=F5_SHARP_TMP, inversion=2)
    m.note(sec, 0, 8.89, (45, 50), E4_SHARP_TMP, E5_SHARP_TMP)
    m.note(sec, 0.5, 8.89, (50, 46), F4_SHARP_TMP, F5_SHARP_TMP)
    m.note(sec, 1.0, 8.89, (46, 50), E4_SHARP_TMP, E5_SHARP_TMP)
    m.note(sec, 1.5, 8.89, (50, 52), F4_SHARP_TMP, F5_SHARP_TMP)
    m.note(sec, 2, 4.44, (52, 50), G4_SHARP_P, E5_SHARP_TMP)
    m.note(sec, 3, 4.44, (50, 55), E4_SHARP_TMP, C5_SHARP_TMP)
    m.note(sec, 0, 8.89, 20, C4_SHARP_TMP, C5_SHARP_TMP)
    m.note(sec, 0.5, 8.89, 20, D4_P, F5_SHARP_TMP)
    m.note(sec, 1.0, 8.89, 20, C4_SHARP_TMP, E5_SHARP_TMP)
    m.note(sec, 1.5, 8.89, 20, D4_P, F5_SHARP_TMP)
    m.note(sec, 2, 4.44, (20, 21), E4_SHARP_TMP, E5_SHARP_TMP)
    m.note(sec, 3, 4.44, 22, C4_SHARP_TMP, E5_SHARP_TMP)
    # 声部 3
    m.note(sec, 0, 4, (17, 15), E5_SHARP_TMP, E6_SHARP_TMP)
    m.note(sec, 1, 4, (15, 13), C5_P, C6_P)
    m.note(sec, 2, 4, 13, G4_SHARP_P, G4_SHARP_P)
    m.note(sec, 0, 4, (13, 15), E5_SHARP_TMP, E6_SHARP_TMP)
    # 句尾确定性玻璃珠（C# 大三：C#–E#–G#）
    glass_sequence(m, sec, 2.0, 4.0, [C6_SHARP_TMP, E6_SHARP_TMP, G6_SHARP_P, C7_SHARP_TMP],
                   amp=(0.09, 0.03))


def build_B_part3(m: Score):
    """B Part 3：F# 大调变奏（B 段顶点）。"""
    F4_SHARP_TMP = A4 * 5 / 6
    F3_SHARP_TMP = F4_SHARP_TMP / 2
    F2_SHARP_TMP = F3_SHARP_TMP / 2
    F5_SHARP_TMP = F4_SHARP_TMP * 2
    F6_SHARP_TMP = F5_SHARP_TMP * 2
    C3_SHARP_TMP = F2_SHARP_TMP * 3 / 2
    C4_SHARP_TMP = C3_SHARP_TMP * 2
    C5_SHARP_TMP = C4_SHARP_TMP * 2
    C6_SHARP_TMP = C5_SHARP_TMP * 2
    C7_SHARP_TMP = C6_SHARP_TMP * 2
    E4_SHARP_TMP = 343.75                            # 不是 F 的等音
    E6_SHARP_TMP = E4_SHARP_TMP * 4
    A4_SHARP_TMP = F4_SHARP_TMP * 5 / 4
    B4_TMP = F4_SHARP_TMP * 4 / 3                    # 转调 F# 大，注意 B=488.89 不为 495

    # ---------------- 第 1 小节：F# ----------------
    sec = m.set(B_BAR, 4, 4)
    bump_major(m, sec, F2_SHARP_TMP)
    bump_major(m, sec, F3_SHARP_TMP)
    # 声部 1
    m.note(sec, 0, 2, 30, F2_SHARP_TMP)
    m.note(sec, 2, 2, 30, C3_SHARP_TMP)
    # 声部 2（主）
    A5_SHARP_TMP = A4_SHARP_TMP * 2
    major_chord(m, sec, F3_SHARP_TMP, 0, 2, 45, key_hz=F4_SHARP_TMP)
    major_chord(m, sec, F4_SHARP_TMP, 0, 2, 45, key_hz=F5_SHARP_TMP)
    m.note(sec, 0, 2.11, (50, 60), F4_SHARP_TMP, F5_SHARP_TMP)
    m.note(sec, 2, 4.44, (60, 55), C4_SHARP_TMP, F5_SHARP_TMP)
    m.note(sec, 3, 4.44, (55, 60), F4_SHARP_TMP, F5_SHARP_TMP)
    m.note(sec, 2, 4.44, (55, 50), A4_SHARP_TMP, C6_SHARP_TMP)
    m.note(sec, 3, 4.44, (50, 55), F5_SHARP_TMP, C6_SHARP_TMP)
    m.note(sec, 0, 2.11, (50, 60), F5_SHARP_TMP, F6_SHARP_TMP)
    m.note(sec, 2, 4.44, (60, 55), C5_SHARP_TMP, F6_SHARP_TMP)
    m.note(sec, 3, 4.44, (55, 60), A5_SHARP_TMP, F6_SHARP_TMP)
    # 声部 3
    F7_SHARP_TMP = F6_SHARP_TMP * 2
    A6_SHARP_TMP = A5_SHARP_TMP * 2
    A7_SHARP_TMP = A6_SHARP_TMP * 2
    m.note(sec, 0, 4, (13, 15), C6_SHARP_TMP, C7_SHARP_TMP)
    m.note(sec, 1, 4, (15, 18), F6_SHARP_TMP, F7_SHARP_TMP)
    m.note(sec, 2, 4, (18, 20), G6_SHARP_P, 2 * G6_SHARP_P)
    m.note(sec, 3, 4, 20, A6_SHARP_TMP, A7_SHARP_TMP)

    # ---------------- 第 2 小节：C# ----------------
    C2_SHARP_TMP = C3_SHARP_TMP / 2
    B5_TMP = 2 * B4_TMP                              # B5_TMP 不为 B5_P
    E5_SHARP_TMP = E4_SHARP_TMP * 2
    sec = m.set(B_BAR, 4, 4)
    bump_major(m, sec, C2_SHARP_TMP)
    bump_major(m, sec, C3_SHARP_TMP)
    bump_major(m, sec, C4_SHARP_TMP)
    # 声部 1
    G2_SHARP_P = G4_SHARP_P / 4
    m.note(sec, 0, 2, 30, G2_SHARP_P)
    m.note(sec, 2, 2, 30, C3_SHARP_TMP)
    # 声部 2（主）
    major_chord(m, sec, C3_SHARP_TMP, 0, 2, 45, key_hz=F4_SHARP_TMP)
    major_chord(m, sec, C4_SHARP_TMP, 0, 2, 45, key_hz=F5_SHARP_TMP, inversion=2)
    m.note(sec, 0, 2.11, (70, 60), G4_SHARP_P, E5_SHARP_TMP)
    m.note(sec, 2, 4.44, (55, 60), C4_SHARP_TMP, E5_SHARP_TMP)
    m.note(sec, 3, 4.44, (60, 70), G4_SHARP_P, F5_SHARP_TMP)
    m.note(sec, 2, 4.44, 35, B4_TMP, B5_TMP)
    m.note(sec, 3, 4.44, 50, E5_SHARP_TMP, C6_SHARP_TMP)
    m.note(sec, 0, 2.11, (70, 60), G5_SHARP_P, G6_SHARP_P)
    m.note(sec, 2, 4.44, (55, 60), E5_SHARP_TMP, E6_SHARP_TMP)
    m.note(sec, 3, 4.44, (60, 70), B5_TMP, F6_SHARP_TMP)
    # 声部 3
    D6_SHARP_TMP = A6_SHARP_TMP * 2 / 3
    m.note(sec, 0, 4, (20, 18), G6_SHARP_P, 2 * G6_SHARP_P)
    m.note(sec, 1, 4, (18, 16), E6_SHARP_TMP, 2 * E6_SHARP_TMP)
    m.note(sec, 2, 4, (16, 14), D6_SHARP_TMP, 2 * D6_SHARP_TMP)
    m.note(sec, 3, 4, 14, C6_SHARP_TMP, C7_SHARP_TMP)

    # ---------------- 第 3 小节：F#（高音变奏 + 颤音） ----------------
    A2_SHARP_TMP = A4_SHARP_TMP / 4
    sec = m.set(B_BAR, 4, 4)
    bump_major(m, sec, F2_SHARP_TMP)
    bump_major(m, sec, F3_SHARP_TMP)
    # 声部 1
    m.note(sec, 0, 2, 50, A2_SHARP_TMP)
    m.note(sec, 2, 2, 50, C3_SHARP_TMP)
    # 声部 2（主）
    major_chord(m, sec, F3_SHARP_TMP, 0, 2, 45, key_hz=F4_SHARP_TMP)
    major_chord(m, sec, F4_SHARP_TMP, 0, 2, 45, key_hz=F5_SHARP_TMP)
    m.note(sec, 0, 8 / 3, 80, A4_SHARP_TMP, F5_SHARP_TMP)
    m.note(sec, 1.5, 8.89, 90, C5_SHARP_TMP, F5_SHARP_TMP)
    m.note(sec, 2, 4.44, 80, B4_TMP, F5_SHARP_TMP)
    m.note(sec, 3, 4.44, 70, A4_SHARP_TMP, F5_SHARP_TMP)
    m.note(sec, 0, 8 / 3, 80, A5_SHARP_TMP, F6_SHARP_TMP)
    m.note(sec, 1.5, 8.89, 90, C6_SHARP_TMP, F6_SHARP_TMP)
    m.note(sec, 2, 4.44, 80, B5_TMP, F6_SHARP_TMP)
    m.note(sec, 3, 4.44, 70, A5_SHARP_TMP, F6_SHARP_TMP)
    # 声部 3
    for i, freq in enumerate([F5_SHARP_TMP, C5_SHARP_TMP] * 4):
        m.note(sec, 0.5 * i, 16, 25, freq, 2 * freq)
    for i, freq in enumerate([A4_SHARP_TMP, F4_SHARP_TMP] * 4):
        m.note(sec, 0.5 * i, 8.89, 40, freq)
    # 颤音
    B6_TMP = B5_TMP * 2
    m.note(sec, -0.125, 32, 25, D6_SHARP_TMP, 2 * D6_SHARP_TMP)
    for i, freq in enumerate([C6_SHARP_TMP, D6_SHARP_TMP] * 16):
        m.note(sec, 0.125 * i, 32, 25, freq, 2 * freq)
    for i, freq in enumerate([A6_SHARP_TMP, B6_TMP] * 16):
        m.note(sec, 0.125 * i, 32, 15, freq, 2 * freq)

    # ---------------- 第 4 小节：C# ----------------
    sec = m.set(B_BAR, 4, 4)
    bump_major(m, sec, C2_SHARP_TMP)
    bump_major(m, sec, C3_SHARP_TMP)
    bump_major(m, sec, C4_SHARP_TMP)
    # 声部 1
    m.note(sec, 0, 2, 30, G2_SHARP_P)
    m.note(sec, 2, 2, 30, C3_SHARP_TMP)
    # 声部 2（主）
    major_chord(m, sec, E3_P, 0, 2, 30, key_hz=E5_P, inversion=2)
    m.note(sec, -0.25, 16, 60, G4_SHARP_P, F5_SHARP_TMP)
    m.note(sec, -0.125, 16, 60, A4_SHARP_TMP, F5_SHARP_TMP)
    m.note(sec, 0, 8.89, 80, G4_SHARP_P, G5_SHARP_P)
    m.note(sec, 0.5, 8.89, 80, F4_SHARP_TMP, F5_SHARP_TMP)
    m.note(sec, 1.0, 8.89, 90, E4_SHARP_TMP, G5_SHARP_P)
    m.note(sec, 1.5, 8.89, 90, F4_SHARP_TMP, F5_SHARP_TMP)
    m.note(sec, 2, 2.80, 80, G4_SHARP_P, G5_SHARP_P)
    m.note(sec, 0, 8.89, 50, G5_SHARP_P, G6_SHARP_P)
    m.note(sec, 0.5, 8.89, 50, F5_SHARP_TMP, F6_SHARP_TMP)
    m.note(sec, 1.0, 8.89, 50, E5_SHARP_TMP, G5_SHARP_P)
    m.note(sec, 1.5, 8.89, 50, F5_SHARP_TMP, F6_SHARP_TMP)
    m.note(sec, 2, 2.80, 50, G5_SHARP_P, G6_SHARP_P)
    m.note(sec, 3.5, 8.89, 70, E4_SHARP_TMP, G5_SHARP_P)
    # 声部 3
    for i, freq in enumerate([E5_SHARP_TMP, C5_SHARP_TMP] * 4):
        m.note(sec, 0.5 * i, 16, 25, freq, 2 * freq)
    for i, freq in enumerate([G4_SHARP_P, E4_SHARP_TMP] * 4):
        m.note(sec, 0.5 * i, 16, 25, freq, 2 * freq)

    decorate_layer(m, sec, C7_SHARP_TMP, ramp_vel=(15, 40), cluster_amp=0.3)
    glass_sequence(m, sec, 2.5, 4.0, [G5_SHARP_P, C6_SHARP_TMP, E6_SHARP_TMP, G6_SHARP_P],
                   amp=(0.08, 0.03))


def build_B_part4(m: Score):
    """B Part 4：D#m → A#m → B → E → 过渡（A 踏板，交回 A′ 的 D 小调）。"""
    F4_SHARP_TMP = A4 * 5 / 6
    F3_SHARP_TMP = F4_SHARP_TMP / 2
    F2_SHARP_TMP = F3_SHARP_TMP / 2
    F5_SHARP_TMP = F4_SHARP_TMP * 2
    F6_SHARP_TMP = F5_SHARP_TMP * 2
    C3_SHARP_TMP = F2_SHARP_TMP * 3 / 2
    C4_SHARP_TMP = C3_SHARP_TMP * 2
    C5_SHARP_TMP = C4_SHARP_TMP * 2
    C6_SHARP_TMP = C5_SHARP_TMP * 2
    C7_SHARP_TMP = C6_SHARP_TMP * 2
    E4_SHARP_TMP = 343.75                            # 不是 F 的等音
    E3_SHARP_TMP = E4_SHARP_TMP / 2
    E6_SHARP_TMP = E4_SHARP_TMP * 4
    A4_SHARP_TMP = F4_SHARP_TMP * 5 / 4
    B4_TMP = F4_SHARP_TMP * 4 / 3                    # 转调 F# 大，注意 B=488.89 不为 495

    # ---------------- 第 1 小节：D#m ----------------
    sec = m.set(B_BAR, 4, 4)
    D2_SHARP_TMP = F2_SHARP_TMP * 5 / 6
    D3_SHARP_TMP = D2_SHARP_TMP * 2
    D4_SHARP_TMP = D3_SHARP_TMP * 2
    D5_SHARP_TMP = D4_SHARP_TMP * 2
    D6_SHARP_TMP = D5_SHARP_TMP * 2
    D7_SHARP_TMP = D6_SHARP_TMP * 2
    E5_SHARP_TMP = E4_SHARP_TMP * 2
    bump_minor(m, sec, D2_SHARP_TMP)
    bump_minor(m, sec, D3_SHARP_TMP)
    # 声部 1
    m.note(sec, 0, 2, 30, F2_SHARP_TMP)
    m.note(sec, 2, 2, 30, D3_SHARP_TMP)
    # 声部 2（主）
    A5_SHARP_TMP = A4_SHARP_TMP * 2
    minor_chord(m, sec, D3_SHARP_TMP, 0, 2, 35, key_hz=A4_SHARP_TMP)
    minor_chord(m, sec, D4_SHARP_TMP, 0, 2, 35, key_hz=A5_SHARP_TMP)
    m.note(sec, 0, 2.11, (55, 60), F4_SHARP_TMP, A4_SHARP_TMP)
    m.note(sec, 2, 4.44, (60, 55), A4_SHARP_TMP, E5_SHARP_TMP)
    m.note(sec, 2, 4.44, 30, D4_SHARP_TMP, A4_SHARP_TMP)
    m.note(sec, 3, 4.44, 55, F4_SHARP_TMP, A4_SHARP_TMP)
    # 声部 3
    m.note(sec, 0, 2, 25, F5_SHARP_TMP, F6_SHARP_TMP)
    m.note(sec, 2, 2, 25, D5_SHARP_TMP, D6_SHARP_TMP)
    decorate_layer(m, sec, D7_SHARP_TMP)

    # ---------------- 第 2 小节：A#m ----------------
    sec = m.set(B_BAR, 4, 4)
    A3_SHARP_TMP = A4_SHARP_TMP / 2
    A2_SHARP_TMP = A3_SHARP_TMP / 2
    E3_SHARP_TMP = E4_SHARP_TMP / 2
    bump_minor(m, sec, A2_SHARP_TMP)
    bump_minor(m, sec, A3_SHARP_TMP)
    # 声部 1
    m.note(sec, 0, 2, 30, E3_SHARP_TMP)
    m.note(sec, 2, 2, 30, C3_SHARP_TMP)
    # 声部 2（主）
    minor_chord(m, sec, A3_SHARP_TMP, 0, 2, 40, key_hz=E5_SHARP_TMP)
    m.note(sec, 0, 2.11, (55, 60), E4_SHARP_TMP, E5_SHARP_TMP)
    m.note(sec, 2, 4.44, (60, 55), A4_SHARP_TMP, E5_SHARP_TMP)
    m.note(sec, 2, 4.44, 30, A3_SHARP_TMP, E5_SHARP_TMP)
    m.note(sec, 3, 4.44, 40, E4_SHARP_TMP, E5_SHARP_TMP)
    m.note(sec, 3, 4.44, (55, 50), E4_SHARP_TMP, E5_SHARP_TMP)
    # 声部 3
    m.note(sec, 0, 2, 25, E5_SHARP_TMP, E6_SHARP_TMP)
    m.note(sec, 2, 2, 25, C5_SHARP_TMP, C6_SHARP_TMP)
    decorate_layer(m, sec, C7_SHARP_TMP)

    # ---------------- 第 3 小节：B ----------------
    sec = m.set(B_BAR, 4, 4)
    B5_TMP = B4_TMP * 2
    B6_TMP = B5_TMP * 2
    B3_TMP = B4_TMP / 2
    B2_TMP = B3_TMP / 2
    bump_major(m, sec, B2_TMP)
    bump_major(m, sec, B3_TMP)
    # 声部 1
    m.note(sec, 0, 2, 30, B2_TMP)
    m.note(sec, 2, 2, 30, F3_SHARP_TMP)
    # 声部 2（主）
    major_chord(m, sec, B3_TMP, 0, 2, 30, key_hz=B4_TMP)
    m.note(sec, 0, 4.44, (50, 53), B3_TMP, B4_TMP)
    m.note(sec, 1, 4.44, (53, 59), D4_SHARP_TMP, B4_TMP)
    m.note(sec, 2, 4.44, (59, 64), F4_SHARP_TMP, B4_TMP)
    m.note(sec, 3, 4.44, (64, 66), A4, B4_TMP)
    # 声部 3
    decorate_layer(m, sec, B6_TMP)

    # ---------------- 第 4 小节：E ----------------
    sec = m.set(B_BAR, 4, 4)
    bump_major(m, sec, E2_P)
    bump_major(m, sec, E3_P)
    # 声部 1
    m.note(sec, 0, 1, 30, E2_P)
    G3_SHARP_P = G4_SHARP_P / 2
    # 声部 2（主）
    major_chord(m, sec, E3_P, 0, 2, 45, key_hz=E4_P)
    m.note(sec, 0, 4.44, (65, 57), G4_SHARP_P, B4_P)
    m.note(sec, 1, 4.44, (57, 50), E4_P, B4_P)
    m.note(sec, 2, 4.44, (50, 44), B3_P, B4_P)
    m.note(sec, 3, 4.44, (43, 20), G3_SHARP_P, B4_P)
    # 声部 3
    decorate_layer(m, sec, G6_SHARP_P)
    glass_sequence(m, sec, 2.0, 4.0, [E5_P, G5_SHARP_P, B5_P, E6_P], amp=(0.09, 0.03))

    # ---------------- 过渡（2 小节）：A 踏板 + 玻璃琶音，把 f 收下来交给 A′ 的 mp ----------------
    sec = m.set(B_BAR, 4, 4)
    glass_sequence(m, sec, 0.25, 4.0, [A5, C6_P, E6_P, A6], amp=(0.15, 0.12), step=0.25)
    m.note(sec, 0, 2, 35, A3, A4)                    # 过渡段增加一点音效
    m.note(sec, 0.0, 2, 26, A2)                      # 低音 A2/A3 托底，避免 B→A′ 之间突然发空
    m.note(sec, 0.0, 2, 18, E3_P)

    sec = m.set(A_BAR, 4, 4)
    glass_sequence(m, sec, 0.25, 4.0, [A5, C6_SHARP_TMP, E6_P, A6], amp=(0.12, 0.15), step=0.25)
    m.note(sec, 0, 8, (42, 14), A3, A4)
    m.note(sec, 0.5, 8, (42, 14), C4_SHARP_TMP, A4)
    m.note(sec, 1, 8, (28, 14), A3, A4)
    m.note(sec, 1, 4, (42, 20), E4_P, A4)
    m.note(sec, 0.0, 1, 28, A2)
    m.note(sec, 0.0, 1, 18, E3_P)
    m.note(sec, 2.5, 8, (20, 30), A3, D5_P)
    m.note(sec, 3.0, 8, (30, 40), D4_P, A5)
    m.note(sec, 3.5, 8, (40, 50), E4_P, A5)
    m.note(sec, 3.5, 8, (40, 50), E4_P, D6_P)
    # 转移到 A′ 段（A2_* 装饰器已移调到 D 小调，此 A 踏板即 D 小的属）


def build_B(m: Score):
    build_B_part1(m)
    build_B_part2(m)
    build_B_part3(m)
    build_B_part4(m)


# ============================================================================
# 小收尾
# ============================================================================
def build_coda(m: Score):
    """小收尾（5 小节 × A_BAR = 12.5 s）：主题余韵 → Fmaj7 → Am→A 大三 → 减速心跳 → 最后一个音。"""
    # ---- 1) A 小调主题的回声（Am），旋律取主题开头 C5→B4→A4→E4 ----
    sec = m.set(A_BAR, 4, 4)
    alternate_bass(m, sec, A2, 26, 22)
    m.note(sec, 0.0, 1, 0.34, A2)
    m.note(sec, 0.0, 1, 0.24, E3_P)
    m.note(sec, 0.0, 1, 0.24, A3)
    for r, a0 in ((A3, 34), (C4_P, 28), (E4_P, 30)):
        layer(m, sec, 0.0, 1, a0, r, A4, amp_end=14)
    for b, l, a, f in [(0.0, 8 / 3, 0.44, C5_P), (1.5, 4, 0.42, B4_P),
                       (2.0, 4, 0.40, A4), (3.0, 4, 0.36, E4_P)]:
        tone(m, sec, b, l, a, f, A5)
    grace(m, sec, 1.5, 0.18, C5_P, A5)
    glass_sequence(m, sec, 2.0, 4.0, [A5, C6_P, E6_P, A6], amp=(0.09, 0.03))
    shape_dyn(m, sec, [(0.0, -0.6), (1.2, 0.3), (3.0, 0.0), (4.0, -1.6)])

    # ---- 2) F 大七（F–A–C–E）：把 Am 轻轻推开一小步 ----
    sec = m.set(A_BAR, 4, 4)
    m.note(sec, 0.0, 1, 0.32, F3_P / 2)              # F2 88 Hz 长低音
    m.note(sec, 0.0, 1, 0.26, F3_P)
    for r, a0 in ((F3_P, 34), (A3, 28), (C4_P, 28), (E4_P, 24)):
        layer(m, sec, 0.0, 1, a0, r, F4_P, amp_end=13)
    for b, l, a, f in [(0.0, 4, 0.42, A4), (1.0, 4, 0.42, C5_P),
                       (2.0, 4, 0.42, E5_P), (3.0, 4, 0.38, C5_P)]:
        tone(m, sec, b, l, a, f, A5)
    glass_sequence(m, sec, 1.5, 4.0, [F5_P, A5, C6_P, F6_P], amp=(0.08, 0.03))
    shape_dyn(m, sec, [(0.0, -0.8), (1.2, 0.3), (3.0, 0.0), (4.0, -1.4)])

    # ---- 3) Am → A 大三（皮卡第）：小三度 C4 渐出，大三度 C#4（A3×5/4=275）渐入 ----
    sec = m.set(A_BAR, 4, 4)
    alternate_bass(m, sec, A2, 24, 20)
    m.note(sec, 0.0, 1, 0.34, A2)
    m.note(sec, 0.0, 1, 0.24, E3_P)
    for r, a0, a1 in ((A3, 34, 16), (E4_P, 30, 14)):
        layer(m, sec, 0.0, 1, a0, r, A4, amp_end=a1)
    layer(m, sec, 0.0, 1, 0.30, C4_P, A4, amp_end=0.04)          # 小三度渐出
    layer(m, sec, 0.0, 1, 0.05, A3 * 5 / 4, A4, amp_end=0.34)   # 大三度 C#4 渐入
    for b, l, a, f in [(0.0, 4, 0.44, A4), (1.0, 4, 0.44, A4 * 5 / 4),
                       (2.0, 4, 0.46, E5_P), (3.0, 2, 0.44, A5)]:
        tone(m, sec, b, l, a, f, A5)
    glass_sequence(m, sec, 2.0, 4.0, [A5, C6_P * 5 / 4, E6_P, A6], amp=(0.08, 0.03))
    shape_dyn(m, sec, [(0.0, -0.7), (1.2, 0.3), (3.0, 0.0), (4.0, -1.3)])

    # ---- 4) A 大三纯律和弦缓缓熄灭 + 单键“心跳”从 880 减速到 55 次/秒（与引子 1→1760 反向呼应） ----
    sec = m.set(A_BAR, 4, 4)
    m.note(sec, 0.0, 1, 0.30, A2)
    m.note(sec, 0.0, 1, 0.22, E3_P)
    m.note(sec, 0.0, 1, 0.20, A3)
    for r, a0 in ((A3, 30), (A3 * 5 / 4, 26), (E4_P, 30), (A4, 24)):
        layer(m, sec, 0.0, 1, a0, r, A5, amp_end=6)
    m.ramp(A_BAR, rate0=880.0, rate1=55.0, curve="exp", vel=(40, 16),
           at=(sec, 0.0), overlay=True, base="A6")
    shape_dyn(m, sec, [(0.0, 0.0), (1.0, 0.4), (4.0, -3.0)])

    # ---- 5) 最后一个音：只敲一次 A2（本小节第 0 拍），让混响送它走 ----
    sec = m.set(A_BAR, 4, 4)
    m.strike(vel=58, gate_ms=2200, base="A2", at=(sec, 0.0))


# ============================================================================
# 力度规划（手动增益）
# ============================================================================
# 力度层级：干声 RMS 目标（dBFS）。相邻两级相差 2.5 dB；整体响度最终由 to_wav 归一化决定。
LEVELS_DB = {"p": -27.9, "mp": -25.4, "mf": -22.9, "f": -20.4}

# 每段增益（dB，作用在事件力度上：vel × 10^(dB/32)），与 build_score 的 101 段一一对应。
# 数值由写谱时的实测干声 RMS 与目标层级标定而来；B 段内部相对关系保持原样（0 dB）。

# 引子（14 段）：mf → f。跑动 5 小节从 mf 起逐节渐强，A/E 叠层 → 过渡 → Ammaj7 继续推，
# “A 小调旋律 / C 大三和弦”到达 f，随后 Dm→E 与尾声弱起略收，把 f 之后的 mp 让给 A 段。
INTRO_GAIN_DB = (
    -3.93, -4.41, -5.18, -5.25, -5.77,          # 跑动 5 小节：mf -22.9 → -21.75
    -4.94, -5.28, -3.49, -3.48, -4.77,          # A/E I → A/E II → 过渡 I → 过渡 II → Ammaj7
    -6.67, -6.24, -5.23, -3.41,                 # 旋律(f) → C(f) → Dm→E → 尾声弱起
)

# A 段（32 小节）：part1 mp · part2 p · part3 mp · part4 mf（整段同增益，保留段内起伏）
A1_GAIN_DB = (
    (-4.64,) * 8 +                              # part1 → mp (-25.4)
    (-6.71,) * 8 +                              # part2 → p  (-27.9)
    (-4.39,) * 8 +                              # part3 → mp (-25.4)
    (-2.63,) * 8                                # part4 → mf (-22.9)
)

# B 段（18 段）：f。前 16 小节保持写谱力度不动（整段增益 0）；末尾两小节过渡压到 mp。
B_GAIN_DB = (
    (0.0,) * 16 +                               # part1..4：原样保留 B 段内部相对力度
    (8.07, 6.63)                                # 过渡 2 段 → mp (-25.4)；原本过轻，只提这两段
)

# A′ 段（32 小节）：与 A 同样的 mp · p · mp · mf；因移调后频谱/响度不同，按 D 小调实测重新标定
A2_GAIN_DB = (
    (-4.44,) * 8 +                              # part1 → mp
    (-6.67,) * 8 +                              # part2 → p
    (-4.96,) * 8 +                              # part3 → mp
    (-2.28,) * 8                                # part4 → mf
)

# 小收尾（5 小节）：mf → p
CODA_GAIN_DB = (
    1.98, 2.02, 0.08, 2.32, -0.48               # mf -22.9 → -23.6 → -24.5 → -26.3 → p -27.9
)

SECTION_GAIN_DB = INTRO_GAIN_DB + A1_GAIN_DB + B_GAIN_DB + A2_GAIN_DB + CODA_GAIN_DB
assert len(SECTION_GAIN_DB) == 101, len(SECTION_GAIN_DB)

# 段落分组（用于 --levels 核对；段号 [起, 止] 闭区间）
SECTION_GROUPS = {
    "intro_run": (0, 4),    "intro_main": (5, 13),
    "A1_part1": (14, 21),   "A1_part2": (22, 29),   "A1_part3": (30, 37),   "A1_part4": (38, 45),
    "B_part1": (46, 49),    "B_part2": (50, 53),    "B_part3": (54, 57),    "B_part4": (58, 61),
    "B_trans": (62, 63),
    "A2_part1": (64, 71),   "A2_part2": (72, 79),   "A2_part3": (80, 87),   "A2_part4": (88, 95),
    "coda": (96, 100),
}


def apply_dynamics(m: Score, offset: int = 0):
    """按 SECTION_GAIN_DB 给每段所有事件乘固定力度倍率（单次、无迭代、不改段内平衡）。

    offset: 该 Score 第一段在整曲段表中的段号（完整装配为 0；只渲染 B 段时为 46）。
    """
    gains = SECTION_GAIN_DB[offset:offset + len(m.sections)]
    assert len(gains) == len(m.sections), "段数超出 SECTION_GAIN_DB 范围"
    for sec, gdb in zip(m.sections, gains):
        if abs(gdb) < 1e-9:
            continue
        f = 10.0 ** (gdb / 32.0)          # 合成器振幅 ∝ vel^1.6 → 力度倍率 10^(dB/32)
        for i, ev in enumerate(m.events):
            if sec.start - 1e-9 <= ev.t_on < sec.end - 1e-9:
                m.events[i] = Event(ev.t_on, ev.t_off, ev.note,
                                    int(max(1, min(127, round(ev.vel * f)))))
    return m


def report_levels(m: Score, sr: int = 16000, offset: int = 0):
    """渲染干声并打印各段 / 各组的 RMS（dBFS），用于核对 SECTION_GAIN_DB 是否落实力度规划。

    offset: 该 Score 第一段在整曲段表中的段号（完整装配为 0；只渲染 B 段时为 46）。
    """
    x = m.to_audio(sr=sr)
    rows = []
    for sec in m.sections:
        seg = x[int(round(sec.start * sr)):int(round(sec.end * sr))].astype(np.float64)
        rows.append(20.0 * math.log10(float(np.sqrt(np.mean(seg ** 2))) + 1e-12))
    for i, (sec, r) in enumerate(zip(m.sections, rows)):
        print(f"  [{i + offset:3d}] {sec.start:7.2f}-{sec.end:7.2f}s  rms={r:7.2f} dBFS")
    print("group means:")
    last = offset + len(rows) - 1
    for name, (lo, hi) in SECTION_GROUPS.items():
        a, b = max(lo, offset) - offset, min(hi, last) - offset
        if a > b:
            continue
        power = sum(10.0 ** (r / 10.0) for r in rows[a:b + 1]) / (b - a + 1)
        print(f"  {name:11s} [{a + offset:3d}..{b + offset:3d}]  rms={10.0 * math.log10(power):7.2f} dBFS")
    return rows


# ============================================================================
# 装配
# ============================================================================
def build_score() -> Score:
    """完整装配：引子 → A（Am，32 小节）→ B（18 段）→ A′（Dm，32 小节）→ 小收尾（Am，5 小节）。"""
    m = Score(base="A6", vel=72)
    build_intro(m)
    build_A1_part1(m); build_A1_part2(m); build_A1_part3(m); build_A1_part4(m)
    build_B(m)
    build_A2_part1(m); build_A2_part2(m); build_A2_part3(m); build_A2_part4(m)
    build_coda(m)
    # 手动力度增益（不要换成 auto_balance：按段 RMS 硬拉会把和弦/过渡的力度推爆）
    apply_dynamics(m)
    return m


# B 段在整曲段表中的起始段号（引子 14 段 + A 32 小节）
B_SECTION_OFFSET = len(INTRO_GAIN_DB) + len(A1_GAIN_DB)


def build_b_only() -> Score:
    """只装配 B 段（快速试听）：段号从 0 起，力度表偏移 46 段后施加（前 16 段 0 dB，过渡两段提至 mp）。"""
    m = Score(base="A6", vel=72)
    build_B(m)
    apply_dynamics(m, offset=B_SECTION_OFFSET)
    return m


if __name__ == "__main__":
    import sys

    if "--b" in sys.argv:
        score = build_b_only()
        out_path = OUT / "B_section.wav"
        offset = B_SECTION_OFFSET
    else:
        score = build_score()
        out_path = OUT / "EssenceofThought.wav"
        offset = 0

    if "--levels" in sys.argv:
        report_levels(score, offset=offset)
        raise SystemExit(0)

    print(score.summary())
    print()
    print("sections: %d, duration: %.2f s, events: %d" % (
        len(score.sections), score.duration(), len(score.events)))
    score.to_wav(out_path, stereo=True, reverb=0.24, reverb_sec=2.6,
                 low_cut_hz=28.0, fade_in_ms=8.0, fade_out_ms=4500, target_peak=0.90)
    print("written:", out_path.name)
