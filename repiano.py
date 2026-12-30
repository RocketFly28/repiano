"""repiano.py — 单音高、每秒高速重复的「钢琴」生成器 (repetition-pitch piano)

思路
----
真实钢琴只弹一个音（默认 E6，也可换成任意音高），用代码以每秒 R 次重复触发：
  * R < ~8 Hz   : 听到的是一个个独立的音（节奏）
  * R ≈ 10–30Hz : 粗糙、颤动
  * R > ~30 Hz  : 融合成一个「虚拟音高」，音高 ≈ R（repetition pitch）
所以改变 R 就等于改变音高，而琴键/音源始终只有一个基频。

又因为 E6 = 1318.51 Hz，E6/3 = 439.5 Hz ≈ A4 (440 Hz)
（A5/2 = 440、A6/4 = 440、A4/1 = 440 也成立），
用次谐波速率 R = base_hz / n 可以「按」出同一条泛音列的虚拟音高。

快速上手
--------
    from repiano import Score

    s = Score(base="E6")                 # 基频默认 E6，可换 "A5" / 81 / "E6+14c"
    s.rest(0.6)
    s.strike(vel=78, gate_ms=1400)       # 一次真正的单音（长门限，自然衰减）
    s.rest(0.6)
    s.ramp(6.0, rate0=1.0, divisor1=3,   # 1/s 指数加速到 E6/3 = 439.5/s
           vel=(46, 70))
    s.hold(2.5, divisor=3, vel=66)       # 平台：虚拟 A4（门限自动缩到 0.86ms）
    s.hold(2.0, divisor=2, base="A5", vel=64)  # 换琴键，仍是 440/s 的 A4
    s.to_midi("piece.mid")               # 给 Pianoteq / Kontakt / DAW 离线渲染
    s.to_wav("preview.wav")              # 自带粗略加法合成试听（需要 numpy）

音乐化记谱（小节 / 拍 / 音符时值 / 多声部）
------------------------------------------
    m = Score(base="E6")
    m.set(2.0, 4, 4)                    # 段0：每小节 2 秒，4/4 拍（四分音符=1拍）
    m.note(0, 0.0, 2, 0.80, "A4")       # 段0 第0拍，二分音符，力度0.8，普通单音
    m.note(0, 0.0, 2, 0.70, "C#5")      # 同一时刻 → 和弦（支持任意多声部叠加）
    m.note(0, 2.5, 4, 0.60, "E5")       # startbeat 可为小数（第2.5拍，四分音符）
    m.note(2.0, 1.0, 1, 0.85, 440.0, 1318.51)
                                        # 段1 整小节：E6 键每秒 440 次 → 虚拟 A4
    m.to_midi("music.mid"); m.to_wav("music.wav")

    叠加 ramp / hold（不与 set/note 抢光标）：
        m.ramp(2.5, rate0=55, rate1=660, at=(0, 0.0), overlay=True)
        m.hold(1.25, rate=220, at=(0, 2.0), overlay=True)

    整块移调（构建代码不用改，只在调用处包一层或加装饰器）：
        with m.transpose(3/2):                 # 上纯五度：A 小 → E 小（纯律）
            build_A1_part3(m)
        with m.transpose(3/4): ...             # 下纯四度（更低音区）
        with m.transpose(semitones=7): ...     # 十二平均律升 7 个半音
        with m.transpose(cents=-14): ...       # 微调音分
        @transposed(pure="P5")                 # 装饰器等价写法
        def build_part(m): ...
    移调会同时缩放 frequency/rate、basicfrequency/key、base，脉冲网格与门限
    duty/R 自动重算（占空比不变），时间/拍点完全不动；嵌套时比例相乘。
    interval_ratio(3/2) / interval_ratio(pure="P5") / interval_ratio(semitones=7)
    可单独取音程比值。

    set(DPM, beats=4, beat_unit=4, *, bars=1, vel=None) -> 新段编号
        DPM       : 每小节的时长（秒）；每拍秒数 = DPM / beats
        beats     : 每小节几拍（4/4 的分子，3/4 为 3，6/8 为 6）
        beat_unit : 以几分音符为一拍（4=四分音符，8=八分音符…）
        bars      : 该段包含几小节（默认 1）；新段自动接在上一段之后
    note(startsectionNum, startbeat, len, amplitude=0.8,
         frequency=None, basicfrequency=None, *, vel=None, gate_ms=None, duty=None)
        startsectionNum : set() 返回的段编号（从 0 起）
        startbeat       : 段内起始拍，可小数（0.5 = 半拍）
        len             : 音符时值：1=全音符, 2=二分, 4=四分, 8=八分, 16=十六分…
                          实际时值(拍) = beat_unit / len；4/4 时 len=4 即 1 拍
        amplitude       : 力度/幅值：0~1 归一化（1=127），>1 视为 MIDI 力度，0=休止；
                          传序列（如 (0.5, 0.05)）在音符时值内均匀分段线性插值，
                          重复层逐脉冲改力度 → 渐弱/渐强/先强后弱；单音只支持标量
        frequency       : 频率 Hz 或音名（"A4"）；只给 frequency → 普通单音
        basicfrequency  : 基频 Hz 或音名；只给 basicfrequency → 普通单音
                          两者都给且不同 → 以 basicfrequency 为击键音高、
                          每秒 frequency 次重复（虚拟音高 ≈ frequency，>30 Hz）
        说明：note() 里的 frequency/basicfrequency 数值一律按 Hz；音名会自动用
              十二平均律换算。to_wav 支持任意频率；MIDI 只能写整数音高（四舍五入
              到最近半音），精确频率请用 440/880/1318.51 这类落在半音上的值或听 WAV。

常用参数
--------
  base     : 基频音高，音名 "E6" / MIDI 编号 88 / 带音分 "E6+14c" / 小数 MIDI
             / 频率字符串 "440Hz"；也可用 Score.from_freq(440.0)
  vel      : 力度（MIDI 1..127）。Score(vel=72) 设全局默认；各方法/各段的 vel
             参数可覆盖。音乐记谱的 note() 用 amplitude 0..1（或 >1 的 MIDI 力度）
  rate     : 每秒触发次数（>=1 个事件的时间间隔）
  divisor  : 次谐波序号 n，等价于 rate = base_hz / n（与 rate 二选一）
  vel      : MIDI 力度 1..127，或元组 (v0, v1) 表示段内线性渐变
  gate_ms  : 每次触键按住多久（毫秒）的名义上限，默认 180。
             实际门限 = min(gate_ms, duty/R)：慢速段接近自然断奏，高速段
             自动缩短到占周期的 duty（默认 0.38）。占空比必须明显小于 1，
             每个脉冲才是独立敲击，虚拟音高的边带才强；门限接近/超过周期
             时脉冲糊成连续音，只剩粗糙度。单次长音用 strike(gate_ms=1200)
  duty     : 占空比上限，Score(duty=0.38)；想更“厚”可调到 0.5，想更“点状”
             调到 0.25
  at       : 指定本段绝对开始时间（秒）；默认接在上一段之后
  base     : 每次调用都可单独覆盖（例如 hold(..., base="A5") 换键不换速率）

用真实软音源时
--------------
  1. MIDI 只带 gate（NoteOn→NoteOff）；请把音源的振幅 release / 释音包络
     调到很短（1–5 ms），否则制音尾巴会让相邻脉冲重叠、抹平边带，
     最后只剩“粗糙的 E6”而听不出虚拟音高。慢速段可再放宽 release。
  2. 采样钢琴尽量关掉 round-robin/随机相位，或固定同一力度层：重复触发
     同一样本时相位一致，周期脉冲更相干，虚拟基频更清楚。
  3. 准备一个限幅器/低切；440 次/秒的段落能量远高于单音。

输出
----
  to_midi(path, ...)  零依赖 SMF 写出（format 0，单轨）
  to_wav(path, ...)   粗略钢琴加法合成预览（numpy 可选；用于试听/验证频谱）
  to_csv(path)        事件表（t_on, t_off, note, vel ...）
  to_events()         直接拿 [(t_on, t_off, note_midi, vel), ...]
  play_live(...)      实时 MIDI 输出（需要 mido；抖动大，只适合低速试听）
  subharmonic_table() 打印 base/n 对应的虚拟音高
"""

from __future__ import annotations

import csv
import functools
import math
import re
import struct
import time
import wave
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

__all__ = [
    "A4_HZ", "Event", "Section", "Score", "note_to_midi", "midi_to_hz", "hz_to_midi",
    "midi_to_name", "pitch_to_freq", "note_to_hz", "freq_to_pitch", "freq_to_note",
    "amp_to_vel", "virtual_pitch", "describe_rate",
    "interval_ratio", "transposed",
]

A4_HZ = 440.0
_NOTE_PC = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
_NAME_RE = re.compile(
    r"^\s*([A-Ga-g])([#b]?)(-?\d+)\s*(?:([+-]?\d+(?:\.\d+)?)\s*c(?:ents?)?)?\s*$"
)
_HZ_RE = re.compile(r"^\s*([0-9]+(?:\.[0-9]+)?)\s*hz\s*$", re.IGNORECASE)
_PITCH_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
# 常见纯律音程（频率比 numerator / denominator）
_PURE_INTERVALS = {
    "P1": (1, 1), "m2": (16, 15), "M2": (9, 8), "m3": (6, 5), "M3": (5, 4),
    "P4": (4, 3), "TT": (45, 32), "P5": (3, 2), "m6": (8, 5), "M6": (5, 3),
    "m7": (9, 5), "M7": (15, 8), "P8": (2, 1),
}


# ----------------------------------------------------------------------------
# 音高/频率换算
# ----------------------------------------------------------------------------
def note_to_midi(x) -> float:
    """音名（"E6" / "F#3" / "Eb4" / "E6+14c"）/ MIDI 编号 / "440Hz" → 浮点 MIDI 编号。"""
    if isinstance(x, (int, float)) and not isinstance(x, bool):
        return float(x)
    sx = str(x)
    mh = _HZ_RE.match(sx)
    if mh:
        f = float(mh.group(1))
        if f <= 0:
            raise ValueError(f"频率必须 > 0: {x!r}")
        return hz_to_midi(f)
    m = _NAME_RE.match(sx)
    if not m:
        raise ValueError(f"无法识别的音名: {x!r}（例: E6, F#3, Bb2, E6+14c, 88, 440Hz）")
    letter, acc, octave, cents = m.groups()
    pc = _NOTE_PC[letter.upper()] + (1 if acc == "#" else -1 if acc == "b" else 0)
    midi = 12 * (int(octave) + 1) + pc
    if cents:
        midi += float(cents) / 100.0
    return float(midi)


def midi_to_hz(midi: float) -> float:
    """MIDI 编号（可为小数）→ 频率 Hz（十二平均律，A4=440）。"""
    return A4_HZ * 2.0 ** ((float(midi) - 69.0) / 12.0)


def hz_to_midi(freq: float) -> float:
    """频率 Hz → 浮点 MIDI 编号。"""
    freq = float(freq)
    if freq <= 0:
        raise ValueError("频率必须 > 0")
    return 69.0 + 12.0 * math.log2(freq / A4_HZ)


def pitch_to_freq(pitch) -> float:
    """音高 → 十二平均律频率 (Hz, A4=440)。

    pitch 可为：音名 "E6"/"F#3"/"E6+14c"、MIDI 编号 88、或频率字符串 "440Hz"
    （"440Hz" 原样返回）。例：pitch_to_freq("A4") == 440.0，
    pitch_to_freq(88) ≈ 1318.51。"""
    if isinstance(pitch, str):
        mh = _HZ_RE.match(pitch)
        if mh:
            f = float(mh.group(1))
            if f <= 0:
                raise ValueError("频率必须 > 0")
            return f
    return midi_to_hz(note_to_midi(pitch))


# 别名：音名/MIDI → Hz
note_to_hz = pitch_to_freq


def freq_to_pitch(freq: float) -> float:
    """频率 Hz → 十二平均律上最近的浮点 MIDI 编号（hz_to_midi 的别名）。"""
    return hz_to_midi(freq)


def freq_to_note(freq: float, show_cents: bool = True) -> str:
    """频率 Hz → 最近的十二平均律音名（可带偏差音分），如 freq_to_note(439.5) → 'A4-2.0c'。"""
    return midi_to_name(hz_to_midi(freq), show_cents)


def amp_to_vel(amp) -> int:
    """力度/幅值 → MIDI velocity (0..127)。

    amp 为 None 或 <=0 → 0（休止）；0<amp<=1 → 按比例映射到 127；
    amp>1 → 直接当作 MIDI 力度值（四舍五入并截到 1..127）。"""
    if amp is None:
        return 0
    a = float(amp)
    if a <= 0:
        return 0
    v = a * 127.0 if a <= 1.0 else a
    return int(max(1, min(127, round(v))))


def _amp_at(amp, u: float) -> float:
    """amp 标量或序列（如 (0.8, 0.1)）在进度 u∈[0,1] 的值：序列按节点均匀分段线性插值。"""
    if isinstance(amp, (tuple, list)):
        vals = [float(x) for x in amp]
        if not vals:
            raise ValueError("amplitude 序列不能为空")
        if len(vals) == 1:
            return vals[0]
        u = min(1.0, max(0.0, float(u)))
        pos = u * (len(vals) - 1)
        i = min(len(vals) - 2, int(pos))
        frac = pos - i
        return vals[i] + (vals[i + 1] - vals[i]) * frac
    return float(amp)


def midi_to_name(midi: float, show_cents: bool = True) -> str:
    """浮点 MIDI → 最近的十二平均律音名，可附带偏差音分（如 'A4-2.0c'）。"""
    midi = float(midi)
    nearest = int(round(midi))
    cents = (midi - nearest) * 100.0
    name = f"{_PITCH_NAMES[nearest % 12]}{nearest // 12 - 1}"
    if show_cents and abs(cents) >= 0.05:
        name += f"{cents:+.1f}c"
    return name


def virtual_pitch(rate: float):
    """重复率 rate (次/秒) 对应的虚拟音高感知（repetition pitch）。

    返回 (最近音名, 偏差音分)。仅对 rate 高于 ~30 Hz 时具有音高意义。
    """
    m = hz_to_midi(rate)
    nearest = int(round(m))
    cents = (m - nearest) * 100.0
    return f"{_PITCH_NAMES[nearest % 12]}{nearest // 12 - 1}", cents


def describe_rate(rate: float) -> str:
    """一行人类可读的速率→虚拟音高描述。"""
    name, cents = virtual_pitch(rate)
    return f"{rate:9.2f} 次/秒 → {name} {cents:+.1f}¢"


def interval_ratio(value=None, *, semitones: float = 0.0, cents: float = 0.0,
                   pure: str | None = None) -> float:
    """音程 → 频率比值 (ratio)。

    value 为数值时原样当比值，如 interval_ratio(3/2) == 1.5；
    value / pure 为纯律音程名（P1, m2, M2, m3, M3, P4, TT, P5, m6, M6, m7, M7, P8），
    如 interval_ratio(pure="P5") == 1.5、interval_ratio("m3") == 1.2；
    或给十二平均律的 semitones / cents，如 interval_ratio(semitones=7) ≈ 1.4983、
    interval_ratio(cents=-14) ≈ 0.99194。
    三种写法只能给一种；比值必须 > 0。
    """
    has_val = value is not None
    has_pure = pure is not None
    has_et = bool(semitones) or bool(cents)
    if (has_val + has_pure + has_et) > 1:
        raise ValueError("interval_ratio: 比值 / pure / semitones(cents) 只能给一种")
    if has_pure or (has_val and isinstance(value, str)):
        name = pure if has_pure else value
        key = str(name).strip()
        # 注意大小写必须敏感：m3=6/5（小三度）与 M3=5/4（大三度）不同
        if key not in _PURE_INTERVALS:
            raise ValueError(
                f"未知纯律音程: {name!r}（可用: {', '.join(_PURE_INTERVALS)}）")
        num, den = _PURE_INTERVALS[key]
        return num / den
    if has_val:
        r = float(value)
    else:
        r = 2.0 ** (float(semitones) / 12.0 + float(cents) / 1200.0)
    if not r > 0:
        raise ValueError("音程比值必须 > 0")
    return r


def transposed(ratio=None, *, semitones: float = 0.0, cents: float = 0.0,
               pure: str | None = None):
    """装饰器：给「第一个参数是 Score 的构建函数」整块移调。

        @transposed(3/2)            # 或 @transposed(pure="P5") / @transposed(semitones=7)
        def build_part(m): ...

    装饰后调用 build_part(m) 等同于 with m.transpose(...): build_part(m)；
    构建代码（note / layer / set ...）本身不用改。
    """
    r = interval_ratio(ratio, semitones=semitones, cents=cents, pure=pure)

    def deco(fn):
        @functools.wraps(fn)
        def wrapper(m, *args, **kwargs):
            with m.transpose(r):
                return fn(m, *args, **kwargs)
        return wrapper
    return deco


# ----------------------------------------------------------------------------
# 事件
# ----------------------------------------------------------------------------
@dataclass(frozen=True)
class Event:
    t_on: float    # 秒
    t_off: float   # 秒（>= t_on）
    note: float    # 浮点 MIDI；to_midi 时四舍五入到整数
    vel: int       # 1..127


@dataclass(frozen=True)
class _SegInfo:
    kind: str
    t0: float
    t1: float
    n: int


@dataclass(frozen=True)
class Section:
    """set() 定义的一个音乐段（默认一小节；bars>1 时为多小节）。"""
    index: int
    dpm: float        # 每小节时长（秒）
    beats: int        # 每小节拍数（拍号分子）
    beat_unit: int    # 以几分音符为一拍（拍号分母：4=四分音符）
    bars: int         # 小节数
    start: float      # 起始时间（秒）
    beat_s: float     # 每拍时长（秒）= dpm / beats
    end: float        # 结束时间（秒）= start + dpm * bars
    vel: float | None = None

    @property
    def total_beats(self) -> float:
        return self.beats * self.bars


# ----------------------------------------------------------------------------
# 乐谱（事件序列）构建器
# ----------------------------------------------------------------------------
class Score:
    """一条「只弹一个音、改变每秒次数」的时间线。

    所有段落方法都返回 self，可链式调用。没给 at 时自动接在上一段结束处。
    """

    def __init__(self, base="E6", gate_ms: float = 180.0, duty: float = 0.38,
                 ppq: int = 9600, bpm: float = 240.0, program: int = 0,
                 vel: float = 72.0):
        # base 可为音名 / MIDI 编号 / 频率字符串 "440Hz"（见 note_to_midi）
        self.base = note_to_midi(base)
        if self.base <= 0 or self.base > 127:
            raise ValueError("base 超出 MIDI 0..127 范围")
        self.gate_ms = float(gate_ms)
        # duty: 重复率超过 1/(duty*gate) 后，门限自动缩短到 duty/R（占空比上限）。
        # 0.38 意味着每个脉冲只占周期的 38%，剩余 62% 是间隙——这是让
        # 重复音高（sideband）清晰的关键；接近 1.0 会糊成连续音。
        self.duty = float(duty)
        self.ppq = int(ppq)
        self.bpm = float(bpm)
        self.program = program
        # 全局默认力度（MIDI 1..127）；各方法的 vel / note() 的 amplitude 可覆盖
        self.vel = float(max(1.0, min(127.0, float(vel))))
        self.events: list[Event] = []
        self.t = 0.0
        self.sections: list[Section] = []
        self._segments: list[_SegInfo] = []
        self._music_notes = 0
        # 移调比例（默认 1.0；with m.transpose(ratio) 内创建的记谱事件按此缩放）
        self._transpose = 1.0

    @classmethod
    def from_freq(cls, freq: float, **kwargs) -> "Score":
        """用指定基频 (Hz) 创建 Score，例如 Score.from_freq(440.0)。"""
        freq = float(freq)
        if freq <= 0:
            raise ValueError("freq 必须 > 0")
        kwargs.pop("base", None)
        s = cls(**kwargs)
        s.base = hz_to_midi(freq)
        return s

    # ---- 基础属性 ---------------------------------------------------------
    @property
    def base_hz(self) -> float:
        return midi_to_hz(self.base)

    def duration(self) -> float:
        """总时长（秒），包含尾休止与最后一个段的完整小节。"""
        end = max((e.t_off for e in self.events), default=0.0)
        if self.sections:
            end = max(end, self.sections[-1].end)
        return max(self.t, end)

    def __len__(self) -> int:
        return len(self.events)

    @contextmanager
    def transpose(self, ratio=None, *, semitones: float = 0.0, cents: float = 0.0,
                  pure: str | None = None):
        """整块移调上下文：块内新建的事件按比例缩放音高/速率，时间完全不动。

            with m.transpose(3/2):          # 上纯五度（纯律）；A 小 → E 小
                build_part(m)
            with m.transpose(semitones=7):  # 十二平均律升 7 个半音
            with m.transpose(pure="P5"):    # 纯律音程名
        可嵌套（比例相乘）；退出时自动还原。移调在生成期生效：
        frequency/rate 与 basicfrequency/key/base 一起缩放，所以重复层的
        脉冲网格 1/R 与门限 duty/R 自动重算、占空比保持；duty/shape 等不受影响。
        """
        r = interval_ratio(ratio, semitones=semitones, cents=cents, pure=pure)
        old = self._transpose
        self._transpose = old * r
        try:
            yield self
        finally:
            self._transpose = old

    def _scale_midi(self, midi: float) -> float:
        """把浮点 MIDI 音高按当前移调比例缩放（乘 ratio ≡ 加 12·log2(ratio)）。"""
        if self._transpose == 1.0:
            return float(midi)
        return float(midi) + 12.0 * math.log2(self._transpose)

    # ---- 内部工具 ---------------------------------------------------------
    @staticmethod
    def _vel_at(vel, u: float) -> int:
        if isinstance(vel, (tuple, list)):
            v = float(vel[0]) + (float(vel[1]) - float(vel[0])) * u
        else:
            v = float(vel)
        return int(max(1, min(127, round(v))))

    def _emit(self, t_on: float, gate_s: float, note: float, vel: int) -> None:
        gate_s = max(0.0002, float(gate_s))
        self.events.append(Event(float(t_on), float(t_on + gate_s), float(note),
                                 int(max(1, min(127, int(vel))))))

    @staticmethod
    def _rate_of(rate, divisor, base_midi: float) -> float:
        if (rate is None) == (divisor is None):
            raise ValueError("rate 与 divisor 必须且只能给一个")
        if divisor is not None:
            divisor = float(divisor)
            if divisor <= 0:
                raise ValueError("divisor 必须 > 0")
            return midi_to_hz(base_midi) / divisor
        rate = float(rate)
        if rate <= 0:
            raise ValueError("rate 必须 > 0")
        return rate

    def _gate_nominal(self, gate_ms) -> float:
        g = self.gate_ms if gate_ms is None else float(gate_ms)
        if g <= 0:
            raise ValueError("gate_ms 必须 > 0")
        return g / 1000.0

    def _resolve_at(self, at) -> float:
        """把 at 解析成绝对秒：None=当前光标；数值=秒；(段号, 拍)=段内绝对时间。"""
        if at is None:
            return self.t
        if isinstance(at, (tuple, list)):
            if len(at) != 2:
                raise ValueError("at=(段号, 拍) 需要两个元素")
            if not self.sections:
                raise ValueError("还没有音乐段，不能用 at=(段号, 拍)")
            si = int(at[0])
            if si < 0:
                si += len(self.sections)
            if not (0 <= si < len(self.sections)):
                raise ValueError(f"段号超出范围: {at[0]}（共有 {len(self.sections)} 段）")
            sec = self.sections[si]
            return sec.start + float(at[1]) * sec.beat_s
        return float(at)

    # ---- 段落方法 ---------------------------------------------------------
    def rest(self, duration: float) -> "Score":
        """休止 duration 秒（只移动光标，不发声）。"""
        if duration < 0:
            raise ValueError("duration 不能为负")
        self.t += float(duration)
        return self

    def strike(self, vel=None, gate_ms=None, base=None, at=None,
               overlay: bool = False) -> "Score":
        """在光标处弹一次（单个音）。光标前进 gate 时长。vel=None 用全局力度。

        at      : 绝对秒，或 (段号, 段内拍) 可把单音放进 set() 定义的段里
        overlay : True 时不移动光标（与 set/note 或已有时间线叠加）
        """
        base_m = self._scale_midi(self.base if base is None else note_to_midi(base))
        start = self._resolve_at(at)
        gate_s = self._gate_nominal(gate_ms)
        v = self._vel_at(self.vel if vel is None else vel, 0.0)
        self._emit(start, gate_s, base_m, v)
        if not overlay:
            self.t = start + gate_s
        self._segments.append(_SegInfo("strike", start, start + gate_s, 1))
        return self

    def hold(self, duration: float, rate=None, divisor=None, *,
             vel=None, gate_ms=None, base=None, at=None,
             overlay: bool = False) -> "Score":
        """以恒定速率重复 duration 秒。

        rate    : 每秒弹多少次（如 440）
        divisor : 次谐波序号 n，rate = base_hz / n（如 base=E6 时 n=3 → 439.5/s）
        两者二选一。vel 可为整数或 (v0, v1)，None 用全局默认力度。
        at      : 绝对秒，或 (段号, 段内拍)；配合 overlay=True 可直接叠进音乐段
        overlay : True 时不移动光标（与 set/note 或其他层叠加）
        """
        duration = float(duration)
        if duration <= 0:
            raise ValueError("duration 必须 > 0")
        base_m = self._scale_midi(self.base if base is None else note_to_midi(base))
        if rate is not None:
            rate = float(rate) * self._transpose
        R = self._rate_of(rate, divisor, base_m)
        vel = self.vel if vel is None else vel
        start = self._resolve_at(at)
        if not overlay:
            self.t = start + duration

        gate_s = min(self._gate_nominal(gate_ms), self.duty / R)
        count = int(math.ceil(duration * R - 1e-9))
        n_emit = 0
        for n in range(max(count, 0)):
            t = n / R
            if t >= duration - 1e-12:
                break
            u = t / duration
            self._emit(start + t, gate_s, base_m, self._vel_at(vel, u))
            n_emit += 1
        self._segments.append(_SegInfo(f"hold R={R:.3f}/s n={divisor if divisor else '-'}",
                                       start, start + duration, n_emit))
        return self

    def ramp(self, duration: float, rate0=None, rate1=None,
             divisor0=None, divisor1=None, *, curve: str = "exp",
             vel=None, gate_ms=None, base=None, at=None,
             overlay: bool = False) -> "Score":
        """速率连续变化（= 虚拟音高滑奏 / 加速减速）。

        rate0/rate1 或 divisor0/divisor1 给出两端；curve="exp"（指数，推荐，
        听感上音高匀速滑动）或 "lin"（线性）。事件严格按速率积分的反函数
        求解，不是简单等间隔，所以渐变过程均匀。

        叠加到 set/note 的音乐段里：
            sec = m.set(2.5, 4, 4); m.note(sec, ...)
            m.ramp(2.5, rate0=55, rate1=660, at=(sec, 0.0), overlay=True)
        at      : 绝对秒，或 (段号, 段内拍)；默认当前光标
        overlay : True 时不移动光标（段光标保持原样，后续 set/note 不受影响）
        """
        duration = float(duration)
        if duration <= 0:
            raise ValueError("duration 必须 > 0")
        base_m = self._scale_midi(self.base if base is None else note_to_midi(base))
        if rate0 is not None:
            rate0 = float(rate0) * self._transpose
        if rate1 is not None:
            rate1 = float(rate1) * self._transpose
        r0 = self._rate_of(rate0, divisor0, base_m)
        r1 = self._rate_of(rate1, divisor1, base_m)
        vel = self.vel if vel is None else vel
        start = self._resolve_at(at)
        if not overlay:
            self.t = start + duration

        gate_nom = self._gate_nominal(gate_ms)
        T = duration
        use_exp = (curve == "exp") and abs(math.log(r1 / r0)) > 1e-9

        if use_exp:
            g = math.log(r1 / r0) / T
            total = r0 * math.expm1(g * T) / g
        else:
            g = 0.0
            total = T * (r0 + r1) / 2.0

        def time_at(k: int) -> float:
            if use_exp:
                return math.log1p(g * k / r0) / g
            # 线性速率：解 r0*t + (r1-r0)*t^2/(2T) = k，取数值稳定形式
            disc = max(0.0, r0 * r0 + 2.0 * (r1 - r0) * k / T)
            return 2.0 * k / (r0 + math.sqrt(disc))

        def rate_at(t: float) -> float:
            if use_exp:
                return r0 * math.exp(g * t)
            return r0 + (r1 - r0) * t / T

        K = int(math.floor(total + 1e-9))
        n_emit = 0
        for k in range(0, K + 1):
            t = 0.0 if k == 0 else time_at(k)
            if t >= T - 1e-12:
                continue
            if t < 0:
                continue
            r_t = rate_at(t)
            gate_s = min(gate_nom, self.duty / r_t)
            self._emit(start + t, gate_s, base_m, self._vel_at(vel, t / T))
            n_emit += 1
        kind = "exp" if use_exp else "lin"
        self._segments.append(_SegInfo(f"ramp {kind} {r0:.2f}->{r1:.2f}/s",
                                       start, start + duration, n_emit))
        return self

    def gliss(self, duration: float, rate0: float, rate1: float, **kw) -> "Score":
        """ramp 的别名：用重复速率做出的音高滑奏。"""
        return self.ramp(duration, rate0=rate0, rate1=rate1, **kw)

    def add_event(self, t_on: float, t_off: float, note=None, vel=None) -> "Score":
        """直接放入一个原始事件（秒），不移动光标。note 可为音名/MIDI/"440Hz"。"""
        if t_off <= t_on:
            raise ValueError("t_off 必须大于 t_on")
        note_m = self._scale_midi(self.base if note is None else note_to_midi(note))
        v = self._vel_at(self.vel if vel is None else vel, 0.0)
        self.events.append(Event(float(t_on), float(t_off), note_m, v))
        return self

    # ---- 音乐化记谱：小节 / 拍 / 音符时值 / 多声部 ------------------------
    def set(self, DPM: float, beats: int = 4, beat_unit: int = 4, *,
            bars: int = 1, vel=None) -> int:
        """定义一个新的音乐段（默认一小节），返回段编号（从 0 起）。

        DPM       : 每小节时长（秒）。每拍秒数 = DPM / beats。
                    例：DPM=2.0, beats=4 → 每拍 0.5s = 120 BPM。
        beats     : 每小节拍数（4/4 的分子；3/4 填 3；6/8 填 6）
        beat_unit : 以几分音符为一拍（4=四分音符，8=八分音符…）
        bars      : 该段包含的小节数（默认 1）；段总长 = DPM * bars
        vel       : 该段默认 MIDI 力度（可选，note() 未给 amplitude 时使用）

        新段自动接在上一段结束处（第一段接在当前光标时间之后）。
        返回段编号，供 note(startsectionNum, ...) 使用。
        """
        DPM = float(DPM)
        beats = int(beats)
        beat_unit = int(beat_unit)
        bars = int(bars)
        if DPM <= 0:
            raise ValueError("DPM（每小节秒数）必须 > 0")
        if beats <= 0:
            raise ValueError("beats（每小节拍数）必须 > 0")
        if beat_unit not in (1, 2, 4, 8, 16, 32):
            raise ValueError("beat_unit 必须为 1/2/4/8/16/32（几分音符为一拍）")
        if bars <= 0:
            raise ValueError("bars 必须 > 0")
        if vel is not None:
            vel = float(max(1.0, min(127.0, float(vel))))
        idx = self.sections.__len__()
        start = self.t
        beat_s = DPM / beats
        end = start + DPM * bars
        self.sections.append(Section(idx, DPM, beats, beat_unit, bars,
                                     start, beat_s, end, vel))
        self.t = end
        return idx

    @staticmethod
    def _hz_arg(x):
        """note() 的 frequency/basicfrequency 解析：数值按 Hz；字符串可为音名/Hz。"""
        if x is None:
            return None
        if isinstance(x, (int, float)) and not isinstance(x, bool):
            f = float(x)
        else:
            sx = str(x).strip()
            mh = _HZ_RE.match(sx)
            if mh:
                f = float(mh.group(1))
            else:
                try:
                    f = float(sx)          # 纯数字字符串也按 Hz
                except ValueError:
                    f = pitch_to_freq(sx)  # 音名 → 十二平均律 Hz
        if f <= 0:
            raise ValueError("frequency/basicfrequency 必须 > 0")
        return f

    def note(self, startsectionNum: int, startbeat: float, len: float,
             amplitude=0.8, frequency=None, basicfrequency=None, *,
             vel=None, gate_ms=None, duty=None) -> "Score":
        """在一个音乐段里记一个音符或一层重复音色；可与其他 note 同时发声。

        startsectionNum : set() 返回的段编号
        startbeat       : 段内起始拍（可为小数，如 0.5；0 = 段起点）
        len             : 音符时值 1=全音符, 2=二分, 4=四分, 8=八分, 16=十六分…
                          时值（拍）= beat_unit / len；时值（秒）= 拍数 * 每拍秒数
        amplitude       : 力度/幅值；0~1 归一化映射到 MIDI 力度，>1 视为 MIDI 力度，
                          <=0 为休止（不产生事件）。vel 显式给出时优先于 amplitude。
                          可为序列如 (0.50, 0.05)：整段音符时值内均匀分段线性插值，
                          两个值 = 渐弱/渐强，三个值 = 先强后弱等；重复层按每个脉冲
                          所在进度 u=t/时值 取力度。普通单音只有一个 MIDI 力度，
                          不支持序列渐变（会报错）；请用重复层或拆成多个音。
        frequency       : 频率 Hz 或音名（"A4"）。
                          只给 frequency：普通单音，音高 = frequency。
        basicfrequency  : 基频 Hz 或音名。
                          只给 basicfrequency：普通单音，音高 = basicfrequency。
                          两者都给且不相等：以 basicfrequency 为击键音高，每秒
                          frequency 次重复（repetition pitch，虚拟音高 ≈ frequency），
                          整段音符时值内持续。
        说明：to_wav 支持任意频率（亚音分）；to_midi 会将击键音高四舍五入到最近半音。
        不移动光标；同一时刻/任意重叠的多次 note 调用自动叠加成多声部。
        """
        nsec = self.sections.__len__()
        if nsec == 0:
            raise ValueError("还没有音乐段，请先调用 set(DPM, beats, beat_unit)")
        si = int(startsectionNum)
        if si < 0:
            si += nsec
        if not (0 <= si < nsec):
            raise ValueError(f"startsectionNum 超出范围: {startsectionNum}（共有 {nsec} 段）")
        sec = self.sections[si]
        startbeat = float(startbeat)
        #if startbeat < 0:
            #raise ValueError("startbeat 不能为负")
        note_len = float(len)
        if note_len <= 0:
            raise ValueError("len（音符时值）必须 > 0")
        if duty is not None:
            duty = float(duty)
            if not (0 < duty <= 0.95):
                raise ValueError("duty 必须在 (0, 0.95] 内")

        dur_beats = sec.beat_unit / note_len          # 拍数
        dur_s = dur_beats * sec.beat_s                # 秒
        t_on = sec.start + startbeat * sec.beat_s

        # 力度：vel 优先；否则 amplitude（标量或序列；None 回退到段/全局默认力度）
        amp_spec = None
        v_const = None
        if vel is not None:
            v_const = int(max(1, min(127, round(float(vel)))))
        else:
            amp = amplitude
            if amp is None:
                amp = sec.vel if sec.vel is not None else self.vel
            if isinstance(amp, (tuple, list)):
                amp_spec = [float(x) for x in amp]
                if not amp_spec:
                    raise ValueError("amplitude 序列不能为空")
                v_const = amp_to_vel(amp_spec[0])
            else:
                v_const = amp_to_vel(amp)
        if v_const is None:
            v_const = 0

        f_hz = self._hz_arg(frequency)
        b_hz = self._hz_arg(basicfrequency)
        tp = self._transpose
        if tp != 1.0:
            # 频率/速率同步乘移调比例：重复层 R、key、门限 duty/R 一起缩放，
            # 占空比与 key/rate 关系保持不变（事后改 note 做不到这一层）。
            if f_hz is not None:
                f_hz *= tp
            if b_hz is not None:
                b_hz *= tp

        # 普通单音：没有 basicfrequency，或两者相等（虚拟音高 = 击键音高）
        is_single = (b_hz is None) or (f_hz is None) or                     math.isclose(f_hz, b_hz, rel_tol=1e-6, abs_tol=1e-9)
        if is_single:
            if amp_spec is not None and max(amp_spec) != min(amp_spec):
                raise ValueError(
                    "普通单音只有一个 MIDI 力度，不支持 amplitude 序列渐变；"
                    "渐弱请用重复层（同时给 frequency 和 basicfrequency 且不相等），"
                    "或把音符拆成多个逐渐变弱的音")
            if v_const <= 0:
                return self
            target_hz = f_hz if f_hz is not None else (b_hz if b_hz is not None
                                                       else self.base_hz * tp)
            note_m = hz_to_midi(target_hz)
            gate_s = dur_s if gate_ms is None else float(gate_ms) / 1000.0
            if gate_s <= 0:
                raise ValueError("gate_ms 必须 > 0")
            self._emit(t_on, gate_s, note_m, v_const)
            self._music_notes += 1
            return self

        # 重复音色层：击键 basicfrequency (Hz)，每秒 frequency 次
        R = float(f_hz)
        key_midi = hz_to_midi(b_hz)
        duty_eff = self.duty if duty is None else duty
        gate_s = min(self._gate_nominal(gate_ms), duty_eff / R)
        count = int(math.ceil(dur_s * R - 1e-9))
        n_emit = 0
        for n in range(max(count, 0)):
            t = n / R
            if t >= dur_s - 1e-12:
                break
            if amp_spec is None:
                v = v_const
            else:
                u = 0.0 if dur_s <= 0 else t / dur_s
                v = amp_to_vel(_amp_at(amp_spec, u))
            if v <= 0:
                continue
            self._emit(t_on + t, gate_s, key_midi, v)
            n_emit += 1
        self._music_notes += 1
        return self

    # ---- 信息与表格 -------------------------------------------------------
    def subharmonic_table(self, divisors=range(2, 17), base=None):
        """返回 [(n, rate_hz, 最近音名, 偏差音分), ...]：base/n 的虚拟音高表。"""
        bm = self.base if base is None else note_to_midi(base)
        f = midi_to_hz(bm)
        rows = []
        for n in divisors:
            R = f / n
            m = hz_to_midi(R)
            near = int(round(m))
            cents = (m - near) * 100.0
            rows.append((n, R, f"{_PITCH_NAMES[near % 12]}{near // 12 - 1}", cents))
        return rows

    def print_subharmonic_table(self, divisors=range(2, 17), base=None) -> None:
        bm = self.base if base is None else note_to_midi(base)
        print(f"base = {midi_to_name(bm)} (MIDI {bm:.2f}, {midi_to_hz(bm):.2f} Hz)")
        print(f"{'n':>3} {'rate(次/秒)':>12} {'虚拟音':>6} {'偏差':>8}")
        for n, R, name, cents in self.subharmonic_table(divisors, base):
            print(f"{n:>3} {R:>12.2f} {name:>6} {cents:>+7.1f}¢")

    def summary(self) -> str:
        """文字摘要：时长、事件数、分段列表。"""
        lines = [
            f"Score(base={midi_to_name(self.base)}, MIDI {self.base:.2f}, "
            f"{self.base_hz:.2f} Hz)",
            f"  duration = {self.duration():.2f} s, events = {len(self.events)}, "
            f"ppq = {self.ppq}, bpm = {self.bpm:g} (tick = {1e3 * 60 / (self.ppq * self.bpm):.4f} ms)",
        ]
        if self.sections:
            lines.append(f"  sections = {len(self.sections)}, note() calls = {self._music_notes}")
            for sec in self.sections:
                vtxt = f", vel={sec.vel:g}" if sec.vel is not None else ""
                lines.append(
                    f"    section[{sec.index}] {sec.start:6.2f}–{sec.end:6.2f}s  "
                    f"{sec.beats}/{sec.beat_unit} × {sec.bars} bar(s)  "
                    f"DPM={sec.dpm:g}s  beat={sec.beat_s * 1000:.1f}ms{vtxt}")
        for i, seg in enumerate(self._segments, 1):
            lines.append(f"  [{i:>2}] {seg.t0:7.2f}–{seg.t1:7.2f}s  {seg.n:>6} events  {seg.kind}")
        return "\n".join(lines)

    # ---- 事件导出 ---------------------------------------------------------
    def to_events(self):
        """按时间排序的 [(t_on, t_off, note_midi, vel), ...]。"""
        return [(e.t_on, e.t_off, e.note, e.vel)
                for e in sorted(self.events, key=lambda e: (e.t_on, e.t_off))]

    def to_csv(self, path) -> None:
        """事件表 CSV。rate 列是 1/与前一个事件的时间差，便于检查实际速率。"""
        evs = sorted(self.events, key=lambda e: e.t_on)
        prev = None
        with open(path, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f)
            w.writerow(["index", "t_on_s", "t_off_s", "gate_ms", "note_midi",
                        "note_name", "freq_hz", "vel", "local_rate_per_s"])
            for i, e in enumerate(evs):
                local_rate = (1.0 / (e.t_on - prev)) if (prev is not None and e.t_on > prev) else ""
                w.writerow([i, f"{e.t_on:.6f}", f"{e.t_off:.6f}",
                            f"{(e.t_off - e.t_on) * 1000:.3f}", f"{e.note:.2f}",
                            midi_to_name(e.note), f"{midi_to_hz(e.note):.2f}", e.vel,
                            f"{local_rate:.3f}" if local_rate != "" else ""])
                prev = e.t_on

    # ---- MIDI 导出（零依赖） ---------------------------------------------
    def to_midi(self, path, ppq=None, bpm=None, program=None, channel: int = 0) -> None:
        """写出标准 MIDI 文件（format 0，单轨）。

        支持多声部：同一音高若在时间上重叠，会自动分配到不同 MIDI 通道
        （跳过通道 10 / 索引 9 的鼓通道，共 15 个可用通道），不会互相截断。
        音高按最近半音写成整数（非十二平均律频率请在 to_wav 里听或自行加弯音）。
        时间精度由 Tempo 决定：默认 ppq=9600、bpm=240 → 38400 tick/秒
        （每 tick 26 µs）。440 次/秒的周期是 2273 µs = 87.27 tick，四舍五入
        抖动 < 0.6%。需要更细可把 bpm 提到 480~960（部分 DAW 上限 300）或
        ppq 提到 19200；先确认音源/DAW 接受该速度值。
        导入 DAW 时请选择“使用文件内的 Tempo/节拍”，不要按工程当前速度硬对齐。
        """
        ppq = self.ppq if ppq is None else int(ppq)
        bpm = self.bpm if bpm is None else float(bpm)
        program = self.program if program is None else program
        base_ch = int(channel) & 0x0F
        tps = ppq * bpm / 60.0
        # 可用通道：首选 channel，其余 0..15 中跳过鼓通道 9
        channels = [base_ch] + [c for c in range(16) if c != base_ch and c != 9]
        last_off = {c: {} for c in channels}   # 每通道每音高上次 note-off 的 tick
        used: list[int] = []
        msgs = []  # (tick, order, bytes): order 0=note-off 先于 1=note-on

        for ev in sorted(self.events, key=lambda e: (e.t_on, e.t_off, e.note)):
            on = int(round(ev.t_on * tps))
            off = max(on + 1, int(round(ev.t_off * tps)))
            note = int(max(0, min(127, round(ev.note))))
            vel = int(max(1, min(127, ev.vel)))
            chosen = None
            for c in channels:
                if last_off[c].get(note, -1) <= on:
                    chosen = c
                    break
            if chosen is None:
                raise RuntimeError("同一音高同时重叠超过 15 层，MIDI 通道不够用；请错开或拆分")
            last_off[chosen][note] = off
            if chosen not in used:
                used.append(chosen)
            msgs.append((on, 1, bytes((0x90 | chosen, note, vel))))
            msgs.append((off, 0, bytes((0x80 | chosen, note, 0))))
        msgs.sort(key=lambda x: (x[0], x[1]))

        track = bytearray()

        def put(delta: int, data: bytes) -> None:
            track.extend(_vlq(delta))
            track.extend(data)

        tempo_us = int(round(60_000_000.0 / bpm))
        put(0, b"\xff\x51\x03" + tempo_us.to_bytes(3, "big"))   # Set Tempo
        put(0, b"\xff\x58\x04\x04\x02\x18\x08")                # 4/4
        if program is not None:
            for c in used:
                put(0, bytes((0xC0 | c, int(program) & 0x7F)))
        prev = 0
        for tick, _order, data in msgs:
            put(tick - prev, data)
            prev = tick
        put(0, b"\xff\x2f\x00")                                # End of Track

        header = b"MThd" + struct.pack(">IHHH", 6, 0, 1, ppq)
        body = b"MTrk" + struct.pack(">I", len(track)) + bytes(track)
        Path(path).write_bytes(header + body)

    # ---- 实时 MIDI 播放（可选，依赖 mido） --------------------------------
    def play_live(self, port=None, lead_s: float = 0.5):
        """实时发送到 MIDI 端口（需要 `pip install mido` 及系统 MIDI 输出）。

        支持多声部（同一音高重叠会分到不同通道，共 15 个可用通道）。
        注意：Python 循环 + MIDI 端口抖动通常在 0.1–1 ms 量级，对 >100 次/秒
        的段落会明显破坏虚拟音高与融合感；只适合低速试听或验证音源。
        正式作品请用 to_midi() 给 DAW/软音源离线渲染，或使用音频时钟的
        SuperCollider / Csound / Pure Data 调度（建议用 to_csv() 导出事件）。
        """
        try:
            import mido  # type: ignore
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError("play_live 需要 mido：pip install mido") from exc

        out = mido.open_output(port) if port else mido.open_output()
        channels = [0] + [c for c in range(1, 16) if c != 9]
        last_off = {c: {} for c in channels}
        timeline = []
        for ev in sorted(self.events, key=lambda e: (e.t_on, e.t_off, e.note)):
            note = int(max(0, min(127, round(ev.note))))
            vel = int(max(1, min(127, ev.vel)))
            chosen = None
            for c in channels:
                if last_off[c].get(note, -1.0) <= ev.t_on + 1e-12:
                    chosen = c
                    break
            if chosen is None:
                raise RuntimeError("同一音高同时重叠超过 15 层，MIDI 通道不够用")
            last_off[chosen][note] = ev.t_off
            timeline.append((ev.t_on, 1, chosen, note, vel))
            timeline.append((ev.t_off, 0, chosen, note, 0))
        timeline.sort(key=lambda x: (x[0], x[1]))

        t0 = time.perf_counter() + lead_s
        for t, kind, ch, note, vel in timeline:
            target = t0 + t
            while True:
                rem = target - time.perf_counter()
                if rem <= 0:
                    break
                if rem > 0.0015:
                    time.sleep(rem - 0.001)
            out.send(mido.Message("note_on" if kind else "note_off",
                                  channel=ch, note=note, velocity=vel))
        return out

    # ---- 自带粗略试听合成（可选，依赖 numpy） -----------------------------
    def to_audio(self, sr: int = 48000, release_ms: float = 1.5,
                 attack_ms: float = 0.35, brightness: float = 1.0,
                 noise: float = 0.3, seed: int = 7):
        """渲染 dry 单声道 float32 numpy 数组（未归一化，长度 = duration + 0.65s）。

        给 to_wav 及自己的后处理用；需要 numpy。"""
        try:
            import numpy as np
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError("to_audio/to_wav 需要 numpy：pip install numpy") from exc
        if not self.events:
            raise ValueError("没有事件可渲染")
        rel_fast = max(0.001, release_ms / 1000.0)
        atk_s = max(0.00005, attack_ms / 1000.0)
        tail_s = 0.65
        total_s = self.duration() + tail_s
        buf = np.zeros(int(total_s * sr) + 1, dtype=np.float32)
        rng = np.random.default_rng(seed)

        for ev in sorted(self.events, key=lambda e: e.t_on):
            gate_s = ev.t_off - ev.t_on
            # 短脉冲（高速段）用很短的 release 制造间隙；长音（慢速段）用
            # 接近真实制音器的较长释放，避免硬切出咔哒声。
            if gate_s < 0.02:
                rel_ev = rel_fast
            else:
                rel_ev = max(rel_fast, min(0.08, gate_s * 0.3))
            arr = _synth_event_np(ev.note, ev.vel, gate_s, sr, rng,
                                  rel_ev, atk_s, brightness, noise, np)
            s0 = int(round(ev.t_on * sr))
            if s0 >= len(buf):
                continue
            m = min(len(arr), len(buf) - s0)
            buf[s0:s0 + m] += arr[:m]
        return buf

    def to_wav(self, path, sr: int = 48000, release_ms: float = 1.5,
               attack_ms: float = 0.35, brightness: float = 1.0,
               noise: float = 0.3, normalize: bool = True,
               target_peak: float = 0.92, soft_clip: bool = True,
               seed: int = 7, stereo: bool = False, reverb: float = 0.0,
               reverb_sec: float = 2.2, fade_in_ms: float = 0.0,
               fade_out_ms: float = 0.0, low_cut_hz: float = 0.0) -> None:
        """用加法合成（带非谐泛音/锤击噪声）渲染一个粗略钢琴预览 WAV。

        这不是“真实软音源”，只用于离线试听和验证频谱（侧带、虚拟音高）。
        真实音色请用 to_midi() 交给 Pianoteq / Kontakt / Garritan 等渲染，
        或把本函数当 dry 预览，再用 DAW 做空间/母带。

        基础参数：
          release_ms : 短脉冲（<20ms 门限）松键后的衰减时间常数，默认 1.5ms；
                       长音自动改用较慢释放（gate*0.3，上限 80ms）避免硬切。
          attack_ms / brightness / noise : 起音时间、高频亮度、锤击噪声比例。
        纯 WAVE 后期（默认全关，保持与旧版本逐样本一致）：
          stereo      : True 输出双声道（干声居中）
          reverb      : 混响湿声比例（0~1，如 0.22）；与 stereo 搭配空间感最好
          reverb_sec  : 混响衰减到约 -60dB 的时间（秒），默认 2.2
          low_cut_hz  : 低切高通截止频率（Hz），0=不切
          fade_in_ms / fade_out_ms : 整段开头/结尾余弦淡入淡出（毫秒）
        """
        try:
            import numpy as np
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError("to_wav 需要 numpy：pip install numpy") from exc

        buf = self.to_audio(sr=sr, release_ms=release_ms, attack_ms=attack_ms,
                            brightness=brightness, noise=noise, seed=seed)
        if low_cut_hz and low_cut_hz > 0:
            buf = _low_cut_np(buf, sr, float(low_cut_hz), np)

        # 干声（居中）
        if stereo or reverb > 0:
            L = buf
            R = buf
            if reverb > 0:
                ir_l, ir_r = _make_reverb_ir(sr, float(reverb_sec), seed + 101, np)
                wet_l = _fft_convolve(buf, ir_l, np)
                wet_r = _fft_convolve(buf, ir_r, np)
                n = max(len(buf), len(wet_l), len(wet_r))
                dry = np.zeros(n, dtype=np.float32)
                dry[:len(buf)] = buf
                wl = np.zeros(n, dtype=np.float32)
                wr = np.zeros(n, dtype=np.float32)
                wl[:len(wet_l)] = wet_l
                wr[:len(wet_r)] = wet_r
                L = dry + np.float32(reverb) * wl
                R = dry + np.float32(reverb) * wr
        else:
            L = buf
            R = buf

        if fade_in_ms and fade_in_ms > 0:
            n = min(len(L), int(fade_in_ms * sr / 1000.0))
            if n > 1:
                r = (0.5 - 0.5 * np.cos(np.pi * np.arange(n, dtype=np.float32) / (n - 1))).astype(np.float32)
                if stereo:
                    L[:n] *= r
                    R[:n] *= r
                else:
                    L = L.copy(); R = R.copy(); L[:n] *= r; R[:n] *= r
        if fade_out_ms and fade_out_ms > 0:
            n = min(len(L), int(fade_out_ms * sr / 1000.0))
            if n > 1:
                r = (0.5 + 0.5 * np.cos(np.pi * np.arange(n, dtype=np.float32) / (n - 1))).astype(np.float32)
                if stereo:
                    L = L.copy(); R = R.copy(); L[-n:] *= r; R[-n:] *= r
                else:
                    L = L.copy(); R = R.copy(); L[-n:] *= r; R[-n:] *= r

        peak = max(float(np.max(np.abs(L))), float(np.max(np.abs(R)))) if len(L) else 0.0
        if normalize and peak > 0:
            g = np.float32(target_peak / peak)
            L = L * g; R = R * g
        if soft_clip:
            k = np.float32(1.1)
            L = np.tanh(L * k) / math.tanh(1.1)
            R = np.tanh(R * k) / math.tanh(1.1)

        if stereo:
            pcm = np.stack([L, R], axis=1)
            pcm = np.clip(pcm * 32767.0, -32768, 32767).astype("<i2")
            with wave.open(str(path), "wb") as w:
                w.setnchannels(2); w.setsampwidth(2); w.setframerate(int(sr))
                w.writeframes(pcm.tobytes())
        else:
            mono = L if reverb <= 0 else (L + R) * np.float32(0.5)
            pcm = np.clip(mono * 32767.0, -32768, 32767).astype("<i2")
            with wave.open(str(path), "wb") as w:
                w.setnchannels(1); w.setsampwidth(2); w.setframerate(int(sr))
                w.writeframes(pcm.tobytes())


# ----------------------------------------------------------------------------
# 内部：MIDI 可变长度量
# ----------------------------------------------------------------------------
def _vlq(n: int) -> bytes:
    n = int(n)
    if n < 0:
        raise ValueError("delta time 不能为负")
    out = [n & 0x7F]
    n >>= 7
    while n:
        out.append((n & 0x7F) | 0x80)
        n >>= 7
    out.reverse()
    return bytes(out)


# ----------------------------------------------------------------------------
# 内部：单音粗略钢琴合成（numpy）
# ----------------------------------------------------------------------------
def _synth_event_np(note: float, vel: int, gate_s: float, sr: int, rng,
                    rel_s: float, atk_s: float, brightness: float,
                    noise_amt: float, np):
    """返回一个事件的单声道 float32 波形（包含 gate 后的 release 尾巴）。"""
    f0 = midi_to_hz(note)
    v = max(1, min(127, int(vel))) / 127.0
    # 钢琴弦非谐性：高音区 B 增大
    B = 0.0004 * 2.0 ** ((note - 60.0) * 0.0967)
    total = gate_s + rel_s * 7.0
    n = max(16, int(total * sr))
    t = np.arange(n, dtype=np.float32) / np.float32(sr)
    out = np.zeros(n, dtype=np.float32)

    # 力度越大越亮：高频滚降指数 alpha 越小
    alpha = (2.6 - 1.7 * v) / max(0.2, brightness)
    tau0 = 1.2 * 2.0 ** (-(note - 60.0) / 26.0) * (0.8 + 0.5 * v)

    # 同一琴键的泛音相位固定（模拟采样器每次从样本相位 0 重新触发），
    # 这样周期性重复时脉冲之间保持相干，虚拟音高的边带才会干净；
    # 相位若每个事件都随机，高频泛音会互相抵消成噪声。
    pr = np.random.default_rng(12345 + int(round(note * 100)))

    k = 1
    while k <= 24:
        fk = k * f0 * math.sqrt(1.0 + B * k * k)
        if fk >= min(0.45 * sr, 19000.0):
            break
        amp = (k ** (-alpha)) * math.exp(-0.10 * (k - 1) * (1.0 - 0.55 * v))
        tau = tau0 / (1.0 + 0.45 * (k - 1))
        phase = float(pr.uniform(0.0, 2.0 * math.pi))
        det = 1.0 + float(pr.normal(0.0, 0.00012))
        out += np.float32(amp) * np.exp(-t / np.float32(tau)).astype(np.float32) \
            * np.sin(np.float32(2.0 * math.pi * fk * det) * t + np.float32(phase)).astype(np.float32)
        k += 1

    # 起音
    out *= (1.0 - np.exp(-t / np.float32(atk_s))).astype(np.float32)

    # 锤击噪声（短促、低通一点的白噪声）。同样按琴键固定波形：重复触发
    # 同一采样时，宽带敲击瞬态也是相干的，是虚拟音高低频分量的主要来源。
    # 必须放在 release 之前，才会被同一个门限截断成脉冲。
    if noise_amt > 0:
        m = min(n, int(0.012 * sr))
        if m > 8:
            tn = np.arange(m, dtype=np.float32) / np.float32(sr)
            nz = pr.standard_normal(m).astype(np.float32)
            ker = np.ones(6, dtype=np.float32) / 6.0
            nz = np.convolve(nz, ker, mode="same").astype(np.float32)
            nz *= np.exp(-tn / np.float32(0.0022)) * (1.0 - np.exp(-tn / np.float32(0.0002)))
            out[:m] += np.float32(noise_amt * (v ** 1.1) * 1.4) * nz

    # 松键后的制音器衰减
    gi = min(n, int(gate_s * sr))
    if gi < n:
        out[gi:] *= np.exp(-(t[gi:] - np.float32(gate_s)) / np.float32(rel_s)).astype(np.float32)

    out *= np.float32((v ** 1.6) * 0.35)
    return out

# ----------------------------------------------------------------------------
# 内部：纯 numpy 混响 / 高切 / 卷积（to_wav 的纯 WAVE 美化工序）
# ----------------------------------------------------------------------------
def _fft_convolve(x, h, np):
    n = len(x) + len(h) - 1
    nfft = 1 << (n - 1).bit_length()
    y = np.fft.irfft(np.fft.rfft(x, nfft) * np.fft.rfft(h, nfft), nfft)
    return y[:n].astype(np.float32)


def _make_reverb_ir(sr: int, seconds: float, seed: int, np):
    """立体声指数衰减噪声脉冲响应（高频阻尼 + 18ms 预延迟），能量归一。"""
    seconds = max(0.1, float(seconds))
    n = int(seconds * sr)
    rng = np.random.default_rng(int(seed))
    t = np.arange(n, dtype=np.float32) / np.float32(sr)
    decay = np.exp(-t / np.float32(seconds / 6.9)).astype(np.float32)
    f = np.fft.rfftfreq(n, 1.0 / sr)
    shape = (1.0 / np.sqrt(1.0 + (f / 3500.0) ** 2)).astype(np.float64)
    pre = int(0.018 * sr)
    out = []
    for _ in range(2):
        w = rng.standard_normal(n).astype(np.float32)
        w = np.fft.irfft(np.fft.rfft(w) * shape, n).astype(np.float32)
        h = w * decay
        h = np.concatenate([np.zeros(pre, dtype=np.float32), h])
        h /= np.float32(np.sqrt(np.sum(h * h)) + 1e-12)
        out.append(h.astype(np.float32))
    return out[0], out[1]


def _low_cut_np(buf, sr: int, fc: float, np):
    """零相位二阶高通（零频严格为 0），用于去掉低频隆隆/直流。"""
    n = len(buf)
    f = np.fft.rfftfreq(n, 1.0 / sr)
    g = (f * f) / (f * f + fc * fc)
    return np.fft.irfft(np.fft.rfft(buf) * g, n).astype(np.float32)
