"""Wire protocol between browser (or benchmark client) and server.

One WebSocket per session. Binary messages carry media, text messages carry
JSON control. All binary headers are little-endian, 16 bytes:

client -> server
  u8  kind        1 = audio (int16 mono 16 kHz), 2 = video (JPEG)
  u8  flags       reserved
  u16 reserved
  u32 seq         per-kind sequence number (gaps = lost frames)
  f64 client_ts   browser performance.now() in ms at capture
  ... payload

server -> client
  u8  kind        17 = audio out (int16 mono)
  u8  flags       bit0 = last chunk of this turn
  u16 reserved
  u32 seq         chunk index within the turn
  u32 turn_id     playback drops chunks whose turn_id is no longer current
  u32 sample_rate
  ... payload
"""
from __future__ import annotations

import struct
from dataclasses import dataclass

KIND_AUDIO_IN = 1
KIND_VIDEO_IN = 2
KIND_AUDIO_OUT = 17

FLAG_LAST = 0x01

_IN = struct.Struct("<BBHId")    # 16 bytes
_OUT = struct.Struct("<BBHIII")  # 16 bytes
HEADER_SIZE = 16
assert _IN.size == HEADER_SIZE and _OUT.size == HEADER_SIZE


class ProtocolError(ValueError):
    pass


@dataclass(slots=True)
class InFrame:
    kind: int
    flags: int
    seq: int
    client_ts: float
    payload: bytes


def encode_in(kind: int, seq: int, client_ts: float, payload: bytes, flags: int = 0) -> bytes:
    return _IN.pack(kind, flags, 0, seq & 0xFFFFFFFF, client_ts) + payload


def decode_in(data: bytes) -> InFrame:
    if len(data) < HEADER_SIZE:
        raise ProtocolError(f"frame too short: {len(data)} bytes")
    kind, flags, _, seq, ts = _IN.unpack_from(data)
    if kind not in (KIND_AUDIO_IN, KIND_VIDEO_IN):
        raise ProtocolError(f"unknown frame kind {kind}")
    payload = bytes(data[HEADER_SIZE:])
    if kind == KIND_AUDIO_IN and len(payload) % 2:
        raise ProtocolError("audio payload must be whole int16 samples")
    return InFrame(kind, flags, seq, ts, payload)


def encode_out(turn_id: int, seq: int, sample_rate: int, pcm16: bytes, last: bool = False) -> bytes:
    return _OUT.pack(KIND_AUDIO_OUT, FLAG_LAST if last else 0, 0, seq, turn_id, sample_rate) + pcm16


def decode_out(data: bytes) -> tuple[int, int, int, int, bytes]:
    kind, flags, _, seq, turn_id, sr = _OUT.unpack_from(data)
    if kind != KIND_AUDIO_OUT:
        raise ProtocolError(f"unexpected kind {kind}")
    return flags, seq, turn_id, sr, bytes(data[HEADER_SIZE:])
