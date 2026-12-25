# Copyright 2026 Mingyu Jeong (rathmango)
# Licensed under the Apache License, Version 2.0.
# Adapted from Hyper Grey's Apache-2.0 factor_rom.py.
"""Reduce switched row fanout by factoring repeated ORs in a hardwired weight ROM."""
from __future__ import annotations

from typing import Iterator, List, Sequence, Tuple

import numpy as np

BANK_WIDTH = 24


def factors(codes: np.ndarray, bits_per_code: int = 8) -> Iterator[Tuple[List[int], int]]:
    """Yield shared row sets and their consumers, then any remaining rows."""
    matrix = (codes.astype(np.int64)[:, :, None] & (1 << np.arange(bits_per_code))) != 0
    bits = np.packbits(matrix.reshape(len(codes), -1), axis=1, bitorder="little")
    masks = [int.from_bytes(row, "little") for row in bits]
    while any(masks):
        i = max(range(len(masks)), key=lambda r: masks[r].bit_count())
        rows = [i]
        common = masks[i]
        while len(rows) < 4:
            j = max(
                range(len(masks)),
                key=lambda r: -1 if r in rows else (masks[r] & common).bit_count(),
            )
            if j in rows:
                break
            shared = masks[j] & common
            n = len(rows)
            if shared.bit_count() < 2 or n * shared.bit_count() < (n - 1) * common.bit_count():
                break
            rows.append(j)
            common = shared
        for row in rows:
            masks[row] ^= common
        yield rows, common


def gate(op: str, args: Sequence[str], name: str) -> str:
    pins = ", ".join(f".{p}({arg})" for p, arg in zip("ABCD", args))
    port = "X" if op == "or" else "Y"
    if not (2 <= len(args) <= 4):
        raise ValueError(f"Unsupported gate arity {len(args)} for {op}")
    return f"  wire {name}; sky130_fd_sc_hd__{op}{len(args)}_1 u_{name} ({pins}, .{port}({name}));"


def tree(inputs: List[str], bit: int) -> Iterator[str]:
    """Balanced alternating NOR/NAND stages finishing at positive polarity."""
    nodes = inputs
    depth = 0
    while len(nodes) > 1:
        cells = (len(nodes) + 3) // 4
        op = "nand" if depth % 2 else "or" if cells == 1 else "nor"
        nxt = []
        for k in range(cells):
            group = nodes[k * len(nodes) // cells : (k + 1) * len(nodes) // cells]
            name = f"t{bit}_{depth}_{k}"
            yield gate(op, group, name)
            nxt.append(name)
        nodes, depth = nxt, depth + 1
    value = nodes[0] if nodes else "1'b0"
    yield f"  assign w[{bit}] = {value};"


def bank_lines(name: str, codes: np.ndarray, na: int, bits_per_code: int = 8) -> Iterator[str]:
    width = bits_per_code * codes.shape[1]
    yield "(* keep_hierarchy *)"
    yield f"module {name}(input wire [{na - 1}:0] ra, input wire [15:0] rb, output wire [{width - 1}:0] w);"
    yield f"  wire [{len(codes) - 1}:0] row;"
    for r in range(len(codes)):
        value = f"ra[{r // 16}] & rb[{r % 16}]" if codes[r].any() else "1'b0"
        yield f"  assign row[{r}] = {value};"
    terms: List[List[str]] = [[] for _ in range(width)]
    used: List[set[int]] = [set() for _ in range(width)]
    yield "`ifdef NEAT_SYNTH"
    for index, (rows, bits) in enumerate(factors(codes, bits_per_code)):
        wires = [f"row[{r}]" for r in rows]
        wire = wires[0]
        if len(rows) > 1:
            wire = f"shared_{index}"
            yield gate("or", wires, wire)
        while bits:
            pos = (bits & -bits).bit_length() - 1
            bits ^= 1 << pos
            terms[pos].append(wire)
            used[pos].update(rows)
    for bit, inputs in enumerate(terms):
        yield from tree(inputs, bit)
    yield "`else"
    for bit in range(width):
        original = np.flatnonzero(codes[:, bit // bits_per_code] & (1 << (bit % bits_per_code)))
        if set(int(x) for x in original) != used[bit]:
            raise ValueError(f"ROM factoring support mismatch in {name} bit {bit}")
        expr = " | ".join(f"row[{r}]" for r in original) or "1'b0"
        yield f"  assign w[{bit}] = {expr};"
    yield "`endif"
    yield "endmodule"


def rom_cells(
    W1: np.ndarray,
    Wr: np.ndarray,
    H: int,
    G: int,
    NG: int,
    n_rows: int,
    na: int,
) -> Tuple[List[str], int]:
    """Combine per-group 24-column factored spiking ROMs using two-part row selectors."""
    lines = ["// Shared decoder and factored spiking ROM weights."]
    instances = []
    nonzero = 0
    for group in range(NG):
        base = group * G
        for offset in range(0, G, BANK_WIDTH):
            lo, hi = base + offset, base + min(offset + BANK_WIDTH, G)
            codes = np.vstack((W1[:, lo:hi], Wr[base : base + G, lo:hi])).astype(np.int64) & 255
            if codes.shape[0] != n_rows:
                raise ValueError(f"Expected {n_rows} rows in SNN ROM bank, got {codes.shape[0]}")
            nonzero += int(np.count_nonzero(codes))
            name = f"neat_rom_bank_{group}_{offset // BANK_WIDTH}"
            lines.extend(bank_lines(name, codes, na))
            instances.append(
                f"  {name} u{lo}(ra[{(group + 1) * na - 1}:{group * na}], "
                f"rb[{(group + 1) * 16 - 1}:{group * 16}], w[{8 * hi - 1}:{8 * lo}]);"
            )
    lines.append(
        f"module neat_rom (input wire [{NG * na - 1}:0] ra, input wire [{NG * 16 - 1}:0] rb, "
        f"output wire [{8 * H - 1}:0] w);"
    )
    lines.extend(instances)
    lines.append("endmodule")
    return lines, nonzero
