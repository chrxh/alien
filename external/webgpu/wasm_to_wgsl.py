#!/usr/bin/env python3
"""Translates the GPU kernels from WebAssembly to WGSL compute shaders.

The kernels are compiled by clang to a wasm32 module (see cuda_to_webgpu.h). WebAssembly suits the translation well: its
control flow is structured, its values are typed and all memory accesses have explicit addresses.

Address space of the kernels:
    [0, CONST_BASE)          stack of the invocation, private memory
    [CONST_BASE, ARGS_BASE)  constants of the module incl. the simulation parameters, read-only buffer
    [ARGS_BASE, HEAP_BASE)   arguments of the kernel, read-only buffer
    [HEAP_BASE, ...)         GPU heap, all memory allocated with cudaMalloc

The heap is divided into the memories of MEMORIES with a buffer each. WGSL only allows atomic operations on memory that consists
of atomics, whose loads are up to ten times slower than normal ones (Chrome executes them as an atomic OR on Windows). Therefore a
kernel only declares those memories as atomic that it modifies with atomic operations.

The address space of most accesses is derived statically, the remaining ones are dispatched at run time.

Each invocation clears its private memory when it starts, which takes longer than most kernels if there are many invocations. Therefore the
variables that clang places on the stack become variables of WGSL. The layout of the stack frames is known from the linker.

Output is a JSON file with the WGSL functions, the function lists of the kernels and the constants. The runtime
assembles the shader modules from it.
"""

import argparse
import base64
import json
import math
import re
import struct
import subprocess
import sys

CONST_BASE = 0x10000
FRAME_BASE = 16  # No variable has the address 0, which would be a null pointer
ARGS_BASE = 0x700000
HEAP_BASE = 0x800000

# name: (first address, binding)
MEMORIES = {
    "counters": (HEAP_BASE, 0),  # Small amounts of memory like the number of entries of an array, always atomic
    "pointers": (0x900000, 3),  # Single pointers and values, never modified by atomic operations
    "grids": (0x1000000, 4),  # Large memory that the arguments of the kernels refer to
    "lists": (0x58000000, 6),  # Contents of the arrays except the heaps, most of them are pointers to the entities
    "forces": (0x78000000, 7),  # Forces on the objects, separate since atomic operations would slow down the other memories
    "entities": (0x80000000, 5),  # Contents of the heaps, only accessible by pointers that are stored in the GPU heap
}
POINTERS_BASE, GRIDS_BASE, LISTS_BASE, FORCES_BASE, ENTITIES_BASE = (MEMORIES[name][0] for name in ("pointers", "grids", "lists", "forces", "entities"))
ARGS_BLOB_OFFSET = 128
ARGS_BLOB_WORDS = 31  # Index of the argument word with the size of the structures
MAX_BLOB_BYTES = 4096

sys.setrecursionlimit(20000)

# --------------------------------------------------------------------------------------------------------------------
# WebAssembly decoder
# --------------------------------------------------------------------------------------------------------------------

I32, I64, F32, F64 = 0x7F, 0x7E, 0x7D, 0x7C
VOID = 0x40
WGSL_TYPES = {I32: "u32", I64: "vec2<u32>", F32: "f32", F64: "f32"}
ZERO = {I32: "0u", I64: "vec2<u32>()", F32: "0.0f", F64: "0.0f"}

LOADS = {
    0x28: ("i32.load", I32, 4, False), 0x29: ("i64.load", I64, 8, False), 0x2A: ("f32.load", F32, 4, False),
    0x2B: ("f64.load", F64, 8, False), 0x2C: ("i32.load8_s", I32, 1, True), 0x2D: ("i32.load8_u", I32, 1, False),
    0x2E: ("i32.load16_s", I32, 2, True), 0x2F: ("i32.load16_u", I32, 2, False), 0x30: ("i64.load8_s", I64, 1, True),
    0x31: ("i64.load8_u", I64, 1, False), 0x32: ("i64.load16_s", I64, 2, True), 0x33: ("i64.load16_u", I64, 2, False),
    0x34: ("i64.load32_s", I64, 4, True), 0x35: ("i64.load32_u", I64, 4, False),
}
STORES = {
    0x36: (I32, 4), 0x37: (I64, 8), 0x38: (F32, 4), 0x39: (F64, 8), 0x3A: (I32, 1), 0x3B: (I32, 2), 0x3C: (I64, 1), 0x3D: (I64, 2),
    0x3E: (I64, 4),
}

# opcode: (operand types, result type, WGSL template, result is a bool)
B = "bool"
OPS = {
    0x45: ((I32,), B, None), 0x46: ((I32, I32), B, "({0} == {1})"), 0x47: ((I32, I32), B, "({0} != {1})"),
    0x48: ((I32, I32), B, "(bitcast<i32>({0}) < bitcast<i32>({1}))"), 0x49: ((I32, I32), B, "({0} < {1})"),
    0x4A: ((I32, I32), B, "(bitcast<i32>({0}) > bitcast<i32>({1}))"), 0x4B: ((I32, I32), B, "({0} > {1})"),
    0x4C: ((I32, I32), B, "(bitcast<i32>({0}) <= bitcast<i32>({1}))"), 0x4D: ((I32, I32), B, "({0} <= {1})"),
    0x4E: ((I32, I32), B, "(bitcast<i32>({0}) >= bitcast<i32>({1}))"), 0x4F: ((I32, I32), B, "({0} >= {1})"),
    0x50: ((I64,), B, "all({0} == vec2<u32>())"), 0x51: ((I64, I64), B, "all({0} == {1})"), 0x52: ((I64, I64), B, "any({0} != {1})"),
    0x53: ((I64, I64), B, "ltS64({0}, {1})"), 0x54: ((I64, I64), B, "ltU64({0}, {1})"), 0x55: ((I64, I64), B, "ltS64({1}, {0})"),
    0x56: ((I64, I64), B, "ltU64({1}, {0})"), 0x57: ((I64, I64), B, "(!ltS64({1}, {0}))"), 0x58: ((I64, I64), B, "(!ltU64({1}, {0}))"),
    0x59: ((I64, I64), B, "(!ltS64({0}, {1}))"), 0x5A: ((I64, I64), B, "(!ltU64({0}, {1}))"),
    0x67: ((I32,), I32, "countLeadingZeros({0})"), 0x68: ((I32,), I32, "countTrailingZeros({0})"), 0x69: ((I32,), I32, "countOneBits({0})"),
    0x6A: ((I32, I32), I32, "({0} + {1})"), 0x6B: ((I32, I32), I32, "({0} - {1})"), 0x6C: ((I32, I32), I32, "({0} * {1})"),
    0x6D: ((I32, I32), I32, "bitcast<u32>(bitcast<i32>({0}) / bitcast<i32>({1}))"), 0x6E: ((I32, I32), I32, "({0} / {1})"),
    0x6F: ((I32, I32), I32, "bitcast<u32>(bitcast<i32>({0}) % bitcast<i32>({1}))"), 0x70: ((I32, I32), I32, "({0} % {1})"),
    0x71: ((I32, I32), I32, "({0} & {1})"), 0x72: ((I32, I32), I32, "({0} | {1})"), 0x73: ((I32, I32), I32, "({0} ^ {1})"),
    0x74: ((I32, I32), I32, None), 0x75: ((I32, I32), I32, None), 0x76: ((I32, I32), I32, None),
    0x77: ((I32, I32), I32, "rotl32({0}, {1})"), 0x78: ((I32, I32), I32, "rotl32({0}, 32u - ({1} & 31u))"),
    0x79: ((I64,), I64, "clz64({0})"), 0x7A: ((I64,), I64, "ctz64({0})"), 0x7B: ((I64,), I64, "popcnt64({0})"),
    0x7C: ((I64, I64), I64, "add64({0}, {1})"), 0x7D: ((I64, I64), I64, "sub64({0}, {1})"), 0x7E: ((I64, I64), I64, "mul64({0}, {1})"),
    0x7F: ((I64, I64), I64, "divS64({0}, {1})"), 0x80: ((I64, I64), I64, "divRemU64({0}, {1}).xy"),
    0x81: ((I64, I64), I64, "remS64({0}, {1})"), 0x82: ((I64, I64), I64, "divRemU64({0}, {1}).zw"),
    0x83: ((I64, I64), I64, "({0} & {1})"), 0x84: ((I64, I64), I64, "({0} | {1})"), 0x85: ((I64, I64), I64, "({0} ^ {1})"),
    0x86: ((I64, I64), I64, "shl64({0}, {1}.x)"), 0x87: ((I64, I64), I64, "shrS64({0}, {1}.x)"), 0x88: ((I64, I64), I64, "shrU64({0}, {1}.x)"),
    0x89: ((I64, I64), I64, "rotl64({0}, {1}.x)"), 0x8A: ((I64, I64), I64, "rotl64({0}, 64u - ({1}.x & 63u))"),
    0xA7: ((I64,), I32, "({0}).x"),
    0xAC: ((I32,), I64, "extS64({0})"), 0xAD: ((I32,), I64, "vec2<u32>({0}, 0u)"),
    0xA8: ((F32,), I32, "bitcast<u32>(i32({0}))"), 0xA9: ((F32,), I32, "u32({0})"),
    0xAA: ((F64,), I32, "bitcast<u32>(i32({0}))"), 0xAB: ((F64,), I32, "u32({0})"),
    0xAE: ((F32,), I64, "f32ToS64({0})"), 0xAF: ((F32,), I64, "f32ToU64({0})"), 0xB0: ((F64,), I64, "f32ToS64({0})"),
    0xB1: ((F64,), I64, "f32ToU64({0})"),
    0xBC: ((F32,), I32, "bitcast<u32>({0})"), 0xBE: ((I32,), F32, "bitcast<f32>({0})"),
    0xC0: ((I32,), I32, "bitcast<u32>(extractBits(bitcast<i32>({0}), 0u, 8u))"),
    0xC1: ((I32,), I32, "bitcast<u32>(extractBits(bitcast<i32>({0}), 0u, 16u))"),
    0xC2: ((I64,), I64, "extS64(bitcast<u32>(extractBits(bitcast<i32>({0}.x), 0u, 8u)))"),
    0xC3: ((I64,), I64, "extS64(bitcast<u32>(extractBits(bitcast<i32>({0}.x), 0u, 16u)))"), 0xC4: ((I64,), I64, "extS64({0}.x)"),
    0xBD: ((F64,), I64, "f32ToF64Bits({0})"), 0xBF: ((I64,), F64, "f64BitsToF32({0})"),
}
FLOAT_OPS = [
    ("eq", B, "({0} == {1})"), ("ne", B, "({0} != {1})"), ("lt", B, "({0} < {1})"), ("gt", B, "({0} > {1})"), ("le", B, "({0} <= {1})"),
    ("ge", B, "({0} >= {1})"),
]
for base, ty in ((0x5B, F32), (0x61, F64)):
    for i, (_, res, tpl) in enumerate(FLOAT_OPS):
        OPS[base + i] = ((ty, ty), res, tpl)
FLOAT_ARITH = [
    (1, "abs({0})"), (1, "(-{0})"), (1, "ceil({0})"), (1, "floor({0})"), (1, "trunc({0})"), (1, "round({0})"), (1, "sqrt({0})"),
    (2, "({0} + {1})"), (2, "({0} - {1})"), (2, "({0} * {1})"), (2, "({0} / {1})"), (2, "min({0}, {1})"), (2, "max({0}, {1})"),
    (2, "copySign({0}, {1})"),
]
for base, ty in ((0x8B, F32), (0x99, F64)):
    for i, (n, tpl) in enumerate(FLOAT_ARITH):
        OPS[base + i] = ((ty,) * n, ty, tpl)
for op, src, tpl, dst in (
    (0xB2, I32, "f32(bitcast<i32>({0}))", F32), (0xB3, I32, "f32({0})", F32), (0xB4, I64, "s64ToF32({0})", F32), (0xB5, I64, "u64ToF32({0})", F32),
    (0xB6, F64, "{0}", F32), (0xB7, I32, "f32(bitcast<i32>({0}))", F64), (0xB8, I32, "f32({0})", F64), (0xB9, I64, "s64ToF32({0})", F64),
    (0xBA, I64, "u64ToF32({0})", F64), (0xBB, F32, "{0}", F64),
):
    OPS[op] = ((src,), dst, tpl)
SAT_OPS = {0: 0xA8, 1: 0xA9, 2: 0xAA, 3: 0xAB, 4: 0xAE, 5: 0xAF, 6: 0xB0, 7: 0xB1}


class Reader:
    def __init__(self, data, pos=0):
        self.data = data
        self.pos = pos

    def byte(self):
        self.pos += 1
        return self.data[self.pos - 1]

    def u(self):
        result = shift = 0
        while True:
            b = self.byte()
            result |= (b & 0x7F) << shift
            shift += 7
            if not b & 0x80:
                return result

    def s(self, bits):
        result = shift = 0
        while True:
            b = self.byte()
            result |= (b & 0x7F) << shift
            shift += 7
            if not b & 0x80:
                if b & 0x40:
                    result -= 1 << shift
                return result & ((1 << bits) - 1)

    def bytes(self, n):
        self.pos += n
        return self.data[self.pos - n:self.pos]

    def name(self):
        return self.bytes(self.u()).decode()


class Node:
    """Control structure or instruction"""

    __slots__ = ("op", "arg", "body", "other", "id", "breakable")

    def __init__(self, op, arg=None):
        self.op = op
        self.arg = arg
        self.body = None
        self.other = None  # Other branch of an if
        self.id = 0
        self.breakable = False


class Function:
    def __init__(self, index, type_, name):
        self.index = index
        self.params, self.results = type_
        self.name = name
        self.locals = []
        self.body = None
        self.import_ = None


class Module:
    def __init__(self, data):
        reader = Reader(data, 8)
        self.functions = []
        self.exports = {}
        self.globals = []
        self.segments = []
        types = []
        function_types = []
        codes = []
        names = {}
        while reader.pos < len(data):
            section = reader.byte()
            size = reader.u()
            end = reader.pos + size
            if section == 1:
                for _ in range(reader.u()):
                    assert reader.byte() == 0x60
                    params = [reader.byte() for _ in range(reader.u())]
                    results = [reader.byte() for _ in range(reader.u())]
                    types.append((params, results))
            elif section == 2:
                for _ in range(reader.u()):
                    module, name = reader.name(), reader.name()
                    assert reader.byte() == 0, "only functions are imported"
                    function = Function(len(self.functions), types[reader.u()], name)
                    function.import_ = (module, name)
                    self.functions.append(function)
            elif section == 3:
                function_types = [types[reader.u()] for _ in range(reader.u())]
            elif section == 6:
                for _ in range(reader.u()):
                    reader.byte()
                    reader.byte()
                    assert reader.byte() == 0x41
                    self.globals.append(reader.s(32))
                    assert reader.byte() == 0x0B
            elif section == 7:
                for _ in range(reader.u()):
                    name = reader.name()
                    self.exports[name] = (reader.byte(), reader.u())
            elif section == 10:
                for _ in range(reader.u()):
                    code_size = reader.u()
                    codes.append((reader.pos, reader.pos + code_size))
                    reader.pos += code_size
            elif section == 11:
                for _ in range(reader.u()):
                    assert reader.u() == 0
                    assert reader.byte() == 0x41
                    offset = reader.s(32)
                    assert reader.byte() == 0x0B
                    self.segments.append((offset, reader.bytes(reader.u())))
            elif section == 0:
                if reader.name() == "name":
                    while reader.pos < end:
                        subsection = reader.byte()
                        subsection_end = reader.u() + reader.pos
                        if subsection == 1:
                            for _ in range(reader.u()):
                                index = reader.u()
                                names[index] = reader.name()
                        reader.pos = subsection_end
            reader.pos = end
        for type_, (start, end) in zip(function_types, codes):
            index = len(self.functions)
            function = Function(index, type_, names.get(index, f"f{index}"))
            self.functions.append(function)
            function.code = (data, start, end)

    def decode(self, function):
        if function.body is not None or function.import_:
            return
        data, start, _ = function.code
        reader = Reader(data, start)
        for _ in range(reader.u()):
            count = reader.u()
            function.locals += [reader.byte()] * count
        self.num_blocks = 0
        root = Node("func")
        root.body = self._sequence(reader, [root])
        function.body = Structurizer(root).run()

    def _sequence(self, reader, labels):
        result = []
        while True:
            op = reader.byte()
            if op == 0x0B:
                return result
            if op in (0x02, 0x03):
                node = Node("block" if op == 0x02 else "loop")
                assert reader.byte() == VOID, "blocks of clang do not have results"
                self.num_blocks += 1
                node.id = self.num_blocks
                node.body = self._sequence(reader, labels + [node])
            elif op == 0x04 or op == 0x0E:
                raise NotImplementedError("if and br_table are not emitted by clang with -fno-jump-tables")
            elif op in (0x0C, 0x0D):
                node = Node("br" if op == 0x0C else "br_if", labels[-1 - reader.u()])
            elif op == 0x00:
                node = Node("unreachable")
            elif op == 0x01:
                continue
            elif op == 0x0F:
                node = Node("return")
            elif op == 0x10:
                node = Node("call", reader.u())
            elif op == 0x11:
                raise NotImplementedError("indirect call")
            elif op == 0x1A:
                node = Node("drop")
            elif op == 0x1B:
                node = Node("select")
            elif op in (0x20, 0x21, 0x22):
                node = Node({0x20: "local.get", 0x21: "local.set", 0x22: "local.tee"}[op], reader.u())
            elif op in (0x23, 0x24):
                node = Node("global.get" if op == 0x23 else "global.set", reader.u())
            elif op in LOADS:
                node = Node("load", (op, reader.u(), reader.u()))
            elif op in STORES:
                node = Node("store", (op, reader.u(), reader.u()))
            elif op == 0x41:
                node = Node("const", (I32, reader.s(32)))
            elif op == 0x42:
                node = Node("const", (I64, reader.s(64)))
            elif op == 0x43:
                node = Node("const", (F32, struct.unpack("<f", reader.bytes(4))[0]))
            elif op == 0x44:
                node = Node("const", (F64, struct.unpack("<d", reader.bytes(8))[0]))
            elif op in OPS:
                node = Node("num", op)
            elif op == 0xFC:
                sub = reader.u()
                if sub in SAT_OPS:
                    node = Node("num", SAT_OPS[sub])
                elif sub == 10:
                    reader.pos += 2
                    node = Node("memory.copy")
                elif sub == 11:
                    reader.pos += 1
                    node = Node("memory.fill")
                else:
                    raise NotImplementedError(f"opcode 0xfc {sub}")
            else:
                raise NotImplementedError(f"opcode {op:#x}")
            result.append(node)


class BasicBlock:
    def __init__(self):
        self.nodes = []
        self.end = None  # Return, unreachable, br or if
        self.targets = []
        self.sources = []


class Structurizer:
    """Converts the nested blocks of clang to ifs. Only code that is reached from several places needs a block in front of it."""

    def __init__(self, root):
        self.root = root
        self.blocks = {}  # Labels to the basic blocks that they lead to
        self.num_nodes = 0

    def run(self):
        first = BasicBlock()
        self.lower(self.root.body, first, None)
        self.analyze(first)
        self.root.body = self.build(first)
        return self.root

    # Without a block that follows, the end of the nodes is the end of the function
    def lower(self, nodes, current, following):
        for node in nodes:
            if node.op == "block":
                self.blocks[node] = BasicBlock()
                self.lower(node.body, current, self.blocks[node])
                current = self.blocks[node]
            elif node.op == "loop":
                self.blocks[node] = BasicBlock()
                current.end = "br"
                current.targets = [self.blocks[node]]
                current = BasicBlock()
                self.lower(node.body, self.blocks[node], current)
            elif node.op == "br_if" and node.arg is not self.root:
                current.end = "if"
                current.targets = [self.blocks[node.arg], BasicBlock()]
                current = current.targets[1]
            elif node.op == "br" and node.arg is not self.root:
                current.end = "br"
                current.targets = [self.blocks[node.arg]]
                return
            elif node.op in ("return", "unreachable"):
                current.end = node.op
                return
            else:
                assert node.op not in ("br", "br_if"), "branches to the end of a function are returns"
                current.nodes.append(node)
        current.end = "br" if following else "return"
        current.targets = [following] if following else []

    def analyze(self, first):
        def skip_empty(block):
            while block.end == "br" and not block.nodes and block.targets[0] is not block:
                block = block.targets[0]
            return block

        # Reverse post order
        self.order = {}
        finished = []
        visited = {first}
        stack = [(first, None)]
        while stack:
            block, targets = stack.pop()
            if targets is None:
                block.targets = [skip_empty(target) for target in block.targets]
                if block.end == "if" and block.targets[0] is block.targets[1]:
                    block.nodes.append(Node("drop"))
                    block.end = "br"
                    del block.targets[1]
                targets = iter(block.targets)
            target = next(targets, None)
            if target is None:
                finished.append(block)
                continue
            stack.append((block, targets))
            if target not in visited:
                visited.add(target)
                stack.append((target, None))
        finished.reverse()
        self.order = {block: i for i, block in enumerate(finished)}
        for block in finished:
            for target in block.targets:
                target.sources.append(block)

        # Dominators
        dominators = {first: first}
        changed = True
        while changed:
            changed = False
            for block in finished[1:]:
                dominator = None
                for source in block.sources:
                    if source in dominators:
                        other = source
                        while dominator and dominator is not other:
                            if self.order[dominator] > self.order[other]:
                                dominator = dominators[dominator]
                            else:
                                other = dominators[other]
                        dominator = other
                if dominators.get(block) is not dominator:
                    dominators[block] = dominator
                    changed = True

        # Loops
        self.loops = {}
        for block in finished:
            for target in block.targets:
                if self.order[target] <= self.order[block]:
                    members = self.loops.setdefault(target, {target})
                    waiting = [block]
                    while waiting:
                        member = waiting.pop()
                        if member not in members:
                            members.add(member)
                            waiting += member.sources

        # Blocks that need a label. Those behind a loop are placed outside of it so that the threads continue together.
        self.merged = {}
        self.behind_loop = {}
        for block in finished[1:]:
            left = [header for header, members in self.loops.items() if dominators[block] in members and block not in members]
            if left:
                self.behind_loop.setdefault(min(left, key=self.order.get), []).append(block)
            elif sum(self.order[source] < self.order[block] for source in block.sources) > 1:
                self.merged.setdefault(dominators[block], []).append(block)
        self.labels = {}

    def create(self, op, arg=None):
        node = Node(op, arg)
        self.num_nodes += 1
        node.id = self.num_nodes
        return node

    def build(self, block):
        def enclose(blocks, get_nodes):
            labels = {}
            for other in reversed(blocks):
                labels[other] = self.labels[other] = self.create("block")
            nodes = get_nodes()
            for other in blocks:
                labels[other].body = nodes
                nodes = [labels[other]] + self.build(other)
            return nodes

        def build_content():
            return block.nodes + enclose(self.merged.get(block, []), lambda: self.build_end(block))

        if block not in self.loops:
            return build_content()

        def build_loop():
            loop = self.create("loop")
            self.labels[block] = loop
            loop.body = build_content()
            return [loop]

        return enclose(self.behind_loop.get(block, []), build_loop)

    def build_end(self, block):
        if block.end in ("return", "unreachable"):
            return [Node(block.end)]
        if block.end == "br":
            return self.build_branch(block.targets[0])
        node = Node("if")
        node.body, node.other = (self.build_branch(target) for target in block.targets)
        return [node]

    def build_branch(self, target):
        return [Node("br", self.labels[target])] if target in self.labels else self.build(target)


# --------------------------------------------------------------------------------------------------------------------
# Address spaces: every value has a kind that tells which address space it points to
# --------------------------------------------------------------------------------------------------------------------

INT, STACK, HEAP, CONST, ARGS, ANY = "I", "S", "H", "C", "A", "U"
GLOBAL = "G"  # Any space except the stack
DIRECT = "D"  # Heap: pointer that is an argument of the kernel
SHARED = "P"  # Heap: derived from such a pointer, in the memory of the counters, pointers or grids
LIST = "L"  # Heap: pointer to the content of an array, in the memory of the lists
FORCE = "F"  # Heap: pointer to the content of an array, in the memory of the forces
ENTITY = "E"  # Heap: any other pointer loaded from the heap, in the memory of the entities
HEAPS = (HEAP, DIRECT, SHARED, LIST, FORCE, ENTITY)
BUFFERS = HEAPS + (CONST, ARGS, GLOBAL)


# The kinds ARGS and DIRECT may be followed by the index of the kernel parameter and the offset of the value in it
def argument(space_, parameter, offset):
    return f"{space_}{parameter}:{offset}"


def argument_offset(kind):
    if not isinstance(kind, str) or len(kind) == 1:
        return None
    parameter, offset = kind[1:].split(":")
    return int(parameter), int(offset)


# Pointers that may point to the stack are sets of (id of the function that owns the frame, position in the frame). The position is the offset to
# the stack pointer of the caller, a variable of the frame if the offset in this variable is unknown, or None. The region GLOBAL stands for
# pointers to the buffers.
def stack_pointer(region, position):
    return frozenset([(region, position)])


class FrameVariable:
    def __init__(self, index, offset, size, alignment):
        self.index = index
        self.offset = offset
        self.size = size
        self.alignment = alignment
        self.indexed = False  # Accesses with an unknown offset need an array
        self.users = set()  # Functions with an access

    def __contains__(self, offset):
        return self.offset <= offset < self.offset + self.size


def move(position, distance):
    return None if position is None or distance is None else position if isinstance(position, FrameVariable) else position + distance


def overlap(a, b):
    if a is None or b is None or a == b:
        return True
    if isinstance(a, FrameVariable):
        return isinstance(b, int) and b in a
    return isinstance(b, FrameVariable) and a in b


def space(kind):
    if isinstance(kind, frozenset):
        return ANY if (GLOBAL, None) in kind else STACK
    return kind[0] if isinstance(kind, str) else kind


# Kind of a value that is loaded from the buffers
def loaded_kind(pointer, offset):
    position = argument_offset(pointer)
    source = space(pointer)
    if source == ARGS:
        return DIRECT if position is None or offset is None else argument(DIRECT, position[0], position[1] + offset)
    return INT if source == INT else ENTITY if source in HEAPS else HEAP


# 64-bit values consist of two halves with a kind each, because structures are copied in units of 64 bits
def halves(kind):
    return kind if isinstance(kind, tuple) else (kind or INT, kind or INT)


def join(a, b):
    if isinstance(a, tuple) or isinstance(b, tuple):
        return tuple(join(x, y) for x, y in zip(halves(a), halves(b)))
    if a is None or a == INT:
        return b if b is not None else a
    if b is None or b == INT or a == b:
        return a
    if isinstance(a, frozenset) and isinstance(b, frozenset):
        # One position per frame, otherwise the analysis would not terminate for pointers that are incremented in a loop
        positions = dict(a)
        for region, position in b:
            other = positions.get(region, position)
            if other != position:
                variables = [x if x is None or isinstance(x, FrameVariable) else find_variable(region, x) for x in (position, other)]
                position = variables[0] if variables[0] is variables[1] else None
            positions[region] = position
        return frozenset(positions.items())
    if isinstance(a, frozenset) or isinstance(b, frozenset):
        pointer = a if isinstance(a, frozenset) else b
        return pointer | {(GLOBAL, None)}
    a, b = space(a), space(b)
    if a == b:
        return a
    if a in HEAPS and b in HEAPS:
        return SHARED if {a, b} == {DIRECT, SHARED} else HEAP
    return GLOBAL


def add_kinds(a, b, a_value=None, b_value=None):
    a, b = a or INT, b or INT
    if isinstance(b, frozenset):
        a, b, a_value, b_value = b, a, b_value, a_value
    if isinstance(a, frozenset):
        return frozenset(
            (region, move(position, to_signed(b_value)) if isinstance(b_value, int) or not isinstance(position, int) else find_variable(region, position))
            for region, position in a
        )
    if INT in (a, b):
        pointer, offset = (b, a_value) if a == INT else (a, b_value)
        position = argument_offset(pointer)
        if space(pointer) == ARGS:
            return ARGS if position is None or not isinstance(offset, int) else argument(ARGS, position[0], position[1] + to_signed(offset))
        return SHARED if space(pointer) == DIRECT else pointer
    a, b = space(a), space(b)
    if ARGS in (a, b):
        return ARGS
    return join(a, b)


def find_variable(region, offset):
    return next((variable for variable in frame_layouts.get(region, ()) if offset in variable), None)


frame_layouts = {}  # Variables of the stack frames by the id of the function


def to_signed(value):
    value &= 0xFFFFFFFF
    return value - 0x100000000 if value >= 0x80000000 else value


class Expr:
    __slots__ = ("code", "type", "kind", "deps", "const", "atom", "bits")

    def __init__(self, code, type_, kind=INT, deps=frozenset(), const=None, atom=False):
        self.code = code
        self.type = type_
        self.kind = kind
        self.deps = deps
        self.const = const
        self.atom = atom
        self.bits = None  # Code for the bits of a selection between floating point constants, which Intel drivers cannot convert in large kernels


# --------------------------------------------------------------------------------------------------------------------
# Translation of functions
# --------------------------------------------------------------------------------------------------------------------

# Imports without a counterpart: the results of these functions are not used
NO_OPS = {"puts", "iprintf", "printf", "__small_printf", "putchar"}

MATH = {
    "sinf": "sin({0})", "cosf": "cos({0})", "tanf": "tan({0})", "asinf": "asin(clamp({0}, -1.0f, 1.0f))", "acosf": "acos(clamp({0}, -1.0f, 1.0f))",
    "atanf": "atan({0})", "atan2f": "atan2({0}, {1})", "tanhf": "tanhSafe({0})", "expf": "exp({0})", "logf": "log({0})", "log2f": "log2({0})",
    "powf": "pow({0}, {1})", "fmaf": "fma({0}, {1}, {2})", "fmodf": "({0} % {1})", "roundf": "(sign({0}) * floor(abs({0}) + 0.5f))",
    "remainderf": "({0} - {1} * round({0} / {1}))", "__powisf2": "powi({0}, {1})", "log": "log({0})", "exp": "exp({0})", "pow": "pow({0}, {1})",
}

# name: suffix of the WGSL function
ATOMICS = {
    "atomicAdd": "Add", "atomicOr": "Or", "atomicAnd": "And", "atomicExchange": "Exchange", "atomicCompareExchange": "CompareExchange",
    "atomicMinU": "MinU", "atomicMaxU": "MaxU", "atomicMinS": "MinS", "atomicMaxS": "MaxS", "atomicAddF": "AddF", "atomicAddD": "AddD",
    "atomicAdd64": "Add64", "atomicOr64": "Or64", "atomicLoad64": "Load64", "atomicMin64": "Min64", "atomicMax64": "Max64",
    "atomicExchange64": "Exchange64", "atomicCompareExchange64": "CompareExchange64",
}


class Construct:
    """WGSL loop that a break statement leaves"""

    def __init__(self, node, exits):
        self.node = node
        self.exits = exits  # Labels that are reached by leaving the construct
        self.crossed = []  # Labels outside of the construct that branches inside of it target


class Translator:
    def __init__(self, module, layouts):
        self.module = module
        self.layouts = layouts
        self.final = False
        self.accesses = {}  # Function id to its accesses to the stack
        self.stack_frames = set()  # Frames that have to stay on the stack
        frame_layouts.clear()
        self.versions = {}  # (function index, kinds of the parameters) to the id of the specialized function
        self.keys = []
        self.callers = []
        self.dirty = set()
        self.decoded = set()
        self.frames = {}  # Kinds of the pointers that are stored in the stack frames by offset, None: unknown offset
        self.frame_readers = {}
        self.result_kinds = {}
        self.local_kinds = {}
        self.changed = False
        self.output = {}
        self.calls = {}
        self.atomic_kinds = {}
        self.counters = {}
        self.writes_args = {}
        self.writes_constants = {}
        self.frame_sizes = {}
        self.scalars = {}  # Function id to the variables of WGSL that replace its stack frame
        self.trapping = {}  # Function index: whether the function may abort the kernel

    # Specializes all reachable functions for the address spaces of their parameters. The analysis is repeated until the
    # kinds are stable, only then the output is final.
    def run(self, entries):
        result = [self.get_version(index, kinds) for index, kinds in entries]
        while self.dirty:
            self.translate(self.dirty.pop())
        return result

    def get_version(self, index, kinds):
        key = (index, tuple(kinds))
        if key not in self.versions:
            self.versions[key] = len(self.keys)
            frame_layouts[len(self.keys)] = [FrameVariable(i, *variable) for i, variable in enumerate(self.layouts.get(self.module.functions[index].name, ()))]
            self.keys.append(key)
            self.callers.append(set())
            self.dirty.add(self.versions[key])
            if index not in self.decoded:
                self.decoded.add(index)
                self.module.decode(self.module.functions[index])
        return self.versions[key]

    # Decides which variables of the stack frames become variables of WGSL and translates all functions again
    def finish(self):
        for version, accesses in self.accesses.items():
            for pointer, offset, size, movable in accesses:
                for region, position in pointer:
                    if region == GLOBAL:
                        continue
                    position = move(position, offset)
                    variable = position if isinstance(position, FrameVariable) else find_variable(region, position) if position is not None else None
                    if not movable or len(pointer) > 1 or variable is None or (variable is not position and position + size > variable.offset + variable.size):
                        self.stack_frames.add(region)
                        continue
                    variable.indexed |= variable is position
                    variable.users.add(version)
        self.final = True
        for version in range(len(self.keys)):
            self.translate(version)
        assert not self.dirty

    def store_to_frame(self, region, position, kind):
        contents = self.frames.setdefault(region, {})
        merged = join(contents.get(position, INT), kind)
        if merged != contents.get(position, INT):
            contents[position] = merged
            self.dirty |= self.frame_readers.get(region, set())

    # Integers used as addresses are values that the analysis has not reached yet, they do not contribute
    def store_to_stack(self, pointer, offset, kind):
        if kind == INT or pointer == INT:
            return
        for region, base in pointer if isinstance(pointer, frozenset) else ():
            if region == GLOBAL:
                continue
            self.store_to_frame(region, move(base, offset), kind)

    def load_from_stack(self, pointer, offset):
        result = INT
        for region, base in pointer:
            if region == GLOBAL:
                result = join(result, HEAP)
                continue
            self.frame_readers.setdefault(region, set()).add(self.version)
            position = move(base, offset)
            for other, kind in self.frames.get(region, {}).items():
                if overlap(position, other):
                    result = join(result, kind)
        return result

    def copy_to_stack(self, target, source, size):
        if space(target) not in (STACK, ANY):
            return
        for offset in [None] if size is None else range(0, size, 4):
            kind = self.load_from_stack(source, offset) if isinstance(source, frozenset) else loaded_kind(source, offset)
            self.store_to_stack(target, offset, kind)

    def translate(self, version):
        function = self.module.functions[self.keys[version][0]]
        self.function = function
        self.version = version
        types = function.params + function.locals
        while True:
            self.types = types
            self.lines = []
            self.num_temps = 0
            self.stack = []
            self.constructs = []
            self.assigned = set()
            self.used_break = False
            self.restart = False
            self.kinds_changed = False
            self.called = set()
            self.accesses[version] = []
            self.atomics = set()
            self.used_counters = set()
            self.args_written = False
            self.constants_written = False
            self.frame_size = 0
            self.sequence(function.body.body, frozenset())
            if function.results and not self.lines[-1].startswith("return"):
                self.return_zero()
            if not self.restart and not self.kinds_changed:
                break
        index = version
        self.calls[index] = self.called
        self.atomic_kinds[index] = self.atomics
        self.counters[index] = self.used_counters
        self.writes_args[index] = self.args_written
        self.writes_constants[index] = self.constants_written
        if not self.final:
            self.frame_sizes[index] = self.frame_size
        self.declare_frame()

        header = []
        params = ", ".join(f"{'p' if i in self.assigned else 'l'}{i}: {WGSL_TYPES[t]}" for i, t in enumerate(function.params))
        result = f" -> {WGSL_TYPES[function.results[0]]}" if function.results else ""
        header.append(f"fn fun{index}({params}){result} {{")
        body = "\n".join(self.lines)
        used = set(re.findall(r"\bl(\d+)\b", body))
        for i, type_ in enumerate(types):
            if i < len(function.params):
                if i in self.assigned:
                    header.append(f"var l{i} = p{i};")
            elif str(i) in used:
                header.append(f"var l{i}: {WGSL_TYPES[type_]};")
        if self.used_break:
            header.append("var brk = 0u;")
        self.output[index] = "\n".join(header) + "\n" + body + "\n}\n"

    # --- stack frames ---

    def record_access(self, pointer, offset, size, movable=True):
        """Returns whether the access goes to variables of WGSL"""
        if not isinstance(pointer.kind, frozenset):
            return False
        self.accesses[self.version].append((pointer.kind, offset, size, movable))
        return self.final and all(region != GLOBAL and region not in self.stack_frames for region, _ in pointer.kind)

    def frame_word(self, pointer, offset):
        """The variable of WGSL with the given address and the position of the addressed byte in it"""
        (region, position), = pointer.kind
        position = move(position, offset)
        if isinstance(position, FrameVariable):
            start = FRAME_BASE + self.frame_sizes[region] + position.offset - offset
            index = f"({self.value(pointer)} - {start & 0xffffffff}u)"
            return f"frame{region}_{position.index}[{index} >> 2u]", f"(({index} & 3u) * 8u)"
        variable = find_variable(region, position)
        index = position - variable.offset
        shift = f"{index % 4 * 8}u"
        if variable.indexed:
            return f"frame{region}_{variable.index}[{index // 4}u]", shift
        self.scalars.setdefault(region, set()).add(f"frame{region}_{variable.index}_{index // 4}")
        return f"frame{region}_{variable.index}_{index // 4}", shift

    def load_bits(self, pointer, offset, size, movable):
        if movable:
            word, shift = self.frame_word(pointer, offset)
            return word if size == 4 else f"(({word} >> {shift}) & {(1 << size * 8) - 1}u)"
        code, kind = self.address(pointer, offset)
        return f"ld{size * 8}{kind}({code})"

    def store_bits(self, pointer, offset, size, movable, text):
        if not movable:
            code, kind = self.address(pointer, offset)
            self.emit(f"st{size * 8}{HEAP if kind == GLOBAL else kind}({code}, {text});")
            return
        word, shift = self.frame_word(pointer, offset)
        if size != 4:
            mask = f"{(1 << size * 8) - 1}u"
            text = f"({word} & ~({mask} << {shift})) | (({text} & {mask}) << {shift})"
        self.emit(f"{word} = {text};")

    # An array is declared as late as possible because its content is cleared there. Loops must not clear it again.
    def declare_frame(self):
        if not self.final or self.version in self.stack_frames:
            return
        for variable in frame_layouts[self.version]:
            if not variable.indexed or variable.users != {self.version}:
                continue
            name = f"frame{self.version}_{variable.index}"
            path, common = [], None
            for i, line in enumerate(self.lines):
                if line.startswith("}"):
                    path.pop()
                if not path:
                    path = [(-1, i)]
                if not (line.startswith("}") and line.endswith("{")):  # An else belongs to the statement of its if
                    path[-1] = (path[-1][0], i)
                if name in line:
                    if common is None:
                        common = list(path)
                    else:
                        length = next((k for k, (a, b) in enumerate(zip(common, path)) if a[0] != b[0]), min(len(common), len(path)))
                        common = common[:length]
                if line.endswith("{"):
                    path.append((i, i + 1))
            depth = next((k for k, (start, _) in enumerate(common) if start >= 0 and self.lines[start].startswith("for ")), len(common))
            self.lines.insert(common[depth - 1][1], f"var {name}: array<u32, {(variable.size + 3) // 4}>;")

    # --- output helpers ---

    def emit(self, line):
        self.lines.append(line)

    def push(self, code, type_, kind=INT, deps=frozenset(), const=None, atom=False):
        if type_ == F64:
            type_ = F32
        expr = Expr(code, type_, kind, deps, const, atom)
        if len(code) > 240:
            self.materialize(expr)
        self.stack.append(expr)

    def materialize(self, expr):
        if expr.atom:
            return
        name = f"t{self.num_temps}"
        self.num_temps += 1
        self.emit(f"let {name} = {expr.code};")
        expr.code = name
        expr.deps = frozenset()
        expr.atom = True
        expr.bits = None

    def push_value(self, code, type_, kind=INT):
        """Pushes a value that must be evaluated right here, e.g. a load"""
        expr = Expr(code, F32 if type_ == F64 else type_, kind)
        self.materialize(expr)
        self.stack.append(expr)

    def pop(self):
        return self.stack.pop()

    def value(self, expr):
        if expr.type == B:
            return f"select(0u, 1u, {expr.code})"
        return expr.code

    def condition(self, expr):
        if expr.type == B:
            return expr.code
        return f"({expr.code} != 0u)"

    def spill(self):
        for expr in self.stack:
            if expr.deps:
                expr.atom = False
                self.materialize(expr)

    # --- control flow ---

    # Leaving the sequence at its end is equivalent to a branch to each of the labels in tails
    def sequence(self, nodes, tails):
        for i, node in enumerate(nodes):
            if node.op == "br":
                self.branch(node.arg, tails)
            elif node.op == "if":
                self.if_(node, tails)
            elif node.op == "return":
                self.return_()
            elif node.op == "unreachable":
                self.emit("trap();")
                self.return_zero()
            elif node.op == "block":
                self.spill()
                inner_tails = frozenset([node.id]) if i + 1 < len(nodes) else tails | {node.id}
                if node.breakable:
                    self.emit("switch 0u { default: {")
                    self.construct(node, inner_tails)
                else:
                    self.sequence(node.body, inner_tails)
            elif node.op == "loop":
                # The browsers recognize a loop of this form as finite. Otherwise they count the iterations with 64 bits, which doubles
                # the time to compile the shaders.
                self.emit(f"for (var n{node.id} = 0u; n{node.id} < 4294967295u; n{node.id}++) {{")
                if self.may_trap(node.body):
                    self.emit("if trapped { break; }")
                self.construct(node, tails)
            else:
                self.instruction(node)

    def if_(self, node, tails):
        condition = self.condition(self.pop())
        assert not self.stack, "clang does not leave values on the stack at the end of a basic block"
        negated = f"!({condition})"
        for nodes, other, code in ((node.body, node.other, condition), (node.other, node.body, negated)):
            if nodes[0].op == "br" and self.is_exit(nodes[0].arg):
                self.emit(f"if {code} {{")
                self.branch(nodes[0].arg, frozenset())
                self.emit("}")
                self.sequence(other, tails)
                return
        start = len(self.lines)
        self.sequence(node.body, tails)
        body = self.lines[start:]
        del self.lines[start:]
        self.sequence(node.other, tails)
        other = self.lines[start:]
        del self.lines[start:]
        if not body:
            body, other, condition = other, body, negated
        if body:
            self.lines += [f"if {condition} {{"] + body
            if other:
                self.lines += ["} else {"] + other
            self.emit("}")

    def is_exit(self, label):
        return self.can_continue(label) if label.op == "loop" else self.can_break(label)

    def may_trap(self, nodes):
        def check(node):
            if node.op == "call":
                callee = self.module.functions[node.arg]
                if callee.import_:
                    return callee.import_ == ("gpu", "trap")
                if callee.index not in self.trapping:
                    self.module.decode(callee)
                    self.trapping[callee.index] = self.may_trap(callee.body.body)
                return self.trapping[callee.index]
            return node.op == "unreachable" or any(self.may_trap(child) for child in (node.body, node.other) if child)

        return any(check(node) for node in nodes)

    def construct(self, node, tails):
        construct = Construct(node, tails)
        self.constructs.append(construct)
        self.sequence(node.body, tails)
        if node.op == "loop" and not self.lines[-1].endswith(("break;", "continue;")) and not self.lines[-1].startswith("return"):
            self.emit("break;")
        self.emit("}" if node.op == "loop" else "} }")
        self.constructs.pop()
        self.resolve_crossed(construct)

    # Dispatches the branches that left a construct towards an outer label
    def resolve_crossed(self, construct):
        for label in construct.crossed:
            outer = self.constructs[-1] if self.constructs else None
            self.used_break = True
            if label.op == "loop" and self.can_continue(label):
                self.emit(f"if brk == {label.id}u {{ brk = 0u; continue; }}")
            elif outer and label.op != "loop" and label.id in outer.exits:
                self.emit(f"if brk == {label.id}u {{ brk = 0u; break; }}")
            elif outer:
                self.emit(f"if brk == {label.id}u {{ break; }}")
                if label not in outer.crossed:
                    outer.crossed.append(label)
            else:
                self.make_breakable(label)

    # Blocks are no obstacle for the continue statement
    def can_continue(self, label):
        loops = [c.node for c in self.constructs if c.node.op == "loop"]
        return bool(loops) and loops[-1] is label

    def can_break(self, label):
        return bool(self.constructs) and label.id in self.constructs[-1].exits

    def make_breakable(self, label):
        if label.op == "block" and not label.breakable:
            label.breakable = True
            self.restart = True

    def branch(self, label, tails):
        if label.op != "loop" and label.id in tails:
            return
        innermost = self.constructs[-1] if self.constructs else None
        if label.op == "loop" and self.can_continue(label):
            self.emit("continue;")
        elif innermost and label.op != "loop" and label.id in innermost.exits:
            self.emit("break;")
        elif innermost and (label.op == "loop" or any(label.id in c.exits for c in self.constructs)):
            self.used_break = True
            self.emit(f"brk = {label.id}u;")
            self.emit("break;")
            if label not in innermost.crossed:
                innermost.crossed.append(label)
        else:
            self.make_breakable(label)

    def return_(self):
        if self.function.results:
            expr = self.pop()
            merged = join(self.result_kinds.get(self.version), expr.kind)
            if merged != self.result_kinds.get(self.version):
                self.result_kinds[self.version] = merged
                self.dirty |= self.callers[self.version]
            self.emit(f"return {self.value(expr)};")
        else:
            self.emit("return;")

    def return_zero(self):
        self.emit(f"return {ZERO[self.function.results[0]]};" if self.function.results else "return;")

    # --- instructions ---

    def update_local_kind(self, key, kind):
        key = (self.version,) + (key if isinstance(key, tuple) else (key,))
        merged = join(self.local_kinds.get(key), kind)
        if merged != self.local_kinds.get(key):
            self.local_kinds[key] = merged
            self.kinds_changed = True

    def local_kind(self, index):
        kind = self.local_kinds.get((self.version, index))
        if index < len(self.function.params):
            kind = join(kind, self.keys[self.version][1][index])
        return kind

    def instruction(self, node):
        op = node.op
        if op == "local.get":
            self.push(f"l{node.arg}", self.types[node.arg], self.local_kind(node.arg), frozenset([node.arg]))
            self.stack[-1].atom = True
        elif op in ("local.set", "local.tee"):
            index = node.arg
            expr = self.pop()
            for other in self.stack:
                if index in other.deps:
                    other.atom = False
                    self.materialize(other)
            code = self.value(expr)
            if code != f"l{index}":
                self.emit(f"l{index} = {code};")
            self.assigned.add(index)
            self.update_local_kind(index, expr.kind)
            if op == "local.tee":
                self.push(f"l{index}", self.types[index], join(expr.kind, self.local_kind(index)), frozenset([index]), atom=True)
        elif op == "const":
            self.constant(*node.arg)
        elif op == "num":
            self.numeric(node.arg)
        elif op == "load":
            self.load(*node.arg)
        elif op == "store":
            self.store(*node.arg)
        elif op == "drop":
            self.pop()
        elif op == "select":
            condition, b, a = self.pop(), self.pop(), self.pop()
            deps = a.deps | b.deps | condition.deps
            if a.type == B and b.type == B:
                self.push(f"select({b.code}, {a.code}, {self.condition(condition)})", B, INT, deps)
            else:
                type_ = a.type if a.type != B else b.type
                if a.type == B or b.type == B:
                    a.kind = b.kind = INT
                self.push(f"select({self.value(b)}, {self.value(a)}, {self.condition(condition)})", I32 if type_ == B else type_, join(a.kind, b.kind), deps)
                if a.bits and b.bits and not self.stack[-1].atom:
                    self.stack[-1].bits = f"select({b.bits}, {a.bits}, {self.condition(condition)})"
        elif op == "global.get":
            assert node.arg == 0, "only the stack pointer is a global"
            if self.final and self.version not in self.stack_frames:
                size = FRAME_BASE + self.frame_sizes[self.version]
                self.push(f"{size}u", I32, stack_pointer(self.version, 0), const=size, atom=True)
            else:
                self.push_value("sp", I32, stack_pointer(self.version, 0))
                self.stack[-1].const = "sp"
        elif op == "global.set":
            value = self.value(self.pop())
            if not self.final or self.version in self.stack_frames:
                self.emit(f"sp = {value};")
        elif op == "memory.copy" or op == "memory.fill":
            size, source, target = self.pop(), self.pop(), self.pop()
            self.mark_write(target.kind)
            if op == "memory.copy":
                self.copy_to_stack(target.kind, source.kind, size.const)
            self.emit_copy("memmove" if op == "memory.copy" else "memset", target, source, size)
        elif op == "call":
            self.call(self.module.functions[node.arg])
        else:
            raise NotImplementedError(op)

    def constant(self, type_, value):
        if type_ == I32:
            kind = CONST if CONST_BASE <= value < self.const_end else INT
            self.push(f"{value}u", I32, kind, const=value, atom=True)
        elif type_ == I64:
            self.push(f"vec2<u32>({value & 0xffffffff}u, {value >> 32}u)", I64, const=value, atom=True)
        else:
            bits = None
            if math.isinf(value) or math.isnan(value) or abs(value) > 3.4028234e38:
                code = "nan()" if math.isnan(value) else ("inf()" if value > 0 else "(-inf())")
            elif value != 0 and abs(value) < 1.17549435e-38:
                code = "0.0f"
            else:
                data = struct.pack("<f", value)
                bits = f"{struct.unpack('<I', data)[0]}u"
                code = repr(struct.unpack("<f", data)[0])
                if "e" not in code and "." not in code:
                    code += ".0"
                code += "f"
                if code.startswith("-"):
                    code = f"({code})"
            self.push(code, F32, const=value, atom=True)
            self.stack[-1].bits = bits

    def numeric(self, op):
        operand_types, result, template = OPS[op]
        operands = [self.pop() for _ in operand_types][::-1]
        deps = frozenset().union(*(o.deps for o in operands))
        a = operands[0]
        b = operands[1] if len(operands) > 1 else None
        if op == 0x45:  # i32.eqz
            self.push(f"!({a.code})" if a.type == B else f"({a.code} == 0u)", B, INT, deps)
            return
        if op in (0x71, 0x72) and a.type == B and b.type == B:
            self.push(f"({a.code} {'&&' if op == 0x71 else '||'} {b.code})", B, INT, deps)
            return
        if op in (0x71, 0x73) and a.type == B and b.const == 1:
            self.push(a.code if op == 0x71 else f"!({a.code})", B, INT, deps)
            return
        if op in (0x74, 0x75, 0x76):
            amount = f"{b.const & 31}u" if b.const is not None else f"({self.value(b)} & 31u)"
            if op == 0x74:
                code = f"({self.value(a)} << {amount})"
            elif op == 0x76:
                code = f"({self.value(a)} >> {amount})"
            else:
                code = f"bitcast<u32>(bitcast<i32>({self.value(a)}) >> {amount})"
            self.push(code, I32, INT, deps)
            return
        kind = INT
        const = None
        if op == 0x6A:
            kind = add_kinds(a.kind, b.kind, a.const, b.const)
        elif op == 0x6B:
            if b.kind == INT:
                kind = add_kinds(a.kind, INT, None, -b.const if isinstance(b.const, int) else None)
            if a.const == "sp" and isinstance(b.const, int):
                self.frame_size = max(self.frame_size, b.const)
        elif op in (0x71, 0x72):
            kind = a.kind if b.const is not None else INT
            if isinstance(kind, frozenset):
                # The stack pointer is a multiple of 16
                aligned = op == 0x72 and isinstance(b.const, int) and b.const < 16
                kind = frozenset((region, position | b.const if aligned and isinstance(position, int) else move(position, None)) for region, position in kind)
        elif op in (0xAC, 0xAD):
            kind = (a.kind or INT, INT)
        elif op == 0xA7:
            kind = halves(a.kind)[0]
        elif op == 0x84:
            kind = join(halves(a.kind), halves(b.kind))
        elif op == 0x86 and b.const == 32:
            kind = (INT, halves(a.kind)[0])
        elif op == 0x88 and b.const == 32:
            kind = (halves(a.kind)[1], INT)
        if a.const is not None and b is not None and b.const is not None and op in (0x6A, 0x6B, 0x6C) and a.const != "sp":
            # WGSL rejects overflowing constant expressions
            value = {0x6A: lambda x, y: x + y, 0x6B: lambda x, y: x - y, 0x6C: lambda x, y: x * y}[op](a.const, b.const) & 0xFFFFFFFF
            self.constant(I32, value)
            if isinstance(kind, frozenset):
                self.stack[-1].kind = kind
            return
        self.push(template.format(*(self.value(o) if o.type == B else o.code for o in operands)), result, kind, deps, const)

    def address(self, expr, offset):
        kind = space(expr.kind or INT)
        kind = SHARED if kind == DIRECT else kind
        if CONST_BASE <= offset < self.const_end:
            kind = CONST if kind == INT else (GLOBAL if kind in BUFFERS else ANY)
        elif kind == INT:
            kind = ANY
        code = self.value(expr)
        if offset:
            code = f"({code} + {offset}u)" if expr.const is None or expr.const == "sp" else f"{(expr.const + offset) & 0xffffffff}u"
        return code, kind

    def load(self, op, align, offset):
        _, type_, size, signed = LOADS[op]
        pointer = self.pop()
        code, kind = self.address(pointer, offset)
        if size == 8:
            suffix = "64" if align >= 2 else "64u"
        elif size == 4:
            suffix = "32" if align >= 2 else "32u"
        elif size == 2:
            suffix = "16" if align >= 1 else "16u"
        else:
            suffix = "8"
        value = f"ld{suffix}{kind}({code})"
        if self.record_access(pointer, offset, size, not suffix.endswith("u")):
            words = [self.load_bits(pointer, offset + i, min(size, 4), True) for i in range(0, size, 4)]
            value = f"vec2<u32>({', '.join(words)})" if size == 8 else words[0]
        if signed and size < 4:
            value = f"bitcast<u32>(extractBits(bitcast<i32>({value}), 0u, {size * 8}u))"
        if type_ == F32:
            value = f"bitcast<f32>({value})"
        elif type_ == F64:
            value = f"f64BitsToF32({value})"
        elif type_ == I64 and size < 8:
            value = f"extS64({value})" if signed else f"vec2<u32>({value}, 0u)"
        result_kind = INT
        if type_ in (I32, I64) and size >= 4:
            if isinstance(pointer.kind, frozenset):
                result_kind = self.load_from_stack(pointer.kind, offset)
                if size == 8:
                    result_kind = (result_kind, self.load_from_stack(pointer.kind, offset + 4))
            else:
                result_kind = loaded_kind(pointer.kind, offset)
                if size == 8:
                    result_kind = (result_kind, loaded_kind(pointer.kind, offset + 4))
        self.push_value(value, type_, result_kind)

    def emit_copy(self, name, target, source, size):
        def get_suffix(kind):
            return ANY if kind == INT else SHARED if space(kind) == DIRECT else space(kind)

        copy = name != "memset"
        count = size.const if isinstance(size.const, int) else None
        target_movable = self.record_access(target, 0 if count else None, count or 0, bool(count))
        source_movable = copy and self.record_access(source, 0 if count else None, count or 0, bool(count))
        if target_movable or source_movable:
            for offset, width in [(i, 4) for i in range(0, count - 3, 4)] + [(i, 1) for i in range(count // 4 * 4, count)]:
                value = self.load_bits(source, offset, width, source_movable) if copy else f"(({self.value(source)} & 0xffu) * 0x01010101u)"
                self.store_bits(target, offset, width, target_movable, value)
            return
        suffix = {ARGS: ANY, CONST: ANY, GLOBAL: HEAP}.get(get_suffix(target.kind), get_suffix(target.kind))
        if suffix != STACK and not (isinstance(size.const, int) and size.const % 4 == 0):
            self.atomics.add(suffix)
        if name != "memset":
            suffix += get_suffix(source.kind)
        self.emit(f"{name}{suffix}({self.value(target)}, {self.value(source)}, {self.value(size)});")

    def mark_write(self, kind):
        if space(kind) == ARGS:
            self.args_written = True
        if kind == CONST:
            self.constants_written = True

    def store(self, op, align, offset):
        type_, size = STORES[op]
        value = self.pop()
        pointer = self.pop()
        code, kind = self.address(pointer, offset)
        self.mark_write(kind)
        kind = HEAP if kind == GLOBAL else kind
        if kind in (STACK, ANY) and type_ in (I32, I64) and size >= 4:
            self.store_to_stack(pointer.kind, offset, halves(value.kind)[0])
            if size == 8:
                self.store_to_stack(pointer.kind, offset + 4, halves(value.kind)[1])
        text = self.value(value)
        if type_ == F32:
            text = value.bits or f"bitcast<u32>({text})"
        elif type_ == F64:
            text = f"f32ToF64Bits({text})"
        elif type_ == I64 and size < 8:
            text = f"({text}).x"
        if size == 8:
            suffix = "64" if align >= 2 else "64u"
        elif size == 4:
            suffix = "32" if align >= 2 else "32u"
        elif size == 2:
            suffix = "16" if align >= 1 else "16u"
        else:
            suffix = "8"
        if kind != STACK and (size < 4 or suffix.endswith("u")):
            # Other threads could change the remaining bytes of the word
            self.atomics.add(kind)
        if self.record_access(pointer, offset, size, not suffix.endswith("u")):
            if size == 8:
                value = Expr(text, I64)
                self.materialize(value)
                self.store_bits(pointer, offset, 4, True, f"{value.code}.x")
                self.store_bits(pointer, offset + 4, 4, True, f"{value.code}.y")
            else:
                self.store_bits(pointer, offset, size, True, text)
            return
        self.emit(f"st{suffix}{kind}({code}, {text});")

    def call(self, callee):
        args = [self.pop() for _ in callee.params][::-1]
        if callee.import_:
            self.call_import(callee, args)
            return
        version = self.get_version(callee.index, [arg.kind or INT if type_ in (I32, I64) else INT for arg, type_ in zip(args, callee.params)])
        self.callers[version].add(self.version)
        self.called.add(version)
        text = f"fun{version}({', '.join(self.value(a) for a in args)})"
        if callee.results:
            self.push_value(text, callee.results[0], self.result_kinds.get(version, INT))
        else:
            self.emit(text + ";")

    def call_import(self, callee, args):
        module, name = callee.import_
        values = [self.value(a) for a in args]
        deps = frozenset().union(*(a.deps for a in args)) if args else frozenset()
        if module == "gpu":
            if name == "blockIndex":
                self.push("blockIndex", I32, atom=True)
            elif name == "gridSize":
                self.push(argument_word(0), I32)
            elif name == "trap":
                self.emit("trap();")
            elif name == "fence":
                self.emit("fence();")
            elif name == "waitForLock":
                self.emit(f"waitForLock({values[0]});")
            elif name == "loadCounter":
                position = argument_offset(args[0].kind) if space(args[0].kind) == DIRECT else None
                if position is None:
                    self.push_value(f"ld32{self.address(args[0], 0)[1]}({values[0]})", I32)
                else:
                    self.used_counters.add(position)
                    self.push_value(f"loadCounter(counter{position[0]}_{position[1]}, {values[0]})", I32)
            elif name == "opaque":
                self.push_value(f"opaque_({values[0]})", I32)
            elif name in ("listPointer", "forcePointer"):
                self.push(values[0], I32, LIST if name == "listPointer" else FORCE, deps, atom=args[0].atom)
            elif name == "randomNumber":
                self.push_value("randomNumber()", I32)
            elif name == "unpackHalf":
                self.push(f"unpack2x16float({values[0]}).x", F32, INT, deps)
            elif name == "packHalf":
                self.push(f"(pack2x16float(vec2<f32>({values[0]}, 0.0f)) & 0xffffu)", I32, INT, deps)
            else:
                kind = space(args[0].kind or ANY)
                if kind not in (STACK, DIRECT) and name != "atomicLoad64":
                    self.atomics.add(kind)
                suffix = {INT: ANY, CONST: ANY, ARGS: ANY, GLOBAL: HEAP}.get(kind, kind)
                if isinstance(args[0].kind, frozenset):
                    self.store_to_stack(args[0].kind, 0, halves(args[-1].kind)[0])
                    result_kind = self.load_from_stack(args[0].kind, 0)
                else:
                    result_kind = loaded_kind(args[0].kind, None)
                size = 8 if I64 in callee.params or I64 in callee.results or F64 in callee.params else 4
                if self.record_access(args[0], 0, size):
                    self.frame_atomic(ATOMICS[name], args, callee.results[0], result_kind)
                else:
                    self.push_value(f"atomic{ATOMICS[name]}_{suffix}({', '.join(values)})", callee.results[0], result_kind)
            return
        if name in NO_OPS:
            if callee.results:
                self.push(ZERO[callee.results[0]], callee.results[0], const=0, atom=True)
        elif name == "sincosf":
            angle = Expr(values[0], F32, INT, deps)
            self.materialize(angle)
            for function, address in (("sin", args[1]), ("cos", args[2])):
                self.store_bits(address, 0, 4, self.record_access(address, 0, 4), f"bitcast<u32>({function}({angle.code}))")
        elif name in ("memcpy", "memmove", "memset"):
            self.mark_write(args[0].kind)
            if name != "memset":
                self.copy_to_stack(args[0].kind, args[1].kind, args[2].const)
            self.emit_copy(name, *args)
            self.push(values[0], I32, args[0].kind, deps)
        elif name in MATH:
            for arg in args:
                if arg.deps or not arg.atom:
                    self.materialize(arg)
            self.push(MATH[name].format(*(self.value(a) for a in args)), callee.results[0], INT, frozenset().union(*(a.deps for a in args)))
        else:
            raise NotImplementedError(f"{self.function.name} calls {name}")

    # Only one thread accesses the stack
    def frame_atomic(self, name, args, type_, kind):
        _, params, value, returned = STACK_ATOMICS[name]
        words = [self.frame_word(args[0], 0)[0]]
        if WGSL_TYPES[type_] == "vec2<u32>" or name == "AddD":
            words.append(self.frame_word(args[0], 4)[0])
        self.push_value(words[0] if len(words) == 1 else f"vec2<u32>({', '.join(words)})", I32 if len(words) == 1 else I64, kind)
        old = self.pop()
        names = {"x": old.code, **dict(zip(re.findall(r"(\w): ", params), (self.value(arg) for arg in args[1:])))}

        def insert(code):
            return re.sub(r"(?<![\w.])[xvc]\b", lambda match: names[match.group()], code)

        if value:
            if len(words) == 1:
                self.emit(f"{words[0]} = {insert(value)};")
            else:
                new = Expr(insert(value), I64)
                self.materialize(new)
                for word, half in zip(words, "xy"):
                    self.emit(f"{word} = {new.code}.{half};")
        self.push(insert(returned), F32 if returned.startswith(("bitcast<f32>", "f64")) else old.type, kind, atom=returned == "x")


# --------------------------------------------------------------------------------------------------------------------
# WGSL runtime library
# --------------------------------------------------------------------------------------------------------------------

LOCK_BITS = 16  # Matches ReservedCounterBytes in WebGpuRuntime.cpp


def argument_word(index):
    return f"args[{index // 4}][{index % 4}]"


def memory_functions(atomic_memories):
    """Loads, stores and atomic operations for all address spaces"""
    result = []
    indices = {name: f"(a - {base}u) >> 2u" for name, (base, _) in MEMORIES.items()}
    words = {name: f"{name}[{index}]" for name, index in indices.items()}
    load = {name: f"atomicLoad(&{word})" if name in atomic_memories else word for name, word in words.items()}
    store = {name: f"pendingStores ^= atomicExchange(&{word}, v);" if name in atomic_memories else f"{word} = v;" for name, word in words.items()}
    # Several threads may store to the same word at the same time, even the same value to the same bits
    store_bits = {
        name: (
            f"let i = {indices[name]}; var x = atomicLoad(&{name}[i]); for (var iteration = 0u; iteration < 4294967295u; iteration++) {{ "
            f"let r = atomicCompareExchangeWeak(&{name}[i], x, x ^ ((x ^ (v << shift)) & (mask << shift))); "
            "pendingStores ^= r.old_value; if r.exchanged { break; } x = r.old_value; }"
            if name in atomic_memories
            else f"let old = {word}; {word} = old ^ ((old ^ (v << shift)) & (mask << shift));"
        )
        for name, word in words.items()
    }

    def by_memory(code):
        """Runs the code for the memory with the address a, which is in the memory of the counters, pointers or grids"""
        return f"if a >= {GRIDS_BASE}u {{ {code['grids']} }} else if a >= {POINTERS_BASE}u {{ {code['pointers']} }} else {{ {code['counters']} }}"

    result.append("var<private> pendingStores = 0u;")
    result.append(f"fn ld32P(a: u32) -> u32 {{ {by_memory({name: f'return {code};' for name, code in load.items()})} }}")
    result.append(f"fn ld32L(a: u32) -> u32 {{ return {load['lists']}; }}")
    result.append(f"fn ld32F(a: u32) -> u32 {{ return {load['forces']}; }}")
    result.append(f"fn ld32E(a: u32) -> u32 {{ return {load['entities']}; }}")
    result.append(
        f"fn ld32H(a: u32) -> u32 {{ if a >= {ENTITIES_BASE}u {{ return ld32E(a); }} if a >= {FORCES_BASE}u {{ return ld32F(a); }} "
        f"if a >= {LISTS_BASE}u {{ return ld32L(a); }} return ld32P(a); }}"
    )
    result.append("fn ld32S(a: u32) -> u32 { return stack[a >> 2u]; }")
    result.append(f"fn ld32C(a: u32) -> u32 {{ let i = (a - {CONST_BASE}u) >> 2u; return consts[i >> 2u][i & 3u]; }}")
    result.append(f"fn ld32A(a: u32) -> u32 {{ let i = (a - {ARGS_BASE}u) >> 2u; return args[i >> 2u][i & 3u]; }}")
    result.append(f"fn ld32G(a: u32) -> u32 {{ if a >= {HEAP_BASE}u {{ return ld32H(a); }} if a >= {ARGS_BASE}u {{ return ld32A(a); }} return ld32C(a); }}")
    result.append(
        f"fn ld32U(a: u32) -> u32 {{ if a >= {HEAP_BASE}u {{ return ld32H(a); }} if a < {CONST_BASE}u {{ return ld32S(a); }} "
        f"if a >= {ARGS_BASE}u {{ return ld32A(a); }} return ld32C(a); }}"
    )
    # Kernels with one thread see their own changes, all others get the value of the start of their workgroup
    result.append(f"fn loadCounter(value: u32, a: u32) -> u32 {{ if {argument_word(0)} == 1u {{ return ld32P(a); }} return value; }}")
    result.append(f"fn st32P(a: u32, v: u32) {{ {by_memory(store)} }}")
    result.append(f"fn st32L(a: u32, v: u32) {{ {store['lists']} }}")
    result.append(f"fn st32F(a: u32, v: u32) {{ {store['forces']} }}")
    result.append(f"fn st32E(a: u32, v: u32) {{ {store['entities']} }}")
    result.append("fn st32S(a: u32, v: u32) { stack[a >> 2u] = v; }")
    shift = "let shift = (a & 3u) * 8u;"
    result.append(f"fn stBitsP(a: u32, v: u32, mask: u32) {{ {shift} {by_memory(store_bits)} }}")
    result.append(f"fn stBitsL(a: u32, v: u32, mask: u32) {{ {shift} {store_bits['lists']} }}")
    result.append(f"fn stBitsF(a: u32, v: u32, mask: u32) {{ {shift} {store_bits['forces']} }}")
    result.append(f"fn stBitsE(a: u32, v: u32, mask: u32) {{ {shift} {store_bits['entities']} }}")
    result.append(
        f"fn stBitsS(a: u32, v: u32, mask: u32) {{ {shift} let old = stack[a >> 2u]; "
        "stack[a >> 2u] = old ^ ((old ^ (v << shift)) & (mask << shift)); }"
    )
    for name, params, arguments in (("st32", "v: u32", "v"), ("stBits", "v: u32, mask: u32", "v, mask")):
        result.append(
            f"fn {name}H(a: u32, {params}) {{ if a >= {ENTITIES_BASE}u {{ {name}E(a, {arguments}); }} else if a >= {FORCES_BASE}u {{ {name}F(a, {arguments}); }} "
            f"else if a >= {LISTS_BASE}u {{ {name}L(a, {arguments}); }} else {{ {name}P(a, {arguments}); }} }}"
        )
        result.append(
            f"fn {name}U(a: u32, {params}) {{ if a >= {HEAP_BASE}u {{ {name}H(a, {arguments}); }} else if a < {CONST_BASE}u {{ {name}S(a, {arguments}); }} "
            "else { fail(); } }"
        )
    for space in "HPLFESCAGU":
        result.append(f"fn ld8{space}(a: u32) -> u32 {{ return (ld32{space}(a) >> ((a & 3u) * 8u)) & 0xffu; }}")
        result.append(f"fn ld16{space}(a: u32) -> u32 {{ return (ld32{space}(a) >> ((a & 2u) * 8u)) & 0xffffu; }}")
        result.append(f"fn ld64{space}(a: u32) -> vec2<u32> {{ let x = ld32{space}(a); return vec2<u32>(x, ld32{space}(a + 4u)); }}")
        result.append(f"fn ld16u{space}(a: u32) -> u32 {{ let x = ld8{space}(a); return x | (ld8{space}(a + 1u) << 8u); }}")
        result.append(f"fn ld32u{space}(a: u32) -> u32 {{ let x = ld16u{space}(a); return x | (ld16u{space}(a + 2u) << 16u); }}")
        result.append(f"fn ld64u{space}(a: u32) -> vec2<u32> {{ let x = ld32u{space}(a); return vec2<u32>(x, ld32u{space}(a + 4u)); }}")
    for space in "HPLFESU":
        result.append(f"fn st8{space}(a: u32, v: u32) {{ stBits{space}(a, v & 0xffu, 0xffu); }}")
        result.append(f"fn st16{space}(a: u32, v: u32) {{ stBits{space}(a, v & 0xffffu, 0xffffu); }}")
        result.append(f"fn st64{space}(a: u32, v: vec2<u32>) {{ st32{space}(a, v.x); st32{space}(a + 4u, v.y); }}")
        result.append(f"fn st16u{space}(a: u32, v: u32) {{ st8{space}(a, v); st8{space}(a + 1u, v >> 8u); }}")
        result.append(f"fn st32u{space}(a: u32, v: u32) {{ st16u{space}(a, v); st16u{space}(a + 2u, v >> 16u); }}")
        result.append(f"fn st64u{space}(a: u32, v: vec2<u32>) {{ st32u{space}(a, v.x); st32u{space}(a + 4u, v.y); }}")
    for t in "HPLFESU":
        result.append(f"""fn memset{t}(target_: u32, value: u32, size: u32) {{
    let word = (value & 0xffu) * 0x01010101u;
    if ((target_ | size) & 3u) == 0u {{
        for (var i = 0u; i < size; i += 4u) {{ st32{t}(target_ + i, word); }}
    }} else {{
        for (var i = 0u; i < size; i += 1u) {{ st8{t}(target_ + i, value); }}
    }}
}}""")
        for s in "HPLFESCAGU":
            result.append(f"""fn memcpy{t}{s}(target_: u32, source: u32, size: u32) {{
    if ((target_ | source | size) & 3u) == 0u {{
        for (var i = 0u; i < size; i += 4u) {{ st32{t}(target_ + i, ld32{s}(source + i)); }}
    }} else {{
        for (var i = 0u; i < size; i += 1u) {{ st8{t}(target_ + i, ld8{s}(source + i)); }}
    }}
}}""")
            result.append(f"""fn memmove{t}{s}(target_: u32, source: u32, size: u32) {{
    if target_ <= source || target_ >= source + size {{ memcpy{t}{s}(target_, source, size); return; }}
    if ((target_ | source | size) & 3u) == 0u {{
        for (var i = size; i > 0u; i -= 4u) {{ st32{t}(target_ + i - 4u, ld32{s}(source + i - 4u)); }}
    }} else {{
        for (var i = size; i > 0u; i -= 1u) {{ st8{t}(target_ + i - 1u, ld8{s}(source + i - 1u)); }}
    }}
}}""")
    # Kernels continue after an invalid memory access. The loops only have to end early for errors that the kernels detect on their own.
    result.append("fn fail() { atomicStore(&counters[0], 1u); }")
    result.append("fn trap() { trapped = true; fail(); }")
    # Atomics on different addresses are not ordered, so other threads may see an unlocked lock before the values stored under it. A thread knows
    # that its stores have taken effect when it gets their old values back. Fences and locks therefore depend on these values in a way that a
    # compiler cannot remove: the branch of the fence is practically never taken, and any value except 1 means unlocked.
    result.append("fn fence() { if pendingStores == 2654435761u { atomicAdd(&counters[1], 1u); } pendingStores = 0u; }")
    # Without random waiting times ten thousands of threads that want the same lock would slow down each other until the driver resets the GPU
    result.append("""fn waitForLock(attempt: u32) {
    if noise == 0u { noise = blockIndex * 747796405u + 1u; }
    let limit = 1u << min(attempt, 11u);
    for (var i = ((noise >> 16u) * limit) >> 16u; i < limit; i++) { noise = noise * 1664525u + 1013904223u; }
    if noise == 2654435761u { atomicAdd(&counters[1], 1u); }
}""")
    result.append("fn unlock(lock: u32, x: vec2<u32>, y: vec2<u32>) { atomicStore(&counters[lock], select(0u, 2u, any(x != y))); }")
    for name in atomic_memories:
        result += atomic_functions(name, indices[name])

    zero = {"u32": "0u", "f32": "0.0f", "vec2<u32>": "vec2<u32>()"}
    for name, (params, arguments, type_) in ATOMIC_SIGNATURES.items():
        params = f"a: u32{', ' if params else ''}{params}"
        arguments = f"a{', ' if arguments else ''}{arguments}"
        # A memory that is not atomic must not be modified by the kernel, which NOT_ATOMIC guarantees if the analysis is not able to prove it
        other = f"return ld64{{}}(a);" if name == "Load64" else f"fail(); return {zero[type_]};"
        calls = {memory: f"return atomic{name}_{memory}({arguments});" if memory in atomic_memories else other for memory in MEMORIES}
        result.append(f"fn atomic{name}_D({params}) -> {type_} {{ if a < {POINTERS_BASE}u {{ {calls['counters']} }} {other.format('P')} }}")
        result.append(f"fn atomic{name}_P({params}) -> {type_} {{ {by_memory(calls)} }}".replace("ld64{}", "ld64P"))
        result.append(f"fn atomic{name}_L({params}) -> {type_} {{ {calls['lists'].format('L')} }}")
        result.append(f"fn atomic{name}_F({params}) -> {type_} {{ {calls['forces'].format('F')} }}")
        result.append(f"fn atomic{name}_E({params}) -> {type_} {{ {calls['entities'].format('E')} }}")
        result.append(
            f"fn atomic{name}_H({params}) -> {type_} {{ if a >= {ENTITIES_BASE}u {{ return atomic{name}_E({arguments}); }} "
            f"if a >= {FORCES_BASE}u {{ return atomic{name}_F({arguments}); }} if a >= {LISTS_BASE}u {{ return atomic{name}_L({arguments}); }} "
            f"return atomic{name}_P({arguments}); }}"
        )
        result.append(f"fn atomic{name}_U({params}) -> {type_} {{ if a < {CONST_BASE}u {{ return atomic{name}_S({arguments}); }} return atomic{name}_H({arguments}); }}")
    for name, (type_, params, value, returned) in STACK_ATOMICS.items():
        load, store = ("ld64S", "st64S") if type_ == "vec2<u32>" or name == "AddD" else ("ld32S", "st32S")
        result.append(f"fn atomic{name}_S(a: u32{params}) -> {type_} {{ let x = {load}(a); {f'{store}(a, {value});' if value else ''} return {returned}; }}")
    return result


# name: (parameters, arguments, type)
ATOMIC_SIGNATURES = {name: ("v: u32", "v", "u32") for name in ("Add", "Or", "And", "Exchange", "MinU", "MaxU", "MinS", "MaxS")}
ATOMIC_SIGNATURES.update({name: ("v: f32", "v", "f32") for name in ("AddF", "AddD")})
ATOMIC_SIGNATURES.update({name: ("v: vec2<u32>", "v", "vec2<u32>") for name in ("Add64", "Or64", "Min64", "Max64", "Exchange64")})
ATOMIC_SIGNATURES["CompareExchange"] = ("c: u32, v: u32", "c, v", "u32")
ATOMIC_SIGNATURES["CompareExchange64"] = ("c: vec2<u32>, v: vec2<u32>", "c, v", "vec2<u32>")
ATOMIC_SIGNATURES["Load64"] = ("", "", "vec2<u32>")

# name: (type, parameters, new value, result), only one thread accesses the stack
V32, V64, VF = ", v: u32", ", v: vec2<u32>", ", v: f32"
STACK_ATOMICS = {
    "Add": ("u32", V32, "x + v", "x"), "Or": ("u32", V32, "x | v", "x"), "And": ("u32", V32, "x & v", "x"), "Exchange": ("u32", V32, "v", "x"),
    "MinU": ("u32", V32, "min(x, v)", "x"), "MaxU": ("u32", V32, "max(x, v)", "x"),
    "MinS": ("u32", V32, "bitcast<u32>(min(bitcast<i32>(x), bitcast<i32>(v)))", "x"),
    "MaxS": ("u32", V32, "bitcast<u32>(max(bitcast<i32>(x), bitcast<i32>(v)))", "x"),
    "CompareExchange": ("u32", ", c: u32, v: u32", "select(x, v, x == c)", "x"),
    "AddF": ("f32", VF, "bitcast<u32>(bitcast<f32>(x) + v)", "bitcast<f32>(x)"), "AddD": ("f32", VF, "addF64Bits(x, f32ToF64Bits(v))", "f64BitsToF32(x)"),
    "Add64": ("vec2<u32>", V64, "add64(x, v)", "x"), "Or64": ("vec2<u32>", V64, "x | v", "x"),
    "Min64": ("vec2<u32>", V64, "select(x, v, ltU64(v, x))", "x"), "Max64": ("vec2<u32>", V64, "select(x, v, ltU64(x, v))", "x"),
    "Exchange64": ("vec2<u32>", V64, "v", "x"), "CompareExchange64": ("vec2<u32>", ", c: vec2<u32>, v: vec2<u32>", "select(x, v, all(x == c))", "x"),
    "Load64": ("vec2<u32>", "", "", "x"),
}


def atomic_functions(memory, index):
    """Atomic operations on a memory that consists of atomics"""
    result = []
    for name, function in (("Add", "Add"), ("Or", "Or"), ("And", "And"), ("Exchange", "Exchange"), ("MinU", "Min"), ("MaxU", "Max")):
        result.append(f"fn atomic{name}_{memory}(a: u32, v: u32) -> u32 {{ return atomic{function}(&{memory}[{index}], v); }}")
    # Loops around atomicCompareExchangeWeak, WGSL has neither signed atomics on unsigned memory nor floating point atomics
    for name in ("MinS", "MaxS", "AddF"):
        type_, _, value, returned = STACK_ATOMICS[name]
        result.append(
            f"fn atomic{name}_{memory}(a: u32, v: {type_}) -> {type_} {{ let i = {index}; var x = atomicLoad(&{memory}[i]); "
            f"for (var iteration = 0u; iteration < 4294967295u; iteration++) {{ let r = atomicCompareExchangeWeak(&{memory}[i], x, {value}); if r.exchanged {{ break; }} x = r.old_value; }} return {returned}; }}"
        )
    result.append(
        f"fn atomicCompareExchange_{memory}(a: u32, c: u32, v: u32) -> u32 {{ let i = {index}; "
        f"for (var iteration = 0u; iteration < 4294967295u; iteration++) {{ let r = atomicCompareExchangeWeak(&{memory}[i], c, v); if r.exchanged || r.old_value != c {{ return r.old_value; }} }} return 0u; }}"
    )
    # A carry between the halves is not atomic with the first addition, but the sum is always right in the end
    result.append(
        f"""fn atomicAdd64_{memory}(a: u32, v: vec2<u32>) -> vec2<u32> {{
    let i = {index};
    let lo = atomicAdd(&{memory}[i], v.x);
    let carry = select(0u, 1u, lo + v.x < lo);
    let high = v.y + carry;
    if high == 0u {{ return vec2<u32>(lo, atomicLoad(&{memory}[i + 1u])); }}
    return vec2<u32>(lo, atomicAdd(&{memory}[i + 1u], high));
}}"""
    )
    result.append(
        f"""fn atomicOr64_{memory}(a: u32, v: vec2<u32>) -> vec2<u32> {{
    let i = {index};
    var x = vec2<u32>();
    if v.x != 0u {{ x.x = atomicOr(&{memory}[i], v.x); }} else {{ x.x = atomicLoad(&{memory}[i]); }}
    if v.y != 0u {{ x.y = atomicOr(&{memory}[i + 1u], v.y); }} else {{ x.y = atomicLoad(&{memory}[i + 1u]); }}
    return x;
}}"""
    )
    # WebGPU has no 64-bit atomics: striped locks at the begin of the counters. Many threads often want to store the same value or a value that is
    # already exceeded, or do not find the value they expect. They leave without the lock because they would block each other for seconds
    # otherwise. The value is consistent if nobody holds the lock after it has been read and its upper half has not changed until then. The loops
    # do not end within the locked part because a compiler could move it behind the loop then, where a thread waits for the others of its group.
    lock = f"16u + (((a >> 3u) * 2654435761u) >> {32 - LOCK_BITS}u)"
    pair = f"vec2<u32>(atomicLoad(&{memory}[i]), atomicLoad(&{memory}[i + 1u]))"
    exchange = f"vec2<u32>(atomicExchange(&{memory}[i], y.x), atomicExchange(&{memory}[i + 1u], y.y))"
    loop = "for (var iteration = 0u; iteration < 4294967295u; iteration++)"
    unchanged = {
        "Load64": "", "Min64": "!ltU64(v, x)", "Max64": "!ltU64(x, v)", "Exchange64": "all(x == v)", "CompareExchange64": "any(x != c)",
    }
    for name, condition in unchanged.items():
        type_, params, value, _ = STACK_ATOMICS[name]
        write = f"let y = {value}; unlock(lock, {exchange}, x);" if value else "unlock(lock, x, x.yx);"
        leave = (
            f"let high = atomicLoad(&{memory}[i + 1u]); x = vec2<u32>(atomicLoad(&{memory}[i]), high); "
            f"if {condition} {{ if atomicLoad(&counters[lock]) != 1u && atomicLoad(&{memory}[i + 1u]) == high {{ return x; }} continue; }} "
            if value
            else ""
        )
        result.append(
            f"fn atomic{name}_{memory}(a: u32{params}) -> {type_} {{ let i = {index}; let lock = {lock}; var x: vec2<u32>; "
            f"var done = false; {loop} {{ if done {{ break; }} {leave}"
            f"if atomicExchange(&counters[lock], 1u) != 1u {{ x = {pair}; {write} done = true; }} else {{ waitForLock(iteration); }} }} return x; }}"
        )
    result.append(
        f"fn atomicAddD_{memory}(a: u32, v: f32) -> f32 {{ let i = {index}; let lock = {lock}; let w = f32ToF64Bits(v); "
        f"var x: vec2<u32>; var done = false; {loop} {{ if done {{ break; }} if atomicExchange(&counters[lock], 1u) != 1u {{ "
        f"x = {pair}; let y = addF64Bits(x, w); unlock(lock, {exchange}, x); done = true; }} else {{ waitForLock(iteration); }} }} return f64BitsToF32(x); }}"
    )
    return result


COMMON = re.split(r"\n(?=(?:fn|var<private>) )", """var<private> trapped = false;
var<private> noise = 0u;
var<private> randomState = 0u;
var<private> blockIndex = 0u;
var<private> sp = 0u;
var<private> infinityBits = 0x7f800000u;
fn inf() -> f32 { return bitcast<f32>(infinityBits); }
fn nan() -> f32 { return bitcast<f32>(infinityBits | 0x400000u); }
fn opaque_(x: u32) -> u32 { return x ^ args[7][2]; }
fn randomHash(x: u32) -> u32 { let y = ((x >> ((x >> 28u) + 4u)) ^ x) * 277803737u; return (y >> 22u) ^ y; }
fn randomNumber() -> u32 {
    if randomState == 0u { randomState = randomHash(randomHash(args[7][1]) + blockIndex * 747796405u + 2891336453u) | 1u; }
    randomState = randomState * 747796405u + 2891336453u;
    return randomHash(randomState) >> 1u;
}
fn rotl32(x: u32, n: u32) -> u32 { let s = n & 31u; if s == 0u { return x; } return (x << s) | (x >> (32u - s)); }
fn copySign(x: f32, y: f32) -> f32 { return bitcast<f32>((bitcast<u32>(x) & 0x7fffffffu) | (bitcast<u32>(y) & 0x80000000u)); }
fn tanhSafe(x: f32) -> f32 { return tanh(clamp(x, -20.0f, 20.0f)); }
fn powi(x: f32, n: u32) -> f32 {
    var e = abs(bitcast<i32>(n)); var b = x; var r = 1.0f;
    for (var iteration = 0u; iteration < 4294967295u; iteration++) { if e == 0 { break; } if (e & 1) != 0 { r *= b; } b *= b; e = e >> 1u; }
    if bitcast<i32>(n) < 0 { return 1.0f / r; } return r;
}
fn extS64(x: u32) -> vec2<u32> { return vec2<u32>(x, bitcast<u32>(bitcast<i32>(x) >> 31u)); }
fn add64(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> { let lo = a.x + b.x; return vec2<u32>(lo, a.y + b.y + select(0u, 1u, lo < a.x)); }
fn sub64(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> { return vec2<u32>(a.x - b.x, a.y - b.y - select(0u, 1u, a.x < b.x)); }
fn mulWide(a: u32, b: u32) -> vec2<u32> {
    let al = a & 0xffffu; let ah = a >> 16u; let bl = b & 0xffffu; let bh = b >> 16u;
    let ll = al * bl; let lh = al * bh; let hl = ah * bl;
    let mid = (ll >> 16u) + (lh & 0xffffu) + (hl & 0xffffu);
    return vec2<u32>((ll & 0xffffu) | (mid << 16u), ah * bh + (lh >> 16u) + (hl >> 16u) + (mid >> 16u));
}
fn mul64(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> { let r = mulWide(a.x, b.x); return vec2<u32>(r.x, r.y + a.x * b.y + a.y * b.x); }
fn ltU64(a: vec2<u32>, b: vec2<u32>) -> bool { return a.y < b.y || (a.y == b.y && a.x < b.x); }
fn ltS64(a: vec2<u32>, b: vec2<u32>) -> bool { return bitcast<i32>(a.y) < bitcast<i32>(b.y) || (a.y == b.y && a.x < b.x); }
fn shl64(a: vec2<u32>, n: u32) -> vec2<u32> {
    let s = n & 63u;
    if s == 0u { return a; }
    if s >= 32u { return vec2<u32>(0u, a.x << (s - 32u)); }
    return vec2<u32>(a.x << s, (a.y << s) | (a.x >> (32u - s)));
}
fn shrU64(a: vec2<u32>, n: u32) -> vec2<u32> {
    let s = n & 63u;
    if s == 0u { return a; }
    if s >= 32u { return vec2<u32>(a.y >> (s - 32u), 0u); }
    return vec2<u32>((a.x >> s) | (a.y << (32u - s)), a.y >> s);
}
fn shrS64(a: vec2<u32>, n: u32) -> vec2<u32> {
    let s = n & 63u;
    let h = bitcast<i32>(a.y);
    if s == 0u { return a; }
    if s >= 32u { return vec2<u32>(bitcast<u32>(h >> (s - 32u)), bitcast<u32>(h >> 31u)); }
    return vec2<u32>((a.x >> s) | (a.y << (32u - s)), bitcast<u32>(h >> s));
}
fn rotl64(a: vec2<u32>, n: u32) -> vec2<u32> { let s = n & 63u; if s == 0u { return a; } return shl64(a, s) | shrU64(a, 64u - s); }
fn clz64(a: vec2<u32>) -> vec2<u32> { return vec2<u32>(select(countLeadingZeros(a.y), 32u + countLeadingZeros(a.x), a.y == 0u), 0u); }
fn ctz64(a: vec2<u32>) -> vec2<u32> { return vec2<u32>(select(countTrailingZeros(a.x), 32u + countTrailingZeros(a.y), a.x == 0u), 0u); }
fn popcnt64(a: vec2<u32>) -> vec2<u32> { return vec2<u32>(countOneBits(a.x) + countOneBits(a.y), 0u); }
fn divRemU64(a: vec2<u32>, b: vec2<u32>) -> vec4<u32> {
    if a.y == 0u && b.y == 0u { if b.x == 0u { return vec4<u32>(); } return vec4<u32>(a.x / b.x, 0u, a.x % b.x, 0u); }
    var q = vec2<u32>(); var r = vec2<u32>();
    for (var i = 63i; i >= 0i; i -= 1i) {
        let overflow = (r.y >> 31u) != 0u;
        r = shl64(r, 1u);
        r.x |= shrU64(a, u32(i)).x & 1u;
        if overflow || !ltU64(r, b) { r = sub64(r, b); if i >= 32i { q.y |= 1u << u32(i - 32i); } else { q.x |= 1u << u32(i); } }
    }
    return vec4<u32>(q, r);
}
fn neg64(a: vec2<u32>) -> vec2<u32> { return sub64(vec2<u32>(), a); }
fn abs64(a: vec2<u32>) -> vec2<u32> { if (a.y >> 31u) != 0u { return neg64(a); } return a; }
fn divS64(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> { let q = divRemU64(abs64(a), abs64(b)).xy; if ((a.y ^ b.y) >> 31u) != 0u { return neg64(q); } return q; }
fn remS64(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> { let r = divRemU64(abs64(a), abs64(b)).zw; if (a.y >> 31u) != 0u { return neg64(r); } return r; }
fn u64ToF32(a: vec2<u32>) -> f32 { return f32(a.y) * 4294967296.0f + f32(a.x); }
fn s64ToF32(a: vec2<u32>) -> f32 { if (a.y >> 31u) != 0u { return -u64ToF32(neg64(a)); } return u64ToF32(a); }
fn f32ToU64(x: f32) -> vec2<u32> { if x <= 0.0f { return vec2<u32>(); } let hi = floor(x / 4294967296.0f); return vec2<u32>(u32(x - hi * 4294967296.0f), u32(hi)); }
fn f32ToS64(x: f32) -> vec2<u32> { if x < 0.0f { return neg64(f32ToU64(-x)); } return f32ToU64(x); }
fn f32ToF64Bits(x: f32) -> vec2<u32> {
    let b = bitcast<u32>(x); let e = (b >> 23u) & 0xffu; let m = b & 0x7fffffu; let s = b & 0x80000000u;
    if e == 0u { return vec2<u32>(0u, s); }
    if e == 255u { return vec2<u32>(0u, s | 0x7ff00000u | (m >> 3u)); }
    return vec2<u32>(m << 29u, s | ((e + 896u) << 20u) | (m >> 3u));
}
fn f64BitsToF32(a: vec2<u32>) -> f32 {
    let s = a.y & 0x80000000u; let e = i32((a.y >> 20u) & 0x7ffu) - 896i;
    if e <= 0i { return 0.0f; }
    if e >= 255i { return bitcast<f32>(s | infinityBits); }
    let m = ((a.y & 0xfffffu) << 3u) | (a.x >> 29u);
    let rounded = (s | (u32(e) << 23u) | m) + ((a.x >> 28u) & 1u);
    return bitcast<f32>(rounded);
}
// Sum of two double precision numbers, needed to accumulate small contributions
fn addF64Bits(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
    var x = a; var y = b;
    if ltU64(vec2<u32>(x.x, x.y & 0x7fffffffu), vec2<u32>(y.x, y.y & 0x7fffffffu)) { x = b; y = a; }
    let ex = (x.y >> 20u) & 0x7ffu; let ey = (y.y >> 20u) & 0x7ffu;
    if ey == 0u || ex == 0x7ffu { return x; }
    let shift = ex - ey;
    if shift > 54u { return x; }
    let mx = shl64(vec2<u32>(x.x, (x.y & 0xfffffu) | 0x100000u), 2u);
    let my = shrU64(shl64(vec2<u32>(y.x, (y.y & 0xfffffu) | 0x100000u), 2u), shift);
    let sign = x.y & 0x80000000u;
    var m: vec2<u32>; var e = i32(ex);
    if ((x.y ^ y.y) >> 31u) == 0u { m = add64(mx, my); } else { m = sub64(mx, my); }
    if all(m == vec2<u32>()) { return vec2<u32>(); }
    let position = 63i - i32(clz64(m).x);
    e += position - 54i;
    if e <= 0i { return vec2<u32>(0u, sign); }
    if position > 52i { m = shrU64(add64(m, shl64(vec2<u32>(1u, 0u), u32(position - 53i))), u32(position - 52i)); } else { m = shl64(m, u32(52i - position)); }
    if (m.y & 0x200000u) != 0u { m = shrU64(m, 1u); e += 1i; }
    return vec2<u32>(m.x, sign | (u32(e) << 20u) | (m.y & 0xfffffu));
}""")


def bindings(atomic_memories, num_constant_bytes):
    result = [
        f"@group(0) @binding(1) var<uniform> consts: array<vec4<u32>, {(num_constant_bytes + 15) // 16}>;",
        f"@group(0) @binding(2) var<uniform> args: array<vec4<u32>, {(ARGS_BLOB_OFFSET + MAX_BLOB_BYTES) // 16}>;",
    ]
    for name, (_, binding) in MEMORIES.items():
        element = "atomic<u32>" if name in atomic_memories else "u32"
        result.append(f"@group(0) @binding({binding}) var<storage, read_write> {name}: array<{element}>;")
    return "\n".join(result) + "\n"


def split_library(declarations):
    """Names and code of the functions and variables of the runtime library"""
    result = {}
    for code in declarations:
        name = re.match(r"(?:fn|var<private>) (\w+)", code).group(1)
        assert name not in result, name
        result[name] = code
    return result


def find_used(library, code):
    """Names of all declarations of the library that are needed by the code"""
    result, pending = set(), [code]
    while pending:
        for name in set(re.findall(r"\b[A-Za-z_]\w*\b", pending.pop())):
            if name in library and name not in result:
                result.add(name)
                pending.append(library[name])
    return sorted(result)


# --------------------------------------------------------------------------------------------------------------------
# Kernels
# --------------------------------------------------------------------------------------------------------------------

# Memories that a kernel does not modify with atomic operations although the analysis is not able to prove it. Other threads must not write to
# the same words either. A kernel that violates this aborts.
NOT_ATOMIC = {
    "cudaNextTimestep_physics_init": ("lists", "entities"),
    "cudaNextTimestep_physics_fillGrids": ("lists", "entities"),
    "cudaNextTimestep_physics_calcFluidForces": ("entities",),
    "cudaNextTimestep_physics_verletPositionUpdate": ("entities",),
    "cudaNextTimestep_physics_applyForces": ("entities",),
    "cudaNextTimestep_physics_moveEnergyParticlesNearSolids": ("entities",),
    "cudaNextTimestep_physics_calcDistanceForces": ("entities",),
    "cudaNextTimestep_physics_calcDistanceAndAngularForces": ("entities",),
    "cudaNextTimestep_physics_verletVelocityUpdate": ("entities",),
    "cudaNextTimestep_cellState_substep1": ("entities",),
    "cudaNextTimestep_cellType_prepare_substep1": ("entities",),
    "cudaNextTimestep_cellType_attacker_findTargets": ("grids", "lists", "entities"),
    "cudaNextTimestep_cellType_detonator_updateStates": ("entities",),
    "cudaNextTimestep_cellType_detonator_propagateExplosions": ("entities",),
    "cudaNextTimestep_physics_applyFriction": ("grids", "lists", "entities"),
    "cudaNextTimestep_signal_setSignal": ("entities",),
    "cudaNextTimestep_cellType_sensor_scan": ("grids", "entities"),
    "cudaNextTimestep_cellType_sensor_publish": ("grids",),
    "cudaExtractAttackEventData": ("grids", "lists", "forces", "entities"),
    "cudaExtractDetonationEventData": ("grids", "lists", "forces", "entities"),
    "cudaExtractFluidParticleData": ("grids", "lists", "forces", "entities"),
    "cudaExtractLineIndices": ("grids", "lists", "forces", "entities"),
    "cudaExtractObjectData": ("grids", "lists", "forces", "entities"),
    "cudaExtractSelectedConnectionData": ("grids", "lists", "forces", "entities"),
    "cudaExtractSelectedObjectData": ("grids", "lists", "forces", "entities"),
    "cudaExtractShadowGrid": ("lists", "forces", "entities"),
    "cudaExtractTriangleIndices": ("grids", "lists", "forces", "entities"),
}


def get_atomic_memories(name, kinds):
    result = ["counters"]
    memory_kinds = (("grids", SHARED), ("lists", LIST), ("forces", FORCE), ("entities", ENTITY))
    result += [memory for memory, kind in memory_kinds if kinds - ({DIRECT, SHARED, LIST, FORCE, ENTITY} - {kind})]
    return tuple(memory for memory in result if memory not in NOT_ATOMIC.get(name, ()))


SCALARS = {"bool", "int", "unsigned int", "float", "double", "unsigned long", "long", "unsigned long long", "long long", "unsigned char", "char", "short", "unsigned short"}

# Structures with one scalar are passed like the scalar, here a pointer
POINTER_STRUCTURES = {"SelectionResult"}


def get_kind(parameter, index):
    if parameter.endswith("*") or parameter in POINTER_STRUCTURES:
        return HEAP
    return INT if parameter in SCALARS else argument(ARGS, index, 0)


def split_parameters(signature):
    text = signature[signature.index("(") + 1:signature.rindex(")")]
    result, depth, current = [], 0, ""
    for c in text:
        depth += (c in "<(") - (c in ">)")
        if c == "," and depth == 0:
            result.append(current.strip())
            current = ""
        else:
            current += c
    if current.strip():
        result.append(current.strip())
    return result


def closure(translator, root):
    result, pending = [], [root]
    while pending:
        index = pending.pop()
        if index not in result:
            result.append(index)
            pending += sorted(translator.calls[index])
    return sorted(result)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("module")
    parser.add_argument("output")
    parser.add_argument("--layout", required=True, help="Output of the linker with the layouts of the stack frames")
    parser.add_argument("--cxxfilt", required=True)
    parser.add_argument("--dump", help="Directory for the complete shader of each kernel")
    arguments = parser.parse_args()

    with open(arguments.module, "rb") as file:
        module = Module(file.read())
    constants = bytearray()
    for offset, data in module.segments:
        constants[len(constants):] = bytes(max(0, offset - CONST_BASE + len(data) - len(constants)))
        constants[offset - CONST_BASE:offset - CONST_BASE + len(data)] = data
    symbols = {name: module.globals[index] for name, (kind, index) in module.exports.items() if kind == 3}
    const_end = CONST_BASE + len(constants)
    constants += bytes(-len(constants) % 4)

    mangled = [name for name, (kind, _) in module.exports.items() if kind == 0 and name.startswith("_Z")]
    demangled = subprocess.run([arguments.cxxfilt], input="\n".join(mangled), capture_output=True, text=True, check=True).stdout.splitlines()
    kernels = {}
    for name, signature in zip(mangled, demangled):
        index = module.exports[name][1]
        function = module.functions[index]
        parameters = split_parameters(signature)
        kinds = [get_kind(p, i) for i, p in enumerate(parameters)]
        assert len(kinds) == len(function.params), (signature, function.params)
        kernel_name = signature[:signature.index("(")].removeprefix("void ")
        assert kernel_name not in kernels, kernel_name
        kernels[kernel_name] = (index, kinds)

    layouts = {}
    with open(arguments.layout) as file:
        for line in file:
            if line.startswith("Function: "):
                layout = layouts[line.removeprefix("Function: ").strip()] = []
            elif match := re.match(r"Offset: \[SP([-+]\d+)\], Type: \w+, Align: (\d+), Size: (\d+)", line):
                layout.append((int(match[1]), int(match[3]), int(match[2])))

    # Kernels that modify their arguments get a copy of them on the stack
    names = sorted(kernels)
    copied = set()
    while True:
        translator = Translator(module, layouts)
        translator.const_end = const_end
        entries = [(kernels[name][0], [stack_pointer(name, None) if name in copied and space(kind) == ARGS else kind for kind in kernels[name][1]]) for name in names]
        for name in copied:
            translator.store_to_frame(name, None, DIRECT)
        roots = dict(zip(names, translator.run(entries)))
        modifying = {name for name in names if name not in copied and any(translator.writes_args[i] for i in closure(translator, roots[name]))}
        if not modifying:
            break
        copied |= modifying
    translator.finish()

    def stack_size(index):
        frame_size = translator.frame_sizes[index] if index in translator.stack_frames else 0
        return frame_size + max((stack_size(c) for c in translator.calls[index]), default=0)

    library = split_library(COMMON)
    output = {"functions": {}, "kernels": {}, "library": library, "memory": {}}
    memory_libraries = {}
    for name, (index, kinds) in sorted(kernels.items()):
        root = roots[name]
        functions = closure(translator, root)
        for i in functions:
            if translator.writes_constants[i]:
                raise RuntimeError(f"write to constant memory in {module.functions[translator.keys[i][0]].name}")
        atomic_memories = get_atomic_memories(name, frozenset().union(*(translator.atomic_kinds[i] for i in functions)))
        mode = ",".join(atomic_memories)
        if mode not in output["memory"]:
            memory_libraries[mode] = split_library(memory_functions(atomic_memories))
            output["memory"][mode] = {"bindings": bindings(atomic_memories, len(constants)), "library": memory_libraries[mode]}
        counters = sorted(set().union(*(translator.counters[i] for i in functions)))
        size = FRAME_BASE + (stack_size(root) + 15) // 16 * 16
        if name in copied:
            size += MAX_BLOB_BYTES
        entry = [f"var<private> stack: array<u32, {size // 4}>;"]
        for i in functions:
            entry += [f"var<private> {variable}: u32;" for variable in sorted(translator.scalars.get(i, ()))]
            entry += [
                f"var<private> frame{i}_{variable.index}: array<u32, {(variable.size + 3) // 4}>;"
                for variable in frame_layouts[i]
                if variable.indexed and variable.users != {i} and i not in translator.stack_frames
            ]
        entry += [f"var<workgroup> counter{parameter}_{offset}: u32;" for parameter, offset in counters]
        entry.append("@compute @workgroup_size(64)")
        entry.append("fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) local: u32) {")
        entry.append("blockIndex = group.x * 64u + local;")
        positions = [1 + sum(2 if t == I64 else 1 for t in module.functions[index].params[:i]) for i in range(len(kinds))]
        words = [argument_word(position) for position in positions]
        structures = [i for i, kind in enumerate(kinds) if space(kind) == ARGS]
        if structures:
            # The address of the first structure is always the same, loads with a constant address are faster
            words[structures[0]] = f"{ARGS_BASE + ARGS_BLOB_OFFSET}u"
        if counters:
            # Threads that load the same address with an atomic operation have to wait for each other
            entry.append("if local == 0u {")
            entry += [f"counter{parameter}_{offset} = ld32P(ld32A({words[parameter]} + {offset}u));" for parameter, offset in counters]
            entry.append("}")
            entry.append("workgroupBarrier();")
        entry.append(f"if blockIndex >= {argument_word(0)} {{ return; }}")
        if name in copied:
            size -= MAX_BLOB_BYTES
            entry.append(f"for (var i = 0u; i < {argument_word(ARGS_BLOB_WORDS)}; i += 1u) {{ stack[{size // 4}u + i] = ld32A({ARGS_BASE + ARGS_BLOB_OFFSET}u + i * 4u); }}")
        entry.append(f"sp = {size}u;")
        call = []
        for i, type_ in enumerate(module.functions[index].params):
            if type_ == I64:
                call.append(f"vec2<u32>({words[i]}, {argument_word(positions[i] + 1)})")
            elif type_ == F32:
                call.append(f"bitcast<f32>({words[i]})")
            elif name in copied and i in structures:
                call.append(f"{words[i]} - {ARGS_BASE + ARGS_BLOB_OFFSET - size}u")
            else:
                call.append(words[i])
        entry.append(f"fun{root}({', '.join(call)});")
        entry.append("}")
        for i in functions:
            output["functions"][str(i)] = translator.output[i]
        entry = "\n".join(entry) + "\n"
        code = entry + "".join(translator.output[i] for i in functions)
        used = find_used({**library, **memory_libraries[mode]}, code)
        output["kernels"][name] = {
            "functions": functions, "memory": mode, "entry": entry, "library": [n for n in used if n in library],
            "memoryLibrary": [n for n in used if n in memory_libraries[mode]],
        }

    output["constants"] = base64.b64encode(bytes(constants)).decode()
    output["symbols"] = symbols
    output["constBase"] = CONST_BASE
    output["argsBase"] = ARGS_BASE
    output["argsBlobOffset"] = ARGS_BLOB_OFFSET
    output["memories"] = [{"name": name, "base": base, "binding": binding} for name, (base, binding) in MEMORIES.items()]
    with open(arguments.output, "w", newline="\n") as file:
        json.dump(output, file)

    if arguments.dump:
        for name, kernel in output["kernels"].items():
            memory = output["memory"][kernel["memory"]]
            with open(f"{arguments.dump}/{re.sub('[<>*]', '', name)}.wgsl", "w", newline="\n") as file:
                file.write(memory["bindings"])
                file.writelines(library[n] + "\n" for n in kernel["library"])
                file.writelines(memory["library"][n] + "\n" for n in kernel["memoryLibrary"])
                file.write("".join(output["functions"][str(i)] for i in kernel["functions"]) + kernel["entry"])
        with open(f"{arguments.dump}/functions.txt", "w", newline="\n") as file:
            file.writelines(f"fun{version} {module.functions[key[0]].name} {key[1]}\n" for version, key in enumerate(translator.keys))
    modes = {mode: sum(kernel["memory"] == mode for kernel in output["kernels"].values()) for mode in sorted(output["memory"])}
    print(f"{len(output['kernels'])} kernels, {len(output['functions'])} functions, atomic memories: {modes}")


if __name__ == "__main__":
    main()
