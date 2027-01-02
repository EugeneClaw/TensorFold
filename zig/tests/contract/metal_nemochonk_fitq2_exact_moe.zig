//! Exact routed NemoChonk FITQ 2.0 MoE projections: GPU encoder -> code-9 decode, bit-exact vs Kulisch.
const std = @import("std");
const metal = @import("metal");
const nc = @import("nc_fitq2");
const common = @import("metal_nemochonk_fitq2_common.zig");
const mref = @import("metal_nemochonk_fitq2_moe_ref.zig");
const ref = @import("metal_nemochonk_fitq2_ref.zig");
const rig_ = @import("rig.zig");

const kex = nc.kex;
const kf = nc.kf;
const Desc = @import("tensorfold").fitq2_moe_metal.ExpertDesc;

const Meta = extern struct { e_cut: i32, s4_flag: u32, sum_x: i64, fb: u32, pad: u32 };

fn fillDesc(buf: metal.Buffer, mf: *const mref.MoeFixture, w_guard: usize, s_guard: usize, gu: bool) void {
    const d = buf.slice(Desc, @intCast(mf.experts));
    for (0..mf.experts) |i| {
        d[i] = .{
            .w_off = w_guard + (if (gu) mf.gu_w_off[i] else mf.dn_w_off[i]),
            .s_off = s_guard + (if (gu) mf.gu_s_off[i] else mf.dn_s_off[i]),
            .sin_off = if (gu) 0 else s_guard + mf.dn_sin_off[i],
            .sout_off = s_guard + (if (gu) mf.gu_sout_off[i] else mf.dn_sout_off[i]),
            .slab_idx = 0,
        };
    }
}

fn fillSpanGt30(x: []u16, rows: usize, k: usize, seed: u32) void {
    var st = seed;
    for (0..rows) |r| {
        for (0..k) |c| x[r * k + c] = 0;
        const base = r * k;
        // Put 2^14 in block 0 and 2^-22 in block 1 so FWHT-128 keeps exact span = 36 (31..43, s4_flag=2, no peel).
        x[base] = 0x4680;
        if (k >= 256) {
            x[base + 128] = 0x3480;
            const d = @as(f32, @floatFromInt(@as(i32, @intCast(ref.randNext(&st) % 5)) + 1)) * 0.25;
            x[base + 1] = ref.bf16OfF32(d);
            x[base + 129] = 0x3480;
        }
    }
}

fn poisonIndAndYraw(es: kex.ExactScratch) void {
    const ind_w: []u32 = @alignCast(std.mem.bytesAsSlice(u32, es.ind.buf.contents()[es.ind.off..][0..256]));
    @memset(ind_w, 0);
    ind_w[0] = 4;
    ind_w[1] = 4;
    ind_w[2] = 1;
    ind_w[4] = 4;
    ind_w[5] = 4;
    ind_w[6] = 1;
    ind_w[16] = 4;
    ind_w[17] = 4;
    ind_w[18] = 1;
    const yr: []u32 = @alignCast(std.mem.bytesAsSlice(u32, es.y_raw.buf.contents()[es.y_raw.off..][0..4096]));
    @memset(yr, 0x7FC0_0000);
}

fn runOne(a: std.mem.Allocator, shared: *common.Shared, rows_in: u32, topk_in: u32, gu: bool, wide_span: bool) !bool {
    const latent: u32 = 256;
    const inter: u32 = 512;
    const experts: u32 = 4;
    const rows: usize = @intCast(rows_in);
    const topk: usize = @intCast(topk_in);
    const pairs = rows * topk;
    const n: usize = if (gu) inter else latent;
    const k: usize = if (gu) latent else inter;
    var mf = try mref.makeMoe(a, experts, latent, inter, 9, if (gu) 0x600D else 0xD00D);
    defer mf.deinit();
    var rig = rig_.Rig{ .a = a, .device = shared.device, .queue = shared.queue };
    defer rig.deinit();
    const h_x = try a.alloc(u16, rows * k);
    defer a.free(h_x);
    var st: u32 = 0x1234567;
    if (wide_span) {
        fillSpanGt30(h_x, rows, k, 0x9E3779B9);
    } else {
        for (h_x) |*v| {
            const r = ref.randNext(&st);
            v.* = ref.bf16OfF32(@as(f32, @floatFromInt(@as(i32, @intCast(r % 17)) - 8)) * 0.125);
        }
    }
    const h_tids = try a.alloc(u32, pairs);
    defer a.free(h_tids);
    for (0..pairs) |i| h_tids[i] = @intCast(i % experts);
    const x_ref = try rig.input(std.mem.sliceAsBytes(h_x));
    const tids_ref = try rig.input(std.mem.sliceAsBytes(h_tids));
    const w_ref = try rig.input(mf.w_slab);
    const s_ref = try rig.input(mf.s_slab);
    const sign_ref = try rig.input(if (gu) mf.shared_sign else &.{});
    const desc = try shared.device.buffer(@as(usize, experts) * @sizeOf(Desc), metal.ResourceOptions.shared);
    defer desc.deinit();
    fillDesc(desc, &mf, w_ref.off, s_ref.off, gu);
    const mw: kf.MoeW = .{
        .w_slab0 = w_ref.buf,
        .w_slab1 = w_ref.buf,
        .s_slab = s_ref.buf,
        .gu_descs = desc,
        .dn_descs = desc,
        .shared_gu_sign_in = common.ref(sign_ref),
        .inter = inter,
        .latent = latent,
        .experts = experts,
        .code = 9,
    };
    const y_ref = try rig.output(pairs * n * 4);
    const es = try common.exactScratch(&rig);
    const pass = rig.begin();
    shared.exact.prepDense(pass.e, common.ref(x_ref), if (gu) common.ref(sign_ref) else null, rows_in, @intCast(k), @intCast(k), mw.code, 0.0, 5, true, es);
    const aa = kex.ExactArgs{ .m = @intCast(pairs), .n = @intCast(n), .k = @intCast(k), .code = 9, .slices = 5, .split_k = 1, .dst_stride = @intCast(n), .col_off = 0, .src_stride = @intCast(k), .top_k = @intCast(topk), .num_experts = experts, .flags = 8 | 16, .out_f32 = 1 };
    const e = pass.e;
    const tids_f = common.ref(tids_ref);
    e.setPipeline(shared.exact.moe_dec_fq3p5);
    e.setBuffer(mw.w_slab0, 0, 0);
    e.setBuffer(mw.w_slab1, 0, 1);
    e.setBuffer(mw.s_slab, 0, 2);
    e.setBuffer(desc, 0, 3);
    e.setBuffer(tids_f.buf, tids_f.off, 4);
    e.setBuffer(es.xi.buf, es.xi.off, 5);
    e.setBuffer(es.xlo.buf, es.xlo.off, 6);
    e.setBuffer(es.xhi.buf, es.xhi.off, 7);
    e.setBuffer(es.meta.buf, es.meta.off, 8);
    e.setBuffer(y_ref.buf, y_ref.off, 9);
    e.setBuffer(es.partial.buf, es.partial.off, 10);
    e.setValue(aa, 11);
    e.setBuffer(es.y_i64.buf, es.y_i64.off, 12);
    e.setBuffer(es.xmid.buf, es.xmid.off, 13);
    e.dispatchGroups(metal.Size.of((n + 63) / 64, 1, pairs), metal.Size.of(64, 1, 1));
    try rig.finish(pass);
    const meta_bytes = es.meta.buf.contents()[es.meta.off..][0 .. rows * @sizeOf(Meta)];
    for (0..rows) |r| {
        const m: *const Meta = @ptrCast(@alignCast(meta_bytes[r * @sizeOf(Meta) ..][0..@sizeOf(Meta)]));
        if (m.fb != 0 or m.pad != 0) {
            std.debug.print("FAIL nemochonk fitq2 exact moe: peel/fallback row in controlled fixture\n", .{});
            return false;
        }
        if (wide_span and m.s4_flag != 2) {
            std.debug.print("FAIL nemochonk fitq2 exact moe span>30: expected s4_flag=2 got {d}\n", .{m.s4_flag});
            return false;
        }
    }
    const x_rot = try a.alloc(f32, rows * k);
    defer a.free(x_rot);
    ref.rotateInput(h_x, if (gu) mf.shared_sign else null, rows, k, 0.0, x_rot);
    const got_bytes = rig.bytes(y_ref, pairs * n * 4);
    const got: []const f32 = @alignCast(std.mem.bytesAsSlice(f32, got_bytes));
    const want = try a.alloc(f32, n);
    defer a.free(want);
    const fixture = if (gu) mf.gu else mf.dn;
    for (0..pairs) |pair| {
        const row = pair / topk;
        const eidx: usize = @intCast(h_tids[pair]);
        ref.exactDenseProjection(&fixture[eidx], x_rot[row * k ..][0..k], 1, want);
        for (0..n) |col| {
            if (ref.f32Bits(got[pair * n + col]) != ref.f32Bits(want[col])) {
                std.debug.print("FAIL nemochonk fitq2 exact moe {s} pair={d} col={d} wide={} want=0x{x:0>8} got=0x{x:0>8}\n", .{ if (gu) "GU" else "DN", pair, col, wide_span, ref.f32Bits(want[col]), ref.f32Bits(got[pair * n + col]) });
                return false;
            }
        }
    }
    return true;
}

fn cpuMoeChunkExact(
    a: std.mem.Allocator,
    mf: *const mref.MoeFixture,
    x_bf16: []const u16,
    tids: []const u32,
    rows: usize,
    topk: usize,
    clamp_scale: f32,
    out_bf16: []u16,
) !void {
    const latent: usize = mf.latent;
    const inter: usize = mf.inter;
    const pairs = rows * topk;
    const x_rot = try a.alloc(f32, rows * latent);
    defer a.free(x_rot);
    ref.rotateInput(x_bf16, mf.shared_sign, rows, latent, 0.0, x_rot);
    const gu_pre = try a.alloc(f32, inter);
    defer a.free(gu_pre);
    const act = try a.alloc(u16, inter);
    defer a.free(act);
    const dn_f32 = try a.alloc(f32, latent);
    defer a.free(dn_f32);
    var src: [128]f32 = undefined;
    var dst: [128]f32 = undefined;
    for (0..pairs) |pair| {
        const row = pair / topk;
        const eid: usize = @intCast(tids[pair]);
        ref.exactDenseProjection(&mf.gu[eid], x_rot[row * latent ..][0..latent], 1, gu_pre);
        for (0..inter / 128) |blk| {
            @memcpy(&src, gu_pre[blk * 128 ..][0..128]);
            ref.fwht128Kernel(&src, &dst);
            for (0..128) |j| {
                const c = blk * 128 + j;
                const gw = std.mem.readInt(u32, mf.gu[eid].out_signs[(c >> 5) * 4 ..][0..4], .little);
                var v = if (((gw >> @intCast(c & 31)) & 1) != 0) -dst[j] else dst[j];
                v = ref.f32OfBf16(ref.bf16OfF32(v));
                v = ref.f32OfBf16(ref.bf16OfF32(ref.clampedRelu2F32(v, clamp_scale)));
                const dw = std.mem.readInt(u32, mf.dn[eid].sign_in.?[(c >> 5) * 4 ..][0..4], .little);
                if (((dw >> @intCast(c & 31)) & 1) != 0) v = -v;
                act[c] = ref.bf16OfF32(v);
            }
        }
        var dn_nosign = mf.dn[eid];
        dn_nosign.sign_in = null;
        try ref.exactDenseF32(a, &dn_nosign, act, 1, dn_f32);
        for (0..latent) |c| out_bf16[pair * latent + c] = ref.bf16OfF32(dn_f32[c]);
    }
}

fn fillMoeDesc(gu: metal.Buffer, dn: metal.Buffer, mf: *const mref.MoeFixture, wg: usize, sg: usize) void {
    const gd = gu.slice(Desc, @intCast(mf.experts));
    const dd = dn.slice(Desc, @intCast(mf.experts));
    for (0..mf.experts) |i| {
        gd[i] = .{ .w_off = wg + mf.gu_w_off[i], .s_off = sg + mf.gu_s_off[i], .sin_off = 0, .sout_off = sg + mf.gu_sout_off[i], .slab_idx = 0 };
        dd[i] = .{ .w_off = wg + mf.dn_w_off[i], .s_off = sg + mf.dn_s_off[i], .sin_off = sg + mf.dn_sin_off[i], .sout_off = sg + mf.dn_sout_off[i], .slab_idx = 0 };
    }
}

fn runSpanGt30MoeChunk(a: std.mem.Allocator, shared: *common.Shared, rows_in: u32, topk_in: u32) !bool {
    const latent: u32 = 256;
    const inter: u32 = 512;
    const experts: u32 = 4;
    const rows: usize = rows_in;
    const topk: usize = topk_in;
    const pairs = rows * topk;
    var mf = try mref.makeMoe(a, experts, latent, inter, 9, 0x3A55_0011 + rows_in);
    defer mf.deinit();
    var rig = rig_.Rig{ .a = a, .device = shared.device, .queue = shared.queue };
    defer rig.deinit();
    const h_x = try a.alloc(u16, rows * latent);
    defer a.free(h_x);
    fillSpanGt30(h_x, rows, latent, 0x2468_1357);
    const h_tids = try a.alloc(u32, pairs);
    defer a.free(h_tids);
    for (0..pairs) |i| h_tids[i] = @intCast(i % experts);
    const xr = try rig.input(std.mem.sliceAsBytes(h_x));
    const tr = try rig.input(std.mem.sliceAsBytes(h_tids));
    const wr = try rig.input(mf.w_slab);
    const sr = try rig.input(mf.s_slab);
    const signr = try rig.input(mf.shared_sign);
    const gu_b = try shared.device.buffer(@as(usize, experts) * @sizeOf(Desc), metal.ResourceOptions.shared);
    defer gu_b.deinit();
    const dn_b = try shared.device.buffer(@as(usize, experts) * @sizeOf(Desc), metal.ResourceOptions.shared);
    defer dn_b.deinit();
    fillMoeDesc(gu_b, dn_b, &mf, wr.off, sr.off);
    const mw: kf.MoeW = .{ .w_slab0 = wr.buf, .w_slab1 = wr.buf, .s_slab = sr.buf, .gu_descs = gu_b, .dn_descs = dn_b, .shared_gu_sign_in = common.ref(signr), .inter = inter, .latent = latent, .experts = experts, .code = 9 };
    const yr = try rig.output(pairs * latent * 2);
    const es = try common.exactScratch(&rig);
    poisonIndAndYraw(es);
    const pass = rig.begin();
    shared.exact.moeChunk(pass.e, &mw, common.ref(xr), common.ref(tr), common.ref(yr), rows_in, topk_in, 16.0, 5, es);
    try rig.finish(pass);
    const want = try a.alloc(u16, pairs * latent);
    defer a.free(want);
    try cpuMoeChunkExact(a, &mf, h_x, h_tids, rows, topk, 16.0, want);
    const got: []const u16 = @alignCast(std.mem.bytesAsSlice(u16, rig.bytes(yr, pairs * latent * 2)));
    for (want, got, 0..) |w, g, idx| {
        if (w != g) {
            std.debug.print("FAIL nemochonk fitq2 moeChunk span>30 rows={d} idx={d} want=0x{x:0>4} got=0x{x:0>4}\n", .{ rows_in, idx, w, g });
            return false;
        }
    }
    if (!try rig.intact()) {
        std.debug.print("FAIL nemochonk fitq2 moeChunk span>30 guard corrupt\n", .{});
        return false;
    }
    return true;
}

fn runMetal32CapAndSk1(a: std.mem.Allocator, shared: *common.Shared) !bool {
    var ex_m32 = shared.exact;
    ex_m32.nax_fq5_s4 = null;
    ex_m32.moe_nax_32_s4 = null;
    const latent: u32 = 256;
    const inter: u32 = 512;
    const experts: u32 = 4;
    const rows: u32 = 6;
    const topk: u32 = 2;
    const pairs: usize = rows * topk;
    var mf = try mref.makeMoe(a, experts, latent, inter, 9, 0x7777_0005);
    defer mf.deinit();
    const h_x = try a.alloc(u16, @as(usize, rows) * latent);
    defer a.free(h_x);
    fillSpanGt30(h_x, rows, latent, 0x1357_2468);
    const h_tids = try a.alloc(u32, pairs);
    defer a.free(h_tids);
    for (0..pairs) |i| h_tids[i] = @intCast(i % experts);
    var rig = rig_.Rig{ .a = a, .device = shared.device, .queue = shared.queue };
    defer rig.deinit();
    const xr = try rig.input(std.mem.sliceAsBytes(h_x));
    const tr = try rig.input(std.mem.sliceAsBytes(h_tids));
    const wr = try rig.input(mf.w_slab);
    const sr = try rig.input(mf.s_slab);
    const signr = try rig.input(mf.shared_sign);
    const gu_b = try shared.device.buffer(@as(usize, experts) * @sizeOf(Desc), metal.ResourceOptions.shared);
    defer gu_b.deinit();
    const dn_b = try shared.device.buffer(@as(usize, experts) * @sizeOf(Desc), metal.ResourceOptions.shared);
    defer dn_b.deinit();
    fillMoeDesc(gu_b, dn_b, &mf, wr.off, sr.off);
    const mw: kf.MoeW = .{ .w_slab0 = wr.buf, .w_slab1 = wr.buf, .s_slab = sr.buf, .gu_descs = gu_b, .dn_descs = dn_b, .shared_gu_sign_in = common.ref(signr), .inter = inter, .latent = latent, .experts = experts, .code = 9 };
    const yr = try rig.output(pairs * latent * 2);
    // Size decode scratch strictly for 4 rows so rows=6 overflowing the cap trips rig guards.
    var es = try common.exactScratch(&rig);
    const max_p: usize = @as(usize, kex.max_decode_rows) * topk;
    es.xi = common.ref(try rig.scratch(max_p * inter * 4));
    es.xlo = common.ref(try rig.scratch(max_p * inter * 2));
    es.xmid = common.ref(try rig.scratch(max_p * inter * 2));
    es.xhi = common.ref(try rig.scratch(max_p * inter * 2));
    es.partial = common.ref(try rig.scratch(max_p * 12 * inter * 8));
    poisonIndAndYraw(es);
    const pass = rig.begin();
    ex_m32.moeChunk(pass.e, &mw, common.ref(xr), common.ref(tr), common.ref(yr), rows, topk, 16.0, 5, es);
    try rig.finish(pass);
    const want = try a.alloc(u16, pairs * latent);
    defer a.free(want);
    try cpuMoeChunkExact(a, &mf, h_x, h_tids, rows, topk, 16.0, want);
    const got: []const u16 = @alignCast(std.mem.bytesAsSlice(u16, rig.bytes(yr, pairs * latent * 2)));
    if (!std.mem.eql(u16, want, got) or !try rig.intact()) {
        std.debug.print("FAIL nemochonk fitq2 metal32 moeChunk cap=4 rows=6\n", .{});
        return false;
    }
    // Dense sk==1 (k=128) with normal, peel (span=45), and fallback (Inf) rows plus poisoned ind.
    var rig_d = rig_.Rig{ .a = a, .device = shared.device, .queue = shared.queue };
    defer rig_d.deinit();
    var fx = try ref.makePackedDense(a, 128, 128, 12, 128, 128, 0xCAFE_1280, false);
    defer fx.deinit(a);
    const dx = try a.alloc(u16, 3 * 128);
    defer a.free(dx);
    @memset(dx, 0);
    dx[0] = ref.bf16OfF32(1.5);
    dx[1] = ref.bf16OfF32(-0.25);
    dx[128 + 0] = 0x4680;
    dx[128 + 1] = 0xC680;
    dx[128 + 2] = 0x3080;
    dx[256 + 0] = ref.bf16OfF32(std.math.inf(f32));
    dx[256 + 1] = ref.bf16OfF32(1.0);
    const dxr = try rig_d.input(std.mem.sliceAsBytes(dx));
    const dwr = try rig_d.input(fx.streams);
    const dsr = try rig_d.input(fx.s_row);
    const dso = try rig_d.input(fx.out_signs);
    const dyr = try rig_d.output(3 * 128 * 4);
    const es_d = try common.exactScratch(&rig_d);
    poisonIndAndYraw(es_d);
    const dw: kf.DenseW = .{ .streams = common.ref(dwr), .s_row = common.ref(dsr), .sign_in = null, .out_signs = common.ref(dso), .n = 128, .k = 128, .code = 12, .rot_in = 128, .rot_out = 128 };
    const pd = rig_d.begin();
    ex_m32.dense(pd.e, common.ref(dxr), dw, common.ref(dyr), 3, 128, 128, 0, true, 0.0, 5, es_d);
    try rig_d.finish(pd);
    const want_d = try a.alloc(f32, 3 * 128);
    defer a.free(want_d);
    try ref.exactDenseF32(a, &fx, dx, 3, want_d);
    const got_d: []const f32 = @alignCast(std.mem.bytesAsSlice(f32, rig_d.bytes(dyr, 3 * 128 * 4)));
    for (want_d, got_d, 0..) |w, g, idx| {
        if (ref.f32Bits(w) != ref.f32Bits(g)) {
            std.debug.print("FAIL nemochonk fitq2 metal32 dense sk=1 idx={d} want=0x{x:0>8} got=0x{x:0>8}\n", .{ idx, ref.f32Bits(w), ref.f32Bits(g) });
            return false;
        }
    }
    return try rig_d.intact();
}

pub fn run(a: std.mem.Allocator, shared: *common.Shared, only: ?[]const u8) !usize {
    if (only) |needle| if (std.mem.indexOf(u8, needle, "nemochonk fitq2") == null) return 0;
    var bad: usize = 0;
    for ([_]u32{ 1, 4 }) |rows| {
        if (!try runOne(a, shared, rows, 2, true, false)) bad += 1;
        if (!try runOne(a, shared, rows, 2, false, false)) bad += 1;
        if (!try runOne(a, shared, rows, 2, true, true)) bad += 1;
        if (!try runOne(a, shared, rows, 2, false, true)) bad += 1;
        if (!try runSpanGt30MoeChunk(a, shared, rows, 2)) bad += 1;
    }
    if (!try runMetal32CapAndSk1(a, shared)) bad += 1;
    if (bad == 0) std.debug.print("PASS nemochonk fitq2 exact routed MoE code 9: normal, span>30, Metal 3.2 cap=4, and sk=1 bit-exact\n", .{});
    return bad;
}
