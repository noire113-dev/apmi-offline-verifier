//! Self-contained, zero-dependency DXBC `SHEX`/`SHDR` (SM4/SM5) bytecode parser
//! for Azur Promilia pixel shader reflection.
//!
//! Only 2 of the 528 dumped Azur Promilia shaders carry `RDEF` chunks, while
//! 528/528 carry `SHEX` or `SHDR` bytecode chunks. Parsing the tokenized program
//! directly gives exact sampler/resource bindings and character `cb0` lighting
//! register layouts across Body, Outfit, Hair, Face, Eye, Brow, Sheer, and
//! Outline shaders.

use std::collections::{HashMap, HashSet};

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PsReflection {
    /// Bitmask of `s0..s15` declared `mode_comparison` or referenced by `sample_c*` / `gather4*_c`.
    pub cmp_samplers: u16,
    /// Highest declared or used `s*` slot, clamped to `<= 15`.
    pub max_sampler_slot: u32,
    /// Bitmask of `t0..t31` referenced by `sample_c*` / `gather4*_c`.
    pub shadow_tex_slots: u32,
    /// Highest declared or used `t*` slot.
    pub max_tex_slot: u32,
    /// Bitmask of `t0..t31` declared as `texturecube` or `texturecubearray`.
    pub cube_tex_slots: u32,
    /// Bitmask of `t0..t31` declared as `texture2darray`.
    pub array_tex_slots: u32,
    /// Helper bitmask of non-comparison samplers (`s0..s15`) detected as MatCap
    /// (dynamic-LOD `sample_l` on computed coords), Toon Ramp (`mov_sat` feeding
    /// `sample` on computed coords), or Texture2DArray/Cube samplers.
    pub matcap_or_clamp_samplers: u16,
    /// Character light block base register in `cb0`: `Some(2754)` (Body/Outfit/Hair/Eye/Brow),
    /// `Some(2756)` (Face / Face-OverHair / Face-HairShadow), `Some(2769)` (Sheer/Transparent),
    /// or `None` if the shader does not use that block.
    pub light_base: Option<usize>,
    /// Sun elevation clamp register and component `(cb0_reg, comp_0..3)`:
    /// e.g. `(2758, 0)` for Body/Outfit, `(2758, 1)` for Hair, `(2760, 0)` for Face,
    /// `(2773, 0)` for Sheer.
    pub pitch_clamp_reg: Option<(usize, usize)>,
    /// True only when the shader actually reads all 4 body/sheer sheen/spec/fill slots
    /// relative to `light_base`: `(base+3).w`, `(base+4).w`, `(base+5).x`, `(base+7).z`
    /// (`2757.w / 2758.w / 2759.x / 2761.z` for Body; `2772.w / 2773.w / 2774.x / 2776.z` for Sheer).
    pub has_body_sheen_slots: bool,
    /// True only when both `cb0[2703].xyz` (HeadForward) and `cb0[2704].xyz` (HeadRight)
    /// are used in `dp3` instructions (Face SDF). False for Face-HairShadow (`cb0[2704].x` light count).
    pub uses_head_basis: bool,
    /// Sun direction float4 register in `cb0` (`Some(2699)` or `Some(2701)` for Face-HairShadow).
    pub sun_dir_reg: Option<usize>,
    /// Sun color float4 register in `cb0` (`Some(2700)` or `Some(2702)` for Face-HairShadow).
    pub sun_color_reg: Option<usize>,
    /// True when the PS is a `ColorMask 0` depth/stencil-only pass (`dcl_output` absent, or
    /// zero constant buffers with only literal `(0,0,0,0)` / `(1,1,1,1)` written to `o0`,
    /// e.g. `9887d1a165def2c5-ps`, `d58870dfd6d912e5-ps`, `db2546e497126574-ps`).
    pub is_color_mask_zero_ps: bool,
}

// D3D10 / D3D11 Shader Model 4/5 opcode constants (`d3d11TokenizedProgramFormat.hpp`).
const OP_DIV: u32 = 14;
const OP_DP2: u32 = 15;
const OP_DP3: u32 = 16;
const OP_DP4: u32 = 17;
const OP_EQ: u32 = 24;
const OP_MIN: u32 = 51;
const OP_CUSTOMDATA: u32 = 53;
const OP_MOV: u32 = 54;
const OP_MOVC: u32 = 55;
const OP_MUL: u32 = 56;
const OP_NE: u32 = 57;
const OP_SAMPLE: u32 = 69;
const OP_SAMPLE_C: u32 = 70;
const OP_SAMPLE_C_LZ: u32 = 71;
const OP_SAMPLE_L: u32 = 72;
const OP_SAMPLE_D: u32 = 73;
const OP_SAMPLE_B: u32 = 74;
const OP_DCL_RESOURCE: u32 = 88;
const OP_DCL_CONSTANT_BUFFER: u32 = 89;
const OP_DCL_SAMPLER: u32 = 90;
const OP_DCL_OUTPUT: u32 = 101;
const OP_GATHER4: u32 = 109;
const OP_GATHER4_C: u32 = 126;
const OP_GATHER4_PO: u32 = 127;
const OP_GATHER4_PO_C: u32 = 128;
const OP_DCL_RESOURCE_RAW: u32 = 161;
const OP_DCL_RESOURCE_STRUCTURED: u32 = 162;

const INSTRUCTION_SATURATE_BIT: u32 = 1 << 13;

// Operand types (`D3D10_SB_OPERAND_TYPE`).
const OPERAND_TEMP: u32 = 0;
const OPERAND_INPUT: u32 = 1;
const OPERAND_OUTPUT: u32 = 2;
const OPERAND_IMMEDIATE32: u32 = 4;
const OPERAND_IMMEDIATE64: u32 = 5;
const OPERAND_SAMPLER: u32 = 6;
const OPERAND_RESOURCE: u32 = 7;
const OPERAND_CONSTANT_BUFFER: u32 = 8;

// Resource dimensions (`D3D10_SB_RESOURCE_DIMENSION`).
const RES_DIM_TEXTURECUBE: u32 = 6;
const RES_DIM_TEXTURE2DARRAY: u32 = 8;
const RES_DIM_TEXTURECUBEARRAY: u32 = 10;

// Sampler modes (`D3D10_SB_SAMPLER_MODE`).
const SAMPLER_MODE_COMPARISON: u32 = 1;

#[derive(Debug, Clone)]
struct Operand {
    op_type: u32,
    num_comp: u32,
    sel_mode: u32,
    op0: u32,
    indices: [(Option<u32>, bool); 3],
    index_dim: usize,
    imm: [u32; 4],
    imm_len: usize,
}

impl Operand {
    fn first_imm_index(&self) -> Option<u32> {
        if self.index_dim >= 1 && !self.indices[0].1 {
            self.indices[0].0
        } else {
            None
        }
    }

    fn cb_slot_and_reg(&self) -> Option<(u32, u32)> {
        if self.op_type == OPERAND_CONSTANT_BUFFER
            && self.index_dim >= 2
            && !self.indices[0].1
            && !self.indices[1].1
        {
            Some((self.indices[0].0?, self.indices[1].0?))
        } else {
            None
        }
    }

    fn is_imm_zero(&self) -> bool {
        self.op_type == OPERAND_IMMEDIATE32
            && self.imm_len > 0
            && self.imm[..self.imm_len].iter().all(|&v| v == 0)
    }

    fn write_mask(&self) -> u8 {
        if self.num_comp == 2 && self.sel_mode == 0 {
            ((self.op0 >> 4) & 0xF) as u8
        } else if self.num_comp == 1 {
            1
        } else {
            0xF
        }
    }

    /// Returns the 4-bit `xyzw` mask of source components read given the active lane mask.
    fn read_mask_for_lanes(&self, lane_mask: u8) -> u8 {
        match self.num_comp {
            1 => 1,
            2 => match self.sel_mode {
                0 => ((self.op0 >> 4) & 0xF) as u8,
                2 => 1u8 << ((self.op0 >> 4) & 3),
                1 => {
                    let lanes = [
                        (self.op0 >> 4) & 3,
                        (self.op0 >> 6) & 3,
                        (self.op0 >> 8) & 3,
                        (self.op0 >> 10) & 3,
                    ];
                    let mut out = 0u8;
                    for i in 0..4 {
                        if (lane_mask & (1 << i)) != 0 {
                            out |= 1u8 << lanes[i];
                        }
                    }
                    out
                }
                _ => 0,
            },
            _ => 0,
        }
    }
}

fn read_u32_le(bytes: &[u8], off: usize) -> Option<u32> {
    let slice = bytes.get(off..off + 4)?;
    Some(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

fn find_shader_chunk(dxbc: &[u8]) -> Option<&[u8]> {
    if dxbc.len() < 32 || &dxbc[0..4] != b"DXBC" {
        return None;
    }
    let num_chunks = read_u32_le(dxbc, 28)? as usize;
    let table_end = 32usize.checked_add(num_chunks.checked_mul(4)?)?;
    if table_end > dxbc.len() {
        return None;
    }
    for i in 0..num_chunks {
        let off = read_u32_le(dxbc, 32 + i * 4)? as usize;
        let tag = dxbc.get(off..off + 4)?;
        let sz = read_u32_le(dxbc, off + 4)? as usize;
        if tag == b"SHEX" || tag == b"SHDR" {
            let start = off.checked_add(8)?;
            let end = start.checked_add(sz)?;
            return dxbc.get(start..end);
        }
    }
    None
}

fn parse_operand(toks: &[u32], mut pos: usize, end: usize, depth: u8) -> (Option<Operand>, usize) {
    if pos >= end || depth > 4 {
        return (None, end);
    }
    let op0 = toks[pos];
    pos += 1;

    let num_comp = op0 & 0x3;
    let sel_mode = (op0 >> 2) & 0x3;
    let op_type = (op0 >> 12) & 0xFF;
    let index_dim = ((op0 >> 20) & 0x3) as usize;
    let mut ext = (op0 >> 31) & 1;

    while ext != 0 && pos < end {
        let et = toks[pos];
        pos += 1;
        ext = (et >> 31) & 1;
    }

    let mut imm = [0u32; 4];
    let mut imm_len = 0usize;
    if op_type == OPERAND_IMMEDIATE32 {
        let cnt = match num_comp {
            1 => 1,
            2 => 4,
            _ => 0,
        };
        if pos + cnt > end {
            return (None, end);
        }
        for i in 0..cnt {
            imm[i] = toks[pos + i];
        }
        imm_len = cnt;
        pos += cnt;
    } else if op_type == OPERAND_IMMEDIATE64 {
        let cnt = match num_comp {
            1 => 2,
            2 => 4,
            _ => 0,
        };
        if pos + cnt > end {
            return (None, end);
        }
        pos += cnt;
    }

    let mut indices = [(None, false); 3];
    for d in 0..index_dim.min(3) {
        let repr = (op0 >> (22 + d * 3)) & 0x7;
        match repr {
            0 => {
                // IMMEDIATE32
                if pos >= end {
                    return (None, end);
                }
                indices[d] = (Some(toks[pos]), false);
                pos += 1;
            }
            1 => {
                // IMMEDIATE64
                if pos + 2 > end {
                    return (None, end);
                }
                indices[d] = (Some(toks[pos]), false);
                pos += 2;
            }
            2 => {
                // RELATIVE
                let (_, next_pos) = parse_operand(toks, pos, end, depth + 1);
                pos = next_pos;
                indices[d] = (None, true);
            }
            3 => {
                // IMMEDIATE32_PLUS_RELATIVE
                if pos >= end {
                    return (None, end);
                }
                let val = toks[pos];
                pos += 1;
                let (_, next_pos) = parse_operand(toks, pos, end, depth + 1);
                pos = next_pos;
                indices[d] = (Some(val), true);
            }
            4 => {
                // IMMEDIATE64_PLUS_RELATIVE
                if pos + 2 > end {
                    return (None, end);
                }
                let val = toks[pos];
                pos += 2;
                let (_, next_pos) = parse_operand(toks, pos, end, depth + 1);
                pos = next_pos;
                indices[d] = (Some(val), true);
            }
            _ => {
                indices[d] = (None, false);
            }
        }
    }

    (
        Some(Operand {
            op_type,
            num_comp,
            sel_mode,
            op0,
            indices,
            index_dim,
            imm,
            imm_len,
        }),
        pos,
    )
}

fn is_dcl_opcode(opcode: u32) -> bool {
    (88..=107).contains(&opcode)
        || (147..=156).contains(&opcode)
        || (160..=170).contains(&opcode)
}

/// Reflect sampler bindings, texture slots/dimensions, and Azur Promilia character
/// lighting `cb0` layout directly from a compiled DXBC pixel shader binary.
///
/// Never panics on malformed, truncated, or non-DXBC input (returns partial or
/// default reflection).
pub fn reflect_ps(dxbc: &[u8]) -> PsReflection {
    let mut out = PsReflection::default();
    let Some(chunk) = find_shader_chunk(dxbc) else {
        return out;
    };
    if chunk.len() < 8 {
        return out;
    }

    let ntoks = chunk.len() / 4;
    let mut toks = Vec::with_capacity(ntoks);
    for i in 0..ntoks {
        if let Some(w) = read_u32_le(chunk, i * 4) {
            toks.push(w);
        }
    }
    if toks.len() < 2 {
        return out;
    }

    let total_len = (toks[1] as usize).min(toks.len());

    let mut has_sampler = false;
    let mut has_tex = false;
    let mut declares_cb = false;
    let mut declares_output = false;
    let mut o0_writes = 0u32;
    let mut o0_only_imm_bw = true;

    // Sampler clamp heuristics:
    // - MatCap: `sample_l` with dynamic `r*` LOD and non-`v*` coord
    // - Toon Ramp: `mov_sat rX.xy, ...` immediately feeding `sample(..., rX, t#, s#)`
    // - Array / Cube: `sample*` referencing `array_tex_slots` / `cube_tex_slots`
    // Any sampler ever used with mesh `v*` coords is treated as WRAP (not clamp).
    let mut samp_used_with_v_coord: u16 = 0;
    let mut samp_matcap_dyn_lod: u16 = 0;
    let mut samp_ramp_sat_coord: u16 = 0;
    let mut samp_array_or_cube: u16 = 0;
    let mut last_mov_sat_temp: Option<u32> = None;

    // `cb0` character lighting analyzers.
    let mut cb0_comp_reads: HashMap<usize, u8> = HashMap::new();
    let mut ne_z_regs: HashSet<usize> = HashSet::new();
    let mut ne_x_regs: HashSet<usize> = HashSet::new();
    let mut mul_z_regs: HashSet<usize> = HashSet::new();
    let mut div_x_regs: HashSet<usize> = HashSet::new();
    let mut eq_w_zero_regs: HashSet<usize> = HashSet::new();
    let mut eq_xy_zero_regs: HashSet<usize> = HashSet::new();
    let mut dp3_cb0_xyz: HashSet<usize> = HashSet::new();
    let mut dp2_cb0_xz: HashSet<usize> = HashSet::new();
    let mut movc_cb0_xyz: Vec<(Option<usize>, Option<usize>)> = Vec::new();
    let mut min_sun_y_pairs: Vec<(usize, usize, usize)> = Vec::new();

    let mut pc = 2usize;
    while pc < total_len {
        let tok0 = toks[pc];
        let opcode = tok0 & 0x7FF;

        if opcode == OP_CUSTOMDATA {
            if pc + 1 >= total_len {
                break;
            }
            let inst_len = toks[pc + 1] as usize;
            if inst_len < 2 || pc + inst_len > total_len {
                break;
            }
            pc += inst_len;
            last_mov_sat_temp = None;
            continue;
        }

        let inst_len = ((tok0 >> 24) & 0x7F) as usize;
        if inst_len == 0 || pc + inst_len > total_len {
            break;
        }
        let end = pc + inst_len;
        let mut pos = pc + 1;
        let mut ext = (tok0 >> 31) & 1;
        while ext != 0 && pos < end {
            let et = toks[pos];
            pos += 1;
            ext = (et >> 31) & 1;
        }

        let prev_mov_sat_temp = last_mov_sat_temp;
        last_mov_sat_temp = None;

        match opcode {
            OP_DCL_CONSTANT_BUFFER => {
                declares_cb = true;
            }
            OP_DCL_OUTPUT => {
                declares_output = true;
            }
            OP_DCL_SAMPLER => {
                let mode = (tok0 >> 11) & 0xF;
                let (op, _) = parse_operand(&toks, pos, end, 0);
                if let Some(op) = op {
                    if op.op_type == OPERAND_SAMPLER {
                        if let Some(s) = op.first_imm_index() {
                            if s <= 15 {
                                if mode == SAMPLER_MODE_COMPARISON {
                                    out.cmp_samplers |= 1u16 << s;
                                }
                                if !has_sampler || s > out.max_sampler_slot {
                                    out.max_sampler_slot = s;
                                    has_sampler = true;
                                }
                            }
                        }
                    }
                }
            }
            OP_DCL_RESOURCE => {
                let dim = (tok0 >> 11) & 0x1F;
                let (op, _) = parse_operand(&toks, pos, end, 0);
                if let Some(op) = op {
                    if op.op_type == OPERAND_RESOURCE {
                        if let Some(t) = op.first_imm_index() {
                            if !has_tex || t > out.max_tex_slot {
                                out.max_tex_slot = t;
                                has_tex = true;
                            }
                            if t < 32 {
                                match dim {
                                    RES_DIM_TEXTURECUBE | RES_DIM_TEXTURECUBEARRAY => {
                                        out.cube_tex_slots |= 1u32 << t;
                                    }
                                    RES_DIM_TEXTURE2DARRAY => {
                                        out.array_tex_slots |= 1u32 << t;
                                    }
                                    _ => {}
                                }
                            }
                        }
                    }
                }
            }
            OP_DCL_RESOURCE_RAW | OP_DCL_RESOURCE_STRUCTURED => {
                let (op, _) = parse_operand(&toks, pos, end, 0);
                if let Some(op) = op {
                    if op.op_type == OPERAND_RESOURCE {
                        if let Some(t) = op.first_imm_index() {
                            if !has_tex || t > out.max_tex_slot {
                                out.max_tex_slot = t;
                                has_tex = true;
                            }
                        }
                    }
                }
            }
            OP_SAMPLE
            | OP_SAMPLE_C
            | OP_SAMPLE_C_LZ
            | OP_SAMPLE_L
            | OP_SAMPLE_D
            | OP_SAMPLE_B
            | OP_GATHER4
            | OP_GATHER4_C
            | OP_GATHER4_PO
            | OP_GATHER4_PO_C => {
                let mut ops = Vec::with_capacity(6);
                while pos < end {
                    let (op, next_pos) = parse_operand(&toks, pos, end, 0);
                    pos = next_pos;
                    match op {
                        Some(o) => ops.push(o),
                        None => break,
                    }
                }
                let coord_op = ops.get(1);
                let mut t_slot: Option<u32> = None;
                let mut s_slot: Option<u32> = None;
                let mut lod_op: Option<&Operand> = None;
                for (idx, o) in ops.iter().enumerate() {
                    if o.op_type == OPERAND_RESOURCE {
                        t_slot = o.first_imm_index();
                    } else if o.op_type == OPERAND_SAMPLER {
                        s_slot = o.first_imm_index();
                        if opcode == OP_SAMPLE_L {
                            lod_op = ops.get(idx + 1);
                        }
                    }
                }
                if let Some(t) = t_slot {
                    if !has_tex || t > out.max_tex_slot {
                        out.max_tex_slot = t;
                        has_tex = true;
                    }
                }
                if let Some(s) = s_slot {
                    if s <= 15 && (!has_sampler || s > out.max_sampler_slot) {
                        out.max_sampler_slot = s;
                        has_sampler = true;
                    }
                }
                let is_cmp_op = matches!(
                    opcode,
                    OP_SAMPLE_C | OP_SAMPLE_C_LZ | OP_GATHER4_C | OP_GATHER4_PO_C
                );
                if is_cmp_op {
                    if let Some(s) = s_slot {
                        if s <= 15 {
                            out.cmp_samplers |= 1u16 << s;
                        }
                    }
                    if let Some(t) = t_slot {
                        if t < 32 {
                            out.shadow_tex_slots |= 1u32 << t;
                        }
                    }
                } else if let Some(s) = s_slot {
                    if s <= 15 {
                        let s_bit = 1u16 << s;
                        if let Some(coord) = coord_op {
                            if coord.op_type == OPERAND_INPUT {
                                samp_used_with_v_coord |= s_bit;
                            } else if coord.op_type == OPERAND_TEMP {
                                if opcode == OP_SAMPLE_L {
                                    if let Some(lod) = lod_op {
                                        if lod.op_type == OPERAND_TEMP {
                                            samp_matcap_dyn_lod |= s_bit;
                                        }
                                    }
                                }
                                if opcode == OP_SAMPLE
                                    && prev_mov_sat_temp.is_some()
                                    && coord.first_imm_index() == prev_mov_sat_temp
                                {
                                    samp_ramp_sat_coord |= s_bit;
                                }
                            }
                        }
                        if let Some(t) = t_slot {
                            if t < 32 && ((out.array_tex_slots | out.cube_tex_slots) & (1u32 << t)) != 0 {
                                samp_array_or_cube |= s_bit;
                            }
                        }
                    }
                }
            }
            _ if !is_dcl_opcode(opcode) => {
                let mut ops = Vec::with_capacity(5);
                while pos < end {
                    let (op, next_pos) = parse_operand(&toks, pos, end, 0);
                    pos = next_pos;
                    match op {
                        Some(o) => ops.push(o),
                        None => break,
                    }
                }
                if opcode == OP_MOV && (tok0 & INSTRUCTION_SATURATE_BIT) != 0 && !ops.is_empty() {
                    if ops[0].op_type == OPERAND_TEMP {
                        last_mov_sat_temp = ops[0].first_imm_index();
                    }
                }
                if ops.len() >= 2 {
                    if ops[0].op_type == OPERAND_OUTPUT {
                        o0_writes += 1;
                        let is_bw = opcode == OP_MOV
                            && ops[1].op_type == OPERAND_IMMEDIATE32
                            && ops[1].imm_len >= 4
                            && (ops[1].imm[..4].iter().all(|&v| v == 0)
                                || ops[1].imm[..4].iter().all(|&v| v == 0x3F800000));
                        if !is_bw {
                            o0_only_imm_bw = false;
                        }
                    }
                    let dst_mask = ops[0].write_mask();
                    let lane_mask = match opcode {
                        OP_DP2 => 0b0011,
                        OP_DP3 => 0b0111,
                        OP_DP4 => 0b1111,
                        _ => dst_mask,
                    };
                    let mut cb0_srcs: Vec<(usize, usize, u8)> = Vec::new();
                    for (si, so) in ops[1..].iter().enumerate() {
                        if so.op_type == OPERAND_CONSTANT_BUFFER {
                            declares_cb = true;
                        }
                        if let Some((slot, reg)) = so.cb_slot_and_reg() {
                            if slot == 0 {
                                let reg_u = reg as usize;
                                let rmask = so.read_mask_for_lanes(lane_mask);
                                *cb0_comp_reads.entry(reg_u).or_insert(0) |= rmask;
                                cb0_srcs.push((si, reg_u, rmask));
                            }
                        }
                    }
                    if !cb0_srcs.is_empty() {
                        match opcode {
                            OP_NE if ops.len() == 3 => {
                                for &(si, reg, rmask) in &cb0_srcs {
                                    let other = &ops[2 - si];
                                    if other.is_imm_zero() {
                                        if rmask == 0b0100 {
                                            ne_z_regs.insert(reg);
                                        } else if rmask == 0b0001 {
                                            ne_x_regs.insert(reg);
                                        }
                                    }
                                }
                            }
                            OP_EQ if ops.len() == 3 => {
                                for &(si, reg, rmask) in &cb0_srcs {
                                    let other = &ops[2 - si];
                                    if other.is_imm_zero() {
                                        if rmask == 0b1000 {
                                            eq_w_zero_regs.insert(reg);
                                        } else if rmask == 0b0011 {
                                            eq_xy_zero_regs.insert(reg);
                                        }
                                    }
                                }
                            }
                            OP_MUL => {
                                for &(_, reg, rmask) in &cb0_srcs {
                                    if rmask == 0b0100 {
                                        mul_z_regs.insert(reg);
                                    }
                                }
                            }
                            OP_DIV if ops.len() == 3 => {
                                for &(si, reg, rmask) in &cb0_srcs {
                                    if si == 1 && rmask == 0b0001 {
                                        div_x_regs.insert(reg);
                                    }
                                }
                            }
                            OP_DP3 => {
                                for &(_, reg, rmask) in &cb0_srcs {
                                    if rmask == 0b0111 {
                                        dp3_cb0_xyz.insert(reg);
                                    }
                                }
                            }
                            OP_DP2 => {
                                for &(_, reg, rmask) in &cb0_srcs {
                                    if rmask == 0b0101 {
                                        dp2_cb0_xz.insert(reg);
                                    }
                                }
                            }
                            OP_MOVC if ops.len() == 4 => {
                                let mut rt = None;
                                let mut rf = None;
                                for &(si, reg, rmask) in &cb0_srcs {
                                    if si == 1 && rmask == 0b0111 {
                                        rt = Some(reg);
                                    } else if si == 2 && rmask == 0b0111 {
                                        rf = Some(reg);
                                    }
                                }
                                if rt.is_some() || rf.is_some() {
                                    movc_cb0_xyz.push((rt, rf));
                                }
                            }
                            OP_MIN if ops.len() == 3 && cb0_srcs.len() == 2 => {
                                let (_, r0, m0) = cb0_srcs[0];
                                let (_, r1, m1) = cb0_srcs[1];
                                let single_comp = |m: u8| -> Option<usize> {
                                    match m {
                                        1 => Some(0),
                                        2 => Some(1),
                                        4 => Some(2),
                                        8 => Some(3),
                                        _ => None,
                                    }
                                };
                                if (r0 == 2699 || r0 == 2701)
                                    && m0 == 0b0010
                                    && (2750..=2780).contains(&r1)
                                {
                                    if let Some(c) = single_comp(m1) {
                                        min_sun_y_pairs.push((r0, r1, c));
                                    }
                                } else if (r1 == 2699 || r1 == 2701)
                                    && m1 == 0b0010
                                    && (2750..=2780).contains(&r0)
                                {
                                    if let Some(c) = single_comp(m0) {
                                        min_sun_y_pairs.push((r1, r0, c));
                                    }
                                }
                            }
                            _ => {}
                        }
                    }
                }
            }
            _ => {}
        }

        pc = end;
    }

    // Clamp sampler helper mask: exclude comparison samplers and any sampler used with mesh UVs (`v*`).
    out.matcap_or_clamp_samplers = (samp_matcap_dyn_lod | samp_ramp_sat_coord | samp_array_or_cube)
        & !samp_used_with_v_coord
        & !out.cmp_samplers;
    out.is_color_mask_zero_ps =
        !declares_output || (!declares_cb && o0_writes > 0 && o0_only_imm_bw);

    // Detect character light block base register (`2754` Body/Hair/Eye/Brow, `2756` Face, `2769` Sheer).
    // Requires ambient_tint reads `(base+2).w` & `(base+3).xy` plus one of:
    //   - daylight gate `ne 0, cb0[base].z`
    //   - outline signature `mul ..., cb0[base].z` & `div ..., cb0[base].x`
    //   - brow/accessory tint signature `ne 0, cb0[base+2].x` & `eq 0, cb0[base+2].w` & `eq 0, cb0[base+3].xy`
    for &b in &[2754usize, 2756usize, 2769usize] {
        let has_amb = (cb0_comp_reads.get(&(b + 2)).copied().unwrap_or(0) & 0b1000) != 0
            && (cb0_comp_reads.get(&(b + 3)).copied().unwrap_or(0) & 0b0011) == 0b0011;
        let has_day_gate = ne_z_regs.contains(&b);
        let has_outline_sig = mul_z_regs.contains(&b) && div_x_regs.contains(&b);
        let has_tint_only_sig = ne_x_regs.contains(&(b + 2))
            && eq_w_zero_regs.contains(&(b + 2))
            && eq_xy_zero_regs.contains(&(b + 3));
        if has_amb && (has_day_gate || has_outline_sig || has_tint_only_sig) {
            out.light_base = Some(b);
            break;
        }
    }

    if let Some(&(sun_r, cl_r, cl_c)) = min_sun_y_pairs.first() {
        out.pitch_clamp_reg = Some((cl_r, cl_c));
        out.sun_dir_reg = Some(sun_r);
    }

    // Body/Sheer sheen, spec-rim, and shadow-fill registers relative to `light_base`:
    //   (base+3).w = spec_rim_scale, (base+4).w = sheen_power,
    //   (base+5).x = sheen_intensity, (base+7).z = ambient_fill
    if let Some(b) = out.light_base {
        let r3w = (cb0_comp_reads.get(&(b + 3)).copied().unwrap_or(0) & 0b1000) != 0;
        let r4w = (cb0_comp_reads.get(&(b + 4)).copied().unwrap_or(0) & 0b1000) != 0;
        let r5x = (cb0_comp_reads.get(&(b + 5)).copied().unwrap_or(0) & 0b0001) != 0;
        let r7z = (cb0_comp_reads.get(&(b + 7)).copied().unwrap_or(0) & 0b0100) != 0;
        out.has_body_sheen_slots = r3w && r4w && r5x && r7z;
    }

    // Face SDF world-space HeadForward (`cb0[2703].xyz`) and HeadRight (`cb0[2704].xyz`):
    // both are dotted with light direction via `dp3`. Excludes Face-HairShadow (`cb0[2704].x`)
    // and non-character shaders that only dot one or multiply `cb0[2704]` as a color.
    out.uses_head_basis = dp3_cb0_xyz.contains(&2703) && dp3_cb0_xyz.contains(&2704);

    if out.sun_dir_reg.is_none() {
        if dp2_cb0_xz.contains(&2699) || dp3_cb0_xyz.contains(&2699) {
            out.sun_dir_reg = Some(2699);
        } else if dp2_cb0_xz.contains(&2701) || dp3_cb0_xyz.contains(&2701) {
            out.sun_dir_reg = Some(2701);
        } else if out.light_base.is_some() {
            if (cb0_comp_reads.get(&2699).copied().unwrap_or(0) & 0b0111) == 0b0111 {
                out.sun_dir_reg = Some(2699);
            } else if (cb0_comp_reads.get(&2701).copied().unwrap_or(0) & 0b0111) == 0b0111 {
                out.sun_dir_reg = Some(2701);
            }
        }
    }

    if let Some(b) = out.light_base {
        for &(rt, rf) in &movc_cb0_xyz {
            if rt == Some(b + 1) && matches!(rf, Some(2700) | Some(2702)) {
                out.sun_color_reg = rf;
                break;
            }
            if rf == Some(b + 1) && matches!(rt, Some(2700) | Some(2702)) {
                out.sun_color_reg = rt;
                break;
            }
        }
    }
    if out.sun_color_reg.is_none() {
        let reads_2700_xyz = (cb0_comp_reads.get(&2700).copied().unwrap_or(0) & 0b0111) == 0b0111;
        let reads_2702_xyz = (cb0_comp_reads.get(&2702).copied().unwrap_or(0) & 0b0111) == 0b0111;
        if out.sun_dir_reg == Some(2701) && reads_2702_xyz {
            out.sun_color_reg = Some(2702);
        } else if (out.light_base.is_some() || out.sun_dir_reg == Some(2699)) && reads_2700_xyz {
            out.sun_color_reg = Some(2700);
        }
    }

    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;

    #[test]
    fn malformed_and_empty_inputs_never_panic() {
        assert_eq!(reflect_ps(&[]), PsReflection::default());
        assert_eq!(reflect_ps(b"NOT_DXBC_HEADER_12345678901234567890"), PsReflection::default());
        // Truncated DXBC header claiming 1000 chunks
        let mut bad = vec![0u8; 40];
        bad[0..4].copy_from_slice(b"DXBC");
        bad[28..32].copy_from_slice(&1000u32.to_le_bytes());
        assert_eq!(reflect_ps(&bad), PsReflection::default());
    }

    #[test]
    fn real_azur_promilia_shader_suite() {
        let dir = std::env::var_os("APMI_SHADER_DIR")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(|| Path::new("shaders").to_path_buf());
        if !dir.is_dir() {
            return;
        }
        let try_load = |name: &str| -> Option<PsReflection> {
            let p = dir.join(name);
            p.is_file().then(|| {
                let bytes = std::fs::read(&p).expect(name);
                reflect_ps(&bytes)
            })
        };

        // 1. Character Body shader (`88b0981bb2c2eacc-ps`)
        if let Some(r) = try_load("88b0981bb2c2eacc-ps.bin") {
            assert_eq!(r.cmp_samplers, 1 << 6);
            assert_eq!(r.max_sampler_slot, 7);
            assert_eq!(r.shadow_tex_slots, 1 << 11);
            assert_eq!(r.max_tex_slot, 12);
            assert_eq!(r.matcap_or_clamp_samplers, (1 << 3) | (1 << 4)); // s3 MatCap + s4 Toon Ramp
            assert_eq!(r.light_base, Some(2754));
            assert_eq!(r.pitch_clamp_reg, Some((2758, 0)));
            assert!(r.has_body_sheen_slots);
            assert!(!r.uses_head_basis);
            assert_eq!(r.sun_dir_reg, Some(2699));
            assert_eq!(r.sun_color_reg, Some(2700));
        }

        // 2. Character Hair shader variant A (`643f5567b0e87f9b-ps`) — s0 cmp, s2 Toon Ramp, pitch cb0[2758].y
        if let Some(r) = try_load("643f5567b0e87f9b-ps.bin") {
            assert_eq!(r.cmp_samplers, 1 << 0);
            assert_eq!(r.max_sampler_slot, 4);
            assert_eq!(r.shadow_tex_slots, 1 << 0);
            assert_eq!(r.matcap_or_clamp_samplers, 1 << 2); // s2 Toon Ramp
            assert_eq!(r.light_base, Some(2754));
            assert_eq!(r.pitch_clamp_reg, Some((2758, 1)));
            assert!(!r.has_body_sheen_slots);
            assert!(!r.uses_head_basis);
            assert_eq!(r.sun_dir_reg, Some(2699));
            assert_eq!(r.sun_color_reg, Some(2700));
        }

        // 3. Character Hair shader variant B (`012b02208b528a94-ps`) — CUSTOMDATA ICB + texture2darray t1 + s3 Toon Ramp
        if let Some(r) = try_load("012b02208b528a94-ps.bin") {
            assert_eq!(r.cmp_samplers, 1 << 0);
            assert_eq!(r.max_sampler_slot, 5);
            assert_eq!(r.shadow_tex_slots, 1 << 0);
            assert_eq!(r.array_tex_slots, 1 << 1);
            assert_eq!(r.matcap_or_clamp_samplers, (1 << 1) | (1 << 3)); // s1 array + s3 Toon Ramp
            assert_eq!(r.light_base, Some(2754));
            assert_eq!(r.pitch_clamp_reg, Some((2758, 1)));
            assert!(!r.has_body_sheen_slots);
            assert!(!r.uses_head_basis);
        }

        // 4. Character Face shaders (`6648d754d9c99dad-ps`, `6fc116608bc0e2a2-ps`)
        for face in &["6648d754d9c99dad-ps.bin", "6fc116608bc0e2a2-ps.bin"] {
            if let Some(r) = try_load(face) {
                assert_eq!(r.cmp_samplers, 1 << 0);
                assert_eq!(r.shadow_tex_slots, 1 << 0);
                assert_eq!(r.matcap_or_clamp_samplers, 1 << 3); // s3 Toon Ramp (not tiled dissolve s4!)
                assert_eq!(r.light_base, Some(2756));
                assert_eq!(r.pitch_clamp_reg, Some((2760, 0)));
                assert!(!r.has_body_sheen_slots);
                assert!(r.uses_head_basis);
                assert_eq!(r.sun_dir_reg, Some(2699));
                assert_eq!(r.sun_color_reg, Some(2700));
            }
        }

        // 5. Face-HairShadow shaders (`ba051bb5131d069b-ps`, `c77a09214fdc9d22-ps`) — sun +2, NO head basis!
        for fhs in &["ba051bb5131d069b-ps.bin", "c77a09214fdc9d22-ps.bin"] {
            if let Some(r) = try_load(fhs) {
                assert_eq!(r.cmp_samplers, 1 << 5);
                assert_eq!(r.shadow_tex_slots, 1 << 5);
                assert_eq!(r.matcap_or_clamp_samplers, 1 << 2); // s2 Toon Ramp
                assert_eq!(r.light_base, Some(2756));
                assert_eq!(r.pitch_clamp_reg, Some((2760, 0)));
                assert!(!r.has_body_sheen_slots);
                assert!(!r.uses_head_basis);
                assert_eq!(r.sun_dir_reg, Some(2701));
                assert_eq!(r.sun_color_reg, Some(2702));
            }
        }

        // 6. Sheer/Transparent Back/Front shaders (`368d62b826fa70f6-ps`, `d279733877532c29-ps`) — base 2769 + sheen
        for sheer in &["368d62b826fa70f6-ps.bin", "d279733877532c29-ps.bin"] {
            if let Some(r) = try_load(sheer) {
                assert_eq!(r.cmp_samplers, 1 << 0);
                assert_eq!(r.max_sampler_slot, 8);
                assert_eq!(r.shadow_tex_slots, 1 << 0);
                assert_eq!(r.max_tex_slot, 12);
                assert_eq!(r.array_tex_slots, 1 << 1);
                assert_eq!(r.matcap_or_clamp_samplers, (1 << 1) | (1 << 5) | (1 << 6)); // s1 array, s5 MatCap, s6 Toon Ramp
                assert_eq!(r.light_base, Some(2769));
                assert_eq!(r.pitch_clamp_reg, Some((2773, 0)));
                assert!(r.has_body_sheen_slots);
                assert!(!r.uses_head_basis);
                assert_eq!(r.sun_dir_reg, Some(2699));
                assert_eq!(r.sun_color_reg, Some(2700));
            }
        }

        // 7. Cutout Body shader (`e9ebe605370ad586-ps`) — s7 cmp, s8/s9, t12 shadow, t13 array, t14
        if let Some(r) = try_load("e9ebe605370ad586-ps.bin") {
            assert_eq!(r.cmp_samplers, 1 << 7);
            assert_eq!(r.max_sampler_slot, 9);
            assert_eq!(r.shadow_tex_slots, 1 << 12);
            assert_eq!(r.max_tex_slot, 14);
            assert_eq!(r.array_tex_slots, 1 << 13);
            assert_eq!(r.matcap_or_clamp_samplers, (1 << 3) | (1 << 4) | (1 << 8)); // s3 MatCap, s4 Ramp, s8 array (NOT tiled dissolve s5!)
            assert_eq!(r.light_base, Some(2754));
            assert_eq!(r.pitch_clamp_reg, Some((2758, 0)));
            assert!(r.has_body_sheen_slots);
        }

        // 8. Outlines & Eye
        if let Some(r) = try_load("fad415343029f388-ps.bin") {
            // Body Outline
            assert_eq!(r.cmp_samplers, 1 << 4);
            assert_eq!(r.shadow_tex_slots, 1 << 5);
            assert_eq!(r.matcap_or_clamp_samplers, 1 << 3);
            assert_eq!(r.light_base, Some(2754));
            assert_eq!(r.pitch_clamp_reg, Some((2758, 0)));
            assert!(!r.has_body_sheen_slots);
        }

        if let Some(r) = try_load("7f822668ca1b1406-ps.bin") {
            // Hair Outline
            assert_eq!(r.cmp_samplers, 1 << 0);
            assert_eq!(r.shadow_tex_slots, 1 << 0);
            assert_eq!(r.matcap_or_clamp_samplers, 1 << 2);
            assert_eq!(r.light_base, Some(2754));
            assert_eq!(r.pitch_clamp_reg, Some((2758, 1)));
        }

        if let Some(r) = try_load("c40805243a785e0b-ps.bin") {
            // Eye
            assert_eq!(r.cmp_samplers, 0);
            assert_eq!(r.light_base, Some(2754));
            assert_eq!(r.pitch_clamp_reg, None);
            assert!(!r.has_body_sheen_slots);
            assert_eq!(r.sun_color_reg, Some(2700));
        }

        // 9. Non-character false-positive guards
        if let Some(r) = try_load("f1ba45a0fa9c5966-ps.bin") {
            // Sky shader
            assert_eq!(r.light_base, None);
            assert!(!r.has_body_sheen_slots);
            assert!(!r.uses_head_basis);
        }

        if let Some(r) = try_load("7f6fedbf7d413ef4-ps.bin") {
            // Non-face shader touching cb0[2703..2704]
            assert_eq!(r.light_base, None);
            assert!(!r.uses_head_basis);
        }

        for stencil_ps in &["9887d1a165def2c5-ps.bin", "d58870dfd6d912e5-ps.bin"] {
            if let Some(r) = try_load(stencil_ps) {
                assert!(r.is_color_mask_zero_ps);
            }
        }
        for regex_ps in &["b0913dfe2bf4e907-ps_regex.bin", "07c7684bfbb920a2-ps_regex.bin"] {
            if let Some(r) = try_load(regex_ps) {
                assert_eq!(r.light_base, Some(2754));
                assert!(r.has_body_sheen_slots);
            }
        }

        // 10. Sweep all .bin files in shader dir — must never panic and respect invariants
        for entry in std::fs::read_dir(&dir).expect("read_dir") {
            let path = entry.expect("entry").path();
            if path.extension().and_then(|e| e.to_str()) == Some("bin") {
                let bytes = std::fs::read(&path).expect("read");
                let r = reflect_ps(&bytes);
                assert!(r.max_sampler_slot <= 15);
                assert_eq!(r.matcap_or_clamp_samplers & r.cmp_samplers, 0);
            }
        }
    }
}
