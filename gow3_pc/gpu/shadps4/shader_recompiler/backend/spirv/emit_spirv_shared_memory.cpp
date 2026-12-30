// SPDX-FileCopyrightText: Copyright 2021 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include "shader_recompiler/backend/spirv/emit_spirv_instructions.h"
#include "shader_recompiler/backend/spirv/spirv_emit_context.h"

namespace Shader::Backend::SPIRV {

Id EmitLoadSharedU16(EmitContext& ctx, Id offset) {
    if (!ctx.profile.support_int16) {
        const Id index{ctx.OpShiftRightLogical(ctx.U32[1], offset, ctx.ConstU32(2U))};
        const Id pointer =
            ctx.EmitSharedMemoryAccess(ctx.shared_u16, ctx.shared_memory_u16, index);
        const Id dword{ctx.OpLoad(ctx.U32[1], pointer)};
        const Id half_index{ctx.OpBitwiseAnd(
            ctx.U32[1], ctx.OpShiftRightLogical(ctx.U32[1], offset, ctx.ConstU32(1U)),
            ctx.ConstU32(1U))};
        const Id bit_shift{ctx.OpShiftLeftLogical(ctx.U32[1], half_index, ctx.ConstU32(4U))};
        return ctx.OpBitwiseAnd(ctx.U32[1],
                                ctx.OpShiftRightLogical(ctx.U32[1], dword, bit_shift),
                                ctx.ConstU32(0xffffU));
    }
    const Id shift_id{ctx.ConstU32(1U)};
    const Id index{ctx.OpShiftRightLogical(ctx.U32[1], offset, shift_id)};
    const Id pointer = ctx.EmitSharedMemoryAccess(ctx.shared_u16, ctx.shared_memory_u16, index);
    return ctx.OpLoad(ctx.U16, pointer);
}

Id EmitLoadSharedU32(EmitContext& ctx, Id offset) {
    const Id shift_id{ctx.ConstU32(2U)};
    const Id index{ctx.OpShiftRightLogical(ctx.U32[1], offset, shift_id)};
    const Id pointer = ctx.EmitSharedMemoryAccess(ctx.shared_u32, ctx.shared_memory_u32, index);
    return ctx.OpLoad(ctx.U32[1], pointer);
}

Id EmitLoadSharedU64(EmitContext& ctx, Id offset) {
    const Id shift_id{ctx.ConstU32(3U)};
    const Id index{ctx.OpShiftRightLogical(ctx.U32[1], offset, shift_id)};
    const Id pointer = ctx.EmitSharedMemoryAccess(ctx.shared_u64, ctx.shared_memory_u64, index);
    return ctx.OpLoad(ctx.U64, pointer);
}

void EmitWriteSharedU16(EmitContext& ctx, Id offset, Id value) {
    if (!ctx.profile.support_int16) {
        const Id index{ctx.OpShiftRightLogical(ctx.U32[1], offset, ctx.ConstU32(2U))};
        const Id pointer =
            ctx.EmitSharedMemoryAccess(ctx.shared_u16, ctx.shared_memory_u16, index);
        const Id half_index{ctx.OpBitwiseAnd(
            ctx.U32[1], ctx.OpShiftRightLogical(ctx.U32[1], offset, ctx.ConstU32(1U)),
            ctx.ConstU32(1U))};
        const Id bit_shift{ctx.OpShiftLeftLogical(ctx.U32[1], half_index, ctx.ConstU32(4U))};
        const Id mask{ctx.OpShiftLeftLogical(ctx.U32[1], ctx.ConstU32(0xffffU), bit_shift)};
        const Id keep_mask{ctx.OpNot(ctx.U32[1], mask)};
        const Id scope{ctx.ConstU32(static_cast<u32>(spv::Scope::Workgroup))};
        const Id semantics{ctx.u32_zero_value};
        const Id loop_header{ctx.OpLabel()};
        const Id loop_body{ctx.OpLabel()};
        const Id loop_continue{ctx.OpLabel()};
        const Id loop_merge{ctx.OpLabel()};

        ctx.OpBranch(loop_header);
        ctx.AddLabel(loop_header);
        ctx.OpLoopMerge(loop_merge, loop_continue, spv::LoopControlMask::MaskNone);
        ctx.OpBranch(loop_body);

        ctx.AddLabel(loop_body);
        const Id expected{ctx.OpAtomicLoad(ctx.U32[1], pointer, scope, semantics)};
        const Id preserved{ctx.OpBitwiseAnd(ctx.U32[1], expected, keep_mask)};
        const Id inserted{ctx.OpShiftLeftLogical(
            ctx.U32[1], ctx.OpBitwiseAnd(ctx.U32[1], value, ctx.ConstU32(0xffffU)), bit_shift)};
        const Id desired{ctx.OpBitwiseOr(ctx.U32[1], preserved, inserted)};
        const Id observed{ctx.OpAtomicCompareExchange(ctx.U32[1], pointer, scope, semantics,
                                                      semantics, desired, expected)};
        const Id success{ctx.OpIEqual(ctx.U1[1], observed, expected)};
        ctx.OpBranchConditional(success, loop_merge, loop_continue);

        ctx.AddLabel(loop_continue);
        ctx.OpBranch(loop_header);
        ctx.AddLabel(loop_merge);
        return;
    }
    const Id shift{ctx.ConstU32(1U)};
    const Id index{ctx.OpShiftRightLogical(ctx.U32[1], offset, shift)};
    const Id pointer = ctx.EmitSharedMemoryAccess(ctx.shared_u16, ctx.shared_memory_u16, index);
    ctx.OpStore(pointer, value);
}

void EmitWriteSharedU32(EmitContext& ctx, Id offset, Id value) {
    const Id shift{ctx.ConstU32(2U)};
    const Id index{ctx.OpShiftRightLogical(ctx.U32[1], offset, shift)};
    const Id pointer = ctx.EmitSharedMemoryAccess(ctx.shared_u32, ctx.shared_memory_u32, index);
    ctx.OpStore(pointer, value);
}

void EmitWriteSharedU64(EmitContext& ctx, Id offset, Id value) {
    const Id shift{ctx.ConstU32(3U)};
    const Id index{ctx.OpShiftRightLogical(ctx.U32[1], offset, shift)};
    const Id pointer = ctx.EmitSharedMemoryAccess(ctx.shared_u64, ctx.shared_memory_u64, index);
    ctx.OpStore(pointer, value);
}

} // namespace Shader::Backend::SPIRV
